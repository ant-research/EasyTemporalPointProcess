import inspect
"""Structured marks in the models (#155, phase 2): embeddings, heads, prediction, metrics."""
import json

import numpy as np
import pytest
import torch
import yaml
from torch import nn

import easy_tpp.default_registers.register_metrics  # noqa: F401  (registers the metrics)
from easy_tpp.config_factory import ModelConfig, RunnerConfig
from easy_tpp.model import BaseModel
from easy_tpp.model.structured_marks import MarkEmbedding
from easy_tpp.runner import Runner
from easy_tpp.utils import MetricsHelper, logger

from tests.test_structured_events_data import make_loader, specs, write_json

NUM_S, NUM_O, NUM_P = 4, 5, 3
LENGTHS = (6, 5, 4)
DIMS = dict(dim_subject=NUM_S, dim_object=NUM_O, dim_predicate=NUM_P, mark_projection='predicate')


@pytest.fixture(autouse=True)
def _offline(local_datasets):
    yield


def make_records(lengths=LENGTHS, seed=0):
    rng = np.random.RandomState(seed)
    records = []
    for n in lengths:
        gaps = rng.uniform(0.2, 1.0, n)
        gaps[0] = 0.
        predicate = rng.randint(0, NUM_P, n).tolist()
        records.append({'dim_process': NUM_P, 'seq_len': n,
                        'time_since_start': np.cumsum(gaps).tolist(),
                        'time_since_last_event': gaps.tolist(),
                        'type_event': predicate, 'predicate': predicate,
                        'subject': rng.randint(0, NUM_S, n).tolist(),
                        'object': rng.randint(0, NUM_O, n).tolist()})
    return records


@pytest.fixture
def batch(tmp_path):
    write_json(tmp_path, make_records())
    loader = make_loader(tmp_path, specs(**DIMS), batch_size=3)
    return dict(next(iter(loader.get_loader('train'))))


def build(factory, name='THP', on=True, seed=3, **structured):
    config = factory(name)
    config.structured_marks = on
    config.structured = dict(num_subjects=NUM_S, num_objects=NUM_O, num_predicates=NUM_P, **structured)
    torch.manual_seed(seed)
    return BaseModel.generate_model_from_config(config).eval()


def heads_logits(model, batch):
    mask = batch['seq_non_pad_mask']
    return model.structured_heads(model.layer_type_emb, batch['type_seqs'], batch['subject_seqs'],
                                  batch['object_seqs'], batch['time_delta_seqs'], batch['predicate_seqs'], mask)


def hand_nll(model, batch):
    """Per-event -log P(s) - log P(o) from the heads' own logits, looped by hand."""
    s_logits, o_logits, _ = heads_logits(model, batch)
    s_logp, o_logp = s_logits.log_softmax(-1), o_logits.log_softmax(-1)
    total = 0.
    for b in range(batch['type_seqs'].shape[0]):
        for i in range(1, batch['type_seqs'].shape[1]):
            if not batch['seq_non_pad_mask'][b, i]:
                continue
            total -= s_logp[b, i - 1, batch['subject_seqs'][b, i]].item()
            total -= o_logp[b, i - 1, batch['object_seqs'][b, i]].item()
    return total


# ---------------------------------------------------------------- default off
@pytest.mark.parametrize('name', ['NHP', 'THP', 'RMTPP', 'IntensityFree'])
def test_default_off_is_unchanged(name, model_config_factory, batch):
    model = build(model_config_factory, name, on=False)
    assert type(model.layer_type_emb) is nn.Embedding
    assert not model.structured_marks and not hasattr(model, 'structured_heads')
    keys = set(model.state_dict())
    assert not any('subject_emb' in k or 'object_emb' in k or 'structured' in k for k in keys)
    flat = {k: v for k, v in batch.items() if k not in ('subject_seqs', 'predicate_seqs', 'object_seqs')}
    loss_with, n_with = model.loglike_loss(**batch)
    loss_without, n_without = model.loglike_loss(**flat)
    assert torch.equal(loss_with, loss_without) and n_with == n_without
    assert not hasattr(model, 'last_loss_parts')


def test_flag_default_is_off_in_schema():
    config = ModelConfig()
    assert config.structured_marks is False and config.structured is None


def test_structured_state_dict_extends_flat_keys(model_config_factory):
    off = build(model_config_factory, 'THP', on=False)
    on = build(model_config_factory, 'THP', on=True)
    extra = set(on.state_dict()) - set(off.state_dict())
    assert set(off.state_dict()) <= set(on.state_dict())
    assert all(k.startswith(('structured_heads.', 'layer_type_emb.')) for k in extra)
    assert 'layer_type_emb.weight' in off.state_dict()
    assert isinstance(on.layer_type_emb, nn.Embedding) and isinstance(on.layer_type_emb, MarkEmbedding)


# ---------------------------------------------------------------- likelihood
@pytest.mark.parametrize('name', ['THP', 'NHP', 'RMTPP', 'IntensityFree'])
def test_loss_is_base_plus_head_nll(name, model_config_factory, batch):
    model = build(model_config_factory, name)
    loss, num_events = model.loglike_loss(**batch)
    with model.layer_type_emb.bind(batch['type_seqs'], batch['subject_seqs'], batch['object_seqs']):
        base, base_events = inspect.unwrap(type(model).loglike_loss)(model, **batch)
    assert num_events == base_events
    nll = hand_nll(model, batch)
    assert loss.item() == pytest.approx(base.item() + nll, rel=1e-5, abs=1e-4)
    parts = model.last_loss_parts
    assert set(parts) == {'base', 'subject', 'object'}
    assert parts['base'] == pytest.approx(base.item(), rel=1e-5)
    assert parts['subject'] + parts['object'] == pytest.approx(nll, rel=1e-5, abs=1e-4)


def test_flat_batch_with_flag_on_is_base_loss(model_config_factory, batch):
    model = build(model_config_factory)
    flat = {k: v for k, v in batch.items() if k not in ('subject_seqs', 'predicate_seqs', 'object_seqs')}
    loss, _ = model.loglike_loss(**flat)
    reference, _ = inspect.unwrap(type(model).loglike_loss)(model, **flat)
    assert torch.equal(loss, reference)
    assert model.last_loss_parts == {}


def test_score_mask_restricts_the_head_terms(model_config_factory, batch):
    model = build(model_config_factory)
    score = batch['seq_non_pad_mask'].clone()
    score[:, :3] = False
    s_logits, o_logits, _ = heads_logits(model, batch)
    nll, parts = model.structured_heads.nll(
        model.layer_type_emb, batch['type_seqs'], batch['subject_seqs'], batch['object_seqs'],
        batch['time_delta_seqs'], batch['predicate_seqs'], batch['seq_non_pad_mask'], score)
    expected = 0.
    for b in range(3):
        for i in range(3, batch['type_seqs'].shape[1]):
            if batch['seq_non_pad_mask'][b, i]:
                expected -= s_logits.log_softmax(-1)[b, i - 1, batch['subject_seqs'][b, i]].item()
                expected -= o_logits.log_softmax(-1)[b, i - 1, batch['object_seqs'][b, i]].item()
    assert nll.item() == pytest.approx(expected, rel=1e-5)


def test_padding_is_ignored(model_config_factory, batch):
    model = build(model_config_factory)
    changed = {k: v.clone() if torch.is_tensor(v) else v for k, v in batch.items()}
    pad = ~batch['seq_non_pad_mask']
    assert pad.any()
    changed['subject_seqs'][pad] = 1
    changed['object_seqs'][pad] = 2
    model.loglike_loss(**batch)
    before = dict(model.last_loss_parts)
    model.loglike_loss(**changed)
    assert model.last_loss_parts['subject'] == pytest.approx(before['subject'], rel=1e-6)
    assert model.last_loss_parts['object'] == pytest.approx(before['object'], rel=1e-6)
    assert hand_nll(model, batch) == pytest.approx(before['subject'] + before['object'], rel=1e-5)


def test_heads_are_causal(model_config_factory, batch):
    model = build(model_config_factory)
    s0, o0, _ = heads_logits(model, batch)
    i = 3  # event 3 of the first (length 6) sequence
    for field in ('subject_seqs', 'object_seqs'):
        changed = {k: v.clone() if torch.is_tensor(v) else v for k, v in batch.items()}
        vocab = NUM_S if field == 'subject_seqs' else NUM_O
        changed[field][0, i] = (changed[field][0, i] + 1) % vocab
        s1, o1, _ = heads_logits(model, changed)
        # logits index j scores event j + 1: events <= i read states built from events < i
        assert torch.equal(s1[0, :i], s0[0, :i])
        assert torch.equal(o1[0, :i - 1], o0[0, :i - 1])
        assert not torch.equal(s1[0, i:], s0[0, i:])      # later events see the perturbed event
        assert not torch.equal(o1[0, i:], o0[0, i:])
        assert torch.equal(s1[1:], s0[1:]) and torch.equal(o1[1:], o0[1:])  # other rows untouched
    # event i's own object and subject logits do not depend on its own object
    changed = {k: v.clone() if torch.is_tensor(v) else v for k, v in batch.items()}
    changed['object_seqs'][0, i] = (changed['object_seqs'][0, i] + 1) % NUM_O
    s1, o1, _ = heads_logits(model, changed)
    assert torch.equal(o1[0, :i], o0[0, :i])


# ---------------------------------------------------------------- embedding binding
def test_binding_changes_the_base_input_and_unbound_is_flat(model_config_factory, batch):
    model = build(model_config_factory, embed_combine='sum')
    emb = model.layer_type_emb
    types = batch['type_seqs']
    flat = nn.Embedding.forward(emb, types)
    assert torch.equal(emb(types), flat)  # unbound
    with emb.bind(types, batch['subject_seqs'], batch['object_seqs']):
        bound = emb(types)
        prefix = emb(types[:, :-1])
        other = emb(types.flip(0))  # not the bound ids: flat
        extended = emb(torch.cat([types, types[:, :1]], dim=1))
    expected = flat + emb.subject_emb(batch['subject_seqs']) + emb.object_emb(batch['object_seqs'])
    torch.testing.assert_close(bound, expected)
    torch.testing.assert_close(prefix, expected[:, :-1])
    assert torch.equal(other, nn.Embedding.forward(emb, types.flip(0)))
    torch.testing.assert_close(extended[:, :-1], expected)
    assert torch.equal(extended[:, -1], flat[:, 0])  # appended events carry no subject/object
    assert torch.equal(emb(types), flat)  # binding is released
    pad = ~batch['seq_non_pad_mask']
    assert torch.equal(bound[pad], torch.zeros_like(bound[pad]))


def test_subjects_change_the_base_loss(model_config_factory, batch):
    model = build(model_config_factory)
    model.loglike_loss(**batch)
    base = model.last_loss_parts['base']
    changed = dict(batch, subject_seqs=torch.where(batch['subject_seqs'] < NUM_S,
                                                   (batch['subject_seqs'] + 1) % NUM_S, batch['subject_seqs']))
    model.loglike_loss(**changed)
    assert model.last_loss_parts['base'] != pytest.approx(base, rel=1e-6)


def test_concat_and_shared_entity(model_config_factory, batch):
    model = build(model_config_factory, embed_combine='concat')
    assert model.layer_type_emb.merge is not None
    loss, _ = model.loglike_loss(**batch)
    assert torch.isfinite(loss)
    config = model_config_factory('THP')
    config.structured_marks = True
    config.structured = dict(num_subjects=4, num_objects=4, num_predicates=NUM_P, shared_entity=True)
    shared = BaseModel.generate_model_from_config(config)
    assert shared.layer_type_emb.object_emb is shared.layer_type_emb.subject_emb


def test_gradients_reach_heads_and_embeddings(model_config_factory, batch):
    model = build(model_config_factory)
    model.train()
    loss, _ = model.loglike_loss(**batch)
    loss.backward()
    names = ('layer_type_emb.weight', 'layer_type_emb.subject_emb.weight', 'layer_type_emb.object_emb.weight',
             'structured_heads.subject_head.0.weight', 'structured_heads.object_head.0.weight',
             'structured_heads.gru.weight_ih_l0', 'structured_heads.h0')
    grads = dict(model.named_parameters())
    for name in names:
        assert grads[name].grad is not None and grads[name].grad.abs().sum() > 0, name
    # the head loss alone reaches the history encoder through the embeddings
    model.zero_grad()
    nll, _ = model.structured_heads.nll(model.layer_type_emb, batch['type_seqs'], batch['subject_seqs'],
                                        batch['object_seqs'], batch['time_delta_seqs'],
                                        batch['predicate_seqs'], batch['seq_non_pad_mask'])
    nll.backward()
    assert grads['layer_type_emb.subject_emb.weight'].grad.abs().sum() > 0


# ---------------------------------------------------------------- unsupported cases
def test_s2p2_raises(model_config_factory):
    config = model_config_factory('S2P2')
    config.structured_marks = True
    config.structured = dict(num_subjects=NUM_S, num_objects=NUM_O, num_predicates=NUM_P)
    with pytest.raises(ValueError, match='structured_marks'):
        BaseModel.generate_model_from_config(config)
    with pytest.raises(ValueError, match='S2P2'):
        ModelConfig(model_id='S2P2', structured_marks=True)


def test_set_valued_fields_raise(model_config_factory, batch):
    model = build(model_config_factory)
    sets = dict(batch, subject_seqs=batch['subject_seqs'][..., None],
                set_mask=torch.ones(*batch['type_seqs'].shape, 1, dtype=torch.bool))
    # groups need set_marks as well (tests/test_structured_sets.py)
    with pytest.raises(NotImplementedError, match='set_marks'):
        model.loglike_loss(**sets)
    with pytest.raises(NotImplementedError, match='set_marks'):
        model.predict_one_step_at_every_event(**sets)
    with pytest.raises(NotImplementedError, match='set_marks'):
        model.loglike_loss(**dict(batch, type_set_seqs=batch['type_seqs'][..., None]))


def test_only_one_of_subject_and_object_raises(model_config_factory, batch):
    model = build(model_config_factory)
    with pytest.raises(ValueError, match='both'):
        model.loglike_loss(**{k: v for k, v in batch.items() if k != 'object_seqs'})


def test_config_validation_and_missing_vocabulary(model_config_factory):
    for bad in (dict(factorisation='spo'), dict(history_encoder='lstm'), dict(embed_combine='mean'),
                dict(history_hidden=0)):
        with pytest.raises(ValueError, match='structured'):
            ModelConfig(structured_marks=True, structured=bad)
    config = model_config_factory('THP')
    config.structured_marks = True
    with pytest.raises(ValueError, match='vocabulary'):
        BaseModel.generate_model_from_config(config)
    config.structured = dict(num_subjects=NUM_S, num_objects=NUM_O, num_predicates=NUM_P + 1)
    with pytest.raises(ValueError, match='num_event_types'):
        BaseModel.generate_model_from_config(config)


# ---------------------------------------------------------------- prediction and metrics
def test_one_step_prediction_appends_subject_and_object(model_config_factory, batch):
    model = build(model_config_factory)
    flat_model = build(model_config_factory, on=False)
    with torch.no_grad():
        out = model.predict_one_step_at_every_event(**batch)  # padded rows exercise the regrouping path
        flat_out = flat_model.predict_one_step_at_every_event(
            **{k: v for k, v in batch.items() if k not in ('subject_seqs', 'predicate_seqs', 'object_seqs')})
    assert len(out) == 4 and len(flat_out) == 2
    shape = (3, batch['type_seqs'].shape[1] - 1)
    assert all(tuple(t.shape) == shape for t in out)
    marks = model.layer_type_emb
    with torch.no_grad():
        h = model.structured_heads.history(marks, batch['type_seqs'], batch['subject_seqs'], batch['object_seqs'],
                                           batch['time_delta_seqs'], batch['seq_non_pad_mask'])
        s = model.structured_heads.subject_logits(marks, h, out[1]).argmax(-1)
        o = model.structured_heads.object_logits(marks, h, out[1], s).argmax(-1)
    assert torch.equal(out[2], s) and torch.equal(out[3], o)


def test_metrics_on_a_hand_made_example():
    mask = np.array([[True, True, True], [True, True, False]])
    preds = [np.zeros((2, 3)), np.array([[0, 1, 2], [1, 1, 0]]),
             np.array([[1, 2, 3], [0, 0, 0]]), np.array([[4, 4, 4], [1, 2, 0]])]
    labels = [np.zeros((2, 3)), np.array([[0, 1, 0], [1, 0, 0]]),
              np.array([[1, 2, 0], [0, 1, 9]]), np.array([[4, 0, 4], [1, 2, 0]])]
    names = ['subject_acc', 'object_acc', 'triple_acc', 'acc']
    result = MetricsHelper.get_metrics_callback_from_names(names)(preds, labels, seq_mask=mask)
    # scored positions: (0,0) (0,1) (0,2) (1,0) (1,1)
    assert result['subject_acc'] == pytest.approx(3 / 5)   # misses (0,2) and (1,1)
    assert result['object_acc'] == pytest.approx(4 / 5)    # misses (0,1)
    # predicate hits: (0,0) (0,1) (1,0); all three fields right: (0,0), (1,0)
    assert result['triple_acc'] == pytest.approx(2 / 5)
    assert result['acc'] == pytest.approx(3 / 5)
    flat = MetricsHelper.get_metrics_callback_from_names(names)(preds[:2], labels[:2], seq_mask=mask)
    assert set(flat) == {'acc'}


# ---------------------------------------------------------------- runner
@pytest.mark.slow
def test_runner_train_and_evaluate(tmp_path, monkeypatch, model_config_factory, contract_cpu):
    monkeypatch.chdir(tmp_path)
    data_path = tmp_path / 'data.json'
    data_path.write_text(json.dumps(make_records((6, 5, 6, 4))))
    model_config = model_config_factory('THP').get_yaml_config()
    model_config['structured_marks'] = True
    raw = dict(
        base_config=dict(stage='train', backend='torch', dataset_id='local', runner_id='std_tpp',
                         model_id='THP', exp_id='structured', base_dir=str(tmp_path / 'runs')),
        data_config=dict(train_dir=str(data_path), valid_dir=str(data_path), test_dir=str(data_path),
                         data_format='json',
                         data_specs=dict(num_event_types=NUM_P, pad_token_id=NUM_P, padding_side='right', **DIMS)),
        model_config=model_config,
        trainer_config=dict(batch_size=2, max_epoch=1, shuffle=False, gpu=-1, seed=71, use_tfb=False,
                            metrics=['rmse', 'acc', 'subject_acc', 'object_acc', 'triple_acc']))
    original_handlers = set(logger.handlers)
    try:
        runner = Runner.build_from_config(RunnerConfig.parse_from_yaml_config(yaml.safe_load(yaml.safe_dump(raw)),
                                                                              direct_parse=True))
        assert isinstance(runner.model.layer_type_emb, MarkEmbedding)
        assert runner.model.layer_type_emb.num_subjects == NUM_S
        before = {k: v.clone() for k, v in runner.model.state_dict().items()}
        runner.train()
        after = runner.model.state_dict()
        assert not torch.equal(before['structured_heads.subject_head.0.weight'],
                               after['structured_heads.subject_head.0.weight'])
        assert runner.model.last_loss_parts['subject'] > 0
        metrics = runner.evaluate()
        for name in ('loglike', 'rmse', 'acc', 'subject_acc', 'object_acc', 'triple_acc'):
            assert np.isfinite(metrics[name]), name
        assert 0 <= metrics['triple_acc'] <= min(metrics['subject_acc'], metrics['object_acc'], metrics['acc'])
    finally:
        for handler in set(logger.handlers) - original_handlers:
            handler.close()
            logger.removeHandler(handler)


def test_head_likelihood_does_not_depend_on_padding_side(model_config_factory, tmp_path):
    """Left padding must not feed pad events into the history encoder."""
    write_json(tmp_path, make_records())
    parts = {}
    for side in ('right', 'left'):
        loader = make_loader(tmp_path, specs(**DIMS, padding_side=side), batch_size=3)
        batch = dict(next(iter(loader.get_loader('train'))))
        if side == 'left':
            assert not batch['seq_non_pad_mask'][:, 0].all()  # the short rows really are left padded
        model = build(model_config_factory)
        with torch.no_grad():
            model.loglike_loss(**batch)
        parts[side] = dict(model.last_loss_parts)
    for key in ('subject', 'object'):
        assert parts['left'][key] == pytest.approx(parts['right'][key], rel=1e-5), key


def test_default_embed_combine_is_learned_merge(model_config_factory):
    # Summing three embeddings triples the input variance; RMTPP's RNN trains poorly on it.
    model = build(model_config_factory, name='RMTPP')
    assert model.layer_type_emb.merge is not None


def test_binding_applies_to_stacked_histories(model_config_factory, batch):
    """#230: types stacked r times (as AttNHP does per sample time) get the bound subject/object embeddings."""
    emb = build(model_config_factory, embed_combine='sum').layer_type_emb
    types = batch['type_seqs']
    with emb.bind(types, batch['subject_seqs'], batch['object_seqs']):
        bound = emb(types)
        stacked = emb(types.expand(4, -1, -1).reshape(4 * types.shape[0], -1))
    torch.testing.assert_close(stacked, bound.repeat(4, 1, 1))


def test_attnhp_sample_time_intensity_matches_event_intensity(model_config_factory, batch):
    """#230: with structured marks, AttNHP's intensity at the true next time (sample-time path, used by the
    compensator, thinning and forecasts) equals the intensity used for the event term of the likelihood."""
    model = build(model_config_factory, name='AttNHP', embed_combine='sum')
    ts, dts, ks = batch['time_seqs'], batch['time_delta_seqs'], batch['type_seqs']
    attn = batch['attention_mask'][:, :-1, :-1]
    mask = batch['seq_non_pad_mask'][:, 1:]
    with torch.no_grad(), model.layer_type_emb.bind(ks, batch['subject_seqs'], batch['object_seqs']):
        at_event = model.layer_intensity(model.forward(ts[:, :-1], ks[:, :-1], attn, ts[:, 1:]))
        sampled = model.compute_intensities_at_sample_times(ts[:, :-1], dts[:, :-1], ks[:, :-1],
                                                            torch.stack([dts[:, 1:], dts[:, 1:]], -1),
                                                            attention_mask=attn)
        changed = torch.where(batch['subject_seqs'] < NUM_S, (batch['subject_seqs'] + 1) % NUM_S,
                              batch['subject_seqs'])
    with torch.no_grad(), model.layer_type_emb.bind(ks, changed, batch['object_seqs']):
        sampled_changed = model.compute_intensities_at_sample_times(ts[:, :-1], dts[:, :-1], ks[:, :-1],
                                                                    torch.stack([dts[:, 1:], dts[:, 1:]], -1),
                                                                    attention_mask=attn)
    for k in range(2):
        torch.testing.assert_close(sampled[:, :, k][mask], at_event[mask], rtol=1e-5, atol=1e-6)
    assert not torch.allclose(sampled[mask], sampled_changed[mask])  # subjects reach the sample-time path
