"""Groups of structured events: set_marks with structured_marks (#194)."""
import itertools
import json
import math
from collections import Counter

import numpy as np
import pytest
import torch
import yaml

import easy_tpp.default_registers.register_metrics  # noqa: F401  (registers the metrics)
from easy_tpp.config_factory import RunnerConfig
from easy_tpp.model import BaseModel
from easy_tpp.model.set_marks import log_arrangements
from easy_tpp.model.structured_marks import StructuredSetEmbedding
from easy_tpp.runner import Runner
from easy_tpp.utils import MetricsHelper, logger

from tests.test_structured_events_data import make_loader, specs, write_json
from tests.test_set_marks import randomise_head
from tests.test_structured_marks import DIMS, NUM_O, NUM_P, NUM_S

# daily data: several (predicate, subject, object) events per day, some repeated
DAYS = [
    [(0., [(0, 1, 2), (0, 1, 2), (2, 3, 0)]), (1., [(1, 0, 4)]), (2., [(0, 2, 1), (1, 2, 1)]),
     (3., [(2, 3, 3)]), (4., [(0, 1, 2), (2, 0, 0), (2, 0, 0)])],
    [(0.5, [(1, 1, 1)]), (1.5, [(0, 3, 4), (0, 2, 4)]), (2.5, [(2, 1, 0)]), (3.0, [(1, 0, 3), (1, 0, 3)])],
    [(0., [(2, 2, 2)]), (0.7, [(0, 0, 0)]), (1.4, [(1, 3, 1), (0, 1, 1)])],
]


def day_records(days=DAYS):
    records = []
    for seq in days:
        times, preds, subs, objs = [], [], [], []
        for t, elements in seq:
            for p, s, o in elements:
                times.append(t)
                preds.append(p)
                subs.append(s)
                objs.append(o)
        deltas = [0.] + [b - a for a, b in zip(times, times[1:])]
        records.append({'dim_process': NUM_P, 'seq_len': len(times), 'time_since_start': times,
                        'time_since_last_event': deltas, 'type_event': preds, 'predicate': preds,
                        'subject': subs, 'object': objs})
    return records


@pytest.fixture(autouse=True)
def _offline(local_datasets):
    yield


def load(tmp_path, days=DAYS, side='right'):
    write_json(tmp_path, day_records(days))
    loader = make_loader(tmp_path, specs(**{**DIMS, 'padding_side': side}), batch_size=3, tie_policy='group')
    return dict(next(iter(loader.get_loader('train'))))


@pytest.fixture
def groups(tmp_path):
    return load(tmp_path)


def build(factory, name='THP', dist='count', set_marks=True, seed=3):
    config = factory(name)
    config.structured_marks = True
    config.structured = dict(num_subjects=NUM_S, num_objects=NUM_O, num_predicates=NUM_P)
    config.set_marks, config.set_distribution = set_marks, dist
    torch.manual_seed(seed)
    return BaseModel.generate_model_from_config(config).eval()


def test_batch_holds_groups_of_triples(groups):
    assert groups['subject_seqs'].dim() == 3 and groups['object_seqs'].dim() == 3
    assert groups['predicate_seqs'].dim() == 3 and groups['set_mask'].dim() == 3
    assert int(groups['set_size'].max()) == 3


@pytest.mark.parametrize('name', ['NHP', 'THP', 'RMTPP', 'SAHP', 'AttNHP', 'ODETPP', 'ITHP'])
def test_loss_decomposes_into_its_parts(name, model_config_factory, groups, contract_cpu):
    model = build(model_config_factory, name)
    assert isinstance(model.layer_type_emb, StructuredSetEmbedding)
    loss, num_events = model.loglike_loss(**groups)
    parts = model.last_loss_parts
    assert torch.isfinite(loss) and set(parts) == {'base', 'set', 'subject', 'object', 'arrangements'}
    total = parts['base'] + parts['set'] + parts['subject'] + parts['object'] - parts['arrangements']
    assert loss.item() == pytest.approx(total, rel=1e-5, abs=1e-5)
    assert num_events == int(groups['seq_non_pad_mask'][:, 1:].sum())


def test_element_terms_by_hand(model_config_factory, groups, contract_cpu):
    model = build(model_config_factory, 'NHP')
    model.loglike_loss(**groups)
    parts = model.last_loss_parts
    types, mask = groups['type_seqs'], groups['seq_non_pad_mask']
    with torch.no_grad(), model.layer_type_emb.bind_set(types, groups['predicate_seqs'], groups['set_mask'],
                                                        subject=groups['subject_seqs'], obj=groups['object_seqs']):
        h = model.structured_heads.history_from_embeddings(model.layer_type_emb(types[:, :-1]),
                                                           groups['time_delta_seqs'], mask)
    heads, marks = model.structured_heads, model.layer_type_emb
    subject = obj = arrangements = 0.
    for b in range(types.shape[0]):
        for i in range(1, types.shape[1]):
            if not mask[b, i]:
                continue
            elements = []
            for j in range(groups['set_mask'].shape[-1]):
                if not groups['set_mask'][b, i, j]:
                    continue
                p, s, o = (int(groups[k][b, i, j]) for k in ('predicate_seqs', 'subject_seqs', 'object_seqs'))
                elements.append((p, s, o))
                with torch.no_grad():
                    hp = h[b, i - 1][None]
                    ps = heads.subject_logits(marks, hp, torch.tensor([p])).log_softmax(-1)[0, s]
                    po = heads.object_logits(marks, hp, torch.tensor([p]), torch.tensor([s])).log_softmax(-1)[0, o]
                subject -= ps.item()
                obj -= po.item()
            marks_count = Counter(e[0] for e in elements)
            arrangements += sum(math.lgamma(n + 1) for n in marks_count.values())
            arrangements -= sum(math.lgamma(m + 1) for m in Counter(elements).values())
    assert parts['subject'] == pytest.approx(subject, rel=1e-5)
    assert parts['object'] == pytest.approx(obj, rel=1e-5)
    assert parts['arrangements'] == pytest.approx(arrangements, rel=1e-6, abs=1e-6)
    assert arrangements > 0   # the data have groups with distinct elements of the same predicate


def test_group_probabilities_sum_to_one(model_config_factory, contract_cpu):
    """Given the predicate multiset {0, 0, 1}, the probabilities of all unordered groups of triples sum to 1."""
    model = build(model_config_factory, 'NHP')
    heads, marks = model.structured_heads, model.layer_type_emb
    torch.manual_seed(0)
    h = torch.randn(1, heads.history_hidden)
    with torch.no_grad():
        table = torch.zeros(NUM_P, NUM_S, NUM_O)
        for p in range(NUM_P):
            ls = heads.subject_logits(marks, h, torch.tensor([p])).log_softmax(-1)[0]
            for s in range(NUM_S):
                lo = heads.object_logits(marks, h, torch.tensor([p]), torch.tensor([s])).log_softmax(-1)[0]
                table[p, s] = ls[s] + lo
    pairs = list(itertools.product(range(NUM_S), range(NUM_O)))
    total = 0.
    for two in itertools.combinations_with_replacement(pairs, 2):
        for one in pairs:
            elements = [(0,) + two[0], (0,) + two[1], (1,) + one]
            logp = sum(table[e].item() for e in elements)
            marks_t = torch.tensor([[e[0] for e in elements]])
            tuples = torch.tensor([elements])
            logp += log_arrangements(marks_t, tuples, torch.ones(1, 3, dtype=torch.bool)).item()
            total += math.exp(logp)
    assert total == pytest.approx(1.0, abs=1e-4)


def test_singleton_groups_reduce_to_structured_marks(model_config_factory, tmp_path, contract_cpu):
    """Without ties the subject and object terms equal those of the structured model (pooling a single
    element is its structured embedding) and there is nothing to arrange. The base terms differ by design:
    with set marks the event term is the total intensity and the mark is scored by the set head."""
    singles = [[(t, [e]) for t, e in zip([0., 0.6, 1.1, 2.0], [(0, 1, 2), (1, 0, 4), (2, 3, 3), (0, 2, 1)])],
               [(t, [e]) for t, e in zip([0.2, 0.9, 1.7], [(1, 1, 1), (2, 3, 0), (0, 0, 0)])]]
    grouped = load(tmp_path, singles)
    model = build(model_config_factory, 'THP')
    flat = build(model_config_factory, 'THP', set_marks=False)
    flat.load_state_dict(model.state_dict(), strict=False)
    loss, _ = model.loglike_loss(**grouped)
    parts = model.last_loss_parts
    flat_batch = {k: (v[..., 0] if k in ('subject_seqs', 'object_seqs', 'predicate_seqs') else v)
                  for k, v in grouped.items() if k not in ('set_mask', 'set_size', 'type_set_seqs')}
    flat_loss, _ = flat.loglike_loss(**flat_batch)
    assert parts['arrangements'] == pytest.approx(0.0, abs=1e-7)
    assert parts['subject'] == pytest.approx(flat.last_loss_parts['subject'], rel=1e-5)
    assert parts['object'] == pytest.approx(flat.last_loss_parts['object'], rel=1e-5)


def test_padding_side_does_not_matter(model_config_factory, tmp_path, contract_cpu):
    (tmp_path / 'r').mkdir()
    (tmp_path / 'l').mkdir()
    right, left = load(tmp_path / 'r'), load(tmp_path / 'l', side='left')
    model = build(model_config_factory, 'NHP')
    a, _ = model.loglike_loss(**right)
    b, _ = model.loglike_loss(**left)
    torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)


def test_one_step_prediction_returns_triples(model_config_factory, groups, contract_cpu):
    model = build(model_config_factory, 'NHP')
    with torch.no_grad():
        out = model.predict_one_step_at_every_event(**groups)
    assert len(out) == 4
    triples, counts = out[-2], out[-1]
    assert triples.dim() == 4 and triples.shape[-1] == 3 and counts.shape[-1] == NUM_P
    for k in range(NUM_P):
        assert torch.equal(((triples[..., 0] == k) & (triples[..., 0] >= 0)).sum(-1), counts[..., k].long())
    real = triples[..., 0] >= 0
    assert (triples[..., 1][real] < NUM_S).all() and (triples[..., 2][real] < NUM_O).all()
    assert (triples[~real] == -1).all()


def test_triple_f1_on_a_hand_made_example():
    pred = np.array([[[[0, 1, 2], [0, 1, 2], [1, 0, 0]], [[2, 2, 2], [-1, -1, -1], [-1, -1, -1]]]])
    true = np.array([[[[0, 1, 2], [1, 0, 1], [-1, -1, -1]], [[2, 2, 2], [2, 2, 2], [-1, -1, -1]]]])
    counts = np.zeros((1, 2, 3))
    mask = np.array([[True, True]])
    f1 = MetricsHelper.get_metrics_callback_from_names(['set_triple_f1'])(
        [np.zeros((1, 2)), np.zeros((1, 2)), pred, counts], [np.zeros((1, 2)), np.zeros((1, 2)), true, counts],
        seq_mask=mask)['set_triple_f1']
    assert f1 == pytest.approx(2 * 2 / (4 + 4))   # hits: (0,1,2) once, (2,2,2) once


def generate(model, batch, seed=0):
    torch.manual_seed(seed)
    with torch.no_grad():
        return model.predict_multi_step_since_last_event(**batch)


def test_generation_returns_groups_of_triples(model_config_factory, groups, contract_cpu):
    model = build(model_config_factory, 'NHP')
    randomise_head(model)
    out = generate(model, groups)
    assert len(out) == 8
    pred_dtimes, _, _, _, pred_triples, label_triples, pred_counts, label_counts = out
    steps = model.gen_config.num_step_gen
    assert pred_triples.shape[:2] == (3, steps) and pred_triples.shape[-1] == 3
    live = torch.isfinite(pred_dtimes)
    for k in range(NUM_P):
        assert torch.equal((pred_triples[..., 0] == k).sum(-1), pred_counts[..., k].long())
    assert (pred_counts.sum(-1)[live] >= 1).all()
    real = pred_triples[..., 0] >= 0
    assert (pred_triples[..., 1][real] < NUM_S).all() and (pred_triples[..., 2][real] < NUM_O).all()
    for row in range(3):
        n = int(groups['seq_non_pad_mask'][row].sum())
        for i in range(steps):
            keep = groups['set_mask'][row, n - steps + i].bool()
            truth = torch.stack([groups[k][row, n - steps + i][keep]
                                 for k in ('predicate_seqs', 'subject_seqs', 'object_seqs')], -1)
            got = label_triples[row, i][label_triples[row, i, :, 0] >= 0]
            assert sorted(map(tuple, got.tolist())) == sorted(map(tuple, truth.tolist()))
        assert torch.equal(label_counts[row].sum(-1).long(), groups['set_mask'][row, n - steps:n].sum(-1))


def test_first_generated_elements_are_the_head_argmax(model_config_factory, tmp_path, contract_cpu):
    batch = load(tmp_path, [DAYS[0]])
    model = build(model_config_factory, 'NHP')
    randomise_head(model)
    pred_dtimes, _, _, _, pred_triples, _, pred_counts, _ = generate(model, batch)
    steps = model.gen_config.num_step_gen
    n = int(batch['seq_non_pad_mask'][0].sum()) - steps
    types, dts = batch['type_seqs'][:, :n], batch['time_delta_seqs'][:, :n]
    with torch.no_grad(), model.layer_type_emb.bind_set(
            types, batch['predicate_seqs'][:, :n], batch['set_mask'][:, :n],
            subject=batch['subject_seqs'][:, :n], obj=batch['object_seqs'][:, :n]):
        h = model.structured_heads.history_from_embeddings(model.layer_type_emb(types),
                                                           torch.cat([dts, pred_dtimes[:, :1]], -1))[:, -1:]
    subject, obj = model.structured_heads.predict_by_predicate(model.layer_type_emb, h)
    for p, s, o in pred_triples[0, 0][pred_triples[0, 0, :, 0] >= 0].tolist():
        assert s == int(subject[0, 0, p]) and o == int(obj[0, 0, p])


def test_history_subjects_condition_generation_and_forecast(model_config_factory, tmp_path, contract_cpu):
    other = [[(t, [(p, (s + 1) % NUM_S, o) for p, s, o in elements]) for t, elements in DAYS[0]]]
    (tmp_path / 'a').mkdir()
    (tmp_path / 'b').mkdir()
    model = build(model_config_factory, 'NHP')
    randomise_head(model)
    a = generate(model, load(tmp_path / 'a', [DAYS[0]]), seed=2)
    b = generate(model, load(tmp_path / 'b', other), seed=2)
    assert not torch.allclose(a[0], b[0])
    history = {'times': [0., 1.], 'types': [[(0, 1, 2), (2, 3, 0)], [(1, 0, 4)]]}
    changed = {'times': [0., 1.], 'types': [[(0, 2, 2), (2, 3, 0)], [(1, 0, 4)]]}
    fa = model.forecast(history, 1.5, 2.0, num_paths=16, seed=3)
    fb = model.forecast(changed, 1.5, 2.0, num_paths=16, seed=3)
    assert fa.sample_paths != fb.sample_paths


@pytest.mark.parametrize('dist', ['count', 'bernoulli'])
def test_forecast_samples_groups_of_triples(dist, model_config_factory, contract_cpu):
    model = build(model_config_factory, 'NHP', dist)
    randomise_head(model)
    history = {'times': [0., 1.], 'types': [[(0, 1, 2), (2, 3, 0)], [(1, 0, 4)]]}
    result = model.forecast(history, 1.5, 2.0, num_paths=64, seed=5)
    assert model.forecast(history, 1.5, 2.0, num_paths=64, seed=5).sample_paths == result.sample_paths
    totals, events = torch.zeros(NUM_P), 0
    for times, marks in result.sample_paths:
        assert len(times) == len(marks)
        for group in marks:
            assert group and all(len(e) == 3 for e in group)
            for p, s, o in group:
                assert 0 <= p < NUM_P and 0 <= s < NUM_S and 0 <= o < NUM_O
                totals[p] += 1
            events += 1
    assert events > 0
    torch.testing.assert_close(result.expected_count.float(), totals / 64)


def test_triple_sampler_matches_the_heads(model_config_factory, contract_cpu):
    """Subjects and objects drawn for an element of predicate 1 follow the heads' distributions."""
    from easy_tpp.model.forecast import _sample_triples
    model = build(model_config_factory, 'NHP')
    paths = 20000
    ks = torch.tensor([[0, 1]]).expand(paths, -1)
    ds = torch.tensor([[0., 1.]]).expand(paths, -1)
    ss = torch.tensor([[[[0, 1, 2], [3, 4, 5]], [[1, 0, 4], [3, 4, 5]]]]).expand(paths, -1, -1, -1)
    sm = torch.tensor([[[True, False], [True, False]]]).expand(paths, -1, -1)
    nxt = torch.full((paths, 1), 0.5)
    group = torch.tensor([[0., 1., 0.]]).expand(paths, -1)

    def bound(k, s, m):
        return model.layer_type_emb.bind_set(k, s[..., 0], m, subject=s[..., 1], obj=s[..., 2])

    with torch.no_grad():
        triples, real = _sample_triples(model, bound, ks, ds, ss, sm, nxt, group, torch.Generator().manual_seed(0))
        with bound(ks[:1], ss[:1], sm[:1]):
            h = model.structured_heads.history_from_embeddings(model.layer_type_emb(ks[:1]),
                                                               torch.cat([ds[:1], nxt[:1]], -1))[:, -1]
        probs = torch.softmax(model.structured_heads.subject_logits(model.layer_type_emb, h, torch.tensor([1])), -1)[0]
    assert real.sum(-1).eq(1).all() and (triples[:, 0, 0] == 1).all()
    freq = torch.bincount(triples[:, 0, 1], minlength=NUM_S).float() / paths
    assert (freq - probs).abs().max() < 4 * (0.25 / paths) ** 0.5


def test_runner_train_and_evaluate(tmp_path, monkeypatch, model_config_factory, contract_cpu):
    monkeypatch.chdir(tmp_path)
    data_path = tmp_path / 'data.json'
    data_path.write_text(json.dumps(day_records()))
    model_config = model_config_factory('THP').get_yaml_config()
    model_config.update(structured_marks=True, set_marks=True)
    raw = dict(
        base_config=dict(stage='train', backend='torch', dataset_id='local', runner_id='std_tpp',
                         model_id='THP', exp_id='groups', base_dir=str(tmp_path / 'runs')),
        data_config=dict(train_dir=str(data_path), valid_dir=str(data_path), test_dir=str(data_path),
                         data_format='json', tie_policy='group',
                         data_specs=dict(num_event_types=NUM_P, pad_token_id=NUM_P, padding_side='right', **DIMS)),
        model_config=model_config,
        trainer_config=dict(batch_size=2, max_epoch=1, shuffle=False, gpu=-1, seed=71, use_tfb=False,
                            metrics=['rmse', 'acc', 'set_f1', 'set_triple_f1']))
    original_handlers = set(logger.handlers)
    try:
        runner = Runner.build_from_config(RunnerConfig.parse_from_yaml_config(yaml.safe_load(yaml.safe_dump(raw)),
                                                                              direct_parse=True))
        runner.train()
        assert runner.model.last_loss_parts['subject'] > 0
        metrics = runner.evaluate()
        for name in ('loglike', 'rmse', 'acc', 'set_f1', 'set_triple_f1'):
            assert np.isfinite(metrics[name]), name
        assert 0 <= metrics['set_triple_f1'] <= 1
    finally:
        for handler in set(logger.handlers) - original_handlers:
            logger.removeHandler(handler)


def test_concat_pads_element_widths():
    from easy_tpp.utils.misc import concat_element
    a = np.array([[[[0, 1, 2]], [[1, 1, 1]]]])                       # [1, 2, 1, 3]
    b = np.array([[[[2, 0, 0], [2, 1, 1]]]])                         # [1, 1, 2, 3]
    out = concat_element([[a], [b]], pad_index=-1)[0]
    assert out.shape == (2, 2, 2, 3)
    assert (out[0, :, 1] == -1).all() and (out[1, 1] == -1).all() and (out[1, 0, 1] == [2, 1, 1]).all()


# ---------------------------------------------------------------- #205: set_marks without structured_marks
def flat_set_model(factory, name='NHP', seed=3):
    config = factory(name)
    config.set_marks, config.structured_marks = True, False
    torch.manual_seed(seed)
    return BaseModel.generate_model_from_config(config).eval()


GROUP_FIELDS = ('subject_seqs', 'object_seqs', 'predicate_seqs')


@pytest.mark.parametrize('name', ['NHP', 'THP', 'RMTPP'])
def test_flat_set_marks_ignore_grouped_structure(name, model_config_factory, groups, contract_cpu):
    model = flat_set_model(model_config_factory, name)
    with pytest.warns(UserWarning, match='ignored'):
        loss, n = model.loglike_loss(**groups)
    flat = {k: v for k, v in groups.items() if k not in GROUP_FIELDS}
    reference, n_ref = model.loglike_loss(**flat)
    assert torch.isfinite(loss) and n == n_ref
    torch.testing.assert_close(loss, reference)
    assert set(model.last_loss_parts) == {'base', 'set'}
    with torch.no_grad():
        out = model.predict_one_step_at_every_event(**groups)
        ref = model.predict_one_step_at_every_event(**flat)
    assert len(out) == len(ref) == 3
    torch.testing.assert_close(out[-1], ref[-1])


def test_flat_set_marks_use_predicate_groups(model_config_factory, groups, contract_cpu):
    """Without type_set_seqs the set-valued predicates are the event-type groups (mark_projection: predicate)."""
    model = flat_set_model(model_config_factory)
    only_predicate = {k: v for k, v in groups.items() if k != 'type_set_seqs'}
    as_type_set = {k: v for k, v in groups.items() if k not in GROUP_FIELDS}
    as_type_set['type_set_seqs'] = groups['predicate_seqs']
    loss, _ = model.loglike_loss(**only_predicate)
    reference, _ = model.loglike_loss(**as_type_set)
    torch.testing.assert_close(loss, reference)
    assert 'set' in model.last_loss_parts


def test_structured_without_set_marks_still_raises(model_config_factory, groups):
    model = build(model_config_factory, 'NHP', set_marks=False)
    with pytest.raises(NotImplementedError, match='set_marks'):
        model.loglike_loss(**groups)
# ---------------------------------------------------------------- #207: heads run on real elements only
def test_heads_run_on_real_elements_only(model_config_factory, groups, contract_cpu):
    model = build(model_config_factory, 'NHP')
    rows = []
    handle = model.structured_heads.subject_head.register_forward_hook(
        lambda module, inputs, output: rows.append(inputs[0].shape[:-1]))
    model.loglike_loss(**groups)
    handle.remove()
    mask = groups['seq_non_pad_mask']
    real = (groups['set_mask'][:, 1:].bool() & mask[:, 1:, None].bool()).sum().item()
    padded = groups['set_mask'][:, 1:].numel()
    assert rows == [torch.Size([real])] and real < padded
