import inspect
"""Set-valued and multiset marks in the models (#155, phase 3)."""
import itertools
import math

import numpy as np
import pytest
import torch
from torch import nn

import easy_tpp.default_registers.register_metrics  # noqa: F401  (registers the metrics)
from easy_tpp.config_factory import ModelConfig
from easy_tpp.model import BaseModel
from easy_tpp.model.set_marks import (SetHeads, SetMarkEmbedding, bernoulli_log_prob, count_log_prob, log1mexp,
                                      set_counts)
from easy_tpp.utils import MetricsHelper

from tests.test_structured_events_data import make_loader, specs, write_json

K = 3


@pytest.fixture(autouse=True)
def _offline(local_datasets):
    yield


def record(times, types):
    deltas = [0.] + [b - a for a, b in zip(times, times[1:])]
    return {'dim_process': K, 'time_since_start': times, 'time_since_last_event': deltas, 'type_event': types}


TIED = [record([0., 1., 1., 1., 2., 3., 3., 4.], [2, 1, 1, 0, 2, 0, 0, 1]),   # groups [2] [0,1,1] [2] [0,0] [1]
        record([0.5, 1.5, 1.5, 2.5, 3.], [1, 0, 2, 1, 0]),                   # [1] [0,2] [1] [0]
        record([0., 0.7, 1.2, 2.], [0, 1, 2, 1])]                            # no ties
SINGLE = [record([0., 0.7, 1.2, 2.], [0, 1, 2, 1]), record([0.2, 0.5, 1.5], [2, 0, 1]),
          record([0., 1.1, 1.3, 2.5, 3.], [1, 1, 0, 2, 2])]


def load(tmp_path, records, side='right'):
    write_json(tmp_path, records)
    loader = make_loader(tmp_path, specs(padding_side=side), batch_size=3, tie_policy='group')
    return dict(next(iter(loader.get_loader('train'))))


@pytest.fixture
def tied(tmp_path):
    return load(tmp_path, TIED)


@pytest.fixture
def singles(tmp_path):
    return load(tmp_path, SINGLE)


def build(factory, name='NHP', dist='count', on=True, seed=3, **kwargs):
    config = factory(name)
    config.set_marks, config.set_distribution = on, dist
    for key, value in kwargs.items():
        setattr(config, key, value)
    torch.manual_seed(seed)
    return BaseModel.generate_model_from_config(config).eval()


def randomise_head(model, seed=0):
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.set_heads.head.parameters():
            p.copy_(torch.randn(p.shape, generator=generator) * 0.5)


def flat_part(batch):
    return {k: v for k, v in batch.items() if k not in ('type_set_seqs', 'set_mask', 'set_size')}


def states(model, batch):
    types = batch['type_seqs']
    with model.layer_type_emb.bind_set(types, batch['type_set_seqs'], batch['set_mask']):
        emb = model.layer_type_emb(types[:, :-1])
    return model.set_heads.history(emb, batch['time_delta_seqs'], batch['seq_non_pad_mask'])


def record_intensities(model):
    seen = []
    original = model.compute_loglikelihood

    def spy(*args, **kwargs):
        seen.append(kwargs['lambda_at_event'] + model.eps)
        return original(*args, **kwargs)
    model.compute_loglikelihood = spy
    return seen


# ---------------------------------------------------------------- default off / config
def test_schema_defaults_are_off():
    config = ModelConfig()
    assert config.set_marks is False and config.set_distribution == 'count' and config.set_pooling == 'mean'


@pytest.mark.parametrize('kwargs', [dict(set_distribution='poisson'), dict(set_pooling='max'),
                                    dict(set_marks=True, model_id='S2P2'),
                                    dict(set_marks=True, model_id='IntensityFree')])
def test_schema_rejects_bad_values(kwargs):
    with pytest.raises(ValueError):
        ModelConfig(**kwargs)


@pytest.mark.parametrize('name', ['NHP', 'THP', 'RMTPP'])
def test_default_off_is_unchanged(name, model_config_factory, tied):
    model = build(model_config_factory, name, on=False)
    assert type(model.layer_type_emb) is nn.Embedding and not model.set_marks
    assert not hasattr(model, 'set_heads') and not hasattr(model, 'last_loss_parts')
    assert not any('set_heads' in key for key in model.state_dict())
    loss_with, n_with = model.loglike_loss(**tied)
    loss_without, n_without = model.loglike_loss(**flat_part(tied))
    assert torch.equal(loss_with, loss_without) and n_with == n_without
    assert len(model.predict_one_step_at_every_event(**tied)) == 2


def test_state_dict_extends_flat_keys(model_config_factory):
    off, on = build(model_config_factory, on=False), build(model_config_factory)
    assert set(off.state_dict()) <= set(on.state_dict())
    assert all(k.startswith('set_heads.') for k in set(on.state_dict()) - set(off.state_dict()))
    assert isinstance(on.layer_type_emb, SetMarkEmbedding) and isinstance(on.layer_type_emb, nn.Embedding)


@pytest.mark.parametrize('name', ['S2P2', 'IntensityFree', 'FullyNN', 'WSMTHP'])
def test_unsupported_models_raise(name, model_config_factory):
    config = model_config_factory(name)
    config.set_marks = True
    with pytest.raises(ValueError, match='set_marks'):
        BaseModel.generate_model_from_config(config)


def test_flat_batch_with_flag_on_is_base_loss(model_config_factory, tied):
    model = build(model_config_factory)
    flat = flat_part(tied)
    loss, _ = model.loglike_loss(**flat)
    reference, _ = inspect.unwrap(type(model).loglike_loss)(model, **flat)
    assert torch.equal(loss, reference) and model.last_loss_parts == {}


# ---------------------------------------------------------------- formulas against brute force
def test_log1mexp():
    a = torch.tensor([-1e-8, -0.1, -0.69, -0.7, -5., -50.], dtype=torch.float64)
    assert torch.allclose(log1mexp(a), torch.log(1 - torch.exp(a)), rtol=1e-6)


def test_set_counts():
    ids = torch.tensor([[[0, 1, 1], [2, 3, 3]]])
    mask = torch.tensor([[[True, True, True], [True, False, False]]])
    assert set_counts(ids, mask, 3).tolist() == [[[1., 2., 0.], [0., 0., 1.]]]


def test_multiset_likelihood_matches_brute_force_and_normalises():
    torch.manual_seed(0)
    log_share = torch.randn(K).log_softmax(-1).double()
    log_size = torch.tensor(math.log(1.2), dtype=torch.float64)
    mu = (log_share + log_size).exp()
    total = 0.
    for n in itertools.product(range(25), repeat=K):
        if sum(n) == 0:
            continue
        brute = math.prod(math.exp(-m) * m ** k / math.factorial(k) for m, k in zip(mu.tolist(), n))
        brute /= 1 - math.exp(-mu.sum().item())
        got = count_log_prob(torch.tensor(n, dtype=torch.float64), log_share, log_size).exp().item()
        assert got == pytest.approx(brute, rel=1e-7)
        total += got
    assert total == pytest.approx(1.0, abs=1e-6)


def test_multiset_tiny_size_is_finite():
    value = count_log_prob(torch.tensor([1., 0., 0.]), torch.tensor([0., -50., -50.]), torch.tensor(-25.))
    assert torch.isfinite(value) and value.item() == pytest.approx(0.0, abs=1e-4)  # one element, almost surely


def test_bernoulli_matches_brute_force_and_normalises_over_nonempty_subsets():
    torch.manual_seed(1)
    logits = torch.randn(4).double() * 1.5
    q = torch.sigmoid(logits).tolist()
    total = 0.
    for x in itertools.product((0, 1), repeat=4):
        if sum(x) == 0:
            continue
        brute = math.prod(qi if xi else 1 - qi for qi, xi in zip(q, x)) / (1 - math.prod(1 - qi for qi in q))
        got = bernoulli_log_prob(torch.tensor(x, dtype=torch.float64), logits).exp().item()
        assert got == pytest.approx(brute, rel=1e-9)
        total += got
    assert total == pytest.approx(1.0, abs=1e-9)


def test_bernoulli_extreme_logits_are_finite():
    value = bernoulli_log_prob(torch.tensor([1., 0., 0.]), torch.tensor([-40., -60., -60.]))
    assert torch.isfinite(value)


# ---------------------------------------------------------------- model likelihood
@pytest.mark.parametrize('dist', ['count', 'bernoulli'])
@pytest.mark.parametrize('name', ['NHP', 'THP'])
def test_singleton_groups_reduce_to_flat_loss_plus_size_term(name, dist, model_config_factory, singles):
    assert singles['type_set_seqs'].shape[-1] == 1
    model = build(model_config_factory, name, dist)
    randomise_head(model)
    seen = record_intensities(model)
    with torch.no_grad():
        loss, num_events = model.loglike_loss(**singles)
        h = states(model, singles)
        flat_loss, flat_events = model.loglike_loss(**flat_part(singles))
    lam = seen[0]
    assert num_events == flat_events
    types, head = singles['type_seqs'], model.set_heads.head(h)
    extra = 0.
    for b in range(types.shape[0]):
        for i in range(types.shape[1] - 1):
            k = int(types[b, i + 1])
            if k == model.pad_token_id:
                continue
            p = (lam[b, i] / lam[b, i].sum()).double()
            if dist == 'count':
                s = math.exp(head[b, i, 0].item())
                extra += math.log(s) - s - math.log(1 - math.exp(-s))        # on top of log p_k
            else:
                q = torch.sigmoid(head[b, i].double() + p.log())
                none = float(torch.prod(1 - q))
                extra += (math.log(q[k]) + sum(math.log(1 - q[j]) for j in range(K) if j != k)
                          - math.log(1 - none) - math.log(p[k]))
    assert loss.item() == pytest.approx(flat_loss.item() - extra, rel=1e-4, abs=1e-3)
    assert model.last_loss_parts['base'] + model.last_loss_parts['set'] == pytest.approx(loss.item(), rel=1e-5)


def test_group_loss_is_total_intensity_term_plus_group_term(model_config_factory, tied):
    model = build(model_config_factory)
    randomise_head(model)
    seen = record_intensities(model)
    with torch.no_grad():
        loss, _ = model.loglike_loss(**tied)
        h = states(model, tied)
    lam = seen[0]
    types, mask = tied['type_seqs'], tied['seq_non_pad_mask']
    counts = set_counts(tied['type_set_seqs'], tied['set_mask'], K)
    head = model.set_heads.head(h)
    nll = 0.
    for b in range(types.shape[0]):
        for i in range(types.shape[1] - 1):
            if not mask[b, i + 1]:
                continue
            p, s = lam[b, i] / lam[b, i].sum(), math.exp(head[b, i, 0].item())
            mu = p * s
            n = counts[b, i + 1]
            logp = sum(n[k] * math.log(mu[k]) - mu[k] - math.lgamma(n[k] + 1) for k in range(K))
            nll -= float(logp) - math.log(1 - math.exp(-s))
    assert model.last_loss_parts['set'] == pytest.approx(nll, rel=1e-4, abs=1e-3)
    # event term: log of the total intensity, instead of the mark's intensity
    with torch.no_grad(), model.layer_type_emb.bind_set(types, tied['type_set_seqs'], tied['set_mask']):
        flat, _ = inspect.unwrap(type(model).loglike_loss)(model, **tied)
    marked = sum(math.log(lam[b, i, types[b, i + 1]]) for b in range(3) for i in range(types.shape[1] - 1)
                 if mask[b, i + 1])
    total = sum(math.log(lam[b, i].sum()) for b in range(3) for i in range(types.shape[1] - 1) if mask[b, i + 1])
    assert model.last_loss_parts['base'] == pytest.approx(flat.item() - (total - marked), rel=1e-4, abs=1e-3)


@pytest.mark.parametrize('dist', ['count', 'bernoulli'])
def test_gradients_reach_heads_embedding_and_model(dist, model_config_factory, singles):
    model = build(model_config_factory, 'NHP', dist).train()
    randomise_head(model)
    loss, _ = model.loglike_loss(**singles)
    loss.backward()
    for name, p in model.set_heads.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    assert model.set_heads.head.weight.grad.abs().sum() > 0 and model.set_heads.gru.weight_ih_l0.grad.abs().sum() > 0
    assert model.layer_type_emb.weight.grad.abs().sum() > 0


def test_bernoulli_with_repeated_marks_raises(model_config_factory, tied):
    assert (set_counts(tied['type_set_seqs'], tied['set_mask'], K) > 1).any()
    model = build(model_config_factory, dist='bernoulli')
    with pytest.raises(ValueError, match='repeated'):
        model.loglike_loss(**tied)
    build(model_config_factory, dist='count').loglike_loss(**tied)


def test_score_mask_is_not_supported(model_config_factory, tied):
    model = build(model_config_factory)
    with pytest.raises(NotImplementedError, match='score_mask'):
        model.loglike_loss(**tied, score_mask=tied['seq_non_pad_mask'])
    # multi-step generation of groups is supported (tests/test_set_marks_generation.py)


def test_model_without_per_type_hook_is_rejected(model_config_factory, tied):
    model = build(model_config_factory)
    original = model.compute_loglikelihood

    def no_hook(*args, **kwargs):
        result = original(*args, **kwargs)
        model._set_lambda = None  # as a model that never reports its per-type intensities
        return result
    model.compute_loglikelihood = no_hook
    with pytest.raises(NotImplementedError, match='per-type intensities'):
        model.loglike_loss(**tied)


def test_history_does_not_depend_on_padding_side(model_config_factory, tmp_path):
    right_dir, left_dir = tmp_path / 'r', tmp_path / 'l'
    right_dir.mkdir()
    left_dir.mkdir()
    right, left = load(right_dir, TIED, 'right'), load(left_dir, TIED, 'left')
    assert not left['seq_non_pad_mask'][:, 0].all()
    model = build(model_config_factory)
    randomise_head(model)
    with torch.no_grad():
        h_right, h_left = states(model, right), states(model, left)
    for b, n in enumerate(right['seq_non_pad_mask'].sum(-1).tolist()):
        start = right['seq_non_pad_mask'].shape[1] - n
        assert torch.allclose(h_right[b, :n - 1], h_left[b, start:start + n - 1], atol=1e-6)


# ---------------------------------------------------------------- embedding
def test_pooled_embedding():
    emb = SetMarkEmbedding(5, 4, padding_idx=4, pooling='mean')
    w = emb.weight.detach()
    types = torch.tensor([[0, 1, 4], [2, 3, 4]])
    sets = torch.tensor([[[0, 1, 1], [1, 4, 4], [4, 4, 4]], [[2, 3, 3], [3, 4, 4], [4, 4, 4]]])
    mask = sets.ne(4)
    with emb.bind_set(types, sets, mask):
        out = emb(types)
        assert torch.allclose(out[0, 0], (w[0] + 2 * w[1]) / 3, atol=1e-6)
        assert torch.allclose(out[1, 0], (w[2] + 2 * w[3]) / 3, atol=1e-6)
        assert torch.equal(out[0, 1], w[1]) and torch.equal(out[:, 2], torch.zeros(2, 4))  # singleton, pad
        assert torch.allclose(emb(types[:, :2])[0, 0], out[0, 0])                           # prefix
        longer = torch.cat([types, torch.tensor([[1], [0]])], dim=1)
        assert torch.allclose(emb(longer)[:, :3], out) and torch.equal(emb(longer)[0, 3], w[1])  # extension
        assert torch.equal(emb(torch.tensor([[1, 1, 1], [0, 0, 0]])), emb.flat(torch.tensor([[1, 1, 1], [0, 0, 0]])))
    assert torch.equal(emb(types), emb.flat(types))                                          # unbound
    emb.pooling = 'sum'
    with emb.bind_set(types, sets, mask):
        assert torch.allclose(emb(types)[0, 0], w[0] + 2 * w[1], atol=1e-6)


def test_pooling_option_reaches_the_embedding(model_config_factory):
    assert build(model_config_factory, set_pooling='sum').layer_type_emb.pooling == 'sum'


# ---------------------------------------------------------------- prediction and metrics
def test_head_prediction_rules():
    lam = torch.tensor([[[1., 1., 6.]]]).log()
    top = torch.tensor([[2]])
    heads = SetHeads(4, 4, 3, 'count')
    h = torch.zeros(1, 1, 4)
    with torch.no_grad():
        heads.head.bias.fill_(math.log(3.))                        # mu = 3 * [1/8, 1/8, 3/4]
        assert heads.predict(h, lam, top).tolist() == [[[0., 0., 2.]]]
        heads.head.bias.fill_(math.log(0.5))                       # mu < 1/2 everywhere: argmax only
        assert heads.predict(h, torch.tensor([[[1., 1., 1.]]]).log(), torch.tensor([[1]])).tolist() == [[[0., 1., 0.]]]
    heads = SetHeads(4, 4, 3, 'bernoulli')                         # zero head: q = sigmoid(log p) = p / (1 + p)
    # p = [1/8, 1/8, 3/4] gives q < 1/2 for every mark, so only the forced argmax mark is predicted
    assert heads.predict(h, lam, torch.tensor([[0]])).tolist() == [[[1., 0., 0.]]]
    with torch.no_grad():
        heads.head.bias.fill_(1.0)                                 # q_k = sigmoid(1 + log p_k): mark 2 crosses 1/2
    assert heads.predict(h, lam, torch.tensor([[0]])).tolist() == [[[1., 0., 1.]]]


@pytest.mark.parametrize('name', ['NHP', 'THP', 'RMTPP', 'SAHP', 'AttNHP', 'ODETPP', 'ITHP'])  # WSMTHP rejects set_marks
@pytest.mark.parametrize('dist', ['count', 'bernoulli'])
def test_one_step_prediction_appends_counts(dist, name, model_config_factory, tmp_path):
    batch = load(tmp_path, TIED if dist == 'count' else SINGLE)       # padded rows exercise the regrouping path
    model = build(model_config_factory, name, dist)
    randomise_head(model)
    with torch.no_grad():
        out = model.predict_one_step_at_every_event(**batch)
        flat_out = build(model_config_factory, name, on=False).predict_one_step_at_every_event(**flat_part(batch))
    assert len(out) == 3 and len(flat_out) == 2
    counts = out[-1]
    length = batch['type_seqs'].shape[1]
    assert tuple(counts.shape) == (3, length - 1, K) and (counts >= 0).all()
    mask = batch['seq_non_pad_mask']
    scored = (mask[:, :-1] & mask[:, 1:])
    assert (counts.sum(-1)[scored] >= 1).all() and (counts.sum(-1)[~scored] == 0).all()
    if dist == 'bernoulli':
        assert (counts <= 1).all() and (counts.gather(-1, out[1][..., None])[scored] >= 1).all()


def test_set_metrics_on_a_hand_made_example():
    mask = np.array([[True, True, True, False]])
    preds = [np.zeros((1, 4)), np.zeros((1, 4), dtype=int),
             np.array([[[1, 0, 1], [2, 0, 0], [0, 1, 0], [5, 5, 5]]])]
    labels = [np.zeros((1, 4)), np.zeros((1, 4), dtype=int),
              np.array([[[1, 1, 0], [2, 0, 0], [0, 0, 1], [0, 0, 0]]])]
    result = MetricsHelper.get_metrics_callback_from_names(['set_f1', 'set_jaccard', 'set_exact'])(
        preds, labels, seq_mask=mask)
    assert result['set_f1'] == pytest.approx(0.6)                 # 2 * (1 + 2 + 0) / (5 + 5)
    assert result['set_jaccard'] == pytest.approx((1 / 3 + 1 + 0) / 3)
    assert result['set_exact'] == pytest.approx(1 / 3)
    flat = MetricsHelper.get_metrics_callback_from_names(['set_f1', 'set_jaccard', 'set_exact', 'acc'])(
        preds[:2], labels[:2], seq_mask=mask)
    assert set(flat) == {'acc'}


# ---------------------------------------------------------------- loader to training step
@pytest.mark.parametrize('dist', ['count'])
def test_loader_end_to_end_training_step(dist, model_config_factory, tied):
    model = build(model_config_factory, 'NHP', dist).train()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    loss, num_events = model.loglike_loss(**tied)
    assert torch.isfinite(loss) and num_events > 0
    optimizer.zero_grad()
    (loss / num_events).backward()
    optimizer.step()
    after = model.state_dict()
    assert not torch.equal(before['set_heads.head.weight'], after['set_heads.head.weight'])
    assert not torch.equal(before['layer_type_emb.weight'], after['layer_type_emb.weight'])
    model.eval()
    with torch.no_grad():
        out = model.predict_one_step_at_every_event(**tied)
    assert len(out) == 3


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_count_term_gradient_is_finite_at_tiny_group_size(dtype):
    """Singleton-heavy data drive s towards its floor; exp(-s) == 1 in float32 must not give NaN gradients."""
    from easy_tpp.model.set_marks import count_log_prob, log1mexp
    counts = torch.tensor([[1., 0., 0.]], dtype=dtype)
    log_share = torch.log(torch.tensor([[0.5, 0.3, 0.2]], dtype=dtype))
    for value in (-30.0, -25.0, -17.0, -5.0, 0.0, 3.0):
        log_size = torch.tensor([value], dtype=dtype, requires_grad=True)
        out = count_log_prob(counts, log_share, log_size)
        out.sum().backward()
        assert torch.isfinite(out).all() and torch.isfinite(log_size.grad).all(), value
    a = torch.tensor([-1e-12, -1e-6, -0.5, -0.7, -2.0, -50.0], dtype=dtype, requires_grad=True)
    log1mexp(a).sum().backward()
    assert torch.isfinite(a.grad).all()


def test_wsmthp_set_marks_rejected_at_config_time():
    """WSMTHP's loss does not use the shared likelihood, so set_marks is rejected up front."""
    from easy_tpp.config_factory import ModelConfig
    with pytest.raises(ValueError, match='set_marks'):
        ModelConfig(model_id='WSMTHP', set_marks=True)


def test_pooled_embedding_of_stacked_histories():
    """#230: a history stacked r times (AttNHP repeats it per sample time) keeps the pooled set embedding."""
    emb = SetMarkEmbedding(5, 4, padding_idx=4, pooling='mean')
    types = torch.tensor([[0, 1, 4], [2, 3, 4]])
    sets = torch.tensor([[[0, 1, 1], [1, 4, 4], [4, 4, 4]], [[2, 3, 3], [3, 4, 4], [4, 4, 4]]])
    with emb.bind_set(types, sets, sets.ne(4)):
        out = emb(types)
        stacked = emb(types.expand(3, -1, -1).reshape(6, 3))
        assert torch.equal(stacked, out.repeat(3, 1, 1))
        assert torch.equal(emb(types.flip(0).repeat(3, 1)), emb.flat(types.flip(0).repeat(3, 1)))  # other ids
