"""Multi-step generation and forecast() with set-valued marks (#192)."""
import itertools
import math

import pytest
import torch

from easy_tpp.model.forecast import _sample_group
from easy_tpp.model.set_marks import set_counts

from tests.test_set_marks import K, SINGLE, TIED, build, flat_part, load, randomise_head, record


def generate(model, batch, seed=0):
    torch.manual_seed(seed)
    with torch.no_grad():
        return model.predict_multi_step_since_last_event(**batch)


def real_groups(batch, row):
    keep = batch['seq_non_pad_mask'][row].bool()
    return batch['type_set_seqs'][row][keep], batch['set_mask'][row][keep]


@pytest.mark.parametrize('name', ['NHP', 'THP', 'RMTPP', 'SAHP', 'AttNHP', 'ODETPP', 'ITHP'])
@pytest.mark.parametrize('dist', ['count', 'bernoulli'])
def test_generation_returns_groups(dist, name, model_config_factory, tmp_path, contract_cpu):
    batch = load(tmp_path, TIED if dist == 'count' else SINGLE)
    model = build(model_config_factory, name, dist)
    randomise_head(model)
    out = generate(model, batch)
    assert len(out) == 6
    pred_dtimes, pred_types, _, _, pred_counts, label_counts = out
    steps = model.gen_config.num_step_gen
    assert tuple(pred_counts.shape) == tuple(label_counts.shape) == (3, steps, K)
    live = torch.isfinite(pred_dtimes)
    assert (pred_counts.sum(-1)[live] >= 1).all() and (pred_counts.sum(-1)[~live] == 0).all()
    # the representative type is a member of its group
    assert (pred_counts.gather(-1, pred_types.clamp(0, K - 1)[..., None]).squeeze(-1)[live] >= 1).all()
    if dist == 'bernoulli':
        assert (pred_counts <= 1).all()
    for row in range(3):
        groups, mask = real_groups(batch, row)
        expected = set_counts(groups[-steps:], mask[-steps:], K)
        torch.testing.assert_close(label_counts[row], expected.to(label_counts.dtype))


def test_first_group_is_the_set_head_prediction(model_config_factory, tmp_path, contract_cpu):
    batch = load(tmp_path, [TIED[0]])                 # groups [2] [0,1,1] [2] [0,0] [1]
    model = build(model_config_factory, 'NHP', 'count')
    randomise_head(model)
    pred_dtimes, pred_types, _, _, pred_counts, _ = generate(model, batch)
    steps = model.gen_config.num_step_gen
    n = int(batch['seq_non_pad_mask'][0].sum()) - steps   # history length
    times, dts, types = (batch[k][:, :n] for k in ('time_seqs', 'time_delta_seqs', 'type_seqs'))
    sets, mask = batch['type_set_seqs'][:, :n], batch['set_mask'][:, :n]
    wait = pred_dtimes[:, :1]
    with torch.no_grad(), model.layer_type_emb.bind_set(types, sets, mask):
        lam = model.compute_intensities_at_sample_times(times, dts, types, wait[:, :, None],
                                                        max_steps=n, compute_last_step_only=True)[:, -1:, 0, :K]
        h = model.set_heads.history(model.layer_type_emb(types), torch.cat([dts, wait], -1))[:, -1:]
        top = lam.argmax(-1)
        expected = model.set_heads.predict(h, (lam + model.eps).log(), top)
    torch.testing.assert_close(pred_counts[:, :1], expected)


def test_history_groups_condition_the_generation(model_config_factory, tmp_path, contract_cpu):
    """Changing the members of an earlier group (same representative) changes the generated events."""
    other = record(TIED[0]['time_since_start'], [2, 0, 2, 2, 2, 0, 0, 1])   # [0,1,1] -> [0,2,2]
    model = build(model_config_factory, 'NHP', 'count')
    randomise_head(model)
    (tmp_path / 'a').mkdir()
    (tmp_path / 'b').mkdir()
    a = generate(model, load(tmp_path / 'a', [TIED[0]]), seed=4)
    b = generate(model, load(tmp_path / 'b', [other]), seed=4)
    assert not torch.allclose(a[0], b[0])


def test_flat_batch_keeps_four_outputs(model_config_factory, tmp_path, contract_cpu):
    batch = flat_part(load(tmp_path, SINGLE))
    assert len(generate(build(model_config_factory, 'NHP', 'count'), batch)) == 4


# ---------------------------------------------------------------- forecast
@pytest.mark.parametrize('dist', ['count', 'bernoulli'])
def test_forecast_samples_groups(dist, model_config_factory, contract_cpu):
    model = build(model_config_factory, 'NHP', dist)
    randomise_head(model)
    history = {'times': [0., 1., 2.], 'types': [[0, 1], [2], [0, 2]]}
    result = model.forecast(history, 2.5, 2., num_paths=64, seed=1)
    totals = torch.zeros(K)
    events = 0
    for times, marks in result.sample_paths:
        assert len(times) == len(marks)
        for group in marks:
            assert isinstance(group, list) and group
            assert all(0 <= k < K for k in group)
            if dist == 'bernoulli':
                assert len(set(group)) == len(group)
            for k in group:
                totals[k] += 1
        events += len(marks)
    assert events > 0
    torch.testing.assert_close(result.expected_count.float(), totals / 64)
    again = model.forecast(history, 2.5, 2., num_paths=64, seed=1)
    assert again.sample_paths == result.sample_paths


def test_forecast_history_groups_matter(model_config_factory, contract_cpu):
    model = build(model_config_factory, 'NHP', 'count')
    randomise_head(model)
    a = model.forecast({'times': [0., 1.], 'types': [[0], [1]]}, 1.5, 2., num_paths=32, seed=2)
    b = model.forecast({'times': [0., 1.], 'types': [[0, 2, 2], [1]]}, 1.5, 2., num_paths=32, seed=2)
    assert a.sample_paths != b.sample_paths


def _enumerate(dist, max_total=5):
    if dist == 'bernoulli':
        return [c for c in itertools.product([0, 1], repeat=K) if sum(c)]
    return [c for c in itertools.product(range(max_total + 1), repeat=K) if 0 < sum(c) <= max_total]


@pytest.mark.parametrize('dist', ['count', 'bernoulli'])
def test_group_sampler_matches_the_set_likelihood(dist, model_config_factory, contract_cpu):
    """Empirical frequencies of sampled groups agree with exp(SetHeads.log_prob)."""
    model = build(model_config_factory, 'NHP', dist)
    randomise_head(model, seed=1)
    with torch.no_grad():
        model.set_heads.head.bias.fill_(0.3)
    paths = 20000
    ts = torch.tensor([[0., 1.]]).expand(paths, -1)
    ds = torch.tensor([[0., 1.]]).expand(paths, -1)
    ks = torch.tensor([[0, 1]]).expand(paths, -1)
    ss = torch.tensor([[[0, 3], [1, 2]]]).expand(paths, -1, -1)
    sm = torch.tensor([[[True, False], [True, True]]]).expand(paths, -1, -1)
    nxt = torch.full((paths, 1), 0.4)
    lam = torch.tensor([[0.5, 1.0, 2.0]]).expand(paths, -1)
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        counts = _sample_group(model, ts, ds, ks, ss, sm, nxt, lam, generator)
        with model.layer_type_emb.bind_set(ks[:1], ss[:1], sm[:1]):
            h = model.set_heads.history(model.layer_type_emb(ks[:1]), torch.cat([ds[:1], nxt[:1]], -1))[:, -1:]
        support = _enumerate(dist)
        table = torch.tensor(support, dtype=torch.float32)[None]
        probs = model.set_heads.log_prob(h.expand(1, len(support), -1), lam[:1, None].log().expand(1, len(support), -1),
                                         table).exp()[0]
    assert counts.sum(-1).min() >= 1
    for c, p in zip(support, probs.tolist()):
        freq = (counts == torch.tensor(c, dtype=counts.dtype)).all(-1).float().mean().item()
        assert abs(freq - p) < 4 * math.sqrt(p * (1 - p) / paths) + 1e-3, (c, freq, p)
