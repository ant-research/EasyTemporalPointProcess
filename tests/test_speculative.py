"""Offline CPU checks of the published TPP-SD rules; no author code used."""
import copy
import math

import pytest
import torch

from easy_tpp.model import IntensityFree, autoregressive_sample, speculative_sample
from easy_tpp.model.intensity_free import LogNormalMixtureDistribution
from easy_tpp.model import speculative as implementation


HISTORY = {'times': [0., .3, .7], 'types': [0, 1, 2]}


def _generator(seed=17):
    return torch.Generator(device='cpu').manual_seed(seed)


def _model(factory, encoder, seed=11):
    config = factory('IntensityFree')
    config.model_specs.update(encoder=encoder, num_mix_components=2)
    config.num_layers = 1
    config.dropout_rate = .2
    # Isolate seeded model construction from the test process's RNG.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = IntensityFree(config).double().cpu()
        with torch.no_grad():
            model.linear.weight.mul_(.08)
            model.linear.bias[:2].fill_(-.8)
            model.linear.bias[2:4].fill_(-.6)
    return model


def _batch(size):
    times = torch.tensor([HISTORY['times']], dtype=torch.float64).expand(size, -1).clone()
    types = torch.tensor([HISTORY['types']]).expand(size, -1).clone()
    deltas = torch.cat((torch.zeros_like(times[:, :1]), times[:, 1:] - times[:, :-1]), -1)
    return dict(time_seqs=times, time_delta_seqs=deltas, type_seqs=types,
                seq_non_pad_mask=torch.ones_like(types, dtype=torch.bool))


def _ks_two_sample(a, b):
    a, b = a.sort().values.contiguous(), b.sort().values.contiguous()
    grid = torch.cat((a, b)).sort().values
    distance = (torch.searchsorted(a, grid, right=True) / a.numel()
                - torch.searchsorted(b, grid, right=True) / b.numel()).abs().max()
    # Two-sided asymptotic KS critical value at alpha=.01.
    return float(distance), math.sqrt(-.5 * math.log(.01 / 2)) * math.sqrt(1 / a.numel() + 1 / b.numel())


@pytest.mark.parametrize('encoder', ['gru', 'thp'])
def test_identical_draft_accepts_everything(model_config_factory, contract_cpu, encoder):
    target = _model(model_config_factory, encoder).train()
    draft = copy.deepcopy(target)
    calls = []
    handle = target.register_forward_hook(lambda module, args, output: calls.append(args[0].shape[1]))
    try:
        result = speculative_sample(target, draft, HISTORY, 12., draft_length=5, generator=_generator())
    finally:
        handle.remove()
    assert result.stats['drafted'] == result.stats['accepted']
    assert result.stats['acceptance_rate'] == 1.
    assert result.stats['target_forward_passes'] < result.paths[0][0].numel()
    assert len(calls) == result.stats['target_forward_passes']
    assert calls == [len(HISTORY['times']) + 5 * (i + 1) for i in range(len(calls))]
    assert result.stats['drafted'] == 5 * len(calls)
    assert target.training and draft.training


@pytest.mark.parametrize('encoder', ['gru', 'thp'])
def test_distribution_matches_plain_sampling(model_config_factory, contract_cpu, encoder):
    target = _model(model_config_factory, encoder, 31)
    draft = _model(model_config_factory, encoder, 97)
    history = _batch(3000)
    # Uncensored first arrivals, independently seeded; cap is intentional here.
    plain = autoregressive_sample(target, history, 1e12, generator=_generator(301), max_events=1)
    spec = speculative_sample(target, draft, history, 1e12, generator=_generator(703), max_events=1)
    first_plain = torch.stack([ts[0] - .7 for ts, _ in plain.paths])
    first_spec = torch.stack([ts[0] - .7 for ts, _ in spec.paths])
    distance, critical = _ks_two_sample(first_plain, first_spec)
    assert distance < critical
    p = torch.bincount(torch.stack([ks[0] for _, ks in plain.paths]), minlength=3).double() / 3000
    q = torch.bincount(torch.stack([ks[0] for _, ks in spec.paths]), minlength=3).double() / 3000
    # Per-category two-sample Hoeffding bound, union bound at alpha=.01;
    # TV <= K/2 times the largest category deviation.
    tv_bound = 3 / 2 * math.sqrt(math.log(2 * 3 / .01) / 3000)
    assert float((p - q).abs().sum() / 2) < tv_bound
    plain = autoregressive_sample(target, history, 2.2, generator=_generator(1103))
    spec = speculative_sample(target, draft, history, 2.2, draft_length=4, generator=_generator(1601))
    a = torch.tensor([ts.numel() for ts, _ in plain.paths], dtype=torch.float64)
    b = torch.tensor([ts.numel() for ts, _ in spec.paths], dtype=torch.float64)
    standard_error = (a.var() / a.numel() + b.var() / b.numel()).sqrt()
    assert (a.mean() - b.mean()).abs() < 4 * standard_error
    assert 0 < spec.stats['acceptance_rate'] < 1


def _distribution(loc, scale):
    return LogNormalMixtureDistribution(torch.tensor([loc], dtype=torch.float64),
                                        torch.tensor([math.log(scale)], dtype=torch.float64),
                                        torch.zeros(1, dtype=torch.float64), 0., 1.)


def test_adjusted_time_density_matches_numerical_cdf(contract_cpu):
    target, draft = _distribution(.4, .45), _distribution(-.3, .55)
    generator = _generator(707)
    samples = torch.stack([implementation._sample_adjusted_wait(target, draft, generator, 10000)
                           for _ in range(4000)]).sort().values
    grid = torch.logspace(-5, 3, 100001, dtype=torch.float64)
    density = (target.log_prob(grid).exp() - draft.log_prob(grid).exp()).clamp_min(0)
    areas = (density[1:] + density[:-1]) * (grid[1:] - grid[:-1]) / 2
    cdf = torch.cat((torch.zeros(1, dtype=torch.float64), areas.cumsum(0)))
    cdf /= cdf[-1].clone()
    index = torch.searchsorted(grid, samples).clamp(1, grid.numel() - 1)
    fraction = (samples - grid[index - 1]) / (grid[index] - grid[index - 1])
    theoretical = cdf[index - 1] + fraction * (cdf[index] - cdf[index - 1])
    n = samples.numel()
    upper = torch.arange(1, n + 1, dtype=torch.float64) / n
    lower = torch.arange(n, dtype=torch.float64) / n
    statistic = torch.maximum((upper - theoretical).max(), (theoretical - lower).max())
    assert statistic < math.sqrt(-.5 * math.log(.01 / 2) / n)


@pytest.mark.parametrize('encoder', ['gru', 'thp'])
@pytest.mark.parametrize('plain', [False, True])
def test_horizon_history_rng_and_batch(model_config_factory, contract_cpu, encoder, plain):
    target = _model(model_config_factory, encoder)
    draft = _model(model_config_factory, 'gru' if encoder == 'thp' else 'thp', 29)
    target.time_scale = draft.time_scale = 2.
    history = _batch(2)
    # Right padding on one row, with an arbitrary supplied first interval.
    history['seq_non_pad_mask'][1, -1] = False
    history['type_seqs'][1, -1] = target.pad_token_id
    history['time_delta_seqs'][:, 0] = .1
    original = copy.deepcopy(history)
    # Mixed child training flags must survive sampling, even with dropout.
    target.train()
    target.mark_linear.eval()
    modes = [m.training for m in target.modules()]
    state = torch.random.get_rng_state().clone()
    def run(generator):
        if plain:
            return autoregressive_sample(target, history, torch.tensor([3., 2.]), generator=generator)
        return speculative_sample(target, draft, history, [3., 2.], draft_length=4, generator=generator)
    result = run(_generator(9))
    repeat = run(_generator(9))
    assert torch.equal(state, torch.random.get_rng_state())
    assert [m.training for m in target.modules()] == modes
    for key, value in original.items():
        assert torch.equal(value, history[key])
    for i, ((ts, ks), (again_ts, again_ks)) in enumerate(zip(result.paths, repeat.paths)):
        assert ((ts >= (0.7 if i == 0 else 0.3)) & (ts <= (3. if i == 0 else 2.))).all()
        assert (ts[1:] >= ts[:-1]).all()
        assert ts.shape == ks.shape
        assert not ts.requires_grad
        assert ((ks >= 0) & (ks < 3)).all()
        assert torch.equal(ts, again_ts) and torch.equal(ks, again_ks)
    run(None)
    assert torch.equal(state, torch.random.get_rng_state())


@pytest.mark.parametrize('reject_time,reject_mark', [(True, False), (False, True), (True, True)])
@pytest.mark.parametrize('rejection_position', [0, 2])
def test_partial_rejection_and_last_position(model_config_factory, contract_cpu, monkeypatch,
                                              reject_time, reject_mark, rejection_position):
    target = _model(model_config_factory, 'gru')
    draft = copy.deepcopy(target)
    dist = _distribution(0., 1.)
    probs = torch.tensor([0., -1000., -1000.], dtype=torch.float64)
    monkeypatch.setattr(implementation, '_heads', lambda *args: (dist, probs))
    monkeypatch.setattr(implementation, '_draw_wait', lambda *args: torch.tensor(.25, dtype=torch.float64))
    decisions = [-math.inf, -math.inf] * rejection_position
    decisions += [math.inf if reject_time else -math.inf, math.inf if reject_mark else -math.inf]
    decisions += [-math.inf, -math.inf] * 3
    draws = iter(decisions)
    monkeypatch.setattr(implementation, '_uniform_log', lambda *args: next(draws))
    calls = []
    def adjusted_wait(*args):
        calls.append('time')
        return torch.tensor(.75, dtype=torch.float64)
    def adjusted_mark(*args):
        calls.append('mark')
        return torch.tensor(2)
    monkeypatch.setattr(implementation, '_sample_adjusted_wait', adjusted_wait)
    monkeypatch.setattr(implementation, '_sample_adjusted_mark', adjusted_mark)
    result = speculative_sample(target, draft, HISTORY, 1e6, draft_length=3,
                                generator=_generator(), max_events=3)
    ts, ks = result.paths[0]
    waits = torch.diff(torch.cat((ts.new_tensor([.7]), ts)))
    assert waits[rejection_position] == pytest.approx(.75 if reject_time else .25)
    assert ks[rejection_position] == (2 if reject_mark else 0)
    assert calls == (['time'] if reject_time else []) + (['mark'] if reject_mark else [])
    assert result.stats['accepted'] == 2
    assert result.stats['target_forward_passes'] == (2 if rejection_position == 0 else 1)


def test_adjusted_mark_exact_and_resample_exhaustion():
    generator = _generator(409)
    target = torch.tensor([.2, .5, .3], dtype=torch.float64).log()
    draft = torch.tensor([.4, .1, .5], dtype=torch.float64).log()
    for _ in range(100):
        assert implementation._sample_adjusted_mark(target, draft, generator) == 1
    dist = _distribution(0., 1.)
    with pytest.raises(RuntimeError, match='max_resample_tries=2'):
        implementation._sample_adjusted_wait(dist, dist, generator, 2)


def test_resample_exhaustion_restores_modes(model_config_factory, contract_cpu, monkeypatch):
    target = _model(model_config_factory, 'thp').train()
    draft = copy.deepcopy(target).eval()
    # Force a time rejection; equal distributions have zero residual mass.
    monkeypatch.setattr(implementation, '_uniform_log', lambda *args: torch.tensor(math.inf))
    with pytest.raises(RuntimeError, match='max_resample_tries=2'):
        speculative_sample(target, draft, HISTORY, 2., draft_length=1, max_resample_tries=2)
    assert target.training and not draft.training


def test_error_cases_and_caps(model_config_factory, contract_cpu):
    target = _model(model_config_factory, 'gru')
    draft = copy.deepcopy(target)
    for bad in (object(), torch.nn.Linear(2, 2)):
        with pytest.raises(TypeError, match='IntensityFree'):
            speculative_sample(target, bad, HISTORY, 2.)
        with pytest.raises(TypeError, match='IntensityFree'):
            autoregressive_sample(bad, HISTORY, 2.)
    for model in (target, draft):
        model.tie_head = True
        with pytest.raises(ValueError, match='tie_head'):
            speculative_sample(target, draft, HISTORY, 2.)
        model.tie_head = False
    draft.num_event_types += 1
    with pytest.raises(ValueError, match='num_event_types'):
        speculative_sample(target, draft, HISTORY, 2.)
    draft.num_event_types = target.num_event_types
    for name in ('mean_log_inter_time', 'std_log_inter_time', 'time_scale'):
        saved = copy.deepcopy(getattr(draft, name))
        setattr(draft, name, saved + 1)
        with pytest.raises(ValueError, match='time statistics'):
            speculative_sample(target, draft, HISTORY, 2.)
        setattr(draft, name, saved)
    for length in (0, -1, 1.5):
        with pytest.raises(ValueError, match='draft_length'):
            speculative_sample(target, draft, HISTORY, 2., draft_length=length)
    with pytest.raises(ValueError, match='max_resample_tries'):
        speculative_sample(target, draft, HISTORY, 2., max_resample_tries=0)
    with pytest.raises(ValueError, match='max_events'):
        autoregressive_sample(target, HISTORY, 2., max_events=-1)
    with pytest.raises(ValueError, match='t_end'):
        autoregressive_sample(target, HISTORY, math.inf)
    for plain in (True, False):
        sample = (lambda **kw: autoregressive_sample(target, HISTORY, 100., **kw)) if plain else (
            lambda **kw: speculative_sample(target, draft, HISTORY, 100., **kw))
        assert sample(max_events=0).paths[0][0].numel() == 0
        assert sample(max_events=2).paths[0][0].numel() == 2
    assert speculative_sample(target, draft, HISTORY, .1).stats['target_forward_passes'] == 0
