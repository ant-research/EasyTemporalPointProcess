"""Hitting-time and A-before-B queries (#195): closed forms, quadrature and Monte Carlo agreement."""
import math

import pytest
import torch

from easy_tpp.model import BaseModel, QueryResult

from tests.test_forecast import ConstantIntensity
from tests.test_set_marks import build as build_set_model, randomise_head

HISTORY = {'times': [0., 1.], 'types': [0, 1]}


def neural(factory, name='NHP', seed=11):
    config = factory(name)
    config.thinning.num_sample = 1
    torch.manual_seed(seed)
    model = BaseModel.generate_model_from_config(config).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.3)
    return model


def agree(a, b, slack=0.01):
    return abs(a.probability - b.probability) < 4 * math.hypot(a.std_error, b.std_error) + slack


# ---------------------------------------------------------------- closed forms (constant rates .6, .9, .3)
@pytest.mark.parametrize('types, rate', [([0], .6), ([1, 2], 1.2), ([0, 1, 2], 1.8)])
def test_hitting_matches_the_poisson_closed_form(types, rate, model_config_factory, contract_cpu):
    model = ConstantIntensity(model_config_factory('NHP'))
    exact = -math.expm1(-rate * 1.5)
    result = model.hitting_probability(HISTORY, 2., 1.5, types, num_paths=50, seed=1)
    assert isinstance(result, QueryResult) and result.method == 'importance'
    # every proposal path carries the same weight: the estimate is exact up to float32 rounding
    assert result.probability == pytest.approx(exact, abs=1e-5) and result.std_error < 1e-6
    naive = model.hitting_probability(HISTORY, 2., 1.5, types, num_paths=4000, method='naive', seed=2)
    assert abs(naive.probability - exact) < 4 * naive.std_error + 1e-3


def test_a_before_b_matches_the_closed_form(model_config_factory, contract_cpu):
    model = ConstantIntensity(model_config_factory('NHP'))
    ra, rb, horizon = .6, .3, 2.0                         # A = {0}, B = {2}
    exact = ra / (ra + rb) * -math.expm1(-(ra + rb) * horizon)
    result = model.a_before_b_probability(HISTORY, 2., horizon, [0], [2], num_paths=50, seed=3)
    # Cell integration is exact for constant competing hazards.
    assert result.probability == pytest.approx(exact, abs=1e-4) and result.std_error < 1e-4
    naive = model.a_before_b_probability(HISTORY, 2., horizon, [0], [2], num_paths=4000, method='naive', seed=4)
    assert abs(naive.probability - exact) < 4 * naive.std_error + 1e-3


@pytest.mark.parametrize('num_nodes', [2, 64])
@pytest.mark.parametrize('ra, rb, horizon', [
    (1., 1., 1000.), (1000., 3000., 1.), (.25, .75, 1.),
    (1e-10, 3e-10, 1.), (0., 2., 1000.), (2., 0., 1000.), (0., 0., 1000.),
])
def test_competing_risks_constant_rates(ra, rb, horizon, num_nodes,
                                      model_config_factory, contract_cpu):
    """Even one coarse cell must conserve first-hit mass, including zero/tiny hazards (#258)."""
    config = model_config_factory('NHP')
    config.num_event_types = 2
    config.num_event_types_pad = config.num_event_types + 1
    config.pad_token_id = config.event_pad_index = config.num_event_types
    model = ConstantIntensity(config, rates=(ra, rb))
    kwargs = dict(num_paths=3, num_nodes=num_nodes, seed=0)
    a = model.a_before_b_probability(HISTORY, 2., horizon, [0], [1], **kwargs)
    b = model.a_before_b_probability(HISTORY, 2., horizon, [1], [0], **kwargs)
    either = model.hitting_probability(HISTORY, 2., horizon, [0, 1], **kwargs)
    total = ra + rb
    hit = -math.expm1(-total * horizon)
    for result, rate in ((a, ra), (b, rb)):
        exact = rate / total * hit if total else 0.
        assert 0. <= result.probability <= 1.
        assert result.probability == pytest.approx(exact, rel=2e-6, abs=1e-15)
        assert result.std_error == 0.
    neither = 1. - either.probability
    assert neither == pytest.approx(math.exp(-total * horizon), abs=2e-7)
    assert a.probability + b.probability + neither == pytest.approx(1., abs=2e-7)


def test_competing_risks_with_zero_hazard_cells(model_config_factory, contract_cpu):
    class DelayedRates(ConstantIntensity):
        def compute_intensities_at_sample_times(self, times, deltas, types, samples, **kwargs):
            rates = super().compute_intensities_at_sample_times(times, deltas, types, samples, **kwargs)
            return rates * (samples[:, -1:] - 2.).clamp_min(0)[..., None]

    model = DelayedRates(model_config_factory('NHP'))
    # History-relative offsets 1, 2, 3, 4, 5: the first cell has no hazard, then rates rise linearly.
    kwargs = dict(num_paths=3, num_nodes=5, seed=0)
    a = model.a_before_b_probability(HISTORY, 2., 4., [0], [1, 2], **kwargs)
    b = model.a_before_b_probability(HISTORY, 2., 4., [1, 2], [0], **kwargs)
    either = model.hitting_probability(HISTORY, 2., 4., [0, 1, 2], **kwargs)
    hit = -math.expm1(-1.8 * 3. ** 2 / 2)
    assert a.probability == pytest.approx(hit / 3, abs=2e-7)
    assert b.probability == pytest.approx(2 * hit / 3, abs=2e-7)
    assert 0. <= a.probability <= 1. and 0. <= b.probability <= 1.
    assert a.probability + b.probability + 1. - either.probability == pytest.approx(1., abs=2e-7)


# ---------------------------------------------------------------- neural models
@pytest.mark.parametrize('name', ['NHP', 'THP', 'RMTPP'])
def test_all_types_is_one_minus_survival(name, model_config_factory, contract_cpu):
    """With every type queried the proposal has no events: 1 - exp(-int lambda) by dense quadrature."""
    model = neural(model_config_factory, name)
    history = {'times': [0., 0.4, 1.1], 'types': [0, 2, 1]}
    t0, horizon = 1.5, 2.0
    result = model.hitting_probability(history, t0, horizon, [0, 1, 2], num_paths=3, num_nodes=2001, seed=0)
    times = torch.tensor([[0., 0.4, 1.1]])
    deltas = torch.tensor([[0., 0.4, 0.7]])
    types = torch.tensor([[0, 2, 1]])
    grid = torch.linspace(t0, t0 + horizon, 20001) - 1.1
    with torch.no_grad():
        lam = model.compute_intensities_at_sample_times(
            times, deltas, types, grid[None, None].expand(1, 3, -1).clone(), max_steps=3,
            compute_last_step_only=True)[0, -1, :, :model.num_event_types].sum(-1)
    exact = -math.expm1(-torch.trapezoid(lam, grid).item())
    assert result.probability == pytest.approx(exact, abs=1e-4) and result.std_error < 1e-9


@pytest.mark.parametrize('name', ['NHP', 'THP'])
def test_importance_agrees_with_naive(name, model_config_factory, contract_cpu):
    model = neural(model_config_factory, name)
    history = {'times': [0., 0.5, 1.0], 'types': [1, 2, 1]}
    hit = model.hitting_probability(history, 1.2, 1.5, [0], num_paths=300, seed=5)
    hit_naive = model.hitting_probability(history, 1.2, 1.5, [0], num_paths=3000, method='naive', seed=6)
    assert 0.02 < hit_naive.probability < 0.98
    assert agree(hit, hit_naive)
    first = model.a_before_b_probability(history, 1.2, 1.5, [0], [2], num_paths=300, seed=7)
    first_naive = model.a_before_b_probability(history, 1.2, 1.5, [0], [2], num_paths=3000, method='naive', seed=8)
    assert agree(first, first_naive)


def test_races_add_up(model_config_factory, contract_cpu):
    """P(A first) + P(B first) = P(A or B occurs); with A and B covering every type all are deterministic."""
    model = neural(model_config_factory, 'NHP')
    args = (HISTORY, 1.3, 1.0)
    a = model.a_before_b_probability(*args, [0], [1, 2], num_paths=3, num_nodes=1001, seed=0)
    b = model.a_before_b_probability(*args, [1, 2], [0], num_paths=3, num_nodes=1001, seed=0)
    either = model.hitting_probability(*args, [0, 1, 2], num_paths=3, num_nodes=1001, seed=0)
    assert a.probability + b.probability == pytest.approx(either.probability, abs=1e-4)
    assert 0 < a.probability < either.probability


def test_seed_reproduces(model_config_factory, contract_cpu):
    model = neural(model_config_factory, 'NHP')
    a = model.hitting_probability(HISTORY, 1.3, 1.0, [2], num_paths=50, seed=9)
    b = model.hitting_probability(HISTORY, 1.3, 1.0, [2], num_paths=50, seed=9)
    assert a == b


# ---------------------------------------------------------------- set-valued marks
@pytest.mark.parametrize('dist', ['count', 'bernoulli'])
def test_set_marks_importance_agrees_with_naive(dist, model_config_factory, contract_cpu):
    model = build_set_model(model_config_factory, 'NHP', dist)
    randomise_head(model)
    history = {'times': [0., 1., 2.], 'types': [[0, 1], [2], [0, 2]]}
    hit = model.hitting_probability(history, 2.3, 1.5, [1], num_paths=300, seed=1)
    hit_naive = model.hitting_probability(history, 2.3, 1.5, [1], num_paths=3000, method='naive', seed=2)
    assert 0.02 < hit_naive.probability < 0.98
    assert agree(hit, hit_naive)
    first = model.a_before_b_probability(history, 2.3, 1.5, [1], [2], num_paths=300, seed=3)
    first_naive = model.a_before_b_probability(history, 2.3, 1.5, [1], [2], num_paths=3000, method='naive', seed=4)
    assert agree(first, first_naive)


def test_invalid_queries(model_config_factory):
    model = ConstantIntensity(model_config_factory('NHP'))
    with pytest.raises(ValueError, match='disjoint'):
        model.a_before_b_probability(HISTORY, 2., 1., [0, 1], [1], seed=0)
    with pytest.raises(ValueError, match='types'):
        model.hitting_probability(HISTORY, 2., 1., [5], seed=0)
    with pytest.raises(ValueError, match='method'):
        model.hitting_probability(HISTORY, 2., 1., [0], method='exact', seed=0)
    with pytest.raises(ValueError, match='num_nodes'):
        model.hitting_probability(HISTORY, 2., 1., [0], num_nodes=1, seed=0)


# ---------------------------------------------------------------- IntensityFree tie head (#201)
def tie_model(factory, logit=0.5):
    from tests.test_tie_head import _build, _force_logit
    model = _build(factory, True).eval()
    _force_logit(model, logit)
    return model


def test_tie_head_any_event_matches_the_survival(model_config_factory, contract_cpu):
    """All types queried: P(an event in (t0, t0 + T]) = 1 - S(a + T) / S(a) of the continuous part (the
    first wait is conditioned on no event for a = t0 - t_n > 0, so it is never a tie)."""
    from easy_tpp.model.intensity_free import LogNormalMixtureDistribution
    model = tie_model(model_config_factory)
    history = {'times': [0., 0.5, 0.5, 1.0], 'types': [0, 1, 2, 0]}
    t0, horizon = 1.4, 0.8
    result = model.hitting_probability(history, t0, horizon, [0, 1, 2], num_paths=4000, seed=1)
    with torch.no_grad():
        context = model.forward(torch.tensor([[0., 0.5, 0., 0.5]]), torch.tensor([[0, 1, 2, 0]]))[:, -1]
        locs, log_scales, log_weights = model._mixture_params(context)
        dist = LogNormalMixtureDistribution(locs=locs, log_scales=log_scales, log_weights=log_weights,
                                            mean_log_inter_time=model.mean_log_inter_time,
                                            std_log_inter_time=model.std_log_inter_time)
        a = torch.tensor([t0 - 1.0])
        survival = lambda x: 1 - dist.log_cdf(x).exp()                     # noqa: E731
        exact = (1 - survival(a + horizon) / survival(a)).item()
    assert 0.05 < exact < 0.95
    assert abs(result.probability - exact) < 4 * result.std_error + 1e-3


@pytest.mark.parametrize('logit', [-1.0, 1.0])
def test_tie_head_importance_agrees_with_naive(logit, model_config_factory, contract_cpu):
    model = tie_model(model_config_factory, logit)
    history = {'times': [0., 0.5, 0.5, 1.0], 'types': [0, 1, 2, 0]}
    hit = model.hitting_probability(history, 1.2, 2.0, [1], num_paths=1000, seed=3)
    hit_naive = model.hitting_probability(history, 1.2, 2.0, [1], num_paths=6000, method='naive', seed=4)
    assert 0.02 < hit_naive.probability < 0.98
    assert agree(hit, hit_naive)
    assert hit.std_error < hit_naive.std_error * 2   # fewer paths, comparable error
    first = model.a_before_b_probability(history, 1.2, 2.0, [1], [2], num_paths=1000, seed=5)
    first_naive = model.a_before_b_probability(history, 1.2, 2.0, [1], [2], num_paths=6000, method='naive', seed=6)
    assert agree(first, first_naive)


def test_tie_head_sampler_restricts_types(model_config_factory, contract_cpu):
    model = tie_model(model_config_factory)
    deltas, types = torch.tensor([[0., 0.4]]).expand(500, -1), torch.tensor([[0, 1]]).expand(500, -1)
    allowed = torch.tensor([True, False, True])
    with torch.no_grad():
        _, kinds, probs = model.sample_next_waits(deltas, types, generator=torch.Generator().manual_seed(0),
                                                  allowed=allowed, with_probs=True)
    assert not (kinds == 1).any() and probs.shape == (500, 3)
    torch.testing.assert_close(probs.sum(-1), torch.ones(500))
