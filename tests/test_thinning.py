import math
import warnings

import pytest
import torch

from easy_tpp.model.thinning import MIN_BOUND_GRID_POINTS, EventSampler


def make_sampler(num_sample=6000, num_exp=32, patience_counter=3, **kwargs):
    config = dict(
        num_sample=num_sample, num_exp=num_exp, over_sample_rate=1,
        num_samples_boundary=16, dtime_max=5, patience_counter=patience_counter,
        device=torch.device('cpu'),
        bound_grid='linear',  # Keep the pre-0.6.0 regression cases explicit.
    )
    config.update(kwargs)
    return EventSampler(**config)


def intensity_function(rate):
    def intensity(times, dtimes, types, samples, **kwargs):
        values = rate(samples)[..., None]
        return values[:, -1:] if kwargs.get('compute_last_step_only') else values
    return intensity


def draw(sampler, intensity, horizon=8):
    times = torch.zeros(1, 1)
    return sampler.draw_next_time_one_step(
        times, times.clone(), times.long(), torch.full_like(times, horizon), intensity)


@pytest.mark.parametrize('kind', ['increasing', 'constant', 'decaying'])
@pytest.mark.parametrize('bound_grid', ['linear', 'log'])
def test_sample_mean_matches_survival_integral(kind, bound_grid):
    torch.manual_seed(19)
    sampler = make_sampler(bound_grid=bound_grid)
    if kind == 'increasing':
        rate = lambda t: 0.2 + 2 * t
        cumulative_hazard = lambda t: 0.2 * t + t.square()
        horizon = 5
    elif kind == 'constant':
        rate = lambda t: torch.full_like(t, 2)
        cumulative_hazard = lambda t: 2 * t
        horizon = 8
    else:
        rate = lambda t: 0.5 + 2 * (-t).exp()
        cumulative_hazard = lambda t: 0.5 * t + 2 * (1 - (-t).exp())
        horizon = 20
    grid = torch.linspace(0, horizon, 20001, dtype=torch.float64)
    true_mean = torch.trapezoid((-cumulative_hazard(grid)).exp(), grid).item()
    if kind == 'increasing':
        assert true_mean == pytest.approx(0.79, abs=0.01)
    elif kind == 'constant':
        assert true_mean == pytest.approx(0.5, abs=1e-5)
    samples, weights = draw(sampler, intensity_function(rate), horizon)
    assert samples.mean().item() == pytest.approx(true_mean, rel=0.05)
    assert samples.unique().numel() > 0.9 * sampler.num_sample
    torch.testing.assert_close(weights.sum(-1), torch.ones(1, 1))


def test_bound_uses_future_boundary_and_last_step():
    sampler = make_sampler(num_sample=2)
    times = torch.zeros(2, 3)
    boundary = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    intensity = intensity_function(lambda t: 0.2 + 2 * t)
    for last_only in (False, True):
        bound = sampler.compute_intensity_upper_bound(
            times, times.clone(), times.long(), intensity, last_only, boundary)
        expected = 0.2 + 2 * boundary
        torch.testing.assert_close(bound, expected[:, -1:] if last_only else expected)
        segments = sampler.compute_intensity_segment_bounds(
            times, times.clone(), times.long(), intensity, last_only, boundary)
        grid = torch.linspace(0, 1, max(sampler.num_samples_boundary, MIN_BOUND_GRID_POINTS))[1:]
        expected_segments = 0.2 + 2 * boundary[..., None] * grid
        torch.testing.assert_close(segments, expected_segments[:, -1:] if last_only else expected_segments)


@pytest.mark.parametrize('configured, effective', [(5, 21), (30, 30)])
def test_effective_bound_grid_size(configured, effective):
    sampler = make_sampler(num_sample=1, num_samples_boundary=configured)
    times = torch.zeros(1, 1)

    def intensity(times, dtimes, types, samples, **kwargs):
        torch.testing.assert_close(samples, torch.linspace(0, 2, effective)[None, None])
        return torch.ones_like(samples)[..., None]

    bounds = sampler.compute_intensity_segment_bounds(
        times, times.clone(), times.long(), intensity, False, torch.full_like(times, 2))
    assert sampler.num_samples_boundary == configured
    assert bounds.shape == (1, 1, effective - 1)


def test_bound_grid_defaults_to_log_and_rejects_unknown_values():
    config = dict(num_sample=1, num_exp=1, over_sample_rate=1,
                  num_samples_boundary=21, dtime_max=5, patience_counter=3,
                  device=torch.device('cpu'))
    assert EventSampler(**config).bound_grid == 'log'
    with pytest.raises(ValueError, match='bound_grid'):
        EventSampler(**config, bound_grid='quadratic')


@pytest.mark.parametrize('last_only', [False, True])
def test_log_bound_grid_edges_and_endpoint_bounds(last_only):
    sampler = make_sampler(num_sample=1, bound_grid='log')
    times = torch.zeros(2, 3, dtype=torch.float64)
    boundary = times.new_tensor([[0., .5, 1.], [3., 1000., 2.]])
    fractions = torch.expm1(6 * torch.linspace(0, 1, 21, dtype=times.dtype)) / math.expm1(6)
    edges = boundary[..., None] * fractions
    torch.testing.assert_close(sampler.compute_bound_grid(boundary), edges)
    assert (edges[..., 0] == 0).all()
    torch.testing.assert_close(edges[..., -1], boundary)
    assert edges[1, 1, 1] < 1  # First linear segment would have width 50.
    bounds = sampler.compute_intensity_segment_bounds(
        times, times.clone(), times.long(), intensity_function(lambda t: 1 + t),
        last_only, boundary)
    expected = 1 + edges[..., 1:]
    torch.testing.assert_close(bounds, expected[:, -1:] if last_only else expected)


@pytest.mark.parametrize('last_only', [False, True])
@pytest.mark.parametrize('time_dtype, boundary_dtype', [
    (torch.float32, torch.float32), (torch.float64, torch.float64),
    (torch.float64, torch.float32), (torch.float32, torch.float64),
])
def test_linear_grid_reproduces_legacy_seeded_draws_exactly(last_only, time_dtype, boundary_dtype):
    sampler = make_sampler(num_sample=8, num_exp=128, bound_grid='linear', max_iterations=1)
    times = torch.zeros(2, 3, dtype=time_dtype)
    boundary = torch.tensor([[.7, 1.3, 2.1], [3.2, 4.6, 5.7]], dtype=boundary_dtype)
    effective_boundary = boundary[:, -1:] if last_only else boundary
    # The pre-0.6.0 equal-width formula, including its operation order.
    grid = boundary[..., None] * torch.linspace(0, 1, MIN_BOUND_GRID_POINTS, dtype=time_dtype)
    bounds = 0.2 + 2 * grid[..., 1:]
    if last_only:
        bounds = bounds[:, -1:]
    width = effective_boundary[..., None] / (MIN_BOUND_GRID_POINTS - 1)
    cumulative = torch.cat((torch.zeros_like(width), (bounds * width).cumsum(-1)), -1)
    shape = (*effective_boundary.shape, sampler.num_sample, sampler.num_exp)
    torch.manual_seed(53)
    mass = torch.empty(shape, dtype=boundary_dtype).exponential_(1).cumsum(-1)
    index = (torch.searchsorted(cumulative, mass.flatten(2).contiguous(), right=True) - 1).clamp(0, 19)
    rate = bounds.gather(-1, index)
    proposals = (width * index + (mass.flatten(2) - cumulative.gather(-1, index)) / rate).reshape(shape)
    uniforms = torch.empty(shape).uniform_()
    accepted = ((uniforms * rate.reshape(shape) < 0.2 + 2 * proposals)
                & (mass <= cumulative[..., -1, None, None]))
    first = accepted.long().argmax(-1, keepdim=True)
    expected = torch.where(accepted.any(-1), proposals.gather(-1, first).squeeze(-1),
                           effective_boundary[..., None])
    torch.manual_seed(53)
    samples, _ = sampler.draw_next_time_one_step(
        times, times.clone(), times.long(), boundary,
        intensity_function(lambda t: 0.2 + 2 * t), compute_last_step_only=last_only)
    torch.testing.assert_close(samples, expected, rtol=0, atol=0)


def test_log_inverse_map_uses_nonuniform_widths(monkeypatch):
    sampler = make_sampler(num_sample=1, num_exp=5, bound_grid='log', max_iterations=1)
    bounds = torch.tensor([[[2., 4., 1.]]], dtype=torch.float64)
    monkeypatch.setattr(sampler, 'compute_intensity_segment_bounds', lambda *args, **kwargs: bounds)
    # Three deliberately coarse log segments make incorrect equal widths obvious.
    edges = 3 * torch.expm1(6 * torch.linspace(0, 1, 4, dtype=torch.float64)) / math.expm1(6)
    widths = edges[1:] - edges[:-1]
    knots = (bounds.flatten() * widths).cumsum(0)
    mass = torch.stack((knots[0] / 2, knots[0], (knots[0] + knots[1]) / 2,
                        (knots[1] + knots[2]) / 2, knots[2] + 1))
    increments = torch.diff(torch.cat((mass.new_zeros(1), mass)))
    monkeypatch.setattr(sampler, 'sample_exp_distribution', lambda rate: increments.reshape(1, 1, 1, -1))
    monkeypatch.setattr(sampler, 'sample_uniform_distribution', lambda rate: rate.new_ones(1, 1, 1, 5))
    evaluations = []

    def intensity(times, dtimes, types, samples, **kwargs):
        evaluations.append(samples.clone())
        return torch.zeros_like(samples)[..., None]

    times = torch.zeros(1, 1, dtype=torch.float64)
    samples, _ = sampler.draw_next_time_one_step(
        times, times.clone(), times.long(), times.new_full((1, 1), 3), intensity)
    expected = torch.stack((edges[1] / 2, edges[1], (edges[1] + edges[2]) / 2,
                            (edges[2] + edges[3]) / 2, edges.new_zeros(())))
    torch.testing.assert_close(evaluations[0], expected[None, None])
    torch.testing.assert_close(samples, times.new_full((1, 1, 1), 3))


def test_boundary_censors_samples_instead_of_dtime_max():
    sampler = make_sampler(num_sample=4)
    samples, _ = draw(sampler, intensity_function(torch.zeros_like), horizon=0.25)
    torch.testing.assert_close(samples, torch.full((1, 1, 4), 0.25))


@pytest.mark.parametrize('in_window', [False, True])
def test_float64_times_with_float32_intensity(monkeypatch, in_window):
    sampler = make_sampler(num_sample=1, num_exp=1, max_iterations=1)
    times = torch.zeros(1, 1, dtype=torch.float64)
    boundary = torch.full_like(times, 1e-6)
    calls = []

    def intensity(times, dtimes, types, samples, **kwargs):
        calls.append(samples.clone())
        return torch.ones_like(samples, dtype=torch.float32)[..., None]

    monkeypatch.setattr(sampler, 'sample_exp_distribution',
                        lambda rate: rate.new_full((*rate.shape, 1), 1e-8 if in_window else 1.))
    monkeypatch.setattr(sampler, 'sample_uniform_distribution',
                        lambda rate: rate.new_zeros(*rate.shape, 1))
    samples, _ = sampler.draw_next_time_one_step(
        times, times.clone(), times.long(), boundary, intensity)
    expected = torch.full_like(samples, 1e-8) if in_window else boundary[..., None]
    torch.testing.assert_close(samples, expected, rtol=1e-6, atol=0)
    assert samples.dtype == torch.float64
    assert len(calls) == (2 if in_window else 1)


@pytest.mark.parametrize('bound_grid', ['linear', 'log'])
def test_model_config_passes_thinning_options_without_unknown_key_warning(bound_grid):
    from easy_tpp.config_factory.model_config import ModelConfig, ThinningConfig
    from easy_tpp.model.basemodel import BaseModel

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        config = ModelConfig(
            num_event_types=2, num_event_types_pad=3, pad_token_id=2,
            thinning={'max_iterations': 7, 'bound_grid': bound_grid})
        model = BaseModel(config)
    assert not any('Unknown key' in str(warning.message) for warning in caught)
    assert model.event_sampler.max_iterations == 7
    assert config.get_yaml_config()['thinning']['max_iterations'] == 7
    assert config.copy().thinning.max_iterations == 7
    assert ThinningConfig().max_iterations == 10000
    assert model.event_sampler.bound_grid == bound_grid
    assert config.get_yaml_config()['thinning']['bound_grid'] == bound_grid
    assert config.copy().thinning.bound_grid == bound_grid
    assert ThinningConfig().bound_grid == 'log'


def test_near_zero_intensity_censors_every_stream_in_one_pass(monkeypatch):
    sampler = make_sampler(num_sample=4, num_exp=2, over_sample_rate=2, max_iterations=1)
    calls = []

    def intensity(times, dtimes, types, samples, **kwargs):
        calls.append(samples.clone())
        return torch.full_like(samples, 1e-6)[..., None]

    # One rejected in-window proposal ensures a model call is needed; the next
    # crosses all 20 segments. Both increments are in cumulative-bound units.
    monkeypatch.setattr(sampler, 'sample_exp_distribution',
                        lambda rate: (rate.new_tensor([.25, 9.]) * 2e-6
                                      ).expand(*rate.shape, 2))
    monkeypatch.setattr(sampler, 'sample_uniform_distribution',
                        lambda rate: rate.new_full((*rate.shape, 2), .75))
    samples, _ = draw(sampler, intensity, horizon=8)
    torch.testing.assert_close(samples, torch.full((1, 1, 4), 8.))
    assert len(calls) == 2  # Bound grid + exactly one proposal pass.
    torch.testing.assert_close(calls[1], torch.tensor([[[.25, 0.] * 4]]))


@pytest.mark.parametrize('chunk_size', [3, 6])
def test_inverse_cumulative_bound_map_is_exact(monkeypatch, chunk_size):
    sampler = make_sampler(num_sample=1, num_exp=chunk_size, max_iterations=6 // chunk_size)
    # Rates [2, 4, 1] on [0, 1], [1, 2], [2, 3] give B-knots [0, 2, 6, 7].
    monkeypatch.setattr(sampler, 'compute_intensity_segment_bounds',
                        lambda *args, **kwargs: torch.tensor([[[2., 4., 1.]]]))
    increments = torch.tensor([1., 1., 2., 2., .5, 1.5]).split(chunk_size)
    evaluations, rates, proposal_times = [], [], []

    def proposals(rate):
        return increments[len(evaluations)].reshape(1, 1, 1, chunk_size)

    def intensity(times, dtimes, types, samples, **kwargs):
        evaluations.append(samples.clone())
        return torch.zeros_like(samples)[..., None]

    original_accept = sampler.sample_accept

    def accept(uniforms, rate, *args):
        rates.append(rate.clone())
        proposal_times.append(args[1].clone())
        return original_accept(uniforms, rate, *args)

    monkeypatch.setattr(sampler, 'sample_exp_distribution', proposals)
    monkeypatch.setattr(sampler, 'sample_accept', accept)
    samples, _ = draw(sampler, intensity, horizon=3)
    # Cumulative E = [1, 2, 4, 6, 6.5, 8] maps to [.5, 1, 1.5, 2, 2.5, 4].
    # The final out-of-window time is masked, and the stream is censored.
    torch.testing.assert_close(torch.cat(proposal_times, -1),
                               torch.tensor([[[[.5, 1., 1.5, 2., 2.5, 4.]]]]), rtol=0, atol=0)
    torch.testing.assert_close(torch.cat(evaluations, -1),
                               torch.tensor([[[.5, 1., 1.5, 2., 2.5, 0.]]]))
    torch.testing.assert_close(torch.cat(rates, -1),
                               torch.tensor([[[[2., 4., 4., 1., 1., 1.]]]]))
    torch.testing.assert_close(samples, torch.full((1, 1, 1), 3.))


def test_segment_bounds_sum_types_and_apply_oversampling():
    sampler = make_sampler(num_sample=1, num_samples_boundary=3, over_sample_rate=2)
    times = torch.zeros(1, 1)

    def intensity(times, dtimes, types, samples, **kwargs):
        return torch.stack((1 + samples, 5 - 2 * samples), dim=-1)

    bounds = sampler.compute_intensity_segment_bounds(
        times, times.clone(), times.long(), intensity, False, torch.full_like(times, 2))
    grid = torch.linspace(0, 2, MIN_BOUND_GRID_POINTS)
    torch.testing.assert_close(bounds, (2 * (6 - grid[:-1]))[None, None])


@pytest.mark.parametrize('last_only', [False, True])
@pytest.mark.parametrize('bound_grid', ['linear', 'log'])
def test_sampling_with_zero_and_unequal_boundaries(last_only, bound_grid):
    torch.manual_seed(23)
    sampler = make_sampler(num_sample=4, num_exp=1, num_samples_boundary=4, bound_grid=bound_grid)
    times = torch.zeros(2, 3)
    boundary = torch.tensor([[0., .5, 1.], [3., .75, 0.]])
    samples, weights = sampler.draw_next_time_one_step(
        times, times.clone(), times.long(), boundary,
        intensity_function(torch.zeros_like), compute_last_step_only=last_only)
    expected = boundary[:, -1:] if last_only else boundary
    torch.testing.assert_close(samples, expected[..., None].expand(-1, -1, 4))
    torch.testing.assert_close(weights.sum(-1), torch.ones_like(expected))


def test_exponential_chunks_continue_until_an_event():
    torch.manual_seed(28)
    samples, _ = draw(make_sampler(num_sample=2000, num_exp=1),
                      intensity_function(lambda t: torch.full_like(t, 2)))
    assert samples.mean().item() == pytest.approx(0.5, rel=0.05)
    assert samples.max() < 8


def test_violated_bound_retries_with_larger_rate(monkeypatch):
    torch.manual_seed(13)
    sampler = make_sampler(num_sample=4, num_exp=2)
    monkeypatch.setattr(sampler, 'compute_intensity_segment_bounds',
                        lambda *args, **kwargs: torch.ones(1, 1, sampler.num_samples_boundary - 1))
    rates = []
    original_accept = sampler.sample_accept

    def accept(uniforms, rate, *args):
        rates.append(rate.clone())
        return original_accept(uniforms, rate, *args)

    monkeypatch.setattr(sampler, 'sample_accept', accept)
    monkeypatch.setattr(sampler, 'sample_exp_distribution',
                        lambda rate: rate.new_full((*rate.shape, 2), 0.1))
    samples, _ = draw(sampler, intensity_function(lambda t: torch.full_like(t, 2)))
    assert len(rates) == 2
    assert (rates[1] >= 2).all()
    assert (samples < 1).all()


def test_violated_bound_exhausts_patience(monkeypatch):
    torch.manual_seed(13)
    sampler = make_sampler(num_sample=1, num_exp=1, patience_counter=2)
    monkeypatch.setattr(sampler, 'compute_intensity_segment_bounds',
                        lambda *args, **kwargs: torch.ones(1, 1, sampler.num_samples_boundary - 1))
    attempts = []

    def proposals(rate):
        attempts.append(rate.clone())
        return torch.full((1, 1, 1, 1), 0.1)

    def intensity(times, dtimes, types, samples, **kwargs):
        return torch.full((*samples.shape, 1), 2. * len(attempts))

    monkeypatch.setattr(sampler, 'sample_exp_distribution', proposals)
    with pytest.raises(RuntimeError, match='patience_counter'):
        draw(sampler, intensity)
    assert len(attempts) == 3


def censored_ks(samples, cumulative_hazard, horizon):
    """Two-sided KS distance, including the point mass at the censoring time."""
    values, counts = samples.flatten().double().sort().values.unique_consecutive(return_counts=True)
    assert (values >= 0).all() and (values <= horizon).all()
    empirical_right = counts.cumsum(0).double() / samples.numel()
    empirical_left = empirical_right - counts.double() / samples.numel()
    cdf_left = -torch.expm1(-cumulative_hazard(values))
    cdf_right = torch.where(values == horizon, torch.ones_like(values), cdf_left)
    return torch.maximum((empirical_left - cdf_left).abs().max(),
                         (empirical_right - cdf_right).abs().max()).item()


@pytest.mark.parametrize('a, w', [(-3.0, 8.0), (1.0, -2.0)], ids=['steep_growth', 'decreasing'])
@pytest.mark.parametrize('bound_grid', ['linear', 'log'])
def test_exponential_intensity_matches_analytic_cdf(a, w, bound_grid, contract_cpu):
    torch.manual_seed(37)
    # Many small intervals keep each vectorized proposal chunk small on CPU.
    sampler = make_sampler(num_sample=1, num_exp=4, num_samples_boundary=21, bound_grid=bound_grid)
    times = torch.zeros(1, 4000)
    calls = 0

    def intensity(time_seq, dtimes, types, samples, **kwargs):
        nonlocal calls
        calls += 1
        assert calls < 2000, 'Local bounds must avoid the global-bound hang.'
        return (a + w * samples).exp()[..., None].expand(*samples.shape, 2)

    samples, weights = sampler.draw_next_time_one_step(
        times, times.clone(), times.long(), torch.full_like(times, 5), intensity)
    hazard = lambda t: (2 * math.exp(a) / w) * torch.expm1(w * t)
    assert censored_ks(samples, hazard, 5) < 0.05
    torch.testing.assert_close(weights, torch.ones_like(weights))
    assert calls < 2000
    if w < 0:
        # This case has a substantial atom at the boundary, too.
        assert (samples == 5).float().mean().item() == pytest.approx(
            math.exp(-hazard(torch.tensor(5.0)).item()), abs=0.02)


@pytest.mark.parametrize('bound_grid', ['linear', 'log'])
def test_convex_intensity_matches_analytic_cdf_with_one_sample(bound_grid, contract_cpu):
    torch.manual_seed(39)
    sampler = make_sampler(num_sample=1, num_exp=4, bound_grid=bound_grid)
    times = torch.zeros(1, 4000)
    samples, weights = sampler.draw_next_time_one_step(
        times, times.clone(), times.long(), torch.full_like(times, 4),
        intensity_function(lambda t: 0.3 + 2 * (t - 1).square()))
    hazard = lambda t: 0.3 * t + (2 / 3) * ((t - 1).pow(3) + 1)
    assert samples.shape == (1, 4000, 1)
    assert censored_ks(samples, hazard, 4) < 0.05
    torch.testing.assert_close(weights, torch.ones_like(weights))


def test_decaying_spike_log_grid_cdf_and_iteration_savings(monkeypatch, contract_cpu):
    intensity = intensity_function(lambda t: 1e4 * (-50 * t).exp() + 1)
    sampler = make_sampler(num_sample=4000, num_exp=4, bound_grid='log', max_iterations=200)
    torch.manual_seed(59)
    passes = []
    original_exp = sampler.sample_exp_distribution

    def counted_exp(rate):
        passes.append(None)
        return original_exp(rate)

    monkeypatch.setattr(sampler, 'sample_exp_distribution', counted_exp)
    samples, _ = draw(sampler, intensity, horizon=1000)
    hazard = lambda t: 200 * -torch.expm1(-50 * t) + t
    assert censored_ks(samples, hazard, 1000) < 0.05
    assert len(passes) <= 200

    # Hazard 200 at the spike makes naturally censored draws vanishingly rare.
    # Force rejections to compare envelope traversal on that expensive path,
    # independently of the random-sample CDF check above. Unit increments give
    # a deterministic count of proposal passes for the same intensity/window.
    iteration_counts = {}
    for grid in ('log', 'linear'):
        sampler = make_sampler(num_sample=1, num_exp=500, bound_grid=grid,
                               max_iterations=200 if grid == 'log' else 2000)
        count = []

        def proposals(rate):
            count.append(None)
            return rate.new_ones(*rate.shape, sampler.num_exp)

        monkeypatch.setattr(sampler, 'sample_exp_distribution', proposals)
        monkeypatch.setattr(sampler, 'sample_uniform_distribution',
                            lambda rate: rate.new_ones(*rate.shape, sampler.num_exp))
        samples, _ = draw(sampler, intensity, horizon=1000)
        torch.testing.assert_close(samples, torch.full_like(samples, 1000))
        iteration_counts[grid] = len(count)
    assert iteration_counts['log'] <= 200
    assert iteration_counts['linear'] > 200
    assert iteration_counts['linear'] / iteration_counts['log'] > 20


@pytest.mark.xfail(strict=True, reason='grid-derived bounds are approximate; a peak between grid points can be missed')
@pytest.mark.parametrize('bound_grid', ['linear', 'log'])
def test_missed_zero_baseline_peak_matches_analytic_cdf(bound_grid, contract_cpu):
    torch.manual_seed(40)
    sampler = make_sampler(num_sample=1, num_exp=4, num_samples_boundary=21, bound_grid=bound_grid)
    times = torch.zeros(1, 4000)
    # A compact pulse lies strictly between the first two grid points. With
    # zero baseline, the grid offers virtually no proposals to discover it.
    first_edge = sampler.compute_bound_grid(torch.ones(1, 1))[0, 0, 1].item()
    start, end = .48 * first_edge, .52 * first_edge
    height = 2 / (end - start)
    intensity = intensity_function(
        lambda t: ((t >= start) & (t <= end)).to(t.dtype) * height)
    samples, _ = sampler.draw_next_time_one_step(
        times, times.clone(), times.long(), torch.ones_like(times), intensity)
    hazard = lambda t: height * (t - start).clamp(min=0, max=end - start)
    assert censored_ks(samples, hazard, 1) < 0.05


@pytest.mark.parametrize('bound_grid', ['linear', 'log'])
def test_narrow_peak_retries_and_matches_analytic_cdf(monkeypatch, bound_grid, contract_cpu):
    torch.manual_seed(41)
    # One interval with independent streams ensures a discovered peak restarts
    # every draw, including any already accepted before the peak was observed.
    sampler = make_sampler(num_sample=4000, num_exp=2, num_samples_boundary=5,
                           over_sample_rate=1.5, patience_counter=5, bound_grid=bound_grid)
    baseline, height, center, sigma = 0.5, 12.0, 0.75, 0.04
    rates = []
    original_accept = sampler.sample_accept

    def accept(uniforms, rate, *args):
        rates.append(rate.max().item())
        return original_accept(uniforms, rate, *args)

    monkeypatch.setattr(sampler, 'sample_accept', accept)
    intensity = intensity_function(
        lambda t: baseline + height * (-0.5 * ((t - center) / sigma).square()).exp())
    # Both 21-point grids leave the peak between two grid points.
    samples, _ = draw(sampler, intensity, horizon=10)

    def hazard(t):
        return (baseline * t + height * sigma * math.sqrt(math.pi / 2)
                * (torch.erf((t - center) / (math.sqrt(2) * sigma))
                   + math.erf(center / (math.sqrt(2) * sigma))))

    assert rates[0] < height  # The grid missed the peak's interior maximum.
    assert max(rates) > height  # A violation raised the segment's rate.
    assert censored_ks(samples, hazard, 10) < 0.06


def test_violation_updates_only_its_segment_and_restarts_only_its_interval(monkeypatch):
    sampler = make_sampler(num_sample=2, num_exp=1, num_samples_boundary=3)
    monkeypatch.setattr(sampler, 'compute_intensity_segment_bounds',
                        lambda *args, **kwargs: torch.tensor([[[1., 3.]], [[1., 3.]]]))
    increments = [
        [[[.1], [.8]], [[.2], [.8]]],
        [[[.15], [1.16]], [[.1], [.1]]],
    ]
    rates, evaluations = [], []

    def proposals(rate):
        return torch.tensor(increments[len(evaluations)])[:, None]

    original_accept = sampler.sample_accept

    def accept(uniforms, rate, *args):
        rates.append(rate.clone())
        return original_accept(uniforms, rate, *args)

    def intensity(times, dtimes, types, samples, **kwargs):
        evaluations.append(samples.clone())
        values = torch.full_like(samples, .5)
        values[0] = torch.where(samples[0] > .5, 6., .5)
        return values[..., None]

    monkeypatch.setattr(sampler, 'sample_exp_distribution', proposals)
    monkeypatch.setattr(sampler, 'sample_accept', accept)
    monkeypatch.setattr(sampler, 'sample_uniform_distribution',
                        lambda rate: rate.new_zeros(*rate.shape, 1))
    times = torch.zeros(2, 1)
    samples, _ = sampler.draw_next_time_one_step(
        times, times.clone(), times.long(), torch.ones_like(times), intensity)
    assert len(rates) == 2
    # Accepted .1 in interval 0 was discarded on the other stream's violation;
    # interval 1's previously accepted .2 and .6 survived unchanged.
    torch.testing.assert_close(samples, torch.tensor([[[.15, .6]], [[.2, .6]]]))
    torch.testing.assert_close(rates[0], torch.tensor([[[[1.], [3.]]], [[[1.], [3.]]]]))
    # Finished interval 1 keeps its mass cursors [.2, .8]. Adding [.1, .1]
    # gives [.3, .9], still mapping to rates [1, 3]; only interval 0 restarts.
    torch.testing.assert_close(rates[1], torch.tensor([[[[1.], [6.6]]], [[[1.], [3.]]]]))
    # Segment-crossing proposals are evaluated immediately. The next pass masks
    # the already-finished interval, whose samples survive the other's restart.
    torch.testing.assert_close(evaluations[0], torch.tensor([[[.1, .6]], [[.2, .6]]]))
    torch.testing.assert_close(evaluations[1], torch.tensor([[[.15, .6]], [[0., 0.]]]))


def test_max_iterations_caps_unfinished_sampling(monkeypatch):
    torch.manual_seed(43)
    sampler = make_sampler(num_sample=1, num_exp=1, max_iterations=1)
    # Zero intensity cannot accept; force a small cumulative-bound step so one
    # pass cannot finish the window, without relying on random proposals.
    monkeypatch.setattr(sampler, 'sample_exp_distribution',
                        lambda rate: rate.new_full((*rate.shape, 1), 0.01 * torch.finfo(rate.dtype).eps))
    with pytest.raises(RuntimeError, match='max_iterations') as error:
        draw(sampler, intensity_function(torch.zeros_like), horizon=5)
    message = str(error.value)
    for detail in ('max bound', 'dtime boundary', 'num_samples_boundary', 'dtime_max'):
        assert detail in message


def test_rmtpp_positive_time_weight_prediction_finishes(model_config_factory, contract_cpu, monkeypatch):
    from easy_tpp.config_factory.model_config import ThinningConfig
    from easy_tpp.model import BaseModel

    torch.manual_seed(47)
    config = model_config_factory('RMTPP')
    # Use the production grid/window defaults, with small proposal chunks so
    # the former global envelope would exceed the call budget by a wide margin.
    config.thinning = ThinningConfig(num_sample=4, num_exp=16)
    model = BaseModel.generate_model_from_config(config).eval()
    # Positive time weights drive the window's far end to RMTPP's clamp.
    with torch.no_grad():
        model.w_t.fill_(5)
        model.b_t.zero_()
        model.hidden_to_intensity_logits.weight.zero_()
        model.hidden_to_intensity_logits.bias.fill_(-3)
    calls = 0
    original_intensity = model.compute_intensities_at_sample_times

    def intensity(*args, **kwargs):
        nonlocal calls
        calls += 1
        assert calls < 2000, 'RMTPP prediction must not hang in thinning.'
        return original_intensity(*args, **kwargs)

    monkeypatch.setattr(model, 'compute_intensities_at_sample_times', intensity)
    dtimes = torch.tensor([[0., 1., 1.]])
    with torch.no_grad():
        predictions = model.predict_one_step_at_every_event(
            time_seqs=dtimes.cumsum(-1), time_delta_seqs=dtimes,
            type_seqs=torch.zeros_like(dtimes, dtype=torch.long),
            seq_non_pad_mask=torch.ones_like(dtimes, dtype=torch.bool))
    assert calls < 2000
    for prediction in predictions:
        assert prediction.shape == (1, 2)
        assert torch.isfinite(prediction).all()
    assert (predictions[0] >= 0).all()
    assert ((predictions[1] >= 0) & (predictions[1] < config.num_event_types)).all()
