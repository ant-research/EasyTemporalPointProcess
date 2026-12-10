"""Analytic checks of conditional path forecasts (no external data)."""
import math

import pytest
import torch

from easy_tpp.model import BaseModel, ForecastResult


class ConstantIntensity(BaseModel):
    def __init__(self, config, rates=(.6, .9, .3)):
        super().__init__(config)
        self.register_buffer('rates', torch.tensor(rates))
        self.eps = 0.

    def compute_intensities_at_sample_times(self, times, deltas, types, samples, **kwargs):
        values = self.rates.expand(*samples.shape, -1)
        return values[:, -1:] if kwargs.get('compute_last_step_only') else values


def test_poisson_forecast(model_config_factory, contract_cpu):
    model = ConstantIntensity(model_config_factory('NHP'))
    result = model.forecast({'times': [0., 1.], 'types': [0, 1]}, 2., 1.5,
                            num_paths=6000, seed=71)
    assert isinstance(result, ForecastResult)
    mean = model.rates * 1.5
    torch.testing.assert_close(result.intensity, model.rates.expand(101, -1))
    torch.testing.assert_close(result.expected_count, mean, rtol=0, atol=.07)
    torch.testing.assert_close(result.event_probability, -torch.expm1(-mean), rtol=0, atol=.035)
    # Independent Poisson medians for means .9, 1.35, .45.
    torch.testing.assert_close(result.count_quantiles[1], torch.tensor([1., 1., 0.]))
    # First arrival of each mark has its own exponential waiting time.
    expected_medians = math.log(2) / model.rates
    inside = expected_medians < 1.5
    torch.testing.assert_close(result.time_to_next_event_quantiles[1, inside],
                               expected_medians[inside], rtol=0, atol=.08)
    assert torch.isinf(result.time_to_next_event_quantiles[1, ~inside]).all()
    assert result.time_to_next_event_quantiles_overall[1] == pytest.approx(math.log(2) / 1.8, abs=.04)
    assert len(result.sample_paths) == 6000
    for times, types in result.sample_paths:
        assert all(2. < t < 3.5 for t in times)
        assert all(a < b for a, b in zip(times, times[1:]))
        assert len(times) == len(types)
    empirical = torch.tensor([[types.count(k) for k in range(3)] for _, types in result.sample_paths]).float()
    torch.testing.assert_close(empirical.mean(0), result.expected_count)


def test_elapsed_survival_conditioning(model_config_factory, contract_cpu):
    class Renewal(BaseModel):
        def compute_intensities_at_sample_times(self, times, deltas, types, samples, **kwargs):
            # Rayleigh renewal hazard lambda(age)=age, with one possible mark.
            values = samples.new_zeros(*samples.shape, 3)
            values[..., 0] = samples
            return values[:, -1:] if kwargs.get('compute_last_step_only') else values

    model = Renewal(model_config_factory('NHP'))
    history = {'times': [0.], 'types': [0]}
    young = model.forecast(history, .1, 2., num_paths=3000, seed=9)
    aged = model.forecast(history, 2., 2., num_paths=3000, seed=9)
    # P(W>w | age=a) = exp(-a*w-w*w/2).
    for result, age in ((young, .1), (aged, 2.)):
        median = math.sqrt(age * age + 2 * math.log(2)) - age
        assert result.time_to_next_event_quantiles_overall[1] == pytest.approx(median, abs=.05)
        torch.testing.assert_close(result.intensity[:, 0], result.grid)
    assert aged.time_to_next_event_quantiles_overall[1] < young.time_to_next_event_quantiles_overall[1]


def test_seed_generator_and_rescaling(model_config_factory, contract_cpu):
    config = model_config_factory('NHP')
    model = ConstantIntensity(config).train()
    history = {'times': [0., 1.], 'types': [0, 1]}
    global_state = torch.random.get_rng_state().clone()
    a = model.forecast(history, 2., 1., num_paths=128, seed=73)
    torch.testing.assert_close(global_state, torch.random.get_rng_state())
    b = model.forecast(history, 2., 1., num_paths=128, seed=73)
    c = model.forecast(history, 2., 1., num_paths=128, generator=torch.Generator().manual_seed(73))
    assert a.sample_paths == b.sample_paths == c.sample_paths
    assert model.training
    assert model.event_sampler.num_sample == config.thinning.num_sample
    config.time_scale = 10.
    scaled = ConstantIntensity(config)
    d = scaled.forecast({'times': [0., 10.], 'types': [0, 1]}, 20., 10., num_paths=128, seed=73)
    torch.testing.assert_close(d.grid, a.grid * 10)
    torch.testing.assert_close(d.intensity, a.intensity / 10)
    torch.testing.assert_close(d.expected_count, a.expected_count)
    torch.testing.assert_close(d.time_to_next_event_quantiles, a.time_to_next_event_quantiles * 10)
    for (times_a, types_a), (times_d, types_d) in zip(a.sample_paths, d.sample_paths):
        assert times_d == pytest.approx([t * 10 for t in times_a], abs=1e-5)
        assert types_d == types_a


@pytest.mark.parametrize('name', ['NHP', 'AttNHP', 'FullyNN', 'ITHP', 'IntensityFree',
                                  'ODETPP', 'RMTPP', 'S2P2', 'SAHP', 'THP', 'WSMTHP', 'PromptNHP'])
def test_forecast_model_support(name, model_config_factory, contract_cpu, monkeypatch):
    model = BaseModel.generate_model_from_config(model_config_factory(name)).eval()
    history = {'time_seqs': torch.tensor([[0., .3, .7, 0.]]),
               'type_seqs': torch.tensor([[0, 1, 2, 3]]),
               'seq_non_pad_mask': torch.tensor([[True, True, True, False]])}
    sampled_marks = []
    proposed_intensities = []
    sampler_calls = []
    multinomial = torch.multinomial

    def sample_marks(intensities, num_samples, *, generator=None):
        # Forecast must sample marks from the model's intensity at the accepted
        # time, using its private RNG stream.
        torch.testing.assert_close(intensities, proposed_intensities[-1])
        assert num_samples == 1 and generator is not None
        marks = multinomial(intensities, num_samples, generator=generator)
        sampled_marks.append(marks.clone())
        return marks

    def force_accept(times, deltas, types, boundary, intensity_fn, **kwargs):
        step = len(sampler_calls)
        assert step <= 2
        expected_times = times.new_tensor([0., .3, .7, 1.25, 1.5][:3 + step])
        expected_deltas = times.new_tensor([0., .3, .4, .55, .25][:3 + step])
        torch.testing.assert_close(times, expected_times.expand(3, -1))
        torch.testing.assert_close(deltas, expected_deltas.expand(3, -1))
        expected_types = types.new_tensor([0, 1, 2]).expand(3, -1)
        if sampled_marks:
            expected_types = torch.cat((expected_types, *sampled_marks), -1)
        assert torch.equal(types, expected_types)
        torch.testing.assert_close(boundary, times.new_full((3, 1), .75 - .25 * step))
        # Exercise the sampler's shifted query as well as the mark query. On
        # the first draw, the offset includes survival from .7 to t0=1.
        draws = times.new_full((3, 1, 1), .25) if step < 2 else boundary[..., None]
        proposed_intensities.append(intensity_fn(times, deltas, types, draws)[:, 0, 0])
        sampler_calls.append(step)
        return draws, torch.ones_like(draws)

    monkeypatch.setattr(model.event_sampler, 'draw_next_time_one_step', force_accept)
    monkeypatch.setattr(torch, 'multinomial', sample_marks)
    result = model.forecast(history, 1., .75, num_paths=3, seed=23)
    assert result.expected_count.shape == (3,)
    assert torch.isfinite(result.expected_count).all()
    assert (result.intensity is None) == (name == 'IntensityFree')
    assert sampler_calls == [0, 1, 2] and len(sampled_marks) == 2
    expected_counts = torch.zeros(3, 3)
    for row, (times, types) in enumerate(result.sample_paths):
        assert times == [1.25, 1.5]
        assert types == [int(marks[row, 0]) for marks in sampled_marks]
        expected_counts[row].scatter_add_(0, torch.tensor(types), torch.ones(2))
    torch.testing.assert_close(result.expected_count, expected_counts.mean(0))
    torch.testing.assert_close(result.event_probability, expected_counts.gt(0).float().mean(0))
    assert result.expected_count.sum().item() == pytest.approx(2.)
    assert result.time_to_next_event_quantiles_overall.tolist() == [.25, .25, .25]


@pytest.mark.parametrize('name', ['NHP', 'RMTPP'])
def test_neural_forecast_generates_positive_counts(name, model_config_factory, contract_cpu):
    model = BaseModel.generate_model_from_config(model_config_factory(name)).eval()
    # Keep each model's real intensity and sampler, with known, non-negligible
    # rates independent of randomly initialized recurrent weights.
    with torch.no_grad():
        if name == 'NHP':
            model.layer_intensity[0].weight.zero_()
            model.layer_intensity[0].bias.zero_()
        else:
            model.hidden_to_intensity_logits.weight.zero_()
            model.hidden_to_intensity_logits.bias.zero_()
            model.b_t.zero_()
            model.w_t.zero_()
    result = model.forecast({'times': [0., .3, .7], 'types': [0, 1, 2]},
                            1., 2., num_paths=128, seed=83)
    assert result.intensity.min().item() >= .5
    assert (result.expected_count > .5).all()
    assert all(any(mark in types for _, types in result.sample_paths) for mark in range(3))


def test_wsm_survival_forecast_requires_explicit_horizon(model_config_factory):
    config = model_config_factory('WSMTHP')
    config.model_specs.update(with_survival=True, max_observed_time=None, T_mode='batch')
    model = BaseModel.generate_model_from_config(config)
    with pytest.raises(NotImplementedError, match='forecast.*max_observed_time'):
        model.forecast({'times': [0., .3, .7], 'types': [0, 1, 2]}, 1., 1., seed=7)


@pytest.mark.parametrize('overrides', [dict(num_paths=0), dict(quantiles=[-1]),
                                      dict(grid=[2., 2.5]), dict(horizon=0),
                                      dict(generator=torch.Generator(), seed=1)])
def test_invalid_forecast(overrides, model_config_factory):
    model = ConstantIntensity(model_config_factory('NHP'))
    args = dict(t0=2., horizon=1.)
    args.update(overrides)
    with pytest.raises(ValueError):
        model.forecast({'times': [0.], 'types': [0]}, **args)


def test_unsupported_and_invalid_history(model_config_factory):
    config = model_config_factory('NHP')
    with pytest.raises(NotImplementedError, match='multi-step generation'):
        BaseModel(config).forecast({'times': [0.], 'types': [0]}, 1., 1.)
    model = ConstantIntensity(config)
    for times in ([], [1.], [0.5, 0.2], [float('nan')]):
        with pytest.raises(ValueError, match='history'):
            model.forecast({'times': times, 'types': [0] * len(times)}, 1., 1.)


def test_zero_hazard_censors_without_synthetic_events(model_config_factory):
    model = ConstantIntensity(model_config_factory('NHP'), rates=(0., 0., 0.))
    result = model.forecast({'times': [0.], 'types': [0]}, 1., 2., num_paths=4, seed=8)
    assert result.sample_paths == [([], [])] * 4
    assert result.expected_count.eq(0).all() and result.event_probability.eq(0).all()
    assert torch.isinf(result.time_to_next_event_quantiles).all()
    assert torch.isinf(result.time_to_next_event_quantiles_overall).all()


def test_batch_and_record_preserve_intervals_and_restore_mode(model_config_factory):
    model = ConstantIntensity(model_config_factory('NHP')).train()
    original = model.compute_intensities_at_sample_times
    seen = []

    def inspect(times, deltas, types, samples, **kwargs):
        assert not model.training and not torch.is_grad_enabled()
        assert deltas[0, 0] == .5
        seen.append(True)
        return original(times, deltas, types, samples, **kwargs)

    model.compute_intensities_at_sample_times = inspect
    history = dict(time_seqs=torch.tensor([[0., .5, 1.]]),
                   time_delta_seqs=torch.tensor([[0., .5, .5]]),
                   type_seqs=torch.tensor([[3, 0, 1]]),
                   seq_non_pad_mask=torch.tensor([[False, True, True]]))
    batch_result = model.forecast(history, 2., .5, num_paths=4, seed=9)
    record_result = model.forecast(dict(time_since_start=[.5, 1.],
                                        time_since_last_event=[.5, .5], type_event=[0, 1]),
                                   2., .5, num_paths=4, seed=9)
    assert seen and model.training
    assert batch_result.sample_paths == record_result.sample_paths

    def fail(*args, **kwargs):
        raise RuntimeError('query failure')

    model.compute_intensities_at_sample_times = fail
    with pytest.raises(RuntimeError, match='query failure'):
        model.forecast(history, 2., .5, seed=9)
    assert model.training


def test_waits_below_float_resolution_do_not_stop_the_forecast(model_config_factory):
    """At large absolute times a positive float32 wait can round away; paths must still advance."""
    model = ConstantIntensity(model_config_factory('NHP'), rates=(1., 1., 1.))
    t0 = 2.0 ** 24  # float32 spacing is 2 here, larger than most waits (mean 1/3)
    grid = torch.tensor([t0, t0 + 8.])  # the default 101-point grid cannot increase strictly at this magnitude
    result = model.forecast({'times': [0.], 'types': [0]}, t0, 8., num_paths=4, seed=3, grid=grid)
    for times, marks in result.sample_paths:
        assert all(b > a for a, b in zip(times, times[1:]))
        assert all(t0 <= t <= t0 + 8. + 4. for t in times)
    assert torch.isfinite(result.expected_count).all()


def test_history_with_same_time_events(model_config_factory, contract_cpu):
    """Histories kept with tie_policy: keep contain zero gaps (#206): forecast and queries accept them and
    condition on them like any other history."""
    config = model_config_factory('NHP')
    torch.manual_seed(0)
    model = BaseModel.generate_model_from_config(config).eval()
    tied = {'times': [0., 0.5, 0.5, 0.5, 1.0], 'types': [0, 1, 2, 1, 0]}
    result = model.forecast(tied, 1.2, 2.0, num_paths=50, seed=1)
    for times, _ in result.sample_paths:
        assert all(t > 1.2 for t in times) and all(b > a for a, b in zip(times, times[1:]))
    distinct = {'times': [0., 0.5, 1.0], 'types': [0, 1, 0]}
    assert model.forecast(distinct, 1.2, 2.0, num_paths=50, seed=1).sample_paths != result.sample_paths
    hit = model.hitting_probability(tied, 1.2, 2.0, [2], num_paths=50, seed=2)
    assert 0 <= hit.probability <= 1
    first = model.a_before_b_probability(tied, 1.2, 2.0, [0], [1], num_paths=50, seed=3)
    assert 0 <= first.probability <= 1
    # constant rates: the same-time events do not change the closed form
    constant = ConstantIntensity(config)
    exact = -math.expm1(-.6 * 1.5)
    assert constant.hitting_probability(tied, 2., 1.5, [0], num_paths=10, seed=0).probability == pytest.approx(exact, abs=1e-5)
