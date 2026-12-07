"""Deterministic one-step survival integration and its public contracts."""
import math
from statistics import NormalDist
import warnings

import numpy as np
import pytest
import torch

from easy_tpp.config_factory.model_config import ModelConfig, ThinningConfig
from easy_tpp.config_factory.schema import ThinningConfig as ThinningSchema
from easy_tpp.model import BaseModel
from easy_tpp.utils import MetricsHelper
from tests.test_model_contract import MODELS
from tests.test_runner_evaluate import tiny_runner_config


THINNING_COMPARISON_MODELS = ('NHP', 'RMTPP')


def batch(dtype=torch.float64):
    dtimes = torch.tensor([[0., .15, .4, 1.5]], dtype=dtype)
    return dict(time_seqs=dtimes.cumsum(-1), time_delta_seqs=dtimes,
                type_seqs=torch.zeros_like(dtimes, dtype=torch.long),
                seq_non_pad_mask=torch.ones_like(dtimes, dtype=torch.bool))


def make_model(**options):
    return BaseModel(ModelConfig(
        num_event_types=3, num_event_types_pad=4, pad_token_id=3, gpu=-1,
        thinning=dict(one_step_predictor='quadrature', dtime_max=.35, **options))).eval()


def boundary(model, inputs):
    dtimes = inputs['time_delta_seqs'][:, :-1]
    return torch.maximum(dtimes * model.event_sampler.dtime_max,
                         dtimes + model.event_sampler.dtime_max)


def forbid_sampling(*args, **kwargs):
    raise AssertionError('Quadrature must not sample.')


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('num_exp', [1, 17, 500])
def test_constant_intensity_mean_types_median_and_chunks(monkeypatch, dtype, num_exp):
    model = make_model(num_exp=num_exp, predict_median=True, bound_grid='linear')
    inputs = batch(dtype)
    windows = boundary(model, inputs)
    rates = windows.new_tensor([.2, 1.4, .8])
    calls = []

    def intensity(times, dtimes, types, offsets, **kwargs):
        assert offsets.size(-1) <= min(num_exp, 64)
        assert kwargs == dict(max_steps=3, compute_last_step_only=False)
        calls.append(offsets.clone())
        return rates.expand(*offsets.shape, -1)

    monkeypatch.setattr(model, 'compute_intensities_at_sample_times', intensity, raising=False)
    monkeypatch.setattr(model.event_sampler, 'draw_next_time_one_step', forbid_sampling)
    state = torch.random.get_rng_state().clone()
    mean, types, median = model.predict_one_step_at_every_event(**inputs)
    assert torch.equal(state, torch.random.get_rng_state())
    expected = -torch.expm1(-rates.sum() * windows) / rates.sum()
    torch.testing.assert_close(mean, expected, rtol=0, atol=1e-4)
    torch.testing.assert_close(types, torch.ones_like(types))
    torch.testing.assert_close(median, windows.clamp_max(math.log(2) / rates.sum().item()),
                               rtol=0, atol=1e-6)
    grid = torch.cat(calls, dim=-1)
    fractions = torch.expm1(6 * torch.linspace(0, 1, 129, dtype=dtype)) / math.expm1(6)
    torch.testing.assert_close(grid, windows[..., None] * fractions)
    calls.clear()
    again = model.predict_one_step_at_every_event(**inputs)
    for first, second in zip((mean, types, median), again):
        torch.testing.assert_close(first, second, rtol=0, atol=0)


def test_exponentially_decaying_intensity(monkeypatch):
    model = make_model(quadrature_points=2048, num_exp=31)
    inputs = batch()
    windows = boundary(model, inputs)
    rate, decay = 3., 1.2

    def intensity(times, dtimes, types, offsets, **kwargs):
        proportions = offsets.new_tensor([.1, .2, .7])
        return rate * torch.exp(-decay * offsets[..., None]) * proportions

    monkeypatch.setattr(model, 'compute_intensities_at_sample_times', intensity, raising=False)
    mean, types = model.predict_one_step_at_every_event(**inputs)
    # Integrate exp(-a * (1-exp(-b*t))) using its convergent exponential
    # series: the n=0 term is W and each remaining term integrates directly.
    a = rate / decay
    exact = windows.clone()
    coefficient = 1.
    for n in range(1, 60):
        coefficient *= a / n
        exact += coefficient * (-torch.expm1(-n * decay * windows)) / (n * decay)
    exact *= math.exp(-a)
    torch.testing.assert_close(mean, exact, rtol=0, atol=1e-4)
    torch.testing.assert_close(types, torch.full_like(types, 2))


def test_quadrature_uses_both_window_branches(monkeypatch):
    model = make_model(quadrature_points=2048, predict_median=True)
    model.event_sampler.dtime_max = 5.
    inputs = batch()
    inputs['time_delta_seqs'][0, 2] = 3.
    inputs['time_seqs'] = inputs['time_delta_seqs'].cumsum(-1)
    windows = inputs['time_seqs'].new_tensor([[5., 5.15, 15.]])

    def intensity(times, dtimes, types, offsets, **kwargs):
        return offsets.new_tensor([.1, .2, .1]).expand(*offsets.shape, -1)

    monkeypatch.setattr(model, 'compute_intensities_at_sample_times', intensity, raising=False)
    mean, _, median = model.predict_one_step_at_every_event(**inputs)
    torch.testing.assert_close(mean, -torch.expm1(-.4 * windows) / .4, rtol=0, atol=1e-4)
    torch.testing.assert_close(median, windows.clamp_max(math.log(2) / .4), rtol=0, atol=1e-6)


@pytest.mark.parametrize('rate', [0., 1e-20])
def test_negligible_event_mass_uses_window_type_and_median(monkeypatch, rate):
    model = make_model(predict_median=True)
    inputs = batch()
    windows = boundary(model, inputs)

    def intensity(times, dtimes, types, offsets, **kwargs):
        # At W all rates tie when rate=0, otherwise type 2 dominates.
        fraction = offsets / windows[..., None]
        return torch.stack((torch.zeros_like(fraction), rate * (1 - fraction),
                            rate * fraction), dim=-1)

    monkeypatch.setattr(model, 'compute_intensities_at_sample_times', intensity, raising=False)
    mean, types, median = model.predict_one_step_at_every_event(**inputs)
    torch.testing.assert_close(mean, windows, rtol=0, atol=1e-10)
    torch.testing.assert_close(median, windows, rtol=0, atol=0)
    torch.testing.assert_close(types, torch.full_like(types, 2 if rate else 0))


def test_types_integrate_event_density_before_window(monkeypatch):
    model = make_model(quadrature_points=2048)
    inputs = batch()
    windows = boundary(model, inputs)

    def intensity(times, dtimes, types, offsets, **kwargs):
        fraction = offsets / windows[..., None]
        return 10 * torch.stack((fraction, 1 - fraction, torch.zeros_like(fraction)), -1)

    monkeypatch.setattr(model, 'compute_intensities_at_sample_times', intensity, raising=False)
    _, types = model.predict_one_step_at_every_event(**inputs)
    # The earliest events mostly have type 1, although at W type 0 dominates.
    torch.testing.assert_close(types, torch.ones_like(types))


@pytest.mark.parametrize('name', THINNING_COMPARISON_MODELS)
def test_quadrature_agrees_with_thinning_mean(name, model_config_factory, contract_cpu):
    torch.manual_seed(71)
    config = model_config_factory(name)
    config.thinning = ThinningConfig(one_step_predictor='quadrature',
                                     quadrature_points=2048, num_sample=2000,
                                     num_exp=16, dtime_max=.4)
    model = BaseModel.generate_model_from_config(config).eval()
    inputs = batch(torch.float32)
    inputs = {key: value[:, :3] for key, value in inputs.items()}
    with torch.no_grad():
        mean, _ = model.predict_one_step_at_every_event(**inputs)
        torch.manual_seed(17)
        samples, _ = model.event_sampler.draw_next_time_one_step(
            inputs['time_seqs'][:, :-1], inputs['time_delta_seqs'][:, :-1],
            inputs['type_seqs'][:, :-1], boundary(model, inputs),
            model.compute_intensities_at_sample_times, compute_last_step_only=False)
    standard_error = samples.std(-1, unbiased=True) / math.sqrt(samples.size(-1))
    # Two-sided Bonferroni bound across every position and both model cases,
    # with overall alpha=1e-3 under the sampling mean's normal approximation.
    comparisons = mean.numel() * len(THINNING_COMPARISON_MODELS)
    critical_value = NormalDist().inv_cdf(1 - 1e-3 / (2 * comparisons))
    # Allow deterministic integration error separately from sampling error;
    # the analytic intensity regressions above use this absolute tolerance.
    quadrature_error = 1e-4
    assert torch.all((mean - samples.mean(-1)).abs()
                     <= critical_value * standard_error + quadrature_error)


@pytest.mark.parametrize('side', [None, 'left', 'right'])
@pytest.mark.parametrize('predict_median', [False, True])
def test_quadrature_disables_gradients_across_chunks(monkeypatch, side, predict_median):
    model = make_model(num_exp=17, predict_median=predict_median)
    inputs = batch()
    if side is not None:
        for key, value in inputs.items():
            fill = model.pad_token_id if key == 'type_seqs' else 0
            padding = value.new_full((1, 2), fill)
            inputs[key] = torch.cat((padding, value) if side == 'left'
                                    else (value, padding), dim=1)
    inputs['time_delta_seqs'].requires_grad_(True)
    inputs['time_seqs'].requires_grad_(True)
    model.rates = torch.nn.Parameter(torch.tensor([.2, 1.4, .8], dtype=torch.float64))
    calls = []

    def intensity(times, dtimes, types, offsets, **kwargs):
        assert not torch.is_grad_enabled()
        calls.append(offsets.size(-1))
        return model.rates.exp() + .1 * offsets[..., None]

    monkeypatch.setattr(model, 'compute_intensities_at_sample_times', intensity, raising=False)
    with torch.enable_grad():
        predictions = model.predict_one_step_at_every_event(**inputs)
        assert torch.is_grad_enabled()
    assert len(calls) > 1
    assert len(predictions) == (3 if predict_median else 2)
    for value in predictions:
        assert not value.requires_grad
        assert value.grad_fn is None


@pytest.mark.parametrize('side', ['left', 'right'])
@pytest.mark.parametrize('predict_median', [False, True])
def test_padding_is_never_evaluated(monkeypatch, side, predict_median):
    model = make_model(predict_median=predict_median)
    lengths = [4, 3, 1, 0]
    types = torch.full((4, 6), 3, dtype=torch.long)
    mask = torch.zeros_like(types, dtype=torch.bool)
    for row, length in enumerate(lengths):
        start = 6 - length if side == 'left' else 0
        types[row, start:start + length] = 1
        mask[row, start:start + length] = True
    dtimes = torch.full((4, 6), .2, dtype=torch.float64).masked_fill(~mask, float('nan'))
    inputs = dict(time_seqs=dtimes.nan_to_num().cumsum(-1), time_delta_seqs=dtimes,
                  type_seqs=types, seq_non_pad_mask=mask)
    calls = []

    def intensity(times, deltas, marks, offsets, **kwargs):
        assert (marks != model.pad_token_id).all()
        assert torch.isfinite(deltas).all() and torch.isfinite(offsets).all()
        calls.append(marks.shape)
        return offsets.new_tensor([.2, 1.4, .8]).expand(*offsets.shape, -1)

    monkeypatch.setattr(model, 'compute_intensities_at_sample_times', intensity, raising=False)
    predictions = model.predict_one_step_at_every_event(**inputs)
    valid = mask[:, :-1] & mask[:, 1:]
    assert calls
    assert len(predictions) == (3 if predict_median else 2)
    for value in predictions:
        assert value.shape == (4, 5)
        assert (value[~valid] == 0).all()
    for row, length in enumerate(lengths[:2]):
        real = {key: value[row:row + 1, mask[row]] for key, value in inputs.items()}
        reference = model.predict_one_step_at_every_event(**real)
        for padded, unpadded in zip(predictions, reference):
            torch.testing.assert_close(padded[row, valid[row]], unpadded[0])
    calls.clear()
    empty = {key: value[2:] for key, value in inputs.items()}
    assert all((value == 0).all() for value in model.predict_one_step_at_every_event(**empty))
    assert not calls


@pytest.mark.parametrize('predict_median', [False, True])
def test_empty_prediction_axis(monkeypatch, predict_median):
    model = make_model(predict_median=predict_median)
    monkeypatch.setattr(model, 'compute_intensities_at_sample_times', forbid_sampling, raising=False)
    inputs = {key: value[:, :1] for key, value in batch().items() if key != 'seq_non_pad_mask'}
    for value in model.predict_one_step_at_every_event(**inputs):
        assert value.shape == (1, 0)


def test_default_predictor_still_uses_thinning(monkeypatch):
    config = ModelConfig(num_event_types=3, num_event_types_pad=4, pad_token_id=3,
                         thinning={})
    assert config.thinning.one_step_predictor == 'thinning'
    assert config.thinning.quadrature_points == 128
    assert config.thinning.predict_median is False
    model = BaseModel(config)
    calls = []

    def draw(times, dtimes, types, windows, intensity_fn, **kwargs):
        calls.append(windows.clone())
        samples = torch.stack((windows / 4, windows / 2), -1)
        return samples, torch.full_like(samples, .5)

    monkeypatch.setattr(model.event_sampler, 'draw_next_time_one_step', draw)
    monkeypatch.setattr(model, '_predict_one_step_quadrature', forbid_sampling)
    monkeypatch.setattr(model, 'compute_intensities_at_sample_times',
                        lambda times, dtimes, types, offsets: offsets.new_ones(*offsets.shape, 3),
                        raising=False)
    mean, types = model.predict_one_step_at_every_event(**batch())
    assert len(calls) == 1
    torch.testing.assert_close(mean, calls[0] * 3 / 8)
    torch.testing.assert_close(types, torch.zeros_like(types))


@pytest.mark.parametrize('name', MODELS)
def test_quadrature_model_contract(name, monkeypatch, model_config_factory,
                                   contract_batch, contract_cpu):
    torch.manual_seed(71)
    config = model_config_factory(name)
    config.thinning.one_step_predictor = 'quadrature'
    config.thinning.predict_median = True
    model = BaseModel.generate_model_from_config(config).eval()
    monkeypatch.setattr(model.event_sampler, 'draw_next_time_one_step', forbid_sampling)
    if name == 'IntensityFree':
        monkeypatch.setattr(model, '_predict_one_step_quadrature', forbid_sampling)
        with torch.no_grad():
            torch.manual_seed(17)
            first = model.predict_one_step_at_every_event(**contract_batch)
            config.thinning.one_step_predictor = 'thinning'
            torch.manual_seed(17)
            second = model.predict_one_step_at_every_event(**contract_batch)
        assert len(first) == 3  # IntensityFree returns its exact mixture median with predict_median
    else:
        state = torch.random.get_rng_state().clone()
        with torch.no_grad():
            first = model.predict_one_step_at_every_event(**contract_batch)
            second = model.predict_one_step_at_every_event(**contract_batch)
        assert torch.equal(state, torch.random.get_rng_state())
        assert len(first) == 3
    for left, right in zip(first, second):
        assert left.shape == (2, contract_batch['type_seqs'].size(1) - 1)
        assert torch.isfinite(left).all()
        torch.testing.assert_close(left, right, rtol=0, atol=0)


def test_multi_step_keeps_thinning(monkeypatch, model_config_factory, contract_batch, contract_cpu):
    config = model_config_factory('NHP')
    config.thinning.one_step_predictor = 'quadrature'
    config.thinning.predict_median = True
    model = BaseModel.generate_model_from_config(config).eval()
    monkeypatch.setattr(model, '_predict_one_step_quadrature', forbid_sampling)
    original = model.event_sampler.draw_next_time_one_step
    calls = []

    def draw(*args, **kwargs):
        calls.append(kwargs['compute_last_step_only'])
        return original(*args, **kwargs)

    monkeypatch.setattr(model.event_sampler, 'draw_next_time_one_step', draw)
    with torch.no_grad():
        outputs = model.predict_multi_step_since_last_event(**contract_batch)
    assert len(outputs) == 4
    assert calls and all(calls)
    assert all(value.shape == (2, 2) for value in outputs)


def test_predictor_config_round_trip_and_coercion():
    with warnings.catch_warnings(record=True) as caught:
        config = ModelConfig(thinning=dict(one_step_predictor='quadrature',
                                          quadrature_points='256', predict_median='true'))
    assert not caught
    for restored in (config, config.copy(), ModelConfig.parse_from_yaml_config(config.get_yaml_config())):
        assert restored.thinning.one_step_predictor == 'quadrature'
        assert restored.thinning.quadrature_points == 256
        assert restored.thinning.predict_median is True


@pytest.mark.parametrize('options, key', [
    ({'one_step_predictor': 'other'}, 'one_step_predictor'),
    ({'quadrature_points': 0}, 'quadrature_points'),
    ({'quadrature_points': 1}, 'quadrature_points'),
])
def test_invalid_predictor_config(options, key):
    for construct in (ThinningSchema, ThinningConfig):
        with pytest.raises(ValueError, match='model_config.thinning.' + key):
            construct(**options)
    with pytest.raises(ValueError, match='model_config.thinning.' + key):
        ModelConfig(thinning=options)


@pytest.mark.parametrize('rescale', [False, True])
def test_runner_preserves_mean_types_and_optional_median(tmp_path, monkeypatch, rescale,
                                                        contract_cpu):
    from easy_tpp.runner import Runner

    monkeypatch.setattr(MetricsHelper, '_registry_center', MetricsHelper._registry_center.copy())

    @MetricsHelper.register('median_mae', MetricsHelper.MINIMIZE)
    def median_mae(predictions, labels, **kwargs):
        assert len(predictions) == 3
        return np.abs(predictions[2] - labels[0])[kwargs['seq_mask']].mean()

    config = tiny_runner_config(tmp_path)
    config.model_config.thinning = ThinningConfig(one_step_predictor='quadrature', predict_median=True)
    config.trainer_config.metrics = ['rmse', 'acc', 'median_mae']
    runner = Runner.build_from_config(config)
    # Exercise the runner's restoration of original time units.
    loader = runner._data_loader
    loader.rescale_time = rescale
    loader.time_scale = 3.

    def predict(**inputs):
        labels = inputs['time_delta_seqs'][:, 1:]
        return labels + .5, inputs['type_seqs'][:, 1:], labels + .25

    monkeypatch.setattr(runner.model, 'predict_one_step_at_every_event', predict)
    metrics = runner.evaluate()
    scale = 3. if rescale else 1.
    assert metrics['rmse'] == pytest.approx(.5 * scale)
    assert metrics['acc'] == pytest.approx(1.)
    assert metrics['median_mae'] == pytest.approx(.25 * scale)


@pytest.mark.parametrize('predictor', ['thinning', 'quadrature'])
def test_runner_scores_adjacent_real_events_for_both_padding_sides(
        tmp_path, monkeypatch, predictor, contract_cpu):
    from easy_tpp.runner import Runner
    from easy_tpp.utils import RunnerPhase

    config = tiny_runner_config(tmp_path)
    config.model_config.thinning = ThinningConfig(
        one_step_predictor=predictor, num_sample=16, num_exp=8, dtime_max=.4)
    runner = Runner.build_from_config(config)

    def intensity(times, dtimes, types, offsets, **kwargs):
        assert (types != runner.model.pad_token_id).all()
        return offsets.new_tensor([.2, 1.4]).expand(*offsets.shape, -1)

    def loss(**inputs):
        # Isolate prediction metrics from model-specific likelihood masking.
        return inputs['time_seqs'].new_tensor(1.), int(inputs['seq_non_pad_mask'].sum())

    monkeypatch.setattr(runner.model, 'compute_intensities_at_sample_times', intensity)
    monkeypatch.setattr(runner.model, 'loglike_loss', loss)

    def padded_batches(side):
        # Different batch widths also exercise mask concatenation in the runner.
        # A singleton contributes no prediction targets, including with left padding.
        for width, records in [
            (5, [([0., .25, .75], [1, 0, 1]), ([0., .5], [1, 0])]),
            (3, [([0.], [1])]),
        ]:
            dtimes = torch.zeros(len(records), width)
            times = torch.zeros_like(dtimes)
            types = torch.full(dtimes.shape, runner.model.pad_token_id, dtype=torch.long)
            mask = torch.zeros_like(types, dtype=torch.bool)
            for row, (deltas, marks) in enumerate(records):
                start = width - len(deltas) if side == 'left' else 0
                positions = slice(start, start + len(deltas))
                dtimes[row, positions] = torch.tensor(deltas)
                times[row, positions] = torch.tensor(deltas).cumsum(-1)
                types[row, positions] = torch.tensor(marks)
                mask[row, positions] = True
            yield dict(time_seqs=times, time_delta_seqs=dtimes, type_seqs=types,
                       seq_non_pad_mask=mask)

    metrics = {}
    for side in ('left', 'right'):
        # Real thinning consumes the same draws for the same compacted histories.
        torch.manual_seed(17)
        metrics[side] = runner.run_one_epoch(padded_batches(side), RunnerPhase.VALIDATE)
        assert np.isfinite(metrics[side]['rmse']) and metrics[side]['rmse'] > 0
        assert metrics[side]['acc'] == pytest.approx(1 / 3)
    for name in ('rmse', 'acc'):
        assert metrics['left'][name] == pytest.approx(metrics['right'][name], rel=0, abs=0)
