import math
import pytest
import torch

from easy_tpp.config_factory import ModelConfig
from easy_tpp.model import IntensityFree, RMTPP


def make_model_config(model_id, model_specs=None):
    config = ModelConfig.parse_from_yaml_config({
        'model_id': model_id,
        'hidden_size': 8,
        'num_event_types': 3,
        'num_event_types_pad': 4,
        'event_pad_index': 3,
        'gpu': -1,
        'model_specs': model_specs or {},
        'thinning': {
            'num_sample': 2,
            'num_exp': 4,
            'over_sample_rate': 2,
            'num_samples_boundary': 3,
            'dtime_max': 2,
            'patience_counter': 2,
            'num_step_gen': 2,
        },
    })
    config.set('mean_log_inter_time', 0.0)
    config.set('std_log_inter_time', 1.0)
    return config


def make_padded_batch():
    time_delta_seqs = torch.tensor([
        [0.0, 0.4, 0.6, 0.5, 0.7, 0.8, 0.9, 1.0],
        [0.0, 0.3, 0.2, 0.6, 0.4, 0.0, 0.0, 0.0],
    ])
    time_seqs = torch.cumsum(time_delta_seqs, dim=-1)
    type_seqs = torch.tensor([
        [0, 1, 2, 0, 1, 2, 0, 1],
        [2, 1, 0, 2, 1, 3, 3, 3],
    ])
    batch_non_pad_mask = torch.tensor([
        [True, True, True, True, True, True, True, True],
        [True, True, True, True, True, False, False, False],
    ])
    attention_mask = torch.zeros(2, 8, 8, dtype=torch.bool)
    return time_seqs, time_delta_seqs, type_seqs, batch_non_pad_mask, attention_mask


def test_padded_batch_labels_are_real_events():
    model = RMTPP(make_model_config('RMTPP'))
    batch = make_padded_batch()

    _, _, label_dtimes, label_types = model.predict_multi_step_since_last_event(batch)

    assert torch.equal(label_dtimes[1], batch[1][1, 3:5])
    assert torch.equal(label_types[1], batch[2][1, 3:5])


def test_intensity_free_multi_step_generation():
    torch.manual_seed(0)
    model = IntensityFree(make_model_config(
        'IntensityFree',
        model_specs={'num_mix_components': 3},
    ))
    batch = make_padded_batch()
    sample_dtimes = torch.rand(2, 8, 5) + 0.01

    intensities = model.compute_intensities_at_sample_times(
        batch[0], batch[1], batch[2], sample_dtimes
    )

    assert intensities.shape == (2, 8, 5, 3)
    assert torch.isfinite(intensities).all()
    assert (intensities > 0).all()

    outputs = model.predict_multi_step_since_last_event(batch)
    for output in outputs:
        assert output.shape == (2, 2)
        assert torch.isfinite(output).all()


def test_first_output_is_generated_event(monkeypatch):
    model = RMTPP(make_model_config('RMTPP'))
    batch = make_padded_batch()

    def deterministic_draw(times, dtimes, types, boundary, intensity_fn,
                           compute_last_step_only):
        offsets = times.new_full((times.size(0), 1, 2), 0.123)
        return offsets, torch.full_like(offsets, 0.5)

    def deterministic_intensities(times, dtimes, types, samples, **kwargs):
        intensities = times.new_zeros(*samples.shape, 3)
        intensities[..., 2] = 1
        return intensities

    monkeypatch.setattr(model.event_sampler, 'draw_next_time_one_step', deterministic_draw)
    monkeypatch.setattr(model, 'compute_intensities_at_sample_times', deterministic_intensities)
    for forward in (False, True):
        preds_dt, preds_type, labels_dt, labels_type = model.predict_multi_step_since_last_event(
            batch, forward=forward)
        assert preds_dt.shape == preds_type.shape == labels_dt.shape == labels_type.shape == (2, 2)
        torch.testing.assert_close(preds_dt, torch.full((2, 2), 0.123))
        assert torch.equal(preds_type, torch.full((2, 2), 2))
        for row, length in enumerate(batch[3].sum(-1).tolist()):
            torch.testing.assert_close(labels_dt[row], batch[1][row, length - 2:length])
            torch.testing.assert_close(labels_type[row], batch[2][row, length - 2:length])


def _stub_sampler(model, window_hazard_start):
    """Hazard 0 before window_hazard_start (offset since last event), rate 5 after."""
    def stub_intensities(times, dtimes, types, samples, **kwargs):
        if kwargs.get('compute_last_step_only'):
            samples = samples[:, -1:]
        out = times.new_zeros(*samples.shape, 3)
        out[..., 0] = torch.where(samples >= window_hazard_start,
                                  torch.full_like(samples, 5.0), torch.zeros_like(samples))
        return out
    model.compute_intensities_at_sample_times = stub_intensities
    return stub_intensities


def test_censored_draws_do_not_create_boundary_events():
    torch.manual_seed(0)
    model = RMTPP(make_model_config('RMTPP'))
    batch = make_padded_batch()
    # The first window after any event is [0, delta + 2] with delta <= 1 (<= 3),
    # so zero hazard before offset 4 makes the first windows fully censored.
    _stub_sampler(model, window_hazard_start=4.0)
    windows = model._next_event_window(batch[1])
    assert windows.max() < 4.0

    pred_dt, _, _, _ = model.predict_multi_step_since_last_event(batch)

    assert torch.isfinite(pred_dt).all()
    assert (pred_dt > 0).all()
    # Every wait lies beyond the zero-hazard region: no boundary value (<= 3) leaks.
    assert (pred_dt >= 4.0).all()


def test_generated_times_strictly_increase_with_censoring():
    torch.manual_seed(1)
    model = RMTPP(make_model_config('RMTPP'))
    batch = make_padded_batch()
    _stub_sampler(model, window_hazard_start=4.0)
    pred_dt, _, _, _ = model.predict_multi_step_since_last_event(batch, forward=True)
    assert (pred_dt > 0).all()
    assert (torch.cumsum(pred_dt, dim=-1).diff(dim=-1) > 0).all()


def test_uncensored_draws_unchanged_by_continuation(monkeypatch):
    model = RMTPP(make_model_config('RMTPP'))
    times, deltas, types, _, _ = make_padded_batch()
    calls = []

    def draw(t, d, k, boundary, fn, compute_last_step_only):
        calls.append(1)
        out = boundary[:, -1:, None].expand(-1, -1, 2) * 0.5
        return out, torch.full_like(out, 0.5)

    monkeypatch.setattr(model.event_sampler, 'draw_next_time_one_step', draw)
    waits, _, terminated = model._draw_next_times_continuing_censored(
        times, deltas, types, model._next_event_window(deltas))
    assert len(calls) == 1
    assert not terminated.any()
    torch.testing.assert_close(waits[:, 0, 0], model._next_event_window(deltas)[:, -1] * 0.5)


def test_never_ending_censoring_terminates_only_affected_streams():
    torch.manual_seed(2)
    model = RMTPP(make_model_config('RMTPP'))
    model.max_censor_rounds = 3
    batch = make_padded_batch()
    # Row 0 never gets an event; row 1 has hazard right away.
    def stub(times, dtimes, types, samples, **kwargs):
        if kwargs.get('compute_last_step_only'):
            samples = samples[:, -1:]
        out = times.new_zeros(*samples.shape, 3)
        # Rows are processed in per-length groups, so identify row 1 by its history
        # (its second interval is 0.3; row 0's is 0.4), not by its batch index.
        has_hazard = (dtimes[:, 1] < 0.35).to(samples.dtype)
        rate = 5.0 * has_hazard.view(-1, *([1] * (samples.dim() - 1))) * torch.ones_like(samples)
        out[..., 0] = rate
        return out
    model.compute_intensities_at_sample_times = stub
    with pytest.warns(RuntimeWarning, match='terminated') as record:
        pred_dt, pred_type, _, _ = model.predict_multi_step_since_last_event(batch)
    assert len([w for w in record if issubclass(w.category, RuntimeWarning)]) == 1
    assert torch.isnan(pred_dt[0]).all()
    assert (pred_type[0] == model.pad_token_id).all()
    assert torch.isfinite(pred_dt[1]).all() and (pred_dt[1] > 0).all()
    assert (pred_type[1] != model.pad_token_id).all()


def test_long_waits_are_found_by_doubling_windows():
    """Mean wait 100 with windows of about 3: the old fixed 21-window horizon would end most streams."""
    torch.manual_seed(3)
    model = RMTPP(make_model_config('RMTPP'))
    times, deltas, types, _, _ = make_padded_batch()
    rate = 0.01

    def constant(times_, dtimes, types_, samples, **kwargs):
        if kwargs.get('compute_last_step_only'):
            samples = samples[:, -1:]
        out = times_.new_zeros(*samples.shape, 3)
        out[..., 0] = rate
        return out
    model.compute_intensities_at_sample_times = constant
    model.event_sampler.num_sample = 4000
    window = model._next_event_window(deltas)
    assert window[:, -1].max() < 4.0
    waits, _, terminated = model._draw_next_times_continuing_censored(times, deltas, types, window)
    assert not terminated.any()
    for row in range(waits.size(0)):
        w = waits[row, 0].double()
        se = (1 / rate) / math.sqrt(w.numel())
        assert abs(w.mean().item() - 1 / rate) < 5 * se          # exponential mean 100
        assert abs((w > 300).double().mean().item() - math.exp(-3.0)) < 0.02


def test_hazard_far_beyond_the_old_horizon_is_reached():
    torch.manual_seed(4)
    model = RMTPP(make_model_config('RMTPP'))
    batch = make_padded_batch()
    _stub_sampler(model, window_hazard_start=1000.0)   # old horizon: 21 windows of at most 3
    pred_dt, _, _, _ = model.predict_multi_step_since_last_event(batch)
    assert torch.isfinite(pred_dt).all()
    assert (pred_dt >= 1000.0).all()
