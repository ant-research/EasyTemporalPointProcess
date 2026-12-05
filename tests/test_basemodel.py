import pytest
import torch

from easy_tpp.config_factory import ModelConfig
from easy_tpp.model.basemodel import BaseModel


def make_model(use_mc_samples, num_samples):
    return BaseModel(ModelConfig(
        hidden_size=4, num_event_types=1, num_event_types_pad=2,
        event_pad_index=1, gpu=-1, use_mc_samples=use_mc_samples,
        loss_integral_num_sample_per_step=num_samples,
    ))


@pytest.mark.parametrize('scale', ['missing', None, 2.])
def test_optional_time_scale_defaults_to_no_rescaling(scale):
    config = ModelConfig(hidden_size=4, num_event_types=1, num_event_types_pad=2,
                         event_pad_index=1, gpu=-1)
    if scale == 'missing':
        assert not hasattr(config, 'time_scale')
    else:
        config.time_scale = scale
    model = BaseModel(config)
    assert model.time_scale == (2. if scale == 2. else 1.)


def quadratic_integral(model, dtimes):
    samples = model.make_dtime_loss_samples(dtimes)
    _, integral, _ = model.compute_loglikelihood(
        time_delta_seq=dtimes, lambda_at_event=torch.ones(*dtimes.shape, 1),
        lambdas_loss_samples=samples.square()[..., None],
        seq_mask=torch.ones_like(dtimes), type_seq=torch.zeros_like(dtimes, dtype=torch.long),
    )
    return samples, integral


def test_mc_samples_are_independent_uniform_ratios():
    torch.manual_seed(18)
    model = make_model(True, 64)
    dtimes = torch.tensor([[1.0, 2.0], [3.0, 0.0]])
    first = model.make_dtime_loss_samples(dtimes)
    second = model.make_dtime_loss_samples(dtimes)
    assert first.shape == (2, 2, 64)
    assert second.shape == (2, 2, 64)
    assert (first[dtimes > 0] > 0).all()
    # Apply the 2-D mask before adding the sample axis for broadcasting.
    assert (first[dtimes > 0] < dtimes[dtimes > 0].unsqueeze(-1)).all()
    assert (first[1, 1] == 0).all()
    assert not torch.equal(first, second)
    assert not torch.equal(first[0, 0], first[0, 1] / 2)


def test_mc_quadratic_integral_across_seeds():
    model = make_model(True, 20000)
    estimates = []
    for seed in range(8):
        torch.manual_seed(seed)
        _, integral = quadratic_integral(model, torch.ones(1, 1))
        estimates.append(integral.item())
    estimates = torch.tensor(estimates)
    assert torch.all((estimates - 1 / 3).abs() < 0.02 / 3)
    assert abs(estimates.mean().item() - 1 / 3) < 0.005 / 3
    assert (estimates < 1 / 3).any() and (estimates > 1 / 3).any()


def test_trapezoid_nodes_and_quadratic_integral_unchanged():
    model = make_model(False, 20)
    samples, integral = quadratic_integral(model, torch.ones(1, 1))
    expected = torch.linspace(0, 1, 20)[None, None, :]
    assert torch.equal(samples, expected)
    assert integral.item() == pytest.approx(0.333795, abs=1e-6)


def prediction_model(monkeypatch, bound_grid):
    model = BaseModel(ModelConfig(
        hidden_size=4, num_event_types=2, num_event_types_pad=3,
        pad_token_id=2, gpu=-1,
        thinning=dict(num_sample=4, num_exp=8, num_step_gen=2,
                      over_sample_rate=1, bound_grid=bound_grid),
    ))
    calls = []

    def intensity(times, dtimes, types, samples, **kwargs):
        # Count all positions passed to the intensity API, including its bound
        # grid and mark queries, rather than merely checking masked results.
        padded_count = (types == model.pad_token_id).sum().item()
        calls.append((types.shape, padded_count))
        assert padded_count == 0
        values = torch.stack((1 + samples, torch.full_like(samples, .5)), -1)
        return values[:, -1:] if kwargs.get('compute_last_step_only') else values

    monkeypatch.setattr(model, 'compute_intensities_at_sample_times', intensity, raising=False)
    return model, calls


def prediction_inputs(padding=0):
    dtimes = torch.tensor([[0., .5, 1., .5], [0., 1., .5, 1.]])
    times = dtimes.cumsum(-1)
    types = torch.tensor([[0, 1, 0, 1], [1, 0, 1, 0]])
    mask = torch.ones_like(types, dtype=torch.bool)
    if padding:
        times = torch.cat((times, torch.zeros(2, padding)), -1)
        dtimes = torch.cat((dtimes, torch.full((2, padding), 999.)), -1)
        types = torch.cat((types, torch.full((2, padding), 2, dtype=torch.long)), -1)
        mask = torch.cat((mask, torch.zeros(2, padding, dtype=torch.bool)), -1)
    return dict(time_seqs=times, time_delta_seqs=dtimes, type_seqs=types, seq_non_pad_mask=mask)


@pytest.mark.parametrize('bound_grid', ['linear', 'log'])
@pytest.mark.parametrize('mode', ['one_step', 'multi_step', 'forward'])
@pytest.mark.parametrize('mixed_lengths', [False, True])
def test_prediction_padding_skips_intensity_and_preserves_seeded_results(
        monkeypatch, bound_grid, mode, mixed_lengths):
    model, calls = prediction_model(monkeypatch, bound_grid)

    def predict(inputs):
        torch.manual_seed(67)
        with torch.no_grad():
            if mode == 'one_step':
                return model.predict_one_step_at_every_event(**inputs)
            return model.predict_multi_step_since_last_event(**inputs, forward=(mode == 'forward'))

    reference_inputs = prediction_inputs()
    padded_inputs = prediction_inputs(padding=3)
    if mixed_lengths:
        for inputs in (reference_inputs, padded_inputs):
            inputs['seq_non_pad_mask'][1, 3:] = False
            inputs['type_seqs'][1, 3:] = model.pad_token_id
    unpadded = predict(reference_inputs)
    unpadded_calls = list(calls)
    calls.clear()
    padded = predict(padded_inputs)
    assert calls == unpadded_calls
    assert calls and sum(padded_count for _, padded_count in calls) == 0
    for actual, expected in zip(padded, unpadded):
        if mode == 'one_step':
            assert actual.shape == (2, 6)
            # The anchor immediately before padding also has no real label.
            assert (actual[:, 3:] == 0).all()
            actual = actual[:, :3]
        else:
            assert actual.shape == (2, 2)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize('padding', [0, 2])
def test_one_step_mixed_lengths_and_empty_windows(monkeypatch, padding):
    model, calls = prediction_model(monkeypatch, 'log')
    inputs = prediction_inputs(padding=padding)
    # One full row, one single-event row, and one entirely padded row.
    for key, values in inputs.items():
        empty = torch.zeros_like(values[:1])
        if key == 'type_seqs':
            empty.fill_(model.pad_token_id)
        inputs[key] = torch.cat((values, empty), 0)
    inputs['seq_non_pad_mask'][1, 1:] = False
    inputs['type_seqs'][1, 1:] = model.pad_token_id
    torch.manual_seed(71)
    expected = model.predict_one_step_at_every_event(
        **{key: value[:1, :4] for key, value in inputs.items()})
    calls.clear()
    torch.manual_seed(71)
    actual = model.predict_one_step_at_every_event(**inputs)
    assert calls and all(shape == (1, 3) and count == 0 for shape, count in calls)
    for output, reference in zip(actual, expected):
        assert output.shape == (3, 3 + padding)
        torch.testing.assert_close(output[:1, :3], reference, rtol=0, atol=0)
        assert (output[1:] == 0).all()
        assert (output[:, 3:] == 0).all()


@pytest.mark.parametrize('bound_grid', ['linear', 'log'])
@pytest.mark.parametrize('mode', ['one_step', 'multi_step', 'forward'])
@pytest.mark.parametrize('mixed_lengths', [False, True])
def test_left_and_right_padding_preserve_seeded_predictions(
        monkeypatch, bound_grid, mode, mixed_lengths):
    model, calls = prediction_model(monkeypatch, bound_grid)
    right_inputs = prediction_inputs(padding=3)
    if mixed_lengths:
        right_inputs['seq_non_pad_mask'][1, 3:] = False
        right_inputs['type_seqs'][1, 3:] = model.pad_token_id
    lengths = right_inputs['seq_non_pad_mask'].sum(-1)
    left_inputs = {
        key: torch.stack([
            row.roll(row.numel() - int(length))
            for row, length in zip(values, lengths)
        ])
        for key, values in right_inputs.items()
    }

    def predict(inputs):
        torch.manual_seed(67)
        with torch.no_grad():
            if mode == 'one_step':
                return model.predict_one_step_at_every_event(**inputs)
            return model.predict_multi_step_since_last_event(**inputs, forward=(mode == 'forward'))

    right_outputs = predict(right_inputs)
    right_calls = list(calls)
    calls.clear()
    left_outputs = predict(left_inputs)
    # The intensity stub rejects padding in both bound and mark queries.
    assert calls == right_calls
    assert calls and all(padded_count == 0 for _, padded_count in calls)
    for left, right in zip(left_outputs, right_outputs):
        if mode == 'one_step':
            assert left.shape == right.shape == (2, 6)
            left_mask = left_inputs['seq_non_pad_mask']
            right_mask = right_inputs['seq_non_pad_mask']
            left_mask = left_mask[:, :-1] & left_mask[:, 1:]
            right_mask = right_mask[:, :-1] & right_mask[:, 1:]
            assert (left[~left_mask] == 0).all()
            assert (right[~right_mask] == 0).all()
            left, right = left[left_mask], right[right_mask]
        torch.testing.assert_close(left, right, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize('length', [1, 4])
def test_one_step_all_padding_never_evaluates_intensity(monkeypatch, length):
    model, calls = prediction_model(monkeypatch, 'log')
    inputs = {key: values[:, :length] for key, values in prediction_inputs().items()}
    inputs['seq_non_pad_mask'].zero_()
    inputs['type_seqs'].fill_(model.pad_token_id)
    outputs = model.predict_one_step_at_every_event(**inputs)
    assert calls == []
    for output in outputs:
        assert output.shape == (2, length - 1)
        assert (output == 0).all()


@pytest.mark.parametrize('lengths', [(1,), (2,), (3,), (1, 2, 3, 4)])
def test_forward_multi_step_short_histories(monkeypatch, lengths):
    model, _ = prediction_model(monkeypatch, 'log')
    model.gen_config.num_step_gen = 3

    def draw_next(times, dtimes, types, boundary, intensity, **kwargs):
        samples = times.new_full((times.size(0), 1, 1), .5)
        return samples, torch.ones_like(samples)

    monkeypatch.setattr(model.event_sampler, 'draw_next_time_one_step', draw_next)
    width = max(lengths) + 2
    mask = torch.arange(width)[None, :] < torch.tensor(lengths)[:, None]
    dtimes = torch.ones(len(lengths), width)
    dtimes[:, 0] = 0
    times = dtimes.cumsum(-1)
    types = torch.zeros_like(mask, dtype=torch.long).masked_fill(~mask, model.pad_token_id)
    pred_dtimes, pred_types, label_dtimes, label_types = \
        model.predict_multi_step_since_last_event(
            time_seqs=times, time_delta_seqs=dtimes, type_seqs=types,
            seq_non_pad_mask=mask, forward=True)
    for output in (pred_dtimes, pred_types, label_dtimes, label_types):
        assert output.shape == (len(lengths), 3)
    anchors = times[torch.arange(len(lengths)), torch.tensor(lengths) - 1, None]
    generated_times = anchors + pred_dtimes.cumsum(-1)
    assert (generated_times[:, :1] > anchors).all()
    assert (generated_times[:, 1:] > generated_times[:, :-1]).all()
    for row, length in enumerate(lengths):
        label_count = min(length, 3)
        output_start = 3 - label_count
        label_start = length - label_count
        assert torch.isnan(label_dtimes[row, :output_start]).all()
        assert (label_types[row, :output_start] == model.pad_token_id).all()
        torch.testing.assert_close(
            label_dtimes[row, output_start:3], dtimes[row, label_start:length])
        torch.testing.assert_close(
            label_types[row, output_start:3], types[row, label_start:length])


def test_multi_step_labels_match_held_out_events(monkeypatch):
    model, _ = prediction_model(monkeypatch, 'log')
    inputs = prediction_inputs(padding=2)
    inputs['seq_non_pad_mask'][1, 3:] = False
    inputs['type_seqs'][1, 3:] = model.pad_token_id
    _, _, label_dtimes, label_types = model.predict_multi_step_since_last_event(**inputs)
    for row, length in enumerate((4, 3)):
        torch.testing.assert_close(
            label_dtimes[row], inputs['time_delta_seqs'][row, length - 2:length])
        torch.testing.assert_close(
            label_types[row], inputs['type_seqs'][row, length - 2:length])


@pytest.mark.parametrize('length', [1, 2, 3])
def test_non_forward_multi_step_rejects_short_histories(monkeypatch, length):
    model, _ = prediction_model(monkeypatch, 'log')
    model.gen_config.num_step_gen = 3
    inputs = {key: values[:, :length] for key, values in prediction_inputs().items()}
    with pytest.raises(ValueError, match='more events than num_step_gen'):
        model.predict_multi_step_since_last_event(**inputs, forward=False)
