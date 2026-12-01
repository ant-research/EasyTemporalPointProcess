import pytest
import torch

from easy_tpp.config_factory import ModelConfig
from easy_tpp.model import ANHN


def make_model_config():
    return ModelConfig.parse_from_yaml_config({
        'model_id': 'ANHN',
        'hidden_size': 8,
        'time_emb_size': 8,
        'num_layers': 1,
        'num_heads': 1,
        'num_event_types': 3,
        'num_event_types_pad': 4,
        'event_pad_index': 3,
        'gpu': -1,
        'loss_integral_num_sample_per_step': 5,
    })


def make_batch():
    time_delta_seqs = torch.tensor([
        [0.0, 0.4, 0.6, 0.5, 0.7],
        [0.0, 0.3, 0.2, 0.6, 0.4],
    ])
    time_seqs = torch.cumsum(time_delta_seqs, dim=-1)
    type_seqs = torch.tensor([
        [0, 1, 2, 0, 1],
        [2, 1, 0, 2, 1],
    ], dtype=torch.long)
    seq_non_pad_mask = torch.ones_like(type_seqs, dtype=torch.bool)
    attention_mask = torch.triu(torch.ones(2, 5, 5, dtype=torch.bool), diagonal=1)
    return {
        'time_seqs': time_seqs,
        'time_delta_seqs': time_delta_seqs,
        'type_seqs': type_seqs,
        'seq_non_pad_mask': seq_non_pad_mask,
        'attention_mask': attention_mask,
    }


def test_construction():
    ANHN(make_model_config())


def test_loglike_loss_runs():
    model = ANHN(make_model_config())

    loss, num_events = model.loglike_loss(**make_batch())

    assert torch.isfinite(loss)
    assert num_events > 0
    assert loss.requires_grad
    loss.backward()


def test_sample_states_shape():
    model = ANHN(make_model_config())
    batch = make_batch()
    dtime_seqs = batch['time_delta_seqs'][:, 1:]
    type_seqs = batch['type_seqs'][:, :-1]
    attention_mask = batch['attention_mask'][:, :-1, :-1]

    _, (intensity_base, intensity_alpha, intensity_delta), (base_dtime, _) = model.forward(
        dtime_seqs, type_seqs, attention_mask
    )
    sample_dtimes = model.make_dtime_loss_samples(dtime_seqs)
    states = model.compute_states_at_sample_times(
        intensity_base, intensity_alpha, intensity_delta, base_dtime, sample_dtimes
    )

    assert states.ndim == 4
    assert states.shape == (2, 4, 5, 8)


@pytest.mark.parametrize('changed_field', ['type_seqs', 'time_delta_seqs'])
def test_future_event_does_not_change_earlier_intensities(monkeypatch, changed_field):
    torch.manual_seed(7)
    model = ANHN(make_model_config()).eval()
    batch = make_batch()
    captured = []
    compute_loglikelihood = model.compute_loglikelihood

    def capture_intensities(**kwargs):
        captured.append(kwargs['lambda_at_event'].detach().clone())
        return compute_loglikelihood(**kwargs)

    monkeypatch.setattr(model, 'compute_loglikelihood', capture_intensities)
    changed = {name: value.clone() for name, value in batch.items()}
    if changed_field == 'type_seqs':
        changed[changed_field][:, 2] = (changed[changed_field][:, 2] + 1) % model.num_event_types
    else:
        changed[changed_field][:, 3] += 10.0
        changed['time_seqs'] = changed[changed_field].cumsum(dim=-1)

    offsets = torch.full((2, 5, 2), 0.2)
    sampled = []
    with torch.no_grad():
        for inputs in (batch, changed):
            model.loglike_loss(**inputs)
            sampled.append(model.compute_intensities_at_sample_times(
                inputs['time_seqs'], inputs['time_delta_seqs'], inputs['type_seqs'], offsets,
            ))

    # Event intensities at positions 0 and 1 predict events 1 and 2;
    # their history and evaluation timestamps are unchanged.
    torch.testing.assert_close(captured[0][:, :2], captured[1][:, :2])
    torch.testing.assert_close(sampled[0][:, :2], sampled[1][:, :2])


def test_cumsum_uses_forward_history_timestamps():
    model = ANHN(make_model_config())
    base, target = model.compute_cumsum_dtime(torch.tensor([[1.0, 10.0, 100.0]]))

    torch.testing.assert_close(base[..., 0], torch.tensor([
        [[0.0, -1.0, -11.0], [1.0, 0.0, -10.0], [11.0, 10.0, 0.0]],
    ]))
    torch.testing.assert_close(target[..., 0], torch.tensor([
        [[1.0, 0.0, -10.0], [11.0, 10.0, 0.0], [111.0, 110.0, 100.0]],
    ]))
    history_times = base[0, :, 0, 0]
    assert (history_times[1:] >= history_times[:-1]).all()


def test_sampled_interval_endpoint_matches_event_intensity():
    torch.manual_seed(11)
    model = ANHN(make_model_config()).eval()
    batch = make_batch()
    with torch.no_grad():
        states, _, _ = model.forward(
            batch['time_delta_seqs'][:, 1:], batch['type_seqs'][:, :-1],
            batch['attention_mask'][:, :-1, :-1],
        )
        expected = model.layer_intensity(states)
        actual = model.compute_intensities_at_sample_times(
            batch['time_seqs'][:, :-1], batch['time_delta_seqs'][:, :-1],
            batch['type_seqs'][:, :-1], batch['time_delta_seqs'][:, 1:, None],
        )
    torch.testing.assert_close(actual[:, :, 0], expected)


def test_one_step_prediction_with_thinning():
    torch.manual_seed(13)
    config = make_model_config()
    config = ModelConfig.parse_from_yaml_config({
        **config.get_yaml_config(),
        'thinning': {
            'num_sample': 2,
            'num_exp': 4,
            'over_sample_rate': 2,
            'num_samples_boundary': 3,
            'dtime_max': 2,
            'patience_counter': 2,
        },
    })
    model = ANHN(config).eval()
    batch = make_batch()
    assert model.event_sampler is not None
    with torch.no_grad():
        dtimes, types = model.predict_one_step_at_every_event(**batch)
        inputs = [batch[name][:, :-1] for name in ('time_seqs', 'time_delta_seqs', 'type_seqs')]
        offsets = torch.full((2, 4, 2), 0.2)
        full = model.compute_intensities_at_sample_times(*inputs, offsets)
        last = model.compute_intensities_at_sample_times(*inputs, offsets, compute_last_step_only=True)

    assert dtimes.shape == types.shape == (2, 4)
    assert torch.isfinite(dtimes).all()
    assert (dtimes >= 0).all()
    assert ((types >= 0) & (types < model.num_event_types)).all()
    assert full.shape == (2, 4, 2, 3)
    assert last.shape == (2, 1, 2, 3)
    assert torch.isfinite(full).all()
    assert (full > 0).all()
    torch.testing.assert_close(last, full[:, -1:])
