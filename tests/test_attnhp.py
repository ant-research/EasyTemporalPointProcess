import pytest
import torch

from easy_tpp.config_factory import ModelConfig
from easy_tpp.model import AttNHP


def make_model_config():
    return ModelConfig.parse_from_yaml_config({
        'model_id': 'AttNHP',
        'hidden_size': 4,
        'time_emb_size': 4,
        'num_layers': 1,
        'num_heads': 1,
        'num_event_types': 3,
        'num_event_types_pad': 4,
        'event_pad_index': 3,
        'gpu': -1,
        'dropout_rate': 0.0,
        'loss_integral_num_sample_per_step': 3,
    })


def make_batch():
    dtimes = torch.tensor([[0.0, 0.4, 0.6, 0.5], [0.0, 0.3, 0.2, 0.6]])
    types = torch.tensor([[0, 1, 2, 0], [2, 1, 0, 2]])
    return {
        'time_seqs': dtimes.cumsum(dim=-1),
        'time_delta_seqs': dtimes,
        'type_seqs': types,
        'seq_non_pad_mask': torch.ones_like(types, dtype=torch.bool),
        'attention_mask': torch.triu(torch.ones(2, 4, 4, dtype=torch.bool), diagonal=1),
    }


@pytest.mark.parametrize('seq_len', [1, 4])
def test_full_and_last_step_offsets_match_absolute_time_reference(seq_len):
    torch.manual_seed(17)
    model = AttNHP(make_model_config()).eval()
    batch = make_batch()
    # Keep nonzero history times even in the singleton sequence case.
    times = batch['time_seqs'][:, -seq_len:] + 2.0
    dtimes = batch['time_delta_seqs'][:, -seq_len:]
    types = batch['type_seqs'][:, -seq_len:]
    mask = batch['attention_mask'][:, :seq_len, :seq_len]
    offsets = torch.tensor([[[0.1, 0.7]], [[0.2, 0.9]]])
    full_offsets = offsets.expand(-1, seq_len, -1)

    with torch.no_grad():
        expected = model.layer_intensity(model.compute_states_at_sample_times(
            times, types, mask, times[:, :, None] + full_offsets,
        ))
        full = model.compute_intensities_at_sample_times(times, dtimes, types, full_offsets)
        last = model.compute_intensities_at_sample_times(
            times, dtimes, types, offsets, compute_last_step_only=True,
        )

    assert full.shape == (2, seq_len, 2, 3)
    assert last.shape == (2, 1, 2, 3)
    torch.testing.assert_close(full, expected)
    torch.testing.assert_close(last, full[:, -1:])


def test_loglike_loss_matches_original_absolute_time_calculation():
    torch.manual_seed(19)
    model = AttNHP(make_model_config()).eval()
    batch = make_batch()
    times = batch['time_seqs'][:, :-1]
    types = batch['type_seqs'][:, :-1]
    mask = batch['attention_mask'][:, :-1, :-1]
    target_dtimes = batch['time_delta_seqs'][:, 1:]

    # Before the fix the loss passed absolute samples through the full-length
    # branch unchanged. Reproduce that calculation without the offset API.
    with torch.no_grad():
        event_intensities = model.layer_intensity(model.forward(
            times, types, mask, batch['time_seqs'][:, 1:],
        ))
        torch.manual_seed(17)
        absolute_samples = times[:, :, None] + model.make_dtime_loss_samples(target_dtimes)
        sampled_intensities = torch.stack([
            model.layer_intensity(model.forward(times, types, mask, absolute_samples[:, :, i]))
            for i in range(absolute_samples.size(-1))
        ], dim=2)
        event_ll, non_event_ll, expected_count = model.compute_loglikelihood(
            time_delta_seq=target_dtimes,
            lambda_at_event=event_intensities,
            lambdas_loss_samples=sampled_intensities,
            seq_mask=batch['seq_non_pad_mask'][:, 1:],
            type_seq=batch['type_seqs'][:, 1:],
        )
        expected_loss = -(event_ll - non_event_ll).sum()
        torch.manual_seed(17)
        loss, count = model.loglike_loss(**batch)

    assert count == expected_count == 6
    assert torch.isfinite(loss)
    torch.testing.assert_close(loss, expected_loss)
