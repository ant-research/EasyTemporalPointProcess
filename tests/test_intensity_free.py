import torch

from easy_tpp.model import IntensityFree
from tests.test_multi_step_generation import make_model_config, make_padded_batch


def test_mark_head_excludes_padding_and_padded_loss_is_finite():
    torch.manual_seed(7)
    model = IntensityFree(make_model_config('IntensityFree', {'num_mix_components': 3}))
    times, dtimes, types, mask, attention = make_padded_batch()
    assert model.mark_linear.out_features == model.num_event_types == 3
    intensities = model.compute_intensities_at_sample_times(
        times, dtimes, types, torch.full((2, 8, 2), 0.5))
    assert intensities.shape == (2, 8, 2, 3)
    assert torch.isfinite(intensities).all()

    loss, count = model.loglike_loss(
        time_seqs=times, time_delta_seqs=dtimes, type_seqs=types,
        seq_non_pad_mask=mask, attention_mask=attention,
    )
    assert count == 11
    assert torch.isfinite(loss)
    # Padding contributes neither time nor mark likelihood.
    unpadded_loss = loss.new_zeros(())
    for row, length in enumerate(mask.sum(-1).tolist()):
        row_loss, _ = model.loglike_loss(
            time_seqs=times[row:row + 1, :length],
            time_delta_seqs=dtimes[row:row + 1, :length],
            type_seqs=types[row:row + 1, :length],
            seq_non_pad_mask=mask[row:row + 1, :length],
        )
        unpadded_loss = unpadded_loss + row_loss
    torch.testing.assert_close(loss, unpadded_loss)
    loss.backward()
    assert torch.isfinite(model.mark_linear.weight.grad).all()
