"""Event counts must depend on target validity, not log-intensity (#262)."""
from types import SimpleNamespace

import pytest
import torch

from easy_tpp.model.basemodel import BaseModel
from easy_tpp.model_wrapper import ModelWrapper
from easy_tpp.runner.tpp_runner import TPPRunner
from easy_tpp.utils import RunnerPhase


class FixedIntensityModel(torch.nn.Module):
    """Exercise the shared likelihood without a network, sampling or training."""

    eps = torch.finfo(torch.float32).eps
    pad_token_id = 1
    _set_mode = False
    use_mc_samples = False
    event_sampler = None
    compute_loglikelihood = BaseModel.compute_loglikelihood
    integrate_samples = BaseModel.integrate_samples

    def loglike_loss(self, **batch):
        event_ll, non_event_ll, count = self.compute_loglikelihood(**batch)
        return non_event_ll.sum() - event_ll.sum(), count


def likelihood_batch(mask, types, intensities=None):
    mask = torch.tensor([mask], dtype=torch.bool)
    # Compensate for the stability epsilon so log(1) is exactly zero.
    values = torch.ones(mask.shape) if intensities is None else torch.tensor([intensities])
    return dict(
        time_delta_seq=torch.ones(mask.shape),
        lambda_at_event=(values - FixedIntensityModel.eps).unsqueeze(-1),
        lambdas_loss_samples=torch.full((*mask.shape, 2, 1), 1 - FixedIntensityModel.eps),
        seq_mask=mask, type_seq=torch.tensor([types]),
    )


@pytest.mark.parametrize('mask,types,intensities,expected', [
    ([1, 1, 0], [0, 0, 1], [1., 1., 1.], 2),
    ([1, 1, 0], [0, 0, 1], [1., 2., 1.], 2),
    ([1, 0, 1], [0, 0, 1], [1., 2., 1.], 1),
    ([0, 0], [1, 1], [1., 1.], 0),
    ([], [], [], 0),
])
def test_count_uses_valid_non_padding_targets(mask, types, intensities, expected):
    batch = likelihood_batch(mask, types, intensities)
    batch['type_seq'] = batch['type_seq'].long()
    _, _, count = FixedIntensityModel().compute_loglikelihood(**batch)
    assert isinstance(count, int)
    assert count == expected


def test_unit_intensity_count_through_wrapper_and_runner():
    model = FixedIntensityModel()
    wrapper = ModelWrapper(
        model, SimpleNamespace(model_id='FixedIntensity'),
        SimpleNamespace(is_training=False),
        SimpleNamespace(gpu=-1, use_tfb=False, metrics=[]),
    )
    batches = [likelihood_batch([1, 1, 0], [0, 0, 1]),
               likelihood_batch([1, 0], [0, 1]),
               likelihood_batch([0, 0], [1, 1])]
    for batch, expected in zip(batches, (2, 1, 0)):
        event_ll, _, _ = model.compute_loglikelihood(**batch)
        assert torch.equal(event_ll, torch.zeros_like(event_ll))
        loss, count, *_ = wrapper.run_batch(batch, RunnerPhase.VALIDATE)
        assert count == expected
        assert loss == pytest.approx(expected)

    runner = object.__new__(TPPRunner)
    runner.model = model
    runner.model_wrapper = wrapper
    runner.use_torch = True
    runner.runner_config = SimpleNamespace(
        data_config=SimpleNamespace(data_specs=SimpleNamespace(pad_token_id=1)))
    metrics = runner.run_one_epoch(batches, RunnerPhase.VALIDATE)
    assert metrics['num_events'] == 3
    assert metrics['loglike'] == pytest.approx(-1.)
