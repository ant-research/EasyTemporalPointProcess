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
