import copy

import pytest
import torch
from torch import nn

from easy_tpp.config_factory import ModelConfig
from easy_tpp.config_factory.model_config import ThinningConfig
from easy_tpp.model.ode_tpp import NeuralODE, ODETPP
from easy_tpp.utils import rk4_step_method


def euler_step(diff_func, dt, z0):
    return z0 + dt * diff_func(z0)


def test_linear_ode_analytic_gradients_with_different_durations():
    dynamics = nn.Linear(1, 1, bias=False).double()
    with torch.no_grad():
        dynamics.weight.fill_(0.3)
    z0 = torch.tensor([[1.0], [3.0]], dtype=torch.float64, requires_grad=True)
    dt = torch.tensor([[0.2], [1.0]], dtype=torch.float64)
    ode = NeuralODE(dynamics, rk4_step_method, num_sample_times=8, device='cpu')

    output = ode(z0, dt)
    output.sum().backward()

    expected_output = z0.detach() * torch.exp(0.3 * dt)
    torch.testing.assert_close(output, expected_output, rtol=1e-4, atol=1e-8)
    torch.testing.assert_close(
        dynamics.weight.grad, (expected_output * dt).sum().reshape(1, 1),
        rtol=1e-4, atol=1e-8,
    )
    torch.testing.assert_close(z0.grad, torch.exp(0.3 * dt), rtol=1e-4, atol=1e-8)


@pytest.mark.parametrize('solver', [euler_step, rk4_step_method])
@pytest.mark.parametrize('num_steps', [1, 4])
def test_ode_matches_solver_backprop(solver, num_steps):
    torch.manual_seed(17)
    dynamics = nn.Sequential(nn.Linear(3, 4), nn.Tanh(), nn.Linear(4, 3)).double()
    reference_dynamics = copy.deepcopy(dynamics)
    z0 = torch.randn(3, 3, dtype=torch.float64, requires_grad=True)
    reference_z0 = z0.detach().clone().requires_grad_()
    dt = torch.tensor([[0.05], [0.4], [1.0]], dtype=torch.float64)
    weights = torch.randn_like(z0)
    ode = NeuralODE(dynamics, solver, num_sample_times=num_steps, device='cpu')

    output = ode(z0, dt)
    reference = reference_z0
    for _ in range(num_steps):
        reference = solver(diff_func=reference_dynamics, dt=dt / num_steps, z0=reference)

    torch.testing.assert_close(output, reference, rtol=0, atol=0)
    (output * weights).sum().backward()
    (reference * weights).sum().backward()
    torch.testing.assert_close(z0.grad, reference_z0.grad, rtol=1e-6, atol=1e-8)
    for parameter, expected in zip(dynamics.parameters(), reference_dynamics.parameters()):
        torch.testing.assert_close(parameter.grad, expected.grad, rtol=1e-6, atol=1e-8)


def test_odetpp_single_event_prefix_forward_and_prediction():
    torch.manual_seed(0)
    cfg = ModelConfig(
        hidden_size=8,
        num_event_types=3,
        num_event_types_pad=4,
        pad_token_id=3,
        loss_integral_num_sample_per_step=4,
        gpu=-1,
        model_specs={'ode_num_sample_per_step': 2},
        thinning=ThinningConfig(
            num_seq=1,
            num_sample=2,
            num_exp=10,
            look_ahead_time=5,
            patience_counter=5,
            over_sample_rate=5,
            num_samples_boundary=5,
            dtime_max=5,
            num_step_gen=1,
        ),
    )
    model = ODETPP(cfg).eval()

    dtimes1 = torch.tensor([[0.0]])
    types1 = torch.tensor([[0]])
    left_lim, right_lim = model.forward(dtimes1, types1)
    assert tuple(left_lim.shape) == (1, 0, 8)
    assert tuple(right_lim.shape) == (1, 1, 8)

    batch2 = {
        'time_seqs': torch.tensor([[0.0, 1.0]]),
        'time_delta_seqs': torch.tensor([[0.0, 1.0]]),
        'type_seqs': torch.tensor([[0, 1]]),
        'seq_non_pad_mask': torch.tensor([[True, True]]),
    }
    with torch.no_grad():
        dt_pred, ty_pred = model.predict_one_step_at_every_event(**batch2)
        ms_dt, ms_ty, lbl_dt, lbl_ty = model.predict_multi_step_since_last_event(**batch2, forward=False)
    assert tuple(dt_pred.shape) == (1, 1)
    assert tuple(ty_pred.shape) == (1, 1)
    assert tuple(ms_dt.shape) == (1, 1)
    assert tuple(ms_ty.shape) == (1, 1)
    assert tuple(lbl_dt.shape) == (1, 1)
    assert tuple(lbl_ty.shape) == (1, 1)
