import copy

import pytest
import torch
from torch import nn

from easy_tpp.model.ode_tpp import NeuralODE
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
