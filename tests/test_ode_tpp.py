import copy
from unittest.mock import patch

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


def strong_dynamics_model(num_steps=4, use_mc_samples=False):
    torch.manual_seed(17)
    cfg = ModelConfig(
        hidden_size=4,
        num_event_types=3,
        num_event_types_pad=4,
        pad_token_id=3,
        loss_integral_num_sample_per_step=4,
        use_mc_samples=use_mc_samples,
        gpu=-1,
        model_specs={'ode_num_sample_per_step': num_steps, 'time_factor': 100},
    )
    model = ODETPP(cfg).double().eval()
    with torch.no_grad():
        # DNN initializes its weights at std=1e-4. Reinitialize before scaling
        # so this exercises learned, strongly varying dynamics rather than an
        # almost constant trajectory. Positive states keep ReLU active.
        for layer in model.event_model.linears:
            nn.init.uniform_(layer.weight, 0.0, 0.1)
            layer.weight.add_(0.4 * torch.eye(4, dtype=torch.float64)).mul_(5)
            nn.init.uniform_(layer.bias, 0.0, 0.1)
        nn.init.uniform_(model.layer_type_emb.weight, 0.05, 0.15)
        model.layer_type_emb.weight[model.pad_token_id].zero_()
        nn.init.uniform_(model.layer_intensity[0].weight, 0.05, 0.15)
        model.layer_intensity[0].bias.fill_(-0.5)
    return model


def loss_with_captured_terms(model, batch):
    """Capture actual loss inputs and event terms, as in the V3b diagnostic."""
    terms = {}
    original = model.compute_loglikelihood

    def capture(**kwargs):
        terms.update(kwargs)
        result = original(**kwargs)
        terms['event_ll'] = result[0]
        return result

    with patch.object(model, 'compute_loglikelihood', side_effect=capture):
        loss, num_events = model.loglike_loss(**batch)
    return loss, num_events, terms


@pytest.mark.parametrize('num_steps', [1, 2, 8])
@pytest.mark.parametrize('use_mc_samples', [False, True])
def test_loss_event_and_integral_intensities_match_public_path(num_steps, use_mc_samples):
    model = strong_dynamics_model(num_steps, use_mc_samples)
    dtimes = torch.tensor([[0.0, 0.2, 0.9, 1.7], [0.0, 0.45, 0.0, 0.0]], dtype=torch.float64)
    types = torch.tensor([[0, 1, 2, 0], [2, 0, 1, model.pad_token_id]])
    mask = types.ne(model.pad_token_id)
    batch = dict(time_seqs=dtimes.cumsum(-1), time_delta_seqs=dtimes,
                 type_seqs=types, seq_non_pad_mask=mask)
    # Retain exactly the same integral samples for MC and trapezoid comparisons.
    samples = model.make_dtime_loss_samples(dtimes[:, 1:])
    with torch.no_grad(), patch.object(model, 'make_dtime_loss_samples', return_value=samples):
        _, num_events, terms = loss_with_captured_terms(model, batch)
        prefix = dict(time_seqs=batch['time_seqs'][:, :-1],
                      time_delta_seqs=dtimes[:, :-1], type_seqs=types[:, :-1])
        endpoints = model.compute_intensities_at_sample_times(
            **prefix, sample_dtimes=dtimes[:, 1:, None]).squeeze(-2)
        integral_rates = model.compute_intensities_at_sample_times(**prefix, sample_dtimes=samples)

    scored = mask[:, 1:]
    assert num_events == scored.sum().item()
    # Check every mark as well as the selected, epsilon-stabilized log term
    # actually returned by compute_loglikelihood. PAD is excluded explicitly.
    torch.testing.assert_close(terms['lambda_at_event'][scored].log(),
                               endpoints[scored].log(), rtol=1e-6, atol=1e-10)
    expected_event_ll = (endpoints + model.eps).log().gather(
        -1, types[:, 1:].clamp_max(model.num_event_types - 1)[..., None]).squeeze(-1)
    torch.testing.assert_close(terms['event_ll'][scored], expected_event_ll[scored],
                               rtol=1e-6, atol=1e-10)
    torch.testing.assert_close(terms['lambdas_loss_samples'][scored], integral_rates[scored],
                               rtol=1e-6, atol=1e-10)


def test_public_intensity_is_independent_of_other_queries_and_future_marks():
    model = strong_dynamics_model()
    dtimes = torch.tensor([[0.0, 0.2, 0.7]], dtype=torch.float64)
    types = torch.tensor([[0, 1, 2]])
    times = dtimes.cumsum(-1)
    samples = torch.tensor([[[0.0, 0.6, 0.2, 0.6]]], dtype=torch.float64).expand(1, 3, -1)
    with torch.no_grad():
        rates = model.compute_intensities_at_sample_times(times, dtimes, types, samples)
        alone = model.compute_intensities_at_sample_times(times, dtimes, types, samples[..., 1:2])
        last = model.compute_intensities_at_sample_times(
            times, dtimes, types, samples, compute_last_step_only=True)
        for end in range(1, types.size(1) + 1):
            prefix_rates = model.compute_intensities_at_sample_times(
                times[:, :end], dtimes[:, :end], types[:, :end], samples[:, end - 1:end],
                compute_last_step_only=True)
            torch.testing.assert_close(prefix_rates, rates[:, end - 1:end], rtol=1e-6, atol=1e-10)
    torch.testing.assert_close(alone, rates[..., 1:2, :], rtol=1e-6, atol=1e-10)
    # Batched ODE solves may change floating-point reduction order (~1 ulp); the
    # intensity is still mathematically independent of the other queries.
    torch.testing.assert_close(rates[..., 1, :], rates[..., 3, :], rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(last, rates[:, -1:], rtol=1e-12, atol=1e-12)


def test_public_endpoint_and_loss_event_gradients_match():
    model = strong_dynamics_model()
    dtimes = torch.tensor([[0.0, 0.2, 0.9], [0.0, 0.6, 0.1]],
                          dtype=torch.float64, requires_grad=True)
    types = torch.tensor([[0, 1, 2], [2, 0, 1]])
    batch = dict(time_seqs=dtimes.cumsum(-1), time_delta_seqs=dtimes,
                 type_seqs=types, seq_non_pad_mask=torch.ones_like(types, dtype=torch.bool))
    _, _, terms = loss_with_captured_terms(model, batch)
    parameters = (*model.parameters(), dtimes)
    event_gradients = torch.autograd.grad(terms['event_ll'].sum(), parameters)
    public_rates = model.compute_intensities_at_sample_times(
        batch['time_seqs'][:, :-1], dtimes[:, :-1], types[:, :-1], dtimes[:, 1:, None]).squeeze(-2)
    public_event_ll = (public_rates + model.eps).log().gather(-1, types[:, 1:, None]).sum()
    public_gradients = torch.autograd.grad(public_event_ll, parameters)
    for event_gradient, public_gradient in zip(event_gradients, public_gradients):
        torch.testing.assert_close(event_gradient, public_gradient, rtol=1e-6, atol=1e-10)


@pytest.mark.parametrize('prefix_length', [1, 2, 3])
def test_loss_event_density_with_public_compensator_normalizes(prefix_length):
    model = strong_dynamics_model()
    dtimes = torch.tensor([[0.0, 0.15, 0.35]], dtype=torch.float64)[:, :prefix_length]
    types = torch.tensor([[0, 1, 2]])[:, :prefix_length]
    times = dtimes.cumsum(-1)
    grid = torch.linspace(0.0, 8.0, 8193, dtype=torch.float64)

    with torch.no_grad():
        public_rates = model.compute_intensities_at_sample_times(
            times, dtimes, types, grid[None, None, :].expand(1, prefix_length, -1),
            compute_last_step_only=True)[0, 0]
        # Append a candidate next event at EVERY quadrature time and tap the
        # loss itself for the numerator. Using public_rates twice would only
        # test a numerical identity and would miss the original cross-path bug.
        event_rates = []
        for offsets in grid.split(512):
            candidate_dtimes = torch.cat((dtimes.expand(offsets.numel(), -1), offsets[:, None]), dim=1)
            candidate_types = torch.cat((types.expand(offsets.numel(), -1),
                                         torch.zeros(offsets.numel(), 1, dtype=torch.long)), dim=1)
            batch = dict(time_seqs=candidate_dtimes.cumsum(-1), time_delta_seqs=candidate_dtimes,
                         type_seqs=candidate_types, seq_non_pad_mask=torch.ones_like(candidate_types, dtype=torch.bool))
            _, _, terms = loss_with_captured_terms(model, batch)
            event_rates.append(terms['lambda_at_event'][:, -1])
        event_rates = torch.cat(event_rates)

        def mass(stride):
            rates = public_rates[::stride].sum(-1)
            step = grid[stride] - grid[0]
            hazard = torch.cat((rates.new_zeros(1), ((rates[1:] + rates[:-1]) * (step / 2)).cumsum(0)))
            survival = torch.exp(-hazard)
            density = event_rates[::stride].sum(-1) * survival
            return ((density[1:] + density[:-1]) * (step / 2)).sum(), survival[-1]

        fine_mass, tail = mass(1)
        coarse_mass, _ = mass(2)

    assert torch.isfinite(public_rates).all() and torch.isfinite(event_rates).all()
    assert tail < 1e-6  # Verify the finite horizon captures essentially all mass.
    torch.testing.assert_close(fine_mass, fine_mass.new_tensor(1.0), rtol=0, atol=1e-3)
    torch.testing.assert_close(fine_mass, coarse_mass, rtol=0, atol=1e-4)
