from importlib.resources import files
import copy
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import yaml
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
    ode = NeuralODE(dynamics, solver, num_sample_times=num_steps, device='cpu', max_step=1.0)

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


def test_duration_substeps_match_independent_solves_and_gradients():
    torch.manual_seed(31)
    dynamics = nn.Sequential(nn.Linear(2, 2), nn.Tanh()).double()
    reference_dynamics = copy.deepcopy(dynamics)
    z0 = torch.randn(2, 1, 2, dtype=torch.float64, requires_grad=True)
    reference_z0 = z0.detach().clone().requires_grad_()
    dt = torch.tensor([[[0.0], [0.2], [0.9], [1.1]],
                       [[0.3], [1.6], [2.4], [200.0]]], dtype=torch.float64, requires_grad=True)
    reference_dt = dt.detach().clone().requires_grad_()
    ode = NeuralODE(dynamics, rk4_step_method, num_sample_times=2, device='cpu',
                    max_step=0.5, max_substeps=5, dynamics='tanh')
    output = ode(z0, dt)

    rows = []
    # Explicit counts exercise the minimum, ceil boundary, and computation cap.
    for batch, counts in enumerate(((2, 2, 2, 3), (2, 4, 5, 5))):
        samples = []
        for sample, count in enumerate(counts):
            state = reference_z0[batch, 0]
            for _ in range(count):
                state = rk4_step_method(
                    diff_func=lambda z: reference_dynamics(z).tanh(),
                    dt=reference_dt[batch, sample] / count, z0=state)
            samples.append(state)
        rows.append(torch.stack(samples))
    reference = torch.stack(rows)
    torch.testing.assert_close(output, reference, rtol=1e-12, atol=1e-12)
    weights = torch.randn_like(output)
    (output * weights).sum().backward()
    (reference * weights).sum().backward()
    for actual, expected in zip((z0, dt, *dynamics.parameters()),
                                (reference_z0, reference_dt, *reference_dynamics.parameters())):
        torch.testing.assert_close(actual.grad, expected.grad, rtol=1e-10, atol=1e-10)


def test_bounded_adaptive_ode_gradcheck():
    # Stay away from ceil boundaries: counts are discrete, while the selected
    # RK4 trajectory must remain differentiable in states, durations and weights.
    dynamics = nn.Linear(2, 2).double()
    ode = NeuralODE(dynamics, rk4_step_method, num_sample_times=2, device='cpu',
                    max_step=0.5, max_substeps=4, dynamics='tanh')
    z0 = torch.tensor([[0.2, -0.1], [0.4, 0.3]], dtype=torch.float64, requires_grad=True)
    dt = torch.tensor([[0.7], [1.7]], dtype=torch.float64, requires_grad=True)
    weight = dynamics.weight.detach().clone().requires_grad_()
    bias = dynamics.bias.detach().clone().requires_grad_()

    def solve(state, duration, weight, bias):
        return torch.func.functional_call(
            ode, {'model.weight': weight, 'model.bias': bias}, (state, duration))

    assert torch.autograd.gradcheck(solve, (z0, dt, weight, bias), eps=1e-6, atol=1e-5, rtol=1e-4)


def test_neural_ode_empty_samples():
    ode = NeuralODE(nn.Linear(2, 2), rk4_step_method, num_sample_times=2, device='cpu')
    output = ode(torch.empty(1, 0, 1, 2), torch.empty(1, 0, 4, 1))
    assert output.shape == (1, 0, 4, 2)


@pytest.mark.parametrize('options', [
    {'num_sample_times': 0}, {'num_sample_times': 1.5},
    {'max_step': 0}, {'max_step': float('inf')},
    {'max_substeps': 1}, {'max_substeps': 2.5}, {'dynamics': 'unknown'},
])
def test_invalid_ode_options(options):
    arguments = dict(num_sample_times=2, device='cpu')
    arguments.update(options)
    with pytest.raises(ValueError, match='ode_'):
        NeuralODE(nn.Linear(1, 1), rk4_step_method, **arguments)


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


def strong_dynamics_model(num_steps=4, use_mc_samples=False, **model_specs):
    torch.manual_seed(17)
    cfg = ModelConfig(
        hidden_size=4,
        num_event_types=3,
        num_event_types_pad=4,
        pad_token_id=3,
        loss_integral_num_sample_per_step=4,
        use_mc_samples=use_mc_samples,
        gpu=-1,
        model_specs={'ode_num_sample_per_step': num_steps, **model_specs},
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


def test_odetpp_preset_stability_options():
    preset_path = files('easy_tpp').joinpath('configs/model/ODETPP.yaml')  # installed package data
    preset = yaml.safe_load(preset_path.read_text())
    assert preset['trainer_config']['learning_rate'] == 1e-3
    assert preset['trainer_config']['shuffle'] is True
    specs = preset['model_config']['model_specs']
    assert specs == dict(ode_num_sample_per_step=2, ode_dynamics='tanh',
                         ode_max_step=0.5, ode_max_substeps=64)
    for options in (specs, dict(ode_num_sample_per_step=3, ode_dynamics='relu',
                               ode_max_step=0.25, ode_max_substeps=7)):
        model = strong_dynamics_model(**options)
        assert model.layer_neural_ode.dynamics == options['ode_dynamics']
        assert model.layer_neural_ode.num_sample_times == options['ode_num_sample_per_step']
        assert model.layer_neural_ode.max_step == options['ode_max_step']
        assert model.layer_neural_ode.max_substeps == options['ode_max_substeps']


def test_opt_in_bounded_dynamics_long_gaps_are_finite_float32():
    model = strong_dynamics_model(num_steps=2, ode_dynamics='tanh', ode_max_step=0.5).float()
    assert model.ode_dynamics == 'tanh'
    assert model.ode_max_step == 0.5
    assert model.ode_max_substeps == 64
    with torch.no_grad():
        for layer in model.event_model.linears:
            layer.weight.mul_(1000)
            layer.bias.mul_(1000)
    dtimes = torch.tensor([[0.0, 0.2, 1.7, 20.0, 200.0],
                           [0.0, 200.0, 3.3, 0.0, 0.0]], dtype=torch.float32)
    types = torch.tensor([[0, 1, 2, 0, 1], [2, 0, 1, model.pad_token_id, model.pad_token_id]])
    mask = types.ne(model.pad_token_id)
    left, right = model(dtimes, types)
    fractions = torch.tensor([0.0, 0.23, 1.0])
    samples = dtimes[:, 1:, None] * fractions
    sample_states = model.compute_states_at_sample_times(right[:, :-1], samples)
    for tensor in (left, right, sample_states, model.layer_intensity(sample_states)):
        assert tensor.dtype == torch.float32
        assert torch.isfinite(tensor).all()
    torch.testing.assert_close(sample_states[..., -1, :], left, rtol=1e-5, atol=1e-5)
    assert ((left - right[:, :-1]).abs() <= dtimes[:, 1:, None] + 1e-3).all()

    batch = dict(time_seqs=dtimes.cumsum(-1), time_delta_seqs=dtimes,
                 type_seqs=types, seq_non_pad_mask=mask)
    loss, num_events = model.loglike_loss(**batch)
    assert torch.isfinite(loss)
    assert num_events == mask[:, 1:].sum().item()
    loss.backward()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
               for parameter in model.parameters())


@pytest.mark.parametrize('use_mc_samples', [False, True])
@pytest.mark.parametrize('pad_duration', [1e30, float('inf')])
def test_huge_padded_tail_preserves_states_loss_and_gradients(use_mc_samples, pad_duration):
    model = strong_dynamics_model(num_steps=2, use_mc_samples=use_mc_samples).float()
    # Loaded weights need not have a zero PAD row; forward must enforce it.
    with torch.no_grad():
        model.layer_type_emb.weight[model.pad_token_id].fill_(123)
    dtimes = torch.tensor([[0.0, 0.7, 1.7]])
    types = torch.tensor([[0, 1, 2]])
    padded_dtimes = torch.cat((dtimes, dtimes.new_full((1, 2), pad_duration)), dim=1)
    padded_types = torch.cat((types, types.new_full((1, 2), model.pad_token_id)), dim=1)
    _, right = model(dtimes, types)
    padded_left, padded_right = model(padded_dtimes, padded_types)
    torch.testing.assert_close(padded_right[:, :3], right)
    torch.testing.assert_close(padded_right[:, 3:], right[:, -1:].expand(-1, 2, -1))
    torch.testing.assert_close(padded_left[:, 2:], right[:, -1:].expand(-1, 2, -1))
    samples = model.make_dtime_loss_samples(dtimes[:, 1:])
    padded_samples = torch.cat((samples, samples.new_zeros(1, 2, samples.size(-1))), dim=1)
    batch = dict(time_seqs=dtimes.cumsum(-1), time_delta_seqs=dtimes,
                 type_seqs=types, seq_non_pad_mask=types.ne(model.pad_token_id))
    padded_batch = dict(time_seqs=padded_dtimes.cumsum(-1), time_delta_seqs=padded_dtimes,
                        type_seqs=padded_types, seq_non_pad_mask=padded_types.ne(model.pad_token_id))

    # Use identical real quadrature samples even in MC mode, and verify the
    # sampler receives zero padded durations before it does any arithmetic.
    def padded_sampler(durations):
        torch.testing.assert_close(durations, torch.cat((dtimes[:, 1:], dtimes.new_zeros(1, 2)), dim=1))
        return padded_samples

    with patch.object(model, 'make_dtime_loss_samples', return_value=samples):
        loss, count, terms = loss_with_captured_terms(model, batch)
    with patch.object(model, 'make_dtime_loss_samples', side_effect=padded_sampler):
        padded_loss, padded_count, padded_terms = loss_with_captured_terms(model, padded_batch)
    assert torch.isfinite(padded_loss)
    assert count == padded_count == 2
    torch.testing.assert_close(padded_loss, loss)
    torch.testing.assert_close(padded_terms['lambda_at_event'][:, :2], terms['lambda_at_event'])
    torch.testing.assert_close(padded_terms['lambdas_loss_samples'][:, :2], terms['lambdas_loss_samples'])
    gradients = torch.autograd.grad(loss, tuple(model.parameters()))
    padded_gradients = torch.autograd.grad(padded_loss, tuple(model.parameters()))
    for actual, expected in zip(padded_gradients, gradients):
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize('num_steps', [2, 3])
def test_relu_mode_loads_old_weights_and_matches_fixed_step_outputs(num_steps):
    legacy = strong_dynamics_model(num_steps=num_steps)
    assert legacy.ode_dynamics == 'relu'
    assert legacy.ode_max_step is None
    assert legacy.ode_max_substeps == 64
    # Dynamics options add no parameters or buffers to the checkpoint layout.
    bounded = strong_dynamics_model(num_steps=num_steps, ode_dynamics='tanh', ode_max_step=0.5)
    bounded.load_state_dict(legacy.state_dict(), strict=True)
    restored = strong_dynamics_model(num_steps=num_steps)
    restored.load_state_dict(legacy.state_dict(), strict=True)
    dtimes = torch.tensor([[0.0, 0.7, 1.2], [0.0, 0.3, 0.9]], dtype=torch.float64)
    types = torch.tensor([[0, 1, 2], [2, 0, 1]])
    state = torch.zeros(2, 4, dtype=torch.float64)
    left, right = [], []
    for index in range(types.size(1)):
        for _ in range(num_steps):
            state = rk4_step_method(diff_func=legacy.event_model,
                                    dt=dtimes[:, index, None] * (1.0 / num_steps), z0=state)
        left.append(state)
        state = state + legacy.layer_type_emb(types[:, index])
        right.append(state)
    actual_left, actual_right = restored(dtimes, types)
    torch.testing.assert_close(actual_left, torch.stack(left[1:], dim=1), rtol=0, atol=0)
    torch.testing.assert_close(actual_right, torch.stack(right, dim=1), rtol=0, atol=0)
    sample_dtimes = dtimes[:, 1:, None]
    state = actual_right[:, :-1, None, :]
    for _ in range(num_steps):
        state = rk4_step_method(diff_func=legacy.event_model,
                                dt=sample_dtimes[..., None] * (1.0 / num_steps), z0=state)
    torch.testing.assert_close(restored.compute_states_at_sample_times(actual_right[:, :-1], sample_dtimes),
                               state, rtol=0, atol=0)


def test_large_legacy_step_count_uses_valid_default_max_substeps():
    model = strong_dynamics_model(num_steps=100)
    assert model.ode_dynamics == 'relu'
    assert model.ode_max_step is None
    assert model.ode_max_substeps == model.layer_neural_ode.max_substeps == 100
    state = torch.ones(1, 4, dtype=torch.float64)
    duration = torch.tensor([[0.1]], dtype=torch.float64)
    with patch.object(model.layer_neural_ode, 'solver', wraps=rk4_step_method) as solver:
        output = model.layer_neural_ode(state, duration)
    assert solver.call_count == 100
    reference = state
    for _ in range(100):
        reference = rk4_step_method(diff_func=model.event_model, dt=duration * (1.0 / 100), z0=reference)
    torch.testing.assert_close(output, reference, rtol=0, atol=0)
    with pytest.raises(ValueError, match='ode_max_substeps.*>= ode_num_sample_per_step'):
        strong_dynamics_model(num_steps=100, ode_max_substeps=64)


@pytest.mark.parametrize('num_steps', [1, 2, 8])
@pytest.mark.parametrize('use_mc_samples', [False, True])
@pytest.mark.parametrize('dynamics', ['tanh', 'relu'])
def test_loss_event_and_integral_intensities_match_public_path(num_steps, use_mc_samples, dynamics):
    model = strong_dynamics_model(num_steps, use_mc_samples, ode_dynamics=dynamics)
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
    model = strong_dynamics_model(ode_dynamics='tanh', ode_max_step=0.5)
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
