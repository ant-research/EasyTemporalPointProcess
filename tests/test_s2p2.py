import copy

import pytest
import torch

from easy_tpp.config_factory.model_config import ModelConfig
from easy_tpp.model.s2p2 import S2P2
from easy_tpp.ssm.models import LLH, Int_Forward_LLH, Int_Backward_LLH


pytestmark = pytest.mark.usefixtures('contract_cpu')


@pytest.mark.parametrize('complex_values', [False, True])
@pytest.mark.parametrize('for_loop', [False, True])
def test_s2p2_matches_loop_with_finite_loss_and_gradients(complex_values, for_loop):
    torch.manual_seed(7)
    config = ModelConfig(
        model_id='S2P2', hidden_size=4, num_layers=2,
        num_event_types=3, num_event_types_pad=4, event_pad_index=3,
        gpu=-1, training=True, loss_integral_num_sample_per_step=3,
        model_specs={'P': 4, 'complex_values': complex_values, 'for_loop': for_loop},
    )
    model = S2P2(config)
    reference = copy.deepcopy(model)
    for layer in reference.layers:
        layer.for_loop = True
    dtimes = torch.tensor([[0.0, 0.2, 0.8], [0.0, 0.7, 0.3]])
    batch = {
        'time_seqs': dtimes.cumsum(dim=1),
        'time_delta_seqs': dtimes,
        'type_seqs': torch.tensor([[0, 1, 2], [2, 0, 1]]),
        'seq_non_pad_mask': torch.ones(2, 3, dtype=torch.bool),
        'attention_mask': torch.zeros(2, 3, 3, dtype=torch.bool),
    }

    states = model(tuple(batch.values()))
    expected_states = reference(tuple(batch.values()))
    for key in ('right_xs_BNLP', 'left_xs_BNm1LP'):
        torch.testing.assert_close(states[key], expected_states[key], rtol=1e-4, atol=1e-6)
    for output, expected in zip(states['right_us_BNH'][1:], expected_states['right_us_BNH'][1:]):
        torch.testing.assert_close(output, expected, rtol=1e-4, atol=1e-6)

    # Monte Carlo integration draws random sample times; use the same draws for both.
    torch.manual_seed(0)
    loss, count = model.loglike_loss(**batch)
    torch.manual_seed(0)
    expected_loss, expected_count = reference.loglike_loss(**batch)
    assert count == expected_count == 4
    assert torch.isfinite(loss)
    torch.testing.assert_close(loss, expected_loss, rtol=1e-4, atol=1e-6)
    loss.backward()
    expected_loss.backward()
    for parameter, expected in zip(model.parameters(), reference.parameters()):
        if expected.grad is None:
            assert parameter.grad is None
        else:
            assert parameter.grad is not None
            assert torch.isfinite(parameter.grad).all()
            torch.testing.assert_close(parameter.grad, expected.grad, rtol=1e-4, atol=1e-5)


def test_real_scan_handles_signed_and_zero_states():
    torch.manual_seed(11)
    layer = LLH(P=4, H=4, complex_values=False, for_loop=False, is_first_layer=True)
    initial = torch.tensor([[0.0, -1.0, 1.0, -0.5]])
    impulses = torch.tensor([[[0.0, 0.5, -2.0, 0.0], [1.0, -0.5, 0.0, 1.0]]],
                            requires_grad=True)
    dtimes = torch.tensor([[0.0, 0.3]])
    states, _, _ = layer._ssm(None, None, impulses, dtimes, initial)
    layer.for_loop = True
    expected, _, _ = layer._ssm(None, None, impulses, dtimes, initial)

    torch.testing.assert_close(states, expected, rtol=1e-4, atol=1e-6)
    states.square().sum().backward()
    assert torch.isfinite(impulses.grad).all()


def _float64(module):
    # Module.double() leaves complex parameters unchanged.
    module.double()
    for parameter in module.parameters():
        if parameter.is_complex():
            parameter.data = parameter.data.to(torch.complex128)
    return module


def _old_left_limit(layer, right_limit, dtimes, current_right, next_left):
    """Original formula, including normalization order; small inputs only."""
    if current_right is not None and layer.pre_norm:
        current_right = layer.norm(current_right)
    rates = layer.get_lambda(current_right, shift_u=False)
    if 'lambda_rescaled_P' in rates:
        decay = torch.einsum('...g,p->...gp', dtimes, rates['lambda_rescaled_P']).exp()
    else:
        decay = torch.einsum('...g,...p->...gp', dtimes, rates['lambda_rescaled_NP']).exp()
    result = torch.einsum('...p,...gp->...gp', right_limit, decay)
    if isinstance(layer, Int_Backward_LLH) and next_left is not None:
        if layer.pre_norm:
            next_left = layer.norm(next_left)
        result = result + torch.einsum(
            '...gp,ph,...gh->...gp', decay - 1, layer.B_tilde_PH,
            next_left.to(layer.B_tilde_PH.dtype))
    elif isinstance(layer, Int_Forward_LLH) and current_right is not None:
        if layer.pre_norm:
            current_right = layer.norm(current_right)
        result = result + torch.einsum(
            '...gp,ph,...h->...gp', decay - 1, layer.B_tilde_PH,
            current_right.to(layer.B_tilde_PH.dtype))
    return result


@pytest.mark.parametrize('layer_class', [LLH, Int_Forward_LLH, Int_Backward_LLH])
@pytest.mark.parametrize('complex_values', [False, True])
@pytest.mark.parametrize('relative_time', [False, True])
@pytest.mark.parametrize('pre_norm', [False, True])
def test_left_limit_matches_old_formula_float64(layer_class, complex_values, relative_time, pre_norm):
    torch.manual_seed(41)
    # Unequal dimensions catch accidental broadcasting along P/H or seq/sample.
    layer = _float64(layer_class(P=5, H=7, complex_values=complex_values,
                                 relative_time=relative_time, pre_norm=pre_norm))
    dtype = torch.complex128 if complex_values else torch.float64
    right = torch.randn(2, 3, 5, dtype=dtype, requires_grad=True)
    dtimes = torch.rand(2, 3, 11, dtype=torch.float64, requires_grad=True)
    current = torch.randn(2, 3, 7, dtype=torch.float64, requires_grad=True)
    next_left = torch.randn(2, 3, 11, 7, dtype=torch.float64, requires_grad=True)
    actual = layer.get_left_limit(right, dtimes, current, next_left)
    expected = _old_left_limit(layer, right, dtimes, current, next_left)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-10)
    inputs = (right, dtimes, current, next_left,
              *(parameter for parameter in layer.parameters() if parameter.requires_grad))
    grads = torch.autograd.grad(actual.abs().square().sum(), inputs,
                                allow_unused=True, retain_graph=True)
    reference_grads = torch.autograd.grad(expected.abs().square().sum(), inputs, allow_unused=True)
    for grad, reference in zip(grads, reference_grads):
        if reference is None:
            assert grad is None
        else:
            assert grad is not None and torch.isfinite(grad).all()
            torch.testing.assert_close(grad, reference, rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize('layer_class', [LLH, Int_Forward_LLH, Int_Backward_LLH])
@pytest.mark.parametrize('complex_values', [False, True])
def test_left_limit_largest_intermediate_is_linear(layer_class, complex_values):
    import torch.backends.opt_einsum as opt_einsum
    from torch.utils._python_dispatch import TorchDispatchMode

    class AllocationShapes(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.largest = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            tensors = result if isinstance(result, (tuple, list)) else (result,)
            for tensor in tensors:
                if isinstance(tensor, torch.Tensor):
                    self.largest = max(self.largest, tensor.numel())
            return result

    layer = layer_class(P=5, H=7, complex_values=complex_values, relative_time=True)
    dtype = torch.complex64 if complex_values else torch.float32
    right = torch.randn(2, 3, 5, dtype=dtype)
    current = torch.randn(2, 3, 7)
    peaks = []
    for samples in (11, 22):
        dtimes = torch.rand(2, 3, samples)
        next_left = torch.randn(2, 3, samples, 7)
        # Exercise the contraction order that causes the original OOM even on
        # installations where opt_einsum would otherwise choose a safer path.
        with opt_einsum.flags(enabled=False), torch.no_grad(), AllocationShapes() as shapes:
            result = layer.get_left_limit(right, dtimes, current, next_left)
        assert result.shape == (2, 3, samples, 5)
        # Captures ATen outputs, including einsum's internal products/reshapes.
        # A [B,N,G,P,H] or [N,N,...] allocation violates this bound.
        assert shapes.largest <= 2 * 3 * samples * max(5, 7)
        peaks.append(shapes.largest)
    assert peaks[1] == 2 * peaks[0]


def _three_type_config(**specs):
    return ModelConfig(
        model_id='S2P2', hidden_size=5, num_layers=2,
        num_event_types=3, num_event_types_pad=4, event_pad_index=3,
        gpu=-1, training=True, loss_integral_num_sample_per_step=3,
        thinning={'num_sample': 2, 'num_exp': 3, 'over_sample_rate': 10,
                  'num_samples_boundary': 21, 'dtime_max': 0.05, 'patience_counter': 5},
        model_specs={'P': 4, 'sample_time_chunk_size': 2,
                     'pre_norm': False, 'post_norm': True, **specs},
    )


@pytest.mark.parametrize('variant', [{}, {'int_forward_variant': True}, {'int_backward_variant': True}])
@pytest.mark.parametrize('complex_values', [False, True])
@pytest.mark.parametrize('for_loop', [False, True])
@pytest.mark.parametrize('relative_time', [False, True])
def test_three_types_variable_lengths_forward_loss_prediction(variant, complex_values, for_loop, relative_time):
    torch.manual_seed(53)
    model = S2P2(_three_type_config(**variant, complex_values=complex_values,
                                   for_loop=for_loop, relative_time=relative_time))
    # Includes a singleton history, a two-event history, all three marks, and
    # zero impulses at padding. Large gaps stress complex decay/scan stability.
    dtimes = torch.tensor([[0., 0.2, 1.e5, 0.3], [0., 0.4, 0., 0.], [0., 0., 0., 0.]])
    mask = torch.tensor([[True, True, True, True], [True, True, False, False],
                         [True, False, False, False]])
    batch = {
        'time_seqs': dtimes.cumsum(1), 'time_delta_seqs': dtimes,
        'type_seqs': torch.tensor([[0, 1, 2, 0], [2, 1, 3, 3], [1, 3, 3, 3]]),
        'seq_non_pad_mask': mask,
        'attention_mask': torch.ones(4, 4, dtype=torch.bool).triu(1)[None] | ~mask[:, None],
    }
    states = model(tuple(batch.values()))
    assert states['right_xs_BNLP'].shape == (3, 4, 2, 4)
    assert torch.isfinite(states['right_xs_BNLP']).all()
    reference = copy.deepcopy(model)
    for layer in reference.layers:
        layer.for_loop = True
    expected = reference(tuple(batch.values()))
    for key in ('right_xs_BNLP', 'left_xs_BNm1LP', 'left_u_BNm1H'):
        if key in states:
            torch.testing.assert_close(states[key], expected[key], rtol=1e-4, atol=1e-5)
    torch.manual_seed(61)
    loss, count = model.loglike_loss(**batch)
    assert count == 4 and torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(grad).all() for grad in grads)

    # Padded timestamp sentinels must not produce exp(+large) or NaN * 0.
    padded = {key: value.clone() for key, value in batch.items()}
    padded['time_delta_seqs'][~mask] = -1.e20
    padded['time_seqs'][~mask] = -1.e20
    torch.manual_seed(61)
    padded_loss, padded_count = model.loglike_loss(**padded)
    assert padded_count == count
    torch.testing.assert_close(padded_loss, loss)

    model.eval()
    # Use a short horizon for real thinning; large gaps are tested above.
    prediction_batch = dict(batch, time_delta_seqs=dtimes.clamp_max(0.4))
    prediction_batch['time_seqs'] = prediction_batch['time_delta_seqs'].cumsum(1)
    with torch.no_grad():
        predicted_dt, predicted_type = model.predict_one_step_at_every_event(**prediction_batch)
    assert predicted_dt.shape == predicted_type.shape == (3, 3)
    assert torch.isfinite(predicted_dt).all() and (predicted_dt >= 0).all()
    assert ((predicted_type >= 0) & (predicted_type < 3)).all()


@pytest.mark.parametrize('variant', [{}, {'int_forward_variant': True}, {'int_backward_variant': True}])
@pytest.mark.parametrize('last_only', [False, True])
def test_chunked_sample_times_match_full_depth_pass(variant, last_only, monkeypatch):
    torch.manual_seed(67)
    model = S2P2(_three_type_config(**variant, relative_time=True)).eval()
    reference = copy.deepcopy(model)
    reference.sample_time_chunk_size = 100
    dtimes = torch.tensor([[0., 0.2, 0.5], [0., 0.3, 0.1]])
    marks = torch.tensor([[0, 1, 2], [2, 0, 1]])
    samples = torch.rand(2, 1 if last_only else 3, 11)
    widths = []
    for layer in model.layers:
        original = layer.get_left_limit

        def record(*args, _original=original, **kwargs):
            dt = kwargs['dt_G'] if 'dt_G' in kwargs else args[1]
            widths.append(dt.size(-1))
            return _original(*args, **kwargs)

        monkeypatch.setattr(layer, 'get_left_limit', record)
    with torch.no_grad():
        actual = model.compute_intensities_at_sample_times(
            dtimes.cumsum(1), dtimes, marks, samples, compute_last_step_only=last_only)
        expected = reference.compute_intensities_at_sample_times(
            dtimes.cumsum(1), dtimes, marks, samples, compute_last_step_only=last_only)
    assert actual.shape == (*samples.shape, 3)
    assert widths and max(widths) <= 2
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize('layer_class', [LLH, Int_Forward_LLH, Int_Backward_LLH])
@pytest.mark.parametrize('complex_values', [False, True])
def test_scan_zero_states_and_large_gaps_match_recurrence(layer_class, complex_values):
    torch.manual_seed(73)
    layer = layer_class(P=4, H=5, complex_values=complex_values, is_first_layer=True)
    dtype = torch.complex64 if complex_values else torch.float32
    initial = torch.zeros(2, 4, dtype=dtype, requires_grad=True)
    impulse = torch.zeros(2, 5, 4, dtype=dtype)
    impulse[:, 1] = torch.randn(2, 4, dtype=dtype)
    impulse.requires_grad_()
    dtimes = torch.tensor([[0., 0., 1.e6, 0., 0.2], [0., 1.e6, 0.1, 0., 0.3]])
    actual = layer._ssm(None, None, impulse, dtimes, initial)
    layer.for_loop = True
    expected = layer._ssm(None, None, impulse, dtimes, initial)
    for result, reference in zip(actual, expected):
        if reference is not None:
            torch.testing.assert_close(result, reference, rtol=1e-6, atol=1e-6)
    actual[0].abs().square().sum().backward()
    assert torch.isfinite(initial.grad).all() and torch.isfinite(impulse.grad).all()


@pytest.mark.parametrize('variant', [{}, {'int_forward_variant': True}, {'int_backward_variant': True}])
def test_single_history_and_empty_history_error(variant):
    model = S2P2(_three_type_config(**variant, relative_time=True))
    zeros = torch.zeros(2, 1)
    marks = torch.tensor([[0], [2]])
    mask = torch.ones(2, 1, dtype=torch.bool)
    batch = (zeros, zeros, marks, mask, None)
    assert model(batch)['right_xs_BNLP'].shape == (2, 1, 2, 4)
    samples = torch.rand(2, 1, 3)
    assert model.compute_intensities_at_sample_times(zeros, zeros, marks, samples).shape == (2, 1, 3, 3)
    with pytest.raises(ValueError, match='at least two'):
        model.loglike_loss(batch)
    with pytest.raises(ValueError, match='at least one history event'):
        model((zeros[:, :0], zeros[:, :0], marks[:, :0], mask[:, :0], None))


def test_nonfinite_loss_reports_s2p2_context():
    model = S2P2(_three_type_config(int_backward_variant=True, relative_time=True))
    with torch.no_grad():
        model.intensity_net.intensity_net.weight.fill_(float('nan'))
    dtimes = torch.tensor([[0., 0.2]])
    with pytest.raises(FloatingPointError, match='Int_Backward_LLH.*relative_time=True'):
        model.loglike_loss(
            time_seqs=dtimes.cumsum(1), time_delta_seqs=dtimes,
            type_seqs=torch.tensor([[0, 2]]),
            seq_non_pad_mask=torch.ones(1, 2, dtype=torch.bool))
