import copy

import pytest
import torch

from easy_tpp.config_factory.model_config import ModelConfig
from easy_tpp.model.s2p2 import S2P2
from easy_tpp.ssm.models import LLH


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
