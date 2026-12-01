import pytest
import torch

from easy_tpp.model.baselayer import ScaledSoftplus


def test_scaled_softplus_matches_analytic_values_and_gradients():
    layer = ScaledSoftplus(num_marks=3).double()
    beta = torch.tensor([0.5, 1.0, 2.0], dtype=torch.float64)
    with torch.no_grad():
        layer.log_beta.copy_(beta.log())
    points = torch.cat((torch.linspace(-30, 30, 61, dtype=torch.float64),
                        torch.tensor([12, 15, 20, 20.001], dtype=torch.float64)))
    x = points[:, None].repeat(1, 3).requires_grad_()
    beta_x = beta * x.detach()
    expected = torch.logaddexp(torch.zeros_like(beta_x), beta_x) / beta

    output = layer(x)
    output.sum().backward()

    torch.testing.assert_close(output, expected, rtol=1e-8, atol=1e-8)
    torch.testing.assert_close(x.grad, beta_x.sigmoid(), rtol=1e-8, atol=1e-8)
    expected_beta_grad = (x.detach() * beta_x.sigmoid() - expected).sum(dim=0)
    assert torch.isfinite(layer.log_beta.grad).all()
    torch.testing.assert_close(layer.log_beta.grad, expected_beta_grad, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize('beta', [0.5, 1.0, 2.0])
def test_scaled_softplus_is_continuous_at_threshold(beta):
    layer = ScaledSoftplus(num_marks=1).double()
    with torch.no_grad():
        layer.log_beta.fill_(torch.tensor(beta, dtype=torch.float64).log())
    epsilon = 1e-6
    x = torch.tensor([[20 - epsilon], [20], [20 + epsilon]], dtype=torch.float64) / beta
    x.requires_grad_()

    output = layer(x)
    output.sum().backward()

    torch.testing.assert_close(output, x.detach(), rtol=0, atol=5e-9)
    torch.testing.assert_close(x.grad, torch.ones_like(x), rtol=0, atol=5e-9)
    assert torch.isfinite(layer.log_beta.grad).all()


def test_scaled_softplus_extreme_inputs_have_finite_gradients():
    layer = ScaledSoftplus(num_marks=2)
    x = torch.tensor([[-1e4, 1e4]], requires_grad=True)
    output = layer(x)
    output.sum().backward()
    assert torch.isfinite(output).all()
    assert torch.isfinite(x.grad).all()
    assert torch.isfinite(layer.log_beta.grad).all()
