"""THP honours model_config.use_ln (layer norm after each encoder layer)."""
import torch

from easy_tpp.model import BaseModel


def _build(factory, use_ln, num_layers=2, seed=3):
    config = factory('THP')
    config.use_ln = use_ln
    config.num_layers = num_layers
    torch.manual_seed(seed)
    return BaseModel.generate_model_from_config(config).eval()


def _encode(model, batch):
    with torch.no_grad():
        return model.forward(batch['time_seqs'], batch['type_seqs'], batch['attention_mask'])


def test_default_has_no_norm_and_unchanged_state_dict(model_config_factory):
    model = _build(model_config_factory, use_ln=False)
    assert not hasattr(model, 'norm')
    assert not any(key.startswith('norm.') for key in model.state_dict())


def test_use_ln_normalises_encoder_output(model_config_factory, contract_batch, contract_cpu):
    model = _build(model_config_factory, use_ln=True)
    assert isinstance(model.norm, torch.nn.LayerNorm)
    out = _encode(model, contract_batch)
    # the last operation is the layer norm with its initial affine (weight 1, bias 0)
    torch.testing.assert_close(out.mean(-1), torch.zeros_like(out.mean(-1)), atol=1e-5, rtol=0)
    torch.testing.assert_close(out.var(-1, unbiased=False), torch.ones_like(out.mean(-1)), atol=1e-3, rtol=0)


def test_use_ln_changes_the_model(model_config_factory, contract_batch, contract_cpu):
    off = _build(model_config_factory, use_ln=False)
    on = _build(model_config_factory, use_ln=True)
    # same initial weights apart from the extra norm, so only the norm can differ
    missing = on.load_state_dict(off.state_dict(), strict=False).missing_keys
    assert set(missing) == {'norm.weight', 'norm.bias'}
    assert not torch.allclose(_encode(off, contract_batch), _encode(on, contract_batch))
    loss_off, _ = off.loglike_loss(**contract_batch)
    loss_on, _ = on.loglike_loss(**contract_batch)
    assert torch.isfinite(loss_on) and not torch.isclose(loss_off, loss_on)
