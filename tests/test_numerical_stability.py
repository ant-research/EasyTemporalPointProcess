"""Extreme gaps and large weights must give a finite loss or a clear FloatingPointError."""
import pytest
import torch

from easy_tpp.model import BaseModel

MODELS = ('NHP', 'THP', 'SAHP', 'AttNHP', 'RMTPP', 'FullyNN',
          'IntensityFree', 'FlexTPP', 'ODETPP', 'S2P2', 'WSMTHP', 'ITHP')


def _extreme(batch):
    """Alternate 1e-6 and 1e4 gaps on real positions, keeping times consistent."""
    out = {k: v.clone() for k, v in batch.items()}
    deltas = out['time_delta_seqs']
    gaps = torch.where(torch.arange(deltas.size(1)) % 2 == 0, 1e-6, 1e4).to(deltas.dtype)
    deltas = torch.where(out['seq_non_pad_mask'].bool(), gaps.expand_as(deltas), deltas)
    deltas[:, 0] = 0.
    out['time_delta_seqs'] = deltas
    out['time_seqs'] = deltas.cumsum(-1) * out['seq_non_pad_mask']
    return out


def _build(name, factory, debug=False):
    config = factory(name)
    config.debug_nonfinite = debug
    return BaseModel.generate_model_from_config(config)


@pytest.mark.parametrize('name', MODELS)
def test_extreme_gaps_and_large_weights(name, model_config_factory, contract_batch, contract_cpu):
    torch.manual_seed(5)
    model = _build(name, model_config_factory)
    with torch.no_grad():
        for p in model.parameters():
            p.mul_(10)
    model.train()
    batch = _extreme(contract_batch)
    try:
        loss, _ = model.loglike_loss(**batch)
    except (FloatingPointError, ValueError) as exc:  # ValueError: ITHP grid-size guard
        assert isinstance(exc, FloatingPointError) or 'ITHP' in str(exc)
        return
    if torch.isfinite(loss):
        return
    # A non-finite loss must be traceable: debug mode has to raise a clear error.
    debug = _build(name, model_config_factory, debug=True)
    debug.load_state_dict(model.state_dict())
    with pytest.raises(FloatingPointError, match='Non-finite'):
        debug.loglike_loss(**batch)


@pytest.mark.parametrize('name', MODELS)
def test_debug_off_registers_no_hooks(name, model_config_factory, contract_cpu):
    model = _build(name, model_config_factory)
    assert not any(m._forward_hooks for m in model.modules())
    assert not model._debug_hook_handles


@pytest.mark.parametrize('name', MODELS)
def test_debug_on_names_first_offending_module(name, model_config_factory, contract_batch, contract_cpu):
    model = _build(name, model_config_factory, debug=True)
    assert all(m._forward_hooks for m in model.modules())
    called = []
    probes = [m.register_forward_hook(lambda mod, i, o, n=n: called.append((n, mod)))
              for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)]
    model.loglike_loss(**contract_batch)  # dry run: find a Linear that is really used
    for probe in probes:
        probe.remove()
    target_name, target = called[0]
    original = target.forward
    target.forward = lambda *a, **k: original(*a, **k) * float('nan')
    with pytest.raises(FloatingPointError) as info:
        model.loglike_loss(**contract_batch)
    assert f"'{target_name}'" in str(info.value) and 'shapes' in str(info.value)


def test_scaled_softplus_stays_finite_for_overflowing_beta():
    from easy_tpp.model.baselayer import ScaledSoftplus
    layer = ScaledSoftplus(2)
    with torch.no_grad():
        layer.log_beta.copy_(torch.tensor([200., 1.]))
    x = torch.tensor([[1e30, -1e30], [3., 50.]], requires_grad=True)
    y = layer(x)
    y.sum().backward()
    assert torch.isfinite(y).all() and torch.isfinite(x.grad).all()
    ref = ScaledSoftplus(2)
    torch.testing.assert_close(ref(torch.tensor([[-2., .5]])),
                               torch.nn.functional.softplus(torch.tensor([[-2., .5]])))


def test_debug_hooks_installed_once_for_user_subclasses(model_config_factory, contract_cpu):
    from easy_tpp.model import NHP

    class NoInit(NHP):  # inherits NHP.__init__
        pass

    class OwnInit(NHP):
        def __init__(self, model_config):
            super().__init__(model_config)
            self.extra = torch.nn.Linear(2, 2)  # built after NHP.__init__ returns

    config = model_config_factory('NHP')
    config.debug_nonfinite = True
    for cls in (NoInit, OwnInit):
        model = cls(config)
        assert all(len(m._forward_hooks) == 1 for m in model.modules()), cls.__name__
    assert OwnInit(config).extra._forward_hooks
