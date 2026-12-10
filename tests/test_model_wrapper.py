from importlib.resources import files
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import torch
import pytest
import yaml

from easy_tpp.model import FullyNN
from easy_tpp.model_wrapper import ModelWrapper
from easy_tpp.utils import RunnerPhase
from tests.test_multi_step_generation import make_model_config, make_padded_batch


@pytest.mark.parametrize('clip_norm', [None, 1e-3])
def test_training_gradient_clipping(monkeypatch, clip_norm):
    from easy_tpp.config_factory.model_config import TrainerConfig

    class TinyModel(torch.nn.Module):
        event_sampler = None

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(2))

        def loglike_loss(self, **batch):
            return 1e5 * self.weight.square().sum(), 2

    model = TinyModel()
    wrapper = ModelWrapper(
        model, SimpleNamespace(model_id='Tiny'), SimpleNamespace(is_training=True),
        TrainerConfig(optimizer='SGD', learning_rate=0.1, metrics=[],
                      grad_clip_norm=clip_norm))
    calls = []
    original_clip = torch.nn.utils.clip_grad_norm_

    def clip(parameters, max_norm, **kwargs):
        calls.append((max_norm, kwargs))
        return original_clip(parameters, max_norm, **kwargs)

    monkeypatch.setattr(torch.nn.utils, 'clip_grad_norm_', clip)
    before = model.weight.detach().clone()
    result = wrapper.run_batch({}, RunnerPhase.TRAIN)
    assert result == (2e5, 2, (None, None), (None, None), (None,))
    assert calls == ([] if clip_norm is None else [(clip_norm, {'error_if_nonfinite': True})])
    update_norm = (model.weight.detach() - before).norm().item()
    if clip_norm is not None:
        assert wrapper.last_grad_norm == pytest.approx(1e5 * 2 ** 0.5)
        assert 0 < update_norm <= 0.1 * clip_norm + 1e-7
    else:
        assert wrapper.last_grad_norm is None
        assert update_norm > 1


def test_gradient_clip_config_round_trip_and_rmtpp_preset():
    from easy_tpp.config_factory.model_config import TrainerConfig

    assert TrainerConfig().grad_clip_norm is None
    for value in (None, 1e-3):
        config = TrainerConfig(grad_clip_norm=value)
        restored = TrainerConfig.parse_from_yaml_config(
            yaml.safe_load(yaml.safe_dump(config.get_yaml_config())))
        assert restored.grad_clip_norm == value
        assert config.copy().grad_clip_norm == value
    preset = files('easy_tpp').joinpath('configs/model/RMTPP.yaml')  # installed package data
    trainer_values = yaml.safe_load(preset.read_text())['trainer_config']
    assert 'grad_clip_norm' not in trainer_values
    config = TrainerConfig.parse_from_yaml_config(trainer_values)
    assert config.grad_clip_norm is None


@pytest.mark.parametrize('value', [0, -1, float('nan')])
def test_gradient_clip_config_rejects_nonpositive_values(value):
    from easy_tpp.config_factory.model_config import TrainerConfig
    from easy_tpp.config_factory.schema import TrainerConfig as TrainerSchema

    for construct in (TrainerSchema, TrainerConfig,
                      TrainerConfig.parse_from_yaml_config):
        with pytest.raises(ValueError, match=r'trainer_config\.grad_clip_norm'):
            if construct == TrainerConfig.parse_from_yaml_config:
                construct({'grad_clip_norm': value})
            else:
                construct(grad_clip_norm=value)


@pytest.mark.parametrize('loss_value', [float('nan'), float('inf'), -float('inf')])
@pytest.mark.parametrize('epoch', [None, 3])
def test_nonfinite_training_loss_has_context_and_does_not_update(loss_value, epoch):
    from easy_tpp.config_factory.model_config import TrainerConfig

    class NonfiniteModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))

        def loglike_loss(self, **batch):
            return self.weight.sum() * loss_value, 1

    model = NonfiniteModel()
    wrapper = ModelWrapper(
        model, SimpleNamespace(model_id='NonfiniteStub'), SimpleNamespace(is_training=True),
        TrainerConfig(metrics=[]))
    before = model.weight.detach().clone()
    with pytest.raises(FloatingPointError) as exc:
        wrapper.run_batch({}, RunnerPhase.TRAIN, epoch=epoch, batch_index=7)
    message = str(exc.value)
    assert 'NonfiniteStub' in message
    assert 'batch index 7' in message
    assert 'lowering learning_rate' in message
    assert 'enabling grad_clip_norm' in message
    if epoch is not None:
        assert f'epoch {epoch}' in message
    else:
        assert 'epoch' not in message
    torch.testing.assert_close(model.weight, before)
    assert model.weight.grad is None
    assert not wrapper.opt.state


def test_gradient_clipping_rejects_nonfinite_gradients_before_optimizer_step():
    from easy_tpp.config_factory.model_config import TrainerConfig

    class InfiniteGradientModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))

        def loglike_loss(self, **batch):
            return self.weight.sqrt().sum(), 1  # Finite loss, infinite derivative.

    model = InfiniteGradientModel()
    wrapper = ModelWrapper(
        model, SimpleNamespace(model_id='InfiniteGradient'), SimpleNamespace(is_training=True),
        TrainerConfig(metrics=[], grad_clip_norm=1.0))
    with pytest.raises(RuntimeError, match='non-finite'):
        wrapper.run_batch({}, RunnerPhase.TRAIN)
    torch.testing.assert_close(model.weight, torch.zeros(1))
    assert not wrapper.opt.state


def test_generation_disables_dropout_and_gradients(monkeypatch):
    torch.manual_seed(7)
    config = make_model_config('FullyNN', {'num_mlp_layers': 2})
    config.num_layers = 2
    config.dropout_rate = 0.8
    model = FullyNN(config).train()
    wrapper = ModelWrapper(
        model, SimpleNamespace(model_id='FullyNN'), config,
        SimpleNamespace(gpu=-1, use_tfb=False),
    )
    times, dtimes, types, mask, attention = make_padded_batch()
    batch = dict(time_seqs=times, time_delta_seqs=dtimes, type_seqs=types,
                 seq_non_pad_mask=mask, attention_mask=attention)
    calls = []

    def deterministic_draw(times, dtimes, types, boundary, intensity_fn,
                           compute_last_step_only):
        assert not model.training
        assert not torch.is_grad_enabled()
        # A deterministic sampler that still depends on the dropout-using RNN.
        hidden = model(times, dtimes, types)
        calls.append(hidden.detach().clone())
        offsets = hidden[:, -1:, :1].abs() + 0.1
        assert not offsets.requires_grad
        return offsets, torch.ones_like(offsets)

    monkeypatch.setattr(model.event_sampler, 'draw_next_time_one_step', deterministic_draw)
    first = wrapper.run_batch(batch, RunnerPhase.PREDICT)
    model.train()  # Also verify generation resets a model used for training.
    second = wrapper.run_batch(batch, RunnerPhase.PREDICT)
    for first_pair, second_pair in zip(first, second):
        for first_value, second_value in zip(first_pair, second_pair):
            np.testing.assert_array_equal(first_value, second_value)
            assert first_value.shape == (2, 2)
    assert not model.training
    assert len(calls) == 8
    for before, after in zip(calls[:4], calls[4:]):
        torch.testing.assert_close(before, after)


def _bare_wrapper(model):
    wrapper = object.__new__(ModelWrapper)
    wrapper.model, wrapper.device = model, torch.device('cpu')
    return wrapper


def test_restore_loads_a_matching_checkpoint(tmp_path):
    source, target = torch.nn.Linear(2, 3), torch.nn.Linear(2, 3)
    torch.save(source.state_dict(), tmp_path / 'ckpt')
    _bare_wrapper(target).restore(str(tmp_path / 'ckpt'))
    assert torch.equal(target.weight, source.weight) and torch.equal(target.bias, source.bias)


@pytest.mark.parametrize('saved, configured', [
    (lambda: torch.nn.Sequential(torch.nn.Linear(2, 2)),
     lambda: torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.LayerNorm(2))),   # missing keys
    (lambda: torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.LayerNorm(2)),
     lambda: torch.nn.Sequential(torch.nn.Linear(2, 2))),                          # unexpected keys
])
def test_restore_rejects_a_mismatching_checkpoint(tmp_path, saved, configured):
    """#234: a checkpoint of another configuration is not loaded with keys silently ignored."""
    torch.save(saved().state_dict(), tmp_path / 'ckpt')
    with pytest.raises(ValueError, match='does not match'):
        _bare_wrapper(configured()).restore(str(tmp_path / 'ckpt'))


def test_restore_maps_to_the_wrapper_device(tmp_path, monkeypatch):
    """#234: checkpoints are loaded onto the wrapper's device (GPU checkpoints load on CPU-only machines)."""
    model = torch.nn.Linear(2, 2)
    torch.save(model.state_dict(), tmp_path / 'ckpt')
    seen = {}
    original = torch.load

    def load(path, *args, **kwargs):
        seen.update(kwargs)
        return original(path, *args, **kwargs)
    monkeypatch.setattr(torch, 'load', load)
    _bare_wrapper(model).restore(str(tmp_path / 'ckpt'))
    assert seen.get('map_location') == torch.device('cpu')
