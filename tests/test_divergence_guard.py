"""Offline CPU checks for opt-in divergence detection and state recovery."""
import copy
from types import SimpleNamespace
from unittest.mock import Mock, patch

from omegaconf import OmegaConf
import pytest
import torch

from easy_tpp.config_factory.model_config import TrainerConfig
from easy_tpp.config_factory.schema import divergence_options
from easy_tpp.model_wrapper import ModelWrapper
from easy_tpp.runner.tpp_runner import TPPRunner
from easy_tpp.runner.training_control import (
    PlateauScheduler, TrainingDiverged, finite_training_snapshot,
)
from easy_tpp.utils import RunnerPhase


def test_config_defaults_and_roundtrip():
    assert TrainerConfig().divergence_guard is None
    assert divergence_options({}) == dict(max_retries=3, lr_factor=0.3)
    for supplied in ({}, dict(max_retries=0), dict(max_retries=2, lr_factor=0.5)):
        config = TrainerConfig(divergence_guard=supplied)
        yaml = OmegaConf.to_yaml(OmegaConf.create(config.get_yaml_config()))
        parsed = TrainerConfig.parse_from_yaml_config(OmegaConf.create(yaml))
        assert parsed.get_yaml_config() == config.get_yaml_config()
        assert parsed.copy().get_yaml_config() == config.get_yaml_config()


@pytest.mark.parametrize('key,value', [
    ('max_retries', -1), ('max_retries', 1.5), ('max_retries', True),
    ('max_retries', None), ('lr_factor', 0), ('lr_factor', 1),
    ('lr_factor', -0.1), ('lr_factor', float('nan')), ('lr_factor', float('inf')),
    ('lr_factor', '0.3'), ('lr_factor', None), ('unknown', 1),
])
def test_config_invalid_options(key, value):
    with pytest.raises(ValueError, match=f'divergence_guard.*{key}'):
        TrainerConfig(divergence_guard={key: value})


@pytest.mark.parametrize('value', ['enabled', False, []])
def test_config_requires_mapping(value):
    with pytest.raises(ValueError, match='divergence_guard'):
        TrainerConfig(divergence_guard=value)


@pytest.mark.parametrize('key', ['lr_scheduler', 'divergence_guard'])
def test_config_rejects_list_for_dict_field(key):
    with pytest.raises(ValueError, match=rf'Invalid value for trainer_config\.{key}:'):
        TrainerConfig(**{key: []})


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(()))
        self.event_sampler = None

    def loglike_loss(self, kind='good'):
        if isinstance(kind, Exception):
            raise kind
        if kind == 'loss':
            return self.weight * float('nan'), 1
        if kind == 'gradient':
            # Finite zero loss with infinite derivative at zero.
            return (self.weight - self.weight.detach()).sqrt(), 1
        return self.weight.square(), 1


def _wrapper(**options):
    wrapper = ModelWrapper.__new__(ModelWrapper)
    wrapper.model = TinyModel()
    wrapper.model_id, wrapper.device = 'Tiny', torch.device('cpu')
    wrapper.trainer_config = SimpleNamespace(grad_clip_norm=None, **options)
    wrapper.opt = torch.optim.Adam(wrapper.model.parameters(), lr=0.1)
    wrapper.last_grad_norm = None
    wrapper.needs_ranks = wrapper.needs_prediction = False
    wrapper.write_summary, wrapper.close_summary = Mock(), Mock()
    return wrapper


def _equal(actual, expected):
    if isinstance(expected, torch.Tensor):
        assert torch.equal(actual, expected)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            _equal(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for first, second in zip(actual, expected):
            _equal(first, second)
    else:
        assert actual == expected


def _runner(failures=None, scores=None, before_epoch=None, **options):
    trainer = SimpleNamespace(max_epoch=4, valid_freq=1, early_stopping_patience=None,
                              restore_best=False)
    vars(trainer).update(options)
    wrapper_options = {}
    if 'divergence_guard' in options:
        wrapper_options['divergence_guard'] = options['divergence_guard']
    wrapper = _wrapper(**wrapper_options)
    tracker = SimpleNamespace(current_best={'loglike': float('-inf')}, episode_best=None)

    def update_best(metric, value, epoch):
        if value > tracker.current_best[metric]:
            tracker.current_best[metric], tracker.episode_best = value, epoch
            return True
        return False

    tracker.update_best = update_best
    runner = SimpleNamespace(
        use_torch=True, model=wrapper.model, model_wrapper=wrapper, metrics_tracker=tracker,
        runner_config=SimpleNamespace(trainer_config=trainer,
                                      base_config=SimpleNamespace(specs={'saved_model_dir': 'unused'})),
        _save_model=Mock(), epochs=[], validations=[], snapshots={})
    train_loader, valid_loader = object(), object()
    runner.initial = finite_training_snapshot(wrapper.model, wrapper.opt, None)
    failures = failures or {}
    scores = scores or {0: -1., 1: -2., 2: -3., 3: -4.}

    def run_one_epoch(loader, phase, epoch=None):
        if loader is train_loader:
            runner.epochs.append(epoch)
            if before_epoch is not None:
                before_epoch(runner, epoch)
            runner.current_epoch = epoch
            for index in range(2):
                kind = failures.get((epoch, index), 'good')
                wrapper.run_batch({'kind': kind}, phase, epoch=epoch, batch_index=index)
            return {'loglike': -10.}
        assert loader is valid_loader and phase == RunnerPhase.VALIDATE
        epoch = runner.current_epoch
        runner.validations.append(epoch)
        runner.snapshots[epoch] = finite_training_snapshot(wrapper.model, wrapper.opt, None)
        return {'loglike': scores[epoch]}

    runner.run_one_epoch = run_one_epoch
    runner.train = lambda: TPPRunner._train_model(runner, train_loader, valid_loader)
    return runner


def test_disabled_preserves_training_and_nonfinite_loss_behavior():
    with patch('easy_tpp.runner.tpp_runner.logger.info') as info:
        omitted = _runner()
        omitted.train()
        omitted_messages = info.call_args_list[:]
        info.reset_mock()
        disabled = _runner(divergence_guard=None)
        disabled.train()
        assert info.call_args_list == omitted_messages
    _equal(omitted.model.state_dict(), disabled.model.state_dict())
    _equal(omitted.model_wrapper.opt.state_dict(), disabled.model_wrapper.opt.state_dict())
    assert omitted.epochs == disabled.epochs
    assert omitted.model_wrapper.write_summary.call_args_list == disabled.model_wrapper.write_summary.call_args_list
    for options in ({}, {'divergence_guard': None}):
        runner = _runner(failures={(0, 0): 'loss'}, **options)
        with pytest.raises(FloatingPointError) as error:
            runner.train()
        assert type(error.value) is FloatingPointError
        assert 'Non-finite training loss' in str(error.value)
        assert not hasattr(runner, 'divergence_events')
        _equal(runner.model.state_dict(), runner.initial['model'])
        _equal(runner.model_wrapper.opt.state_dict(), runner.initial['optimizer'])


def test_loss_recovery_restores_weights_optimizer_and_continues():
    def inspect(runner, epoch):
        if epoch == 3:
            expected = copy.deepcopy(runner.snapshots[0])
            expected['optimizer']['param_groups'][0]['lr'] *= 0.3
            _equal(runner.model.state_dict(), expected['model'])
            _equal(runner.model_wrapper.opt.state_dict(), expected['optimizer'])
            assert all(p.grad is None for p in runner.model.parameters())

    runner = _runner(failures={(2, 1): 'loss'}, before_epoch=inspect, divergence_guard={})
    with patch('easy_tpp.runner.tpp_runner.logger.info') as info:
        runner.train()
    assert runner.epochs == [0, 1, 2, 3]
    assert runner.validations == [0, 1, 3]
    assert runner.divergence_events == [dict(
        epoch=2, batch=1, reason='non-finite training loss', restored_from_epoch=0, new_lr=0.03)]
    assert any('Divergence guard recovery' in call.args[0] for call in info.call_args_list)
    runner.model_wrapper.close_summary.assert_called_once_with()
    assert runner.model_wrapper.opt.state_dict()['state'][0]['step'].item() == 4


def test_initial_snapshot_and_multiple_optimizer_groups():
    def inspect(runner, epoch):
        if epoch == 1:
            _equal(runner.model.state_dict(), runner.initial['model'])
            assert not runner.model_wrapper.opt.state
            assert [group['lr'] for group in runner.model_wrapper.opt.param_groups] == [0.05, 0.01]

    runner = _runner(failures={(0, 1): 'loss'}, before_epoch=inspect,
                     divergence_guard={'lr_factor': 0.5})
    extra = torch.nn.Parameter(torch.ones(()))
    runner.model_wrapper.opt.add_param_group({'params': [extra], 'lr': 0.02})
    runner.train()
    assert runner.divergence_events[0]['restored_from_epoch'] == -1
    assert runner.divergence_events[0]['new_lr'] == [0.05, 0.01]


@pytest.mark.parametrize('clip_norm', [None, 1.])
def test_nonfinite_gradient_detected_before_step(clip_norm):
    wrapper = _wrapper(divergence_guard={})
    wrapper.trainer_config.grad_clip_norm = clip_norm
    with patch.object(wrapper.opt, 'step') as step:
        with pytest.raises(TrainingDiverged) as error:
            wrapper.run_batch({'kind': 'gradient'}, RunnerPhase.TRAIN, epoch=2, batch_index=4)
    step.assert_not_called()
    assert (error.value.epoch, error.value.batch, error.value.reason) == (2, 4, 'non-finite gradient norm')
    assert wrapper.model.weight.item() == 1.


def test_gradient_divergence_recovers_in_runner():
    runner = _runner(failures={(0, 0): 'gradient'}, divergence_guard={})
    runner.train()
    assert runner.epochs == [0, 1, 2, 3]
    assert runner.divergence_events[0]['reason'] == 'non-finite gradient norm'


@pytest.mark.parametrize('retries', [0, 1, 2])
def test_retries_exhausted(retries):
    runner = _runner(failures={(epoch, 0): 'loss' for epoch in range(4)},
                     divergence_guard={'max_retries': retries})
    with pytest.raises(TrainingDiverged, match=f'max_retries={retries} exhausted') as error:
        runner.train()
    assert error.value.epoch == retries
    assert error.value.batch == 0
    assert len(runner.divergence_events) == retries
    assert runner.epochs == list(range(retries + 1))


def test_scheduler_state_restored_and_min_lr_respected():
    schedulers, saved = [], {}

    def factory(optimizer, options):
        scheduler = PlateauScheduler(optimizer, options)
        schedulers.append(scheduler)
        return scheduler

    def inspect(runner, epoch):
        scheduler = schedulers[0].scheduler
        if epoch == 1:
            saved.update(copy.deepcopy(scheduler.state_dict()))
        if epoch == 2:
            assert scheduler.state_dict() != saved  # plateau reduction at validation 1
        if epoch == 3:
            _equal(scheduler.state_dict(), saved)
            expected = copy.deepcopy(runner.snapshots[0])
            expected['optimizer']['param_groups'][0]['lr'] = 0.08
            _equal(runner.model.state_dict(), expected['model'])
            _equal(runner.model_wrapper.opt.state_dict(), expected['optimizer'])

    runner = _runner(failures={(2, 1): 'loss'}, before_epoch=inspect,
                     divergence_guard={'lr_factor': 0.1},
                     lr_scheduler={'patience': 0, 'factor': 0.5, 'min_lr': 0.08})
    with patch('easy_tpp.runner.training_control.PlateauScheduler', side_effect=factory):
        runner.train()
    assert runner.divergence_events[0]['new_lr'] == 0.08
    assert runner.lr_history == [(0, 0.1), (1, 0.08), (3, 0.08)]


def test_unrelated_runtime_error_propagates_unchanged():
    original = RuntimeError('unrelated failure (including CUDA out of memory)')
    runner = _runner(failures={(1, 1): original}, divergence_guard={})
    with pytest.raises(RuntimeError) as error:
        runner.train()
    assert error.value is original
    assert runner.divergence_events == []


def test_snapshot_only_taken_for_finite_improving_validation():
    runner = _runner(divergence_guard={}, max_epoch=6,
                     scores={0: -5., 1: -4., 2: -4., 3: -6.,
                             4: float('nan'), 5: float('inf')})
    snapshot_epochs = []

    def snapshot(*args):
        snapshot_epochs.append(getattr(runner, 'current_epoch', -1))
        return finite_training_snapshot(*args)

    with patch('easy_tpp.runner.training_control.finite_training_snapshot',
               side_effect=snapshot) as snapshot_mock:
        runner.train()
    assert snapshot_mock.call_count == 3  # Initial state and two improvements.
    assert snapshot_epochs == [-1, 0, 1]
    assert runner.metrics_tracker.episode_best == 1


def test_nonfinite_validation_does_not_replace_finite_snapshot():
    runner = _runner(failures={(2, 0): 'loss'}, scores={0: -1., 1: float('inf'), 3: -2.},
                     divergence_guard={})
    runner.train()
    assert runner.divergence_events[0]['restored_from_epoch'] == 0
    assert runner.metrics_tracker.episode_best == 0


@pytest.mark.parametrize('unit', ['validations', 'epochs'])
def test_recovery_restores_early_stopping_patience(unit):
    # One stalled check at 1, failure at 2: restored best restarts patience at 3.
    runner = _runner(failures={(2, 1): 'loss'}, divergence_guard={}, max_epoch=6,
                     scores={0: -1., 1: -2., 3: -3., 4: -4., 5: -5.},
                     early_stopping_patience=2, early_stopping_unit=unit)
    runner.train()
    assert runner.epochs == [0, 1, 2, 3, 4]


def test_recovery_restores_scheduler_grace():
    # Validation 1 is a new best by a small amount, but triggers an LR reduction.
    # Its saved state includes grace=2; validation 2 consumes one grace check.
    runner = _runner(failures={(3, 0): 'loss'}, divergence_guard={}, max_epoch=8,
                     scores={0: -10., 1: -9.995, 2: -10., 4: -10., 5: -10., 6: -10., 7: -10.},
                     lr_scheduler=dict(patience=0, factor=0.5, threshold=0.01, min_lr=0.05),
                     early_stopping_patience=1, early_stopping_lr_grace=2)
    runner.train()
    assert runner.divergence_events[0]['restored_from_epoch'] == 1
    assert runner.divergence_events[0]['new_lr'] == 0.05
    assert runner.epochs == list(range(7))  # validations 4 and 5 protected, stop at 6


def test_latest_finite_best_and_final_restore_best():
    runner = _runner(failures={(2, 1): 'loss'}, divergence_guard={}, restore_best=True,
                     scores={0: -5., 1: -1., 3: -2.})
    runner.train()
    assert runner.divergence_events[0]['restored_from_epoch'] == 1
    _equal(runner.model.state_dict(), runner.snapshots[1]['model'])


def test_snapshot_deep_copies_and_rejects_nonfinite_state():
    wrapper = _wrapper(divergence_guard={})
    wrapper.run_batch({}, RunnerPhase.TRAIN)
    snapshot = finite_training_snapshot(wrapper.model, wrapper.opt, None)
    original = copy.deepcopy(snapshot)
    wrapper.run_batch({}, RunnerPhase.TRAIN)
    _equal(snapshot, original)
    with torch.no_grad():
        wrapper.model.weight.fill_(float('inf'))
    assert finite_training_snapshot(wrapper.model, wrapper.opt, None) is None
    with torch.no_grad():
        wrapper.model.weight.fill_(1.)
    wrapper.opt.state[wrapper.model.weight]['exp_avg'].fill_(float('nan'))
    assert finite_training_snapshot(wrapper.model, wrapper.opt, None) is None


def test_consecutive_recoveries_compound_lr_reductions():
    runner = _runner(failures={(1, 0): 'loss', (2, 0): 'loss'},
                     divergence_guard={'lr_factor': .5})
    runner.train()
    assert [e['new_lr'] for e in runner.divergence_events] == pytest.approx([.05, .025])


def test_recovery_reduces_scheduler_lowered_lr():
    runner = _runner(failures={(2, 0): 'loss'}, divergence_guard={'lr_factor': .5},
                     lr_scheduler={'patience': 0, 'factor': .5})
    runner.train()
    assert runner.lr_history[1][1] == pytest.approx(.05)
    assert runner.divergence_events[0]['new_lr'] == pytest.approx(.025)


def test_recovery_keeps_fresh_rng():
    import random
    import numpy as np

    draws = []

    def draw(runner, epoch):
        draws.append((torch.rand(()).item(), np.random.random(), random.random()))

    runner = _runner(failures={(1, 0): 'loss', (2, 0): 'loss'},
                     before_epoch=draw, divergence_guard={})
    torch.manual_seed(277)
    np.random.seed(277)
    random.seed(277)
    initial = (torch.get_rng_state(), np.random.get_state(), random.getstate())
    expected = [(torch.rand(()).item(), np.random.random(), random.random()) for _ in range(4)]
    torch.set_rng_state(initial[0])
    np.random.set_state(initial[1])
    random.setstate(initial[2])
    runner.train()
    assert draws == expected
