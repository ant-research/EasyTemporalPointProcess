"""Offline CPU checks for opt-in validation-driven learning-rate scheduling."""
from types import SimpleNamespace
from unittest.mock import Mock, patch

from omegaconf import OmegaConf
import pytest
import torch

from easy_tpp.config_factory.model_config import TrainerConfig
from easy_tpp.config_factory.schema import plateau_options
from easy_tpp.runner.tpp_runner import TPPRunner
from easy_tpp.runner.training_control import PlateauScheduler
from easy_tpp.utils import RunnerPhase


def test_config_roundtrip_and_defaults():
    assert TrainerConfig().lr_scheduler is None
    assert TrainerConfig().early_stopping_lr_grace == 5
    options = dict(name='plateau', factor=0.3, patience=5, threshold=1.e-3,
                   threshold_mode='abs', min_lr=1.e-6)
    assert plateau_options({}) == options
    for supplied in ({}, {'name': 'plateau'}, options):
        config = TrainerConfig(lr_scheduler=supplied, early_stopping_lr_grace=3)
        yaml = OmegaConf.to_yaml(OmegaConf.create(config.get_yaml_config()))
        parsed = TrainerConfig.parse_from_yaml_config(OmegaConf.create(yaml))
        assert parsed.get_yaml_config() == config.get_yaml_config()
        assert parsed.copy().get_yaml_config() == config.get_yaml_config()
        assert plateau_options(parsed.lr_scheduler) == options


@pytest.mark.parametrize('key,value', [
    ('name', 'cosine'), ('factor', 0), ('factor', 1), ('factor', -0.1),
    ('patience', -1), ('patience', 1.5), ('threshold', -1),
    ('threshold_mode', 'invalid'), ('min_lr', -1), ('unknown', 1),
])
def test_invalid_scheduler_options(key, value):
    with pytest.raises(ValueError, match=f'lr_scheduler.*{key}'):
        TrainerConfig(lr_scheduler={key: value})


def test_invalid_scheduler_mapping_and_grace():
    with pytest.raises(ValueError, match='lr_scheduler'):
        TrainerConfig(lr_scheduler='plateau')
    with pytest.raises(ValueError, match='early_stopping_lr_grace'):
        TrainerConfig(lr_scheduler={}, early_stopping_lr_grace=-1)
    # This setting has no effect without the scheduler.
    TrainerConfig(early_stopping_lr_grace=-1)


def _run(scores, **options):
    """Script validations while a deterministic SGD step updates one CPU weight."""
    trainer = SimpleNamespace(max_epoch=12, valid_freq=1, early_stopping_patience=2,
                              early_stopping_unit='validations', restore_best=False)
    vars(trainer).update(options)
    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.zero_()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    wrapper = SimpleNamespace(opt=optimizer, write_summary=Mock(), close_summary=Mock())
    tracker = SimpleNamespace(current_best={'loglike': float('-inf')}, episode_best=None)

    def update_best(metric, value, epoch):
        if value > tracker.current_best[metric]:
            tracker.current_best[metric], tracker.episode_best = value, epoch
            return True
        return False

    tracker.update_best = update_best
    train_loader, valid_loader = object(), object()
    scores = iter(scores)

    def run_one_epoch(loader, phase, epoch=None):
        if loader is train_loader:
            assert phase == RunnerPhase.TRAIN
            optimizer.zero_grad()
            model.weight.grad = torch.ones_like(model.weight)
            optimizer.step()
            return {'loglike': -20.}
        assert loader is valid_loader and phase == RunnerPhase.VALIDATE
        return {'loglike': next(scores)}

    runner = SimpleNamespace(
        use_torch=True, model=model, model_wrapper=wrapper, metrics_tracker=tracker,
        runner_config=SimpleNamespace(
            trainer_config=trainer,
            base_config=SimpleNamespace(specs={'saved_model_dir': 'unused'})),
        run_one_epoch=Mock(side_effect=run_one_epoch), _save_model=Mock())
    with patch('easy_tpp.runner.tpp_runner.logger.info') as info:
        TPPRunner._train_model(runner, train_loader, valid_loader)
    runner.messages = [call.args[0] for call in info.call_args_list]
    runner.epochs = [call.kwargs['epoch'] for call in runner.run_one_epoch.call_args_list
                     if call.args[0] is train_loader]
    return runner


@pytest.mark.parametrize('restore_best', [False, True])
@pytest.mark.parametrize('unit', ['validations', 'epochs'])
def test_disabled_is_identical(restore_best, unit):
    options = dict(restore_best=restore_best, early_stopping_unit=unit, valid_freq=2)
    with patch('easy_tpp.runner.training_control.PlateauScheduler') as scheduler:
        omitted = _run([-10., -9., -9., -9.], **options)
        disabled = _run([-10., -9., -9., -9.], lr_scheduler=None, **options)
    scheduler.assert_not_called()
    assert omitted.epochs == disabled.epochs
    assert len(omitted.epochs) == (7 if unit == 'validations' else 5)
    assert torch.equal(omitted.model.weight, disabled.model.weight)
    expected_weight = -0.3 if restore_best else -0.1 * len(omitted.epochs)
    assert omitted.model.weight.item() == pytest.approx(expected_weight)
    assert omitted.messages == disabled.messages
    assert (omitted.model_wrapper.write_summary.call_args_list
            == disabled.model_wrapper.write_summary.call_args_list)
    assert not hasattr(omitted, 'lr_history') and not hasattr(disabled, 'lr_history')
    assert not any('lr=' in message or 'Learning rate reduced' in message for message in disabled.messages)


def test_negative_loglike_is_maximised_and_history_logged():
    runner = _run([-10., -9., -9., -9.], max_epoch=4, early_stopping_patience=None,
                  lr_scheduler=dict(patience=1, factor=0.5))
    assert runner.lr_history == [(0, 0.1), (1, 0.1), (2, 0.1), (3, 0.05)]
    assert runner.metrics_tracker.episode_best == 1
    reductions = [message for message in runner.messages if 'Learning rate reduced' in message]
    assert len(reductions) == 1 and 'epoch 3' in reductions[0]
    valid_messages = [message for message in runner.messages if '(valid)' in message]
    assert len(valid_messages) == 4 and all('lr=' in message for message in valid_messages)


def test_empty_mapping_enables_scheduler_with_defaults():
    runner = _run([-10.] * 7, max_epoch=7, early_stopping_patience=None, lr_scheduler={})
    assert runner.lr_history[:6] == [(epoch, 0.1) for epoch in range(6)]
    assert runner.lr_history[6] == (6, 0.03)


def test_scheduler_threshold_does_not_change_best_tracking():
    runner = _run([-10., -9.995], max_epoch=2, early_stopping_patience=None,
                  lr_scheduler=dict(patience=0, factor=0.5, threshold=0.01))
    assert runner.lr_history == [(0, 0.1), (1, 0.05)]
    assert runner.metrics_tracker.episode_best == 1
    assert runner._save_model.call_count == 2


def test_usual_patience_applies_before_any_reduction():
    runner = _run([-10.] * 3, early_stopping_patience=2, lr_scheduler={})
    assert runner.epochs == [0, 1, 2]
    assert runner.lr_history == [(0, 0.1), (1, 0.1), (2, 0.1)]


@pytest.mark.parametrize('unit', ['validations', 'epochs'])
@pytest.mark.parametrize('restore_best', [False, True])
def test_reduction_then_grace_then_stop(unit, restore_best):
    runner = _run([-10.] * 12, early_stopping_patience=1, early_stopping_unit=unit,
                  restore_best=restore_best, early_stopping_lr_grace=2,
                  lr_scheduler=dict(patience=0, factor=0.5, min_lr=0.05))
    # Reduction at 1; validations 2 and 3 are protected; stop at 4.
    assert runner.epochs == list(range(5))
    assert runner.lr_history == [(0, 0.1)] + [(epoch, 0.05) for epoch in range(1, 5)]
    assert runner.metrics_tracker.episode_best == 0
    assert runner._save_model.call_count == 1
    assert runner.model.weight.item() == pytest.approx(-0.1 if restore_best else -0.35)
    assert any('Early stopping at epoch 4' in message for message in runner.messages)


def test_each_actual_reduction_resets_grace():
    runner = _run([-10.] * 12, early_stopping_patience=1, early_stopping_lr_grace=2,
                  lr_scheduler=dict(patience=0, factor=0.5, min_lr=0.025))
    # Reductions at 1 and 2; protect 3 and 4, then stop at 5.
    assert runner.epochs == list(range(6))
    assert runner.lr_history == [(0, 0.1), (1, 0.05)] + [(i, 0.025) for i in range(2, 6)]


def test_already_at_min_lr_uses_usual_patience():
    runner = _run([-10.] * 12, early_stopping_patience=2,
                  lr_scheduler=dict(patience=0, factor=0.5, min_lr=0.1))
    assert runner.epochs == [0, 1, 2]
    assert runner.lr_history == [(0, 0.1), (1, 0.1), (2, 0.1)]
    assert not any('Learning rate reduced' in message for message in runner.messages)


def test_valid_freq_steps_and_grace_count_validations_only():
    runner = _run([-10.] * 12, valid_freq=2, early_stopping_patience=1,
                  early_stopping_lr_grace=2,
                  lr_scheduler=dict(patience=0, factor=0.5, min_lr=0.05))
    assert runner.epochs == list(range(9))
    assert runner.lr_history == [(0, 0.1), (2, 0.05), (4, 0.05), (6, 0.05), (8, 0.05)]


@pytest.mark.parametrize('grace', [0, 5])
def test_grace_does_not_extend_max_epoch(grace):
    runner = _run([-10.] * 3, max_epoch=3, early_stopping_patience=1,
                  early_stopping_lr_grace=grace,
                  lr_scheduler=dict(patience=0, factor=0.5))
    assert runner.epochs == [0, 1, 2]


def test_scheduler_reports_all_groups_and_respects_floor():
    first = torch.nn.Parameter(torch.zeros(1))
    second = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.SGD([{'params': [first], 'lr': 0.1},
                                 {'params': [second], 'lr': 0.02}])
    scheduler = PlateauScheduler(optimizer, dict(patience=0, factor=0.5, min_lr=0.01))
    assert scheduler.step(-10.) == (False, [0.1, 0.02])
    assert scheduler.step(-9.) == (False, [0.1, 0.02])
    assert scheduler.step(-9.) == (True, [0.05, 0.01])
    for _ in range(10):
        scheduler.step(-9.)
    assert scheduler.step(-9.) == (False, [0.01, 0.01])
