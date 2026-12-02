"""Training budget checks without model construction or data loading."""
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from easy_tpp.runner.tpp_runner import TPPRunner
from easy_tpp.utils import RunnerPhase


@pytest.mark.parametrize('patience,valid_freq,expected_epochs', [
    (2, 1, 5),  # Improvement at epoch 2 resets the counter; ties do not improve.
    (2, 2, 9),  # Patience counts validations, rather than training epochs.
    (None, 1, 12),
])
def test_early_stopping(patience, valid_freq, expected_epochs):
    validation_values = iter([-5., -6., -4., -4., -7.] + [-8.] * 12)
    tracker = SimpleNamespace(current_best={'loglike': float('-inf')}, episode_best=None)

    def update_best(metric, value, epoch):
        if value > tracker.current_best[metric]:
            tracker.current_best[metric] = value
            tracker.episode_best = epoch
            return True
        return False

    tracker.update_best = Mock(side_effect=update_best)
    train_loader, valid_loader = object(), object()

    def run_one_epoch(loader, phase):
        if loader is train_loader:
            assert phase == RunnerPhase.TRAIN
            return {'loglike': -10.}
        assert loader is valid_loader
        assert phase == RunnerPhase.VALIDATE
        return {'loglike': next(validation_values)}

    runner = SimpleNamespace(
        runner_config=SimpleNamespace(
            trainer_config=SimpleNamespace(max_epoch=12, valid_freq=valid_freq,
                                           early_stopping_patience=patience),
            base_config=SimpleNamespace(specs={'saved_model_dir': 'unused'})),
        model_wrapper=Mock(), metrics_tracker=tracker,
        run_one_epoch=Mock(side_effect=run_one_epoch), _save_model=Mock())
    with patch('easy_tpp.runner.tpp_runner.logger.info') as info:
        TPPRunner._train_model(runner, train_loader, valid_loader)
    training_calls = [call for call in runner.run_one_epoch.call_args_list
                      if call.args[0] is train_loader]
    assert len(training_calls) == expected_epochs
    assert runner._save_model.call_count == 2
    runner.model_wrapper.close_summary.assert_called_once_with()
    stop_messages = [call.args[0] for call in info.call_args_list
                     if 'Early stopping' in call.args[0]]
    if patience is None:
        assert not stop_messages
    else:
        assert len(stop_messages) == 1
        assert f'epoch {expected_epochs - 1}' in stop_messages[0]
