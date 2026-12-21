"""Training budget checks without model construction or data loading."""
import math
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from easy_tpp.runner.tpp_runner import TPPRunner
from easy_tpp.utils import RunnerPhase


@pytest.mark.parametrize('patience,valid_freq,expected_epochs,validation_values,expected_saves', [
    (2, 1, 5, [-5., -6., -4., -4., -7.], 2),  # Improvement resets patience.
    (2, 2, 9, [-5., -6., -4., -4., -7.], 2),
    (2, 2, 5, [-5., -5., -5.], 1),  # Baseline at epoch 0, then 4 epochs without improvement.
    (None, 1, 12, [-5., -6., -4., -4., -7.], 2),
])
def test_early_stopping(patience, valid_freq, expected_epochs, validation_values, expected_saves):
    _run_early_stopping(patience, valid_freq, expected_epochs, validation_values, expected_saves)


@pytest.mark.parametrize('patience,valid_freq,expected_epochs,validation_values,expected_saves', [
    (4, 2, 5, [-5., -5., -5.], 1),  # Validations at 0, 2, 4: 4 epochs stalled at epoch 4.
    (3, 2, 5, [-5., -5., -5.], 1),  # Checked only at validation points: epoch 4, not 3.
    (1, 2, 3, [-5., -5., -5.], 1),
    (4, 2, 9, [-5., -6., -4., -4., -7.], 2),  # Best at epoch 4, stalled 4 epochs at epoch 8.
    (None, 2, 12, [-5., -5., -5.], 1),
])
def test_early_stopping_epochs_unit(patience, valid_freq, expected_epochs, validation_values,
                                    expected_saves):
    _run_early_stopping(patience, valid_freq, expected_epochs, validation_values, expected_saves,
                        unit='epochs')


def _run_early_stopping(patience, valid_freq, expected_epochs, validation_values, expected_saves,
                        unit=None):
    validation_values = iter(validation_values + [-8.] * 12)
    tracker = SimpleNamespace(current_best={'loglike': float('-inf')}, episode_best=None)

    def update_best(metric, value, epoch):
        if value > tracker.current_best[metric]:
            tracker.current_best[metric] = value
            tracker.episode_best = epoch
            return True
        return False

    tracker.update_best = Mock(side_effect=update_best)
    train_loader, valid_loader = object(), object()

    def run_one_epoch(loader, phase, epoch=None):
        if loader is train_loader:
            assert phase == RunnerPhase.TRAIN
            assert epoch is not None
            return {'loglike': -10.}
        assert loader is valid_loader
        assert phase == RunnerPhase.VALIDATE
        return {'loglike': next(validation_values)}

    runner = SimpleNamespace(
        runner_config=SimpleNamespace(
            trainer_config=SimpleNamespace(max_epoch=12, valid_freq=valid_freq,
                                           early_stopping_patience=patience,
                                           **({} if unit is None else {'early_stopping_unit': unit})),
            base_config=SimpleNamespace(specs={'saved_model_dir': 'unused'})),
        model=torch.nn.Linear(1, 1), model_wrapper=Mock(), metrics_tracker=tracker,
        run_one_epoch=Mock(side_effect=run_one_epoch), _save_model=Mock())
    with patch('easy_tpp.runner.tpp_runner.logger.info') as info:
        TPPRunner._train_model(runner, train_loader, valid_loader)
    training_calls = [call for call in runner.run_one_epoch.call_args_list
                      if call.args[0] is train_loader]
    assert len(training_calls) == expected_epochs
    assert [call.kwargs['epoch'] for call in training_calls] == list(range(expected_epochs))
    assert runner._save_model.call_count == expected_saves
    runner.model_wrapper.close_summary.assert_called_once_with()
    stop_messages = [call.args[0] for call in info.call_args_list
                     if 'Early stopping' in call.args[0]]
    if patience is None:
        assert not stop_messages
    else:
        assert len(stop_messages) == 1
        assert f'epoch {expected_epochs - 1}' in stop_messages[0]
        if unit == 'epochs':
            assert f'patience {patience} epochs' in stop_messages[0]
        else:
            assert f'{patience} consecutive validations' in stop_messages[0]
            assert f'{valid_freq * patience} epochs since the last improvement' in stop_messages[0]


def test_early_stopping_unit_validation():
    from easy_tpp.config_factory.schema import TrainerConfig
    assert TrainerConfig().early_stopping_unit == 'validations'
    assert TrainerConfig(early_stopping_unit='epochs').early_stopping_unit == 'epochs'
    with pytest.raises(ValueError, match='early_stopping_unit'):
        TrainerConfig(early_stopping_unit='batches')


@pytest.mark.parametrize('clip_norm', [None, 1.0])
@pytest.mark.parametrize('phase', [RunnerPhase.TRAIN, RunnerPhase.VALIDATE])
@pytest.mark.parametrize('use_torch', [True, False])
def test_epoch_gradient_norm_metrics_and_batch_context(clip_norm, phase, use_torch):
    wrapper = SimpleNamespace(last_grad_norm=None)

    def run_batch(batch, phase, **context):
        wrapper.last_grad_norm = batch['norm']
        return 4., 2, (None, None), (None, None), (None,)

    wrapper.run_batch = Mock(side_effect=run_batch)
    runner = SimpleNamespace(
        use_torch=use_torch,
        runner_config=SimpleNamespace(
            trainer_config=SimpleNamespace(grad_clip_norm=clip_norm),
            data_config=SimpleNamespace(data_specs=SimpleNamespace(pad_token_id=0))),
        model_wrapper=wrapper)
    with patch('easy_tpp.runner.tpp_runner.logger.info') as info:
        first = TPPRunner.run_one_epoch(runner, [{'norm': 3.}, {'norm': 7.}, {'norm': 2.}],
                                       phase, epoch=4)
        second = TPPRunner.run_one_epoch(runner, [{'norm': 1.}], phase, epoch=5)
    assert first['loglike'] == second['loglike'] == -2.
    assert first['num_events'] == 6
    assert second['num_events'] == 2
    if use_torch and phase == RunnerPhase.TRAIN and clip_norm is not None:
        assert first['grad_norm_max'] == 7.
        assert second['grad_norm_max'] == 1.  # Reset at each epoch.
        messages = [call.args[0] for call in info.call_args_list]
        assert any('Epoch 4' in message and 'grad_norm_max=7' in message for message in messages)
        assert any('Epoch 5' in message and 'grad_norm_max=1' in message for message in messages)
    else:
        assert 'grad_norm_max' not in first
        assert 'grad_norm_max' not in second
        info.assert_not_called()
    calls = wrapper.run_batch.call_args_list
    for call, epoch, batch_index in zip(calls, [4, 4, 4, 5], [0, 1, 2, 0]):
        expected = {'phase': phase}
        if use_torch and phase == RunnerPhase.TRAIN:
            expected.update(epoch=epoch, batch_index=batch_index)
        assert call.kwargs == expected


@pytest.mark.parametrize('restore_best, kept', [(True, 1.), (False, 4.)])
def test_train_restores_the_best_validation_weights(restore_best, kept):
    """#231: after training, the model in memory holds the weights of the best validation epoch (here epoch 1 of
    5), matching the saved checkpoint; restore_best=False keeps the last epoch."""
    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.zero_()
    valid = iter([-5., -1., -3., -4., -6.])
    tracker = SimpleNamespace(current_best={'loglike': float('-inf')}, episode_best=None)

    def update_best(metric, value, epoch):
        if value > tracker.current_best[metric]:
            tracker.current_best[metric], tracker.episode_best = value, epoch
            return True
        return False
    tracker.update_best = update_best
    train_loader, valid_loader = object(), object()

    def run_one_epoch(loader, phase, epoch=None):
        if loader is train_loader:
            with torch.no_grad():
                model.weight.fill_(float(epoch))  # the weight records the epoch
            return {'loglike': -10.}
        return {'loglike': next(valid)}

    runner = SimpleNamespace(
        runner_config=SimpleNamespace(
            trainer_config=SimpleNamespace(max_epoch=5, valid_freq=1, early_stopping_patience=None,
                                           restore_best=restore_best),
            base_config=SimpleNamespace(specs={'saved_model_dir': 'unused'})),
        model=model, model_wrapper=Mock(), metrics_tracker=tracker, run_one_epoch=run_one_epoch,
        _save_model=Mock())
    TPPRunner._train_model(runner, train_loader, valid_loader)
    assert model.weight.item() == kept


def test_restore_best_defaults_to_true():
    from easy_tpp.config_factory.schema import TrainerConfig
    assert TrainerConfig().restore_best is True

@pytest.mark.parametrize('rescale, scale, expected', [(False, 10., -2.), (True, 10., -2. - math.log(10.)),
                                                      (True, None, -2.), (True, 1., -2.)])
def test_loglike_is_reported_in_original_time_units(rescale, scale, expected):
    """#232: with rescale_time, the log-likelihood per event is converted to original time units."""
    wrapper = SimpleNamespace(run_batch=Mock(return_value=(4., 2, (None, None), (None, None), (None,))))
    runner = SimpleNamespace(
        use_torch=True,
        runner_config=SimpleNamespace(trainer_config=SimpleNamespace(grad_clip_norm=None),
                                      data_config=SimpleNamespace(data_specs=SimpleNamespace(pad_token_id=0))),
        model_wrapper=wrapper, _data_loader=SimpleNamespace(rescale_time=rescale, time_scale=scale))
    result = TPPRunner.run_one_epoch(runner, [{}], RunnerPhase.VALIDATE)
    assert result['loglike'] == pytest.approx(expected)
    assert ('loglike_rescaled' in result) == (expected != -2.)


def _run_selection_metric(selection_metric, validation_metrics, *, guard=False, restore_best=True):
    """Script validation dictionaries; each training weight records its epoch."""
    from easy_tpp.utils.metrics import MetricsTracker

    model = torch.nn.Linear(1, 1, bias=False)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    validations = iter(validation_metrics)
    train_loader, valid_loader = object(), object()

    def run_one_epoch(loader, phase, epoch=None):
        if loader is train_loader:
            assert phase == RunnerPhase.TRAIN
            with torch.no_grad():
                model.weight.fill_(float(epoch))
            return {'loglike': -10.}
        assert loader is valid_loader and phase == RunnerPhase.VALIDATE
        return next(validations)

    saved_epochs = []
    runner = SimpleNamespace(
        runner_config=SimpleNamespace(
            trainer_config=SimpleNamespace(
                max_epoch=len(validation_metrics), valid_freq=1, early_stopping_patience=2,
                selection_metric=selection_metric, metrics=[selection_metric],
                divergence_guard={} if guard else None, restore_best=restore_best),
            base_config=SimpleNamespace(specs={'saved_model_dir': 'unused'})),
        model=model, model_wrapper=Mock(opt=optimizer), metrics_tracker=MetricsTracker(),
        run_one_epoch=Mock(side_effect=run_one_epoch),
        _save_model=Mock(side_effect=lambda path: saved_epochs.append(model.weight.item())))
    with patch('easy_tpp.runner.tpp_runner.logger.info') as info:
        TPPRunner._train_model(runner, train_loader, valid_loader)
    return runner, saved_epochs, [call.args[0] for call in info.call_args_list]


@pytest.mark.parametrize('guard', [False, True])
@pytest.mark.parametrize('restore_best', [False, True])
def test_selection_metric_minimizes_rmse(guard, restore_best):
    metrics = [dict(loglike=ll, rmse=rmse) for ll, rmse in
               [(-5., 4.), (-4., 5.), (-6., 3.), (-3., 3.), (-2., 6.), (-1., 1.)]]
    runner, saves, messages = _run_selection_metric('rmse', metrics, guard=guard,
                                                   restore_best=restore_best)
    assert saves == [0., 2.]
    assert runner.metrics_tracker.episode_best == 2
    assert runner.model.weight.item() == (2. if restore_best else 4.)
    report = runner.run_report
    assert report['best_epoch'] == 2
    assert report['best_valid_loglike'] == -6.
    assert report['selection_metric'] == 'rmse'
    assert report['best_valid_selection'] == 3.
    assert report['epochs_run'] == 5
    assert report['stop_reason'] == 'early_stopping'
    assert any('Early stopping at epoch 4: validation rmse' in message for message in messages)
    assert any('current best rmse on valid set is 3.0000' in message for message in messages)


@pytest.mark.parametrize('guard', [False, True])
def test_selection_metric_maximizes_object_mrr_and_skips_nonfinite(guard):
    metrics = [dict(loglike=-10. + epoch, **({} if value is None else {'object_mrr': value}))
               for epoch, value in enumerate([0.2, float('nan'), 0.4, float('inf'), None, 0.9])]
    runner, saves, _ = _run_selection_metric('object_mrr', metrics, guard=guard)
    assert saves == [0., 2.]
    assert runner.metrics_tracker.episode_best == 2
    assert runner.model.weight.item() == 2.
    assert runner.run_report['best_epoch'] == 2
    assert runner.run_report['best_valid_loglike'] == -8.
    assert runner.run_report['selection_metric'] == 'object_mrr'
    assert runner.run_report['best_valid_selection'] == 0.4
    assert runner.run_report['epochs_run'] == 5
    assert runner.run_report['stop_reason'] == 'early_stopping'


def test_selection_metric_guard_still_requires_finite_loglike():
    runner, saves, _ = _run_selection_metric('rmse', [
        {'loglike': -5., 'rmse': 4.},
        {'loglike': float('nan'), 'rmse': 2.},
        {'loglike': -6., 'rmse': 3.},
    ], guard=True)
    assert saves == [0., 2.]
    assert runner.run_report['best_epoch'] == 2
    assert runner.run_report['best_valid_selection'] == 3.


@pytest.mark.parametrize('schema_class', [True, False])
def test_selection_metric_config_validation(schema_class):
    if schema_class:
        from easy_tpp.config_factory.schema import TrainerConfig
    else:
        from easy_tpp.config_factory.model_config import TrainerConfig
    assert TrainerConfig().selection_metric == 'loglike'
    assert TrainerConfig(selection_metric='rmse', metrics=['rmse']).selection_metric == 'rmse'
    for metrics in (None, [], ['acc']):
        with pytest.raises(ValueError, match='selection_metric.*metrics'):
            TrainerConfig(selection_metric='rmse', metrics=metrics)
    for value in (None, 1, True, ['rmse']):
        with pytest.raises(ValueError, match='selection_metric'):
            TrainerConfig(selection_metric=value)


def test_selection_metric_unknown_registry_name():
    from easy_tpp.utils.metrics import MetricsHelper
    with pytest.raises(ValueError, match='selection_metric.*not registered.*registered metrics:') as error:
        _run_selection_metric('unknown_selection_metric', [{'loglike': -1.}])
    for name in MetricsHelper.get_registered_metric_names():
        assert repr(name) in str(error.value)


@pytest.mark.parametrize('maximize', [True, False])
def test_metrics_tracker_selection_direction_and_nonfinite(maximize):
    from easy_tpp.utils.metrics import MetricsTracker

    tracker = MetricsTracker()
    distance = tracker.current_best['distance']
    for value in (None, float('nan'), float('inf'), float('-inf')):
        assert not tracker.update_best('custom', value, 0, maximize=maximize)
    assert tracker.episode_best == 'NeverUpdated'
    assert tracker.current_best['custom'] == (float('-inf') if maximize else float('inf'))
    assert tracker.update_best('custom', 2., 1, maximize=maximize)
    assert not tracker.update_best('custom', 2., 2, maximize=maximize)
    assert tracker.update_best('custom', 3. if maximize else 1., 3, maximize=maximize)
    assert tracker.episode_best == 3
    assert tracker.current_best['distance'] == distance


def test_selection_metric_report_without_an_improvement():
    runner, saves, _ = _run_selection_metric('rmse', [
        {'loglike': -5.}, {'loglike': -4., 'rmse': float('nan')},
    ])
    assert not saves
    assert runner.run_report['best_epoch'] is None
    assert runner.run_report['best_valid_selection'] is None
