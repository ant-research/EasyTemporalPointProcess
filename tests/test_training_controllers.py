"""Validation-only controller actions with a tiny CPU runner."""
from unittest.mock import patch

import pytest
import torch

from easy_tpp.runner.training_control import Action, TrainingController
from easy_tpp.utils import RunnerPhase
from test_run_report import tiny_runner  # shared local pytest fixture


class Callback(TrainingController):
    def __init__(self, callback):
        self.callback = callback
        self.states = []

    def on_validation_end(self, state):
        self.states.append(state)
        return self.callback(state)


def test_set_lr_runs_after_scheduler(tiny_runner):
    runner, train, valid, _ = tiny_runner(lr_scheduler={'patience': 0, 'factor': .5})
    controller = Callback(lambda s: Action.set_lr(.007) if s['epoch'] == 2 else Action())
    runner.train(train, valid, controllers=[controller])
    assert controller.states[2]['lr'] == pytest.approx(.05)
    assert controller.states[3]['lr'] == pytest.approx(.0035)
    assert runner.model_wrapper.opt.param_groups[0]['lr'] == pytest.approx(.0035)
    event, = runner.run_report['controller_actions']
    assert event['kind'] == 'set_lr' and event['value'] == .007 and event['epoch'] == 2


def test_stop_precedes_early_stopping(tiny_runner):
    runner, train, valid, _ = tiny_runner(early_stopping_patience=1)
    runner.add_controller(Callback(lambda s: Action.stop('budget') if s['epoch'] == 2 else Action()))
    runner.train(train, valid)
    assert runner.run_report['stop_reason'] == 'controller'
    assert runner.run_report['epochs_run'] == 3
    assert runner.run_report['controller_actions'][0]['reason'] == 'budget'


def test_restore_best_weights_and_optimizer(tiny_runner):
    runner, train, valid, _ = tiny_runner()

    original = runner.run_one_epoch

    def epoch(loader, phase, **kwargs):
        metrics = original(loader, phase, **kwargs)
        if phase == RunnerPhase.TRAIN:
            runner.model_wrapper.opt.state[runner.model.weight]['momentum_buffer'] = torch.full_like(
                runner.model.weight, kwargs['epoch'] + 1.)
        return metrics

    runner.run_one_epoch = epoch

    def action(state):
        if state['epoch'] == 2:
            return Action.set_lr(.002)
        if state['epoch'] == 3:
            return Action.restore_best()
        return Action()

    runner.train(train, valid, controllers=[Callback(action)])
    assert runner.model.weight.item() == 2.  # best validation was at epoch 1
    assert runner.model_wrapper.opt.param_groups[0]['lr'] == .1
    assert runner.model_wrapper.opt.state[runner.model.weight]['momentum_buffer'].item() == 2.
    assert [a['kind'] for a in runner.run_report['controller_actions']] == ['set_lr', 'restore_best']
    assert runner.run_report['controller_actions'][-1]['restored'] is True


def test_snapshot_is_detached_readonly_and_excludes_test_metrics(tiny_runner):
    runner, train, valid, test = tiny_runner(evaluate_test_during_training=True)

    def inspect(state):
        assert 'test_during_training' not in state['report']
        assert all(set(r) == {'epoch', 'train', 'valid'} for r in state['report']['records'])
        assert state['validation_metrics']['loglike'] != 999.
        with pytest.raises(TypeError):
            state['epoch'] = 99
        with pytest.raises(TypeError):
            state['validation_metrics']['loglike'] = 999.
        with pytest.raises(TypeError):
            state['report']['records'][0]['valid']['loglike'] = 999.
        return Action()

    controller = Callback(inspect)
    runner.train(train, valid, test_loader=test, controllers=[controller])
    assert len(controller.states[0]['report']['records']) == 1
    assert len(runner.run_report['test_during_training']) == 4


def test_default_and_continue_preserve_training(tiny_runner):
    outcomes = []
    for controllers in (None, [], [TrainingController()]):
        runner, train, valid, _ = tiny_runner()
        with patch('easy_tpp.runner.tpp_runner.logger.info') as log:
            runner.train(train, valid, controllers=controllers)
        # Outer timing log varies; all epoch log messages must remain identical.
        messages = [call.args[0] for call in log.call_args_list if not call.args[0].startswith('End ')]
        outcomes.append((runner.trace, runner.model.weight.item(), runner._save_model.call_args_list,
                         runner.model_wrapper.write_summary.call_args_list, messages))
        assert runner.run_report['controller_actions'] == []
        assert runner.model_wrapper.opt.param_groups[0]['lr'] == .1
    assert outcomes[0] == outcomes[1] == outcomes[2]
    assert outcomes[0][1] == 4.
    assert len(outcomes[0][2]) == 2


@pytest.mark.parametrize('value', [0., -1., float('inf'), float('nan')])
def test_invalid_lr(value):
    with pytest.raises(ValueError, match='positive finite'):
        Action.set_lr(value)


def test_controller_order_and_stop_skips_later_controllers(tiny_runner):
    runner, train, valid, _ = tiny_runner()
    first = Callback(lambda state: Action.set_lr(.02))
    second = Callback(lambda state: Action.stop('done'))
    skipped = Callback(lambda state: Action())
    runner.add_controller(first)
    runner.train(train, valid, controllers=[second, skipped])
    assert second.states[0]['lr'] == .02
    assert len(first.states) == len(second.states) == 1
    assert not skipped.states
    assert [a['kind'] for a in runner.run_report['controller_actions']] == ['set_lr', 'stop']
