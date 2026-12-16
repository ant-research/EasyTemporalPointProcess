"""Test-split isolation with no model construction, data files, or tensor operations."""
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import pytest

from easy_tpp.config_factory.model_config import TrainerConfig
from easy_tpp.runner.base_runner import Runner
from easy_tpp.runner.tpp_runner import TPPRunner
from easy_tpp.utils import RunnerPhase


class UntouchableTestLoader:
    def __iter__(self):
        raise AssertionError('Training touched the test split')

    def __bool__(self):
        raise AssertionError('Training inspected the test loader')


def make_runner(option):
    trainer = SimpleNamespace(max_epoch=3, valid_freq=2, restore_best=False)
    if option is not None:
        trainer.evaluate_test_during_training = option
    train, valid = object(), object()
    test = UntouchableTestLoader()

    def run_epoch(loader, phase, **kwargs):
        if loader is test:
            if option is not True:
                list(loader)
            return {'loglike': 1000.}
        assert loader is train or loader is valid
        assert phase == (RunnerPhase.TRAIN if loader is train else RunnerPhase.VALIDATE)
        return {'loglike': -1.}

    runner = SimpleNamespace(
        runner_config=SimpleNamespace(
            trainer_config=trainer,
            data_config=SimpleNamespace(test_dir='test.pkl'),
            base_config=SimpleNamespace(dataset_id='fake', model_id='fake',
                                        specs={'saved_model_dir': 'unused'})),
        _data_loader=SimpleNamespace(train_loader=Mock(return_value=train),
                                     valid_loader=Mock(return_value=valid),
                                     test_loader=Mock(return_value=test)),
        timer=Mock(), model_wrapper=Mock(),
        metrics_tracker=SimpleNamespace(update_best=Mock(return_value=False),
                                        current_best={'loglike': -1.}, episode_best=0),
        run_one_epoch=Mock(side_effect=run_epoch), _save_model=Mock())
    runner._train_model = lambda *args, **kwargs: TPPRunner._train_model(runner, *args, **kwargs)
    return runner, train, valid, test


@pytest.mark.parametrize('option', [None, False, True])
@pytest.mark.parametrize('supplied', [False, True])
def test_training_test_split_opt_in(option, supplied):
    runner, train, valid, test = make_runner(option)
    if option is not True:
        runner._data_loader.test_loader.side_effect = AssertionError('Loaded test split')
    with patch('easy_tpp.runner.tpp_runner.logger.info') as info:
        Runner.train(runner, test_loader=test if supplied else None)
    assert runner._data_loader.test_loader.call_count == int(option is True and not supplied)
    expected = [call(train, RunnerPhase.TRAIN, epoch=0), call(valid, RunnerPhase.VALIDATE)]
    if option is True:
        expected.append(call(test, RunnerPhase.VALIDATE))
    expected.extend([call(train, RunnerPhase.TRAIN, epoch=1),
                     call(train, RunnerPhase.TRAIN, epoch=2), call(valid, RunnerPhase.VALIDATE)])
    if option is True:
        expected.append(call(test, RunnerPhase.VALIDATE))
    assert runner.run_one_epoch.call_args_list == expected
    assert runner.metrics_tracker.update_best.call_args_list == [
        call('loglike', -1., 0), call('loglike', -1., 2)]
    assert sum('(test)' in c.args[0] for c in info.call_args_list) == (2 if option is True else 0)


@pytest.mark.parametrize('option', [None, False])
def test_direct_training_loop_ignores_test_loader_without_opt_in(option):
    runner, train, valid, test = make_runner(option)
    TPPRunner._train_model(runner, train, valid, test_loader=test)
    assert all(c.args[0] is not test for c in runner.run_one_epoch.call_args_list)


def test_opt_in_without_test_split():
    runner, _, _, _ = make_runner(True)
    runner.runner_config.data_config.test_dir = None
    Runner.train(runner)
    runner._data_loader.test_loader.assert_not_called()


def test_explicit_test_evaluation_remains_available():
    runner, _, _, test = make_runner(False)
    runner._evaluate_model = Mock(return_value={'loglike': 2.})
    assert Runner.evaluate(runner, split='test') == {'loglike': 2.}
    runner._data_loader.test_loader.assert_called_once_with()
    runner._evaluate_model.assert_called_once_with(test)


@pytest.mark.parametrize('enabled', [False, True])
def test_option_config_round_trip(enabled):
    assert TrainerConfig().evaluate_test_during_training is False
    config = TrainerConfig.parse_from_yaml_config({'evaluate_test_during_training': enabled})
    assert config.evaluate_test_during_training is enabled
    assert config.get_yaml_config()['evaluate_test_during_training'] is enabled
    assert config.copy().evaluate_test_during_training is enabled


def test_opt_in_test_evaluation_preserves_training_trajectory(tiny_runner):
    import random
    import numpy as np
    import torch

    class RandomLoss(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(()))

        def loss(self):
            return self.weight.square() * (torch.rand(()) + np.random.random() + random.random())

    outcomes = []
    for enabled in (False, True):
        runner, train, valid, test = tiny_runner(evaluate_test_during_training=enabled)
        runner.model = RandomLoss()
        runner.model_wrapper.opt = torch.optim.SGD(runner.model.parameters(), lr=.1)
        trajectory = []

        def epoch(loader, phase, **kwargs):
            loss = runner.model.loss()
            if loader is train:
                runner.model_wrapper.opt.zero_grad()
                loss.backward()
                runner.model_wrapper.opt.step()
                trajectory.append(runner.model.weight.detach().clone())
            return {'loglike': -loss.item()}

        runner.run_one_epoch = epoch
        torch.manual_seed(275)
        np.random.seed(275)
        random.seed(275)
        runner.train(train, valid, test_loader=test)
        outcomes.append((torch.stack(trajectory), torch.rand(()), np.random.random(), random.random()))
    assert torch.equal(outcomes[0][0], outcomes[1][0])
    assert outcomes[0][1:] == outcomes[1][1:]


def test_test_rng_restored_after_evaluation_error():
    import random
    import numpy as np
    import torch
    from easy_tpp.runner.tpp_runner import _preserve_test_rng

    cpu, numpy_state, python_state = torch.get_rng_state(), np.random.get_state(), random.getstate()
    with pytest.raises(RuntimeError, match='test failed'):
        with _preserve_test_rng():
            torch.rand(())
            np.random.random()
            random.random()
            raise RuntimeError('test failed')
    assert torch.equal(torch.get_rng_state(), cpu)
    actual = np.random.get_state()
    assert actual[0] == numpy_state[0] and np.array_equal(actual[1], numpy_state[1])
    assert actual[2:] == numpy_state[2:]
    assert random.getstate() == python_state


def test_test_rng_preserves_initialized_cuda_state_without_gpu(monkeypatch):
    import torch
    from easy_tpp.runner.tpp_runner import _preserve_test_rng

    cuda_state = [torch.tensor([1, 2], dtype=torch.uint8)]
    get_state = Mock(return_value=cuda_state)
    set_state = Mock()
    monkeypatch.setattr(torch.cuda, 'is_initialized', lambda: True)
    monkeypatch.setattr(torch.cuda, 'get_rng_state_all', get_state)
    monkeypatch.setattr(torch.cuda, 'set_rng_state_all', set_state)
    with _preserve_test_rng():
        pass
    get_state.assert_called_once_with()
    set_state.assert_called_once_with(cuda_state)
