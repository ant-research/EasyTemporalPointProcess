import pickle

import pytest
import torch

from easy_tpp.config_factory import BaseConfig, DataConfig, DataSpecConfig, ModelConfig, RunnerConfig
from easy_tpp.config_factory.model_config import TrainerConfig
from easy_tpp.runner import Runner


def tiny_runner_config(tmp_path):
    path = tmp_path / 'events.pkl'
    sequences = [[{'time_since_start': 0., 'time_since_last_event': 0., 'type_event': 0},
                  {'time_since_start': 1., 'time_since_last_event': 1., 'type_event': 1},
                  {'time_since_start': 2.5, 'time_since_last_event': 1.5, 'type_event': 0}]] * 3
    with path.open('wb') as stream:
        pickle.dump({'dim_process': 2, 'train': sequences, 'dev': sequences, 'test': sequences}, stream)
    return RunnerConfig(
        BaseConfig(stage='train', backend='torch', dataset_id='tiny', runner_id='std_tpp',
                   model_id='NHP', exp_id='regression', base_dir=str(tmp_path / 'output')),
        ModelConfig(hidden_size=4, loss_integral_num_sample_per_step=2),
        DataConfig(str(path), str(path), str(path), 'pkl',
                   DataSpecConfig(num_event_types=2, pad_token_id=2)),
        TrainerConfig(batch_size=2, max_epoch=1, gpu=-1, seed=1))


def test_evaluate_without_thinning_returns_metrics(tmp_path):
    runner = Runner.build_from_config(tiny_runner_config(tmp_path))
    metrics = runner.evaluate()
    assert isinstance(metrics, dict)
    assert 'loglike' in metrics
    assert 'rmse' not in metrics


@pytest.mark.parametrize('metric_names', [[], None, ['loglike']])
def test_validation_without_prediction_metrics_skips_prediction(tmp_path, monkeypatch, metric_names):
    config = tiny_runner_config(tmp_path)
    config.trainer_config.metrics = metric_names
    runner = Runner.build_from_config(config)
    monkeypatch.setattr(runner.model, 'event_sampler', torch.nn.Identity())

    def unexpected_prediction(**batch):
        raise AssertionError('Validation must skip prediction without prediction metrics')

    monkeypatch.setattr(runner.model, 'predict_one_step_at_every_event', unexpected_prediction)

    metrics = runner.evaluate()

    assert set(metrics) == {'loglike', 'num_events'}
    assert torch.isfinite(torch.tensor(metrics['loglike']))
    assert metrics['num_events'] == 6


@pytest.mark.parametrize('metric_names', [['rmse'], ['acc'], 'default'])
def test_validation_with_prediction_metrics_calls_prediction(tmp_path, monkeypatch, metric_names):
    config = tiny_runner_config(tmp_path)
    if metric_names == 'default':
        assert set(config.trainer_config.metrics) == {'rmse', 'acc'}
        expected_metrics = list(config.trainer_config.metrics)
    else:
        config.trainer_config.metrics = metric_names
        expected_metrics = metric_names
    runner = Runner.build_from_config(config)
    monkeypatch.setattr(runner.model, 'event_sampler', torch.nn.Identity())
    calls = []

    def predict(**batch):
        calls.append(True)
        return batch['time_delta_seqs'][:, 1:], batch['type_seqs'][:, 1:]

    monkeypatch.setattr(runner.model, 'predict_one_step_at_every_event', predict)

    metrics = runner.evaluate()

    assert len(calls) == 2
    assert set(metrics) == {'loglike', 'num_events', *expected_metrics}
    assert metrics['num_events'] == 6
    for name in expected_metrics:
        assert metrics[name] == (0. if name == 'rmse' else 1.)
