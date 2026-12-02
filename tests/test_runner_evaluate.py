import pickle

import pytest
import torch

from easy_tpp.config_factory import BaseConfig, DataConfig, DataSpecConfig, ModelConfig, RunnerConfig
from easy_tpp.config_factory.model_config import TrainerConfig
from easy_tpp.runner import Runner
from easy_tpp.utils import MetricsHelper


@pytest.fixture
def registered_mae(monkeypatch):
    # Isolate registrations and restore the original registry after the test.
    monkeypatch.setattr(MetricsHelper, '_registry_center', MetricsHelper._registry_center.copy())

    @MetricsHelper.register('mae', MetricsHelper.MINIMIZE)
    def mae(preds, labels, **kwargs):
        errors = abs(preds[0] - labels[0])
        return errors[kwargs['seq_mask']].mean()

    return mae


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


@pytest.mark.parametrize('metric_names', [[], None, ['loglike'], ['num_events'], ['not_a_metric']])
def test_validation_without_prediction_metrics_skips_prediction(tmp_path, monkeypatch, metric_names):
    assert not MetricsHelper.is_registered_metric('loglike')
    assert not MetricsHelper.is_registered_metric('num_events')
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


@pytest.mark.parametrize('metric_names', [['rmse'], ['acc'], ['mae'], 'default'])
def test_validation_with_prediction_metrics_calls_prediction(
        tmp_path, monkeypatch, metric_names, registered_mae):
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

    def unexpected_registry_lookup(name):
        raise AssertionError('Prediction requirements must be cached at wrapper initialization')

    monkeypatch.setattr(MetricsHelper, 'is_registered_metric', unexpected_registry_lookup)

    def predict(**batch):
        calls.append(True)
        time_predictions = batch['time_delta_seqs'][:, 1:]
        if 'mae' in expected_metrics:
            time_predictions = time_predictions + 0.25
        return time_predictions, batch['type_seqs'][:, 1:]

    monkeypatch.setattr(runner.model, 'predict_one_step_at_every_event', predict)

    metrics = runner.evaluate()

    assert len(calls) == 2
    assert set(metrics) == {'loglike', 'num_events', *expected_metrics}
    assert metrics['num_events'] == 6
    for name in expected_metrics:
        expected_value = {'rmse': 0., 'acc': 1., 'mae': 0.25}[name]
        assert metrics[name] == pytest.approx(expected_value)
