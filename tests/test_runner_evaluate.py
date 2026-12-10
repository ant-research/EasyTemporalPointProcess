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


def _scored(pred_dt, label_dt, mask):
    import numpy as np
    return ([np.array(pred_dt, dtype=float), np.zeros(np.shape(pred_dt), dtype=int)],
            [np.array(label_dt, dtype=float), np.zeros(np.shape(pred_dt), dtype=int)],
            np.array(mask, dtype=bool))


def test_mae_medae_hand_computed_with_padding_and_nan():
    import numpy as np
    # errors at scored steps: 1, 3, 2, (nan dropped); padded step has error 100
    preds, labels, mask = _scored([[1., 2., 3., 4.], [5., 6., 7., 9.]],
                                  [[0., 5., 5., 4.], [np.nan, 6., 107., 9.]],
                                  [[1, 1, 1, 0], [1, 0, 0, 0]])
    mask = np.array([[1, 1, 1, 0], [1, 0, 0, 0]], dtype=bool)
    fn = MetricsHelper.get_metrics_callback_from_names(['mae', 'medae', 'rmse'])
    res = fn(preds, labels, seq_mask=mask)
    assert res['mae'] == pytest.approx(2.0)
    assert res['medae'] == pytest.approx(2.0)
    preds, labels, mask = _scored([[1., 2., 3., 4.]], [[1., 5., 5., 10.]], [[1, 1, 1, 1]])
    res = fn(preds, labels, seq_mask=mask)
    assert res['mae'] == pytest.approx(11 / 4)
    assert res['medae'] == pytest.approx(2.5)
    empty = fn(preds, labels, seq_mask=np.zeros((1, 4), dtype=bool))
    assert empty['mae'] != empty['mae']


def test_compute_baseline_stats_tiny_split():
    from easy_tpp.utils.metrics import compute_baseline_stats
    stats = compute_baseline_stats([[0., 1., 3.], [0., 2., 10.]], [[0, 1, 1], [1, 1, 0]])
    assert stats['mean_dtime'] == pytest.approx(4.0)
    assert stats['median_dtime'] == pytest.approx(2.5)
    assert stats['mode_type'] == 1


def test_baselines_scored_from_training_split_only(tmp_path):
    import numpy as np
    config = tiny_runner_config(tmp_path)
    config.trainer_config.metrics = ['acc', 'rmse', 'mae', 'medae']
    config.trainer_config.report_baselines = True
    runner = Runner.build_from_config(config)
    # training intervals are all [1.0, 1.5]: mean = median = 1.25; types [1, 0] tie -> 0
    labels = [np.array([[1.0, 1.5, 0.]]), np.array([[1, 0, 2]])]
    mask = np.array([[True, True, False]])
    base = runner._baseline_metrics(labels, mask)
    assert base['train_mean']['rmse'] == pytest.approx(0.25)
    assert base['train_mean']['mae'] == pytest.approx(0.25)
    assert base['train_median']['medae'] == pytest.approx(0.25)
    assert base['train_mode_type']['acc'] == pytest.approx(0.5)
    assert runner._baseline_stats is runner._training_baseline_stats()  # cached


def test_baselines_only_for_requested_metrics_and_default_off(tmp_path):
    import numpy as np
    config = tiny_runner_config(tmp_path)
    assert config.trainer_config.report_baselines is False
    config.trainer_config.metrics = ['rmse']
    runner = Runner.build_from_config(config)
    labels = [np.array([[1.0, 1.5]]), np.array([[1, 0]])]
    base = runner._baseline_metrics(labels, np.array([[True, True]]))
    assert set(base) == {'train_mean', 'train_median'}
    assert set(base['train_mean']) == {'rmse'}
    assert 'baselines' not in runner.evaluate()


def test_evaluate_split(tmp_path):
    """evaluate() scores the validation split by default; split= selects test or train."""
    path = tmp_path / 'splits.pkl'
    event = lambda t, d, k: {'time_since_start': t, 'time_since_last_event': d, 'type_event': k}  # noqa: E731
    seq = lambda n: [event(float(i), 0. if i == 0 else 1., i % 2) for i in range(n)]  # noqa: E731
    with path.open('wb') as stream:
        pickle.dump({'dim_process': 2, 'train': [seq(3)] * 2, 'dev': [seq(4)] * 2, 'test': [seq(6)] * 2}, stream)
    config = tiny_runner_config(tmp_path)
    config.data_config = DataConfig(str(path), str(path), str(path), 'pkl', DataSpecConfig(num_event_types=2, pad_token_id=2))
    runner = Runner.build_from_config(config)
    # scored events: every event after the first of each sequence
    assert runner.evaluate()['num_events'] == 2 * 3
    assert runner.evaluate(split='dev')['num_events'] == 2 * 3
    assert runner.evaluate(split='test')['num_events'] == 2 * 5
    assert runner.evaluate(split='train')['num_events'] == 2 * 2
    with pytest.raises(ValueError, match='split'):
        runner.evaluate(split='holdout')


def test_evaluate_reports_baselines(tmp_path):
    """#233: report_baselines adds the baselines to evaluate() with the usual rmse/acc metrics."""
    from easy_tpp.config_factory.model_config import ThinningConfig
    config = tiny_runner_config(tmp_path)
    config.model_config.thinning = ThinningConfig(num_sample=2, num_exp=8, over_sample_rate=2,
                                                  num_samples_boundary=3, dtime_max=3., num_step_gen=1)
    config.trainer_config.metrics = ['acc', 'rmse']
    config.trainer_config.report_baselines = True
    result = Runner.build_from_config(config).evaluate()
    assert 'rmse' in result  # predictions are made
    assert set(result['baselines']) == {'train_mean', 'train_median', 'train_mode_type'}
    assert result['baselines']['train_mean']['rmse'] >= 0
    assert 0 <= result['baselines']['train_mode_type']['acc'] <= 1
