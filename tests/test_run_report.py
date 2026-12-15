"""Offline report and diagnosis checks using a tiny, deterministic runner."""
import copy
import hashlib
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from easy_tpp.config_factory.model_config import TrainerConfig
from easy_tpp.diagnostics import diagnose
from easy_tpp.runner.tpp_runner import TPPRunner
from easy_tpp.utils import MetricsTracker, RunnerPhase


@pytest.fixture
def tiny_runner():
    def build(**options):
        runner = TPPRunner.__new__(TPPRunner)
        trainer = TrainerConfig(max_epoch=4, restore_best=False, **options)
        base = SimpleNamespace(model_id='tiny', dataset_id='synthetic', specs={'saved_model_dir': 'unused'})
        runner.runner_config = SimpleNamespace(
            trainer_config=trainer, base_config=base,
            data_config=SimpleNamespace(test_dir=None))
        runner.runner_config.get_yaml_config = lambda: dict(
            trainer_config=trainer.get_yaml_config(), base_config=vars(base))
        runner.model = torch.nn.Linear(1, 1, bias=False)
        runner.model_wrapper = SimpleNamespace(opt=torch.optim.SGD(runner.model.parameters(), lr=0.1),
                                               write_summary=Mock(), close_summary=Mock())
        runner.metrics_tracker = MetricsTracker()
        runner._save_model = Mock()
        runner.timer = Mock()
        train, valid, test = object(), object(), object()
        runner._data_loader = SimpleNamespace(train_loader=lambda: train, valid_loader=lambda: valid)
        scores = iter([-2., -1., -3., -4.])
        runner.trace = []

        def epoch(loader, phase, epoch=None):
            runner.trace.append((phase, epoch))
            if loader is train:
                with torch.no_grad():
                    runner.model.weight.fill_(epoch + 1.)
                return {'loglike': -5. + epoch}
            if loader is test:
                return {'loglike': 999.}
            assert loader is valid
            return {'loglike': next(scores)}

        runner.run_one_epoch = epoch
        return runner, train, valid, test
    return build


def test_report_and_json_round_trip(tiny_runner):
    runner, train, valid, _ = tiny_runner()
    runner.train(train, valid)
    report = runner.get_run_report()
    assert set(report) == {'easy_tpp_version', 'model_id', 'dataset_id', 'config', 'config_hash',
                           'seed', 'records', 'best_epoch', 'best_valid_loglike', 'stop_reason',
                           'epochs_run', 'wall_time', 'checkpoint_path', 'controller_actions'}
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert report['best_epoch'] == 1 and report['best_valid_loglike'] == -1.
    assert report['epochs_run'] == 4 and report['stop_reason'] == 'max_epoch'
    assert report['checkpoint_path'] == runner.get_model_dir()
    assert report['wall_time'] >= 0
    assert [r['epoch'] for r in report['records']] == [0, 1, 2, 3]
    assert all('train' in r and 'valid' in r and 'lr' not in r for r in report['records'])
    report['records'].clear()
    assert len(runner.run_report['records']) == 4


def test_hash_stable_and_sensitive(tiny_runner):
    runner, train, valid, _ = tiny_runner()
    runner.train(train, valid)
    report = runner.run_report
    canonical = json.dumps(report['config'], sort_keys=True, separators=(',', ':'))
    assert report['config_hash'] == hashlib.sha256(canonical.encode()).hexdigest()
    other, train, valid, _ = tiny_runner()
    other.train(train, valid)
    assert report['config_hash'] == other.run_report['config_hash']
    other, train, valid, _ = tiny_runner(seed=7)
    other.train(train, valid)
    assert report['config_hash'] != other.run_report['config_hash']


@pytest.mark.parametrize('persist', [False, True])
def test_file_output_opt_in(tiny_runner, tmp_path, monkeypatch, persist):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / 'nested' / 'report.json'
    runner, train, valid, test = tiny_runner(run_report_path=str(path) if persist else None)
    runner.train(train, valid, test_loader=test)
    assert 'test_during_training' not in runner.run_report
    assert path.exists() is persist
    if persist:
        assert json.loads(path.read_text()) == runner.run_report
    else:
        assert list(tmp_path.iterdir()) == []
        assert runner.runner_config.trainer_config.get_yaml_config()['run_report_path'] is None


def curve(values, trains=None, epochs=None, stop='early_stopping'):
    epochs = list(range(len(values))) if epochs is None else epochs
    trains = values if trains is None else trains
    return dict(stop_reason=stop, records=[dict(epoch=e, valid={'loglike': v}, train={'loglike': t})
                                         for e, v, t in zip(epochs, values, trains)])


@pytest.mark.parametrize('report,label', [
    (curve([0., 1.]), 'still_improving'),
    (curve([1.], stop='max_epoch'), 'still_improving'),
    (curve([], stop='time_limit'), 'still_improving'),
    (curve([100., 99., 98., 0., 1., 2., -100., -99.]), 'unstable'),
    (curve([0., 1., 0.], [0., 1., 2.]), 'overfitting'),
    (curve([1., 0.]), 'peaks_early'),
    (curve([float('nan')]), 'non_finite'),
    (curve(['inf']), 'non_finite'),
    (curve([1.]), 'converged'),
    (curve([]), 'converged'),
])
def test_diagnosis_labels(report, label):
    assert label in diagnose(report)['labels']
    assert diagnose(report) == diagnose(copy.deepcopy(report))


def test_sparse_validation_and_thresholds():
    report = curve([0., 1., 0.], [0., 1., 2.], epochs=[0, 10, 20])
    result = diagnose(report)
    assert result['evidence']['best_epoch'] == 10
    assert 'peaks_early' not in result['labels']
    assert 'overfitting' in result['labels']
    assert 'still_improving' not in diagnose(report, improvement_threshold=2.)['labels']
    long = curve([i / 100 for i in range(30)], epochs=[i * 10 for i in range(30)])
    assert diagnose(long)['evidence']['gain_before_best'] == pytest.approx(.2)


def test_scheduler_and_test_report(tiny_runner):
    runner, train, valid, test = tiny_runner(lr_scheduler={'patience': 0},
                                           evaluate_test_during_training=True)
    runner.train(train, valid, test_loader=test)
    assert runner.run_report['lr_history'] == [list(item) for item in runner.lr_history]
    assert all('lr' in record for record in runner.run_report['records'])
    assert [row['metrics']['loglike'] for row in runner.run_report['test_during_training']] == [999.] * 4


@pytest.mark.parametrize('path', [None, 'reports/run.json'])
def test_report_path_config_roundtrip(path):
    config = TrainerConfig(run_report_path=path)
    parsed = TrainerConfig.parse_from_yaml_config(config.get_yaml_config())
    assert parsed.run_report_path == path
    assert parsed.copy().run_report_path == path


def test_sparse_report_and_early_stopping(tiny_runner):
    runner, train, valid, _ = tiny_runner(valid_freq=2, early_stopping_patience=1)
    runner.runner_config.trainer_config.max_epoch = 10
    runner.train(train, valid)
    assert [row['epoch'] for row in runner.run_report['records']] == [0, 2, 4]
    assert runner.run_report['epochs_run'] == 5
    assert runner.run_report['best_epoch'] == 2
    assert runner.run_report['stop_reason'] == 'early_stopping'


def test_nonfinite_report_is_strict_json(tiny_runner):
    runner, train, valid, _ = tiny_runner()
    original = runner.run_one_epoch

    def epoch(loader, phase, **kwargs):
        metrics = original(loader, phase, **kwargs)
        if loader is valid:
            metrics['loglike'] = float('nan')
        return metrics

    runner.run_one_epoch = epoch
    runner.train(train, valid)
    assert json.loads(json.dumps(runner.run_report, allow_nan=False)) == runner.run_report
    assert 'non_finite' in diagnose(runner.run_report)['labels']
