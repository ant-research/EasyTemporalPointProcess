import ast
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest


def test_missing_optuna_has_install_hint():
    code = '''
import sys
from importlib.abc import MetaPathFinder
class BlockOptuna(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'optuna':
            raise ModuleNotFoundError("No module named 'optuna'", name='optuna')
sys.meta_path.insert(0, BlockOptuna())
try:
    import easy_tpp.hpo
except ImportError as exc:
    assert "pip install 'easy_tpp[hpo]'" in str(exc), str(exc)
else:
    raise AssertionError('Expected the optional dependency error')
'''
    subprocess.run([sys.executable, '-c', code], check=True, env=os.environ.copy())


def test_optuna_is_an_optional_extra():
    root = Path(__file__).resolve().parents[1]
    tree = ast.parse((root / 'setup.py').read_text())
    setup = next(node for node in ast.walk(tree)
                 if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'setup')
    extras = next(item.value for item in setup.keywords if item.arg == 'extras_require')
    assert 'optuna' in ast.literal_eval(extras)['hpo']
    assert 'optuna' not in (root / 'requirements.txt').read_text().lower()


@pytest.mark.parametrize('metrics,thinning,direction,expected', [
    ({'rmse': 0., 'loglike': -7.}, True, 'minimize', 0.),
    ({'loglike': -3., 'num_events': 6}, False, None, -3.),
    ({'rmse': 2., 'loglike': -7.}, True, 'maximize', 2.),
])
@pytest.mark.parametrize('evaluate_test_during_training', [False, True])
def test_trial_loaders_and_objective(tmp_path, monkeypatch, metrics, thinning, direction, expected,
                                    evaluate_test_during_training):
    optuna = pytest.importorskip('optuna')
    from easy_tpp.hpo.optuna_hpo import OptunaTuner
    from easy_tpp.config_factory.model_config import ThinningConfig
    from easy_tpp.runner import Runner
    from tests.test_runner_evaluate import tiny_runner_config

    config = tiny_runner_config(tmp_path)
    if thinning:
        config.model_config.thinning = ThinningConfig(num_exp=2, num_samples_boundary=2)
    requested_metrics = []

    def metric_direction(name):
        requested_metrics.append(name)
        return direction

    monkeypatch.setattr(config, 'get_metric_direction', metric_direction)
    tuner = OptunaTuner.__new__(OptunaTuner)
    tuner.storage = None
    tuner.hpo_config = SimpleNamespace(is_continuous=True, num_trials=1, num_jobs=1)
    trial_trainer_config = {'batch_size': 1}
    if evaluate_test_during_training:
        trial_trainer_config['evaluate_test_during_training'] = True
    monkeypatch.setattr(tuner, 'retrieve_trial_func_by_model_name',
                        lambda name: lambda trial, **kw: {'trainer_config': trial_trainer_config})
    monkeypatch.setattr(tuner, '_optimize_trial_end', lambda study, trial: None)
    build_runner = Runner.build_from_config
    observed_batch_sizes = []

    def build(**kwargs):
        runner = build_runner(**kwargs)

        def train(train_loader, valid_loader, test_loader=None, **kw):
            batch_size = runner.runner_config.trainer_config.batch_size
            assert batch_size == 1
            assert train_loader.batch_size == valid_loader.batch_size == batch_size
            if evaluate_test_during_training:
                assert test_loader.batch_size == batch_size
            else:
                assert test_loader is None
            observed_batch_sizes.append(train_loader.batch_size)
        monkeypatch.setattr(runner, '_train_model', train)
        monkeypatch.setattr(runner, 'evaluate', lambda **kw: metrics)
        monkeypatch.setattr(runner, 'save', lambda: None)
        return runner

    monkeypatch.setattr(Runner, 'build_from_config', build)
    studies = []
    create_study = optuna.create_study

    def create(**kwargs):
        study = create_study(**kwargs)
        studies.append(study)
        return study

    monkeypatch.setattr(optuna, 'create_study', create)
    value, best_config = tuner.optimize(config, train_loader=object(), valid_loader=object())
    assert observed_batch_sizes == [1]
    assert best_config.trainer_config.batch_size == 1
    assert value == expected
    assert requested_metrics == ['rmse' if thinning else 'loglike']
    assert studies[0].direction.name.lower() == (direction or 'maximize')
