"""Portable skill metadata and small, offline CLI round trips."""
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / 'skills/easytpp-train-evaluate/scripts/train_evaluate.py'
QUERY = ROOT / 'skills/easytpp-forecast-query/scripts/forecast_query.py'


def cli(script, *arguments, cwd=None):
    env = dict(os.environ, HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1',
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    if cwd:
        env['HF_DATASETS_CACHE'] = str(Path(cwd) / 'hf-cache')
    # Use this checkout even when the subprocess working directory is temporary.
    env['PYTHONPATH'] = str(ROOT) + os.pathsep + env.get('PYTHONPATH', '')
    result = subprocess.run([sys.executable, str(script), *map(str, arguments)],
                            cwd=cwd or ROOT, env=env, capture_output=True, text=True,
                            timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr
    return result


def test_skill_frontmatter():
    skills = sorted((ROOT / 'skills').glob('*/SKILL.md'))
    assert len(skills) >= 2
    names = set()
    for path in skills:
        text = path.read_text()
        assert text.startswith('---\n'), path
        frontmatter, body = text[4:].split('\n---\n', 1)
        metadata = yaml.safe_load(frontmatter)
        for field in ('name', 'description'):
            assert isinstance(metadata[field], str) and metadata[field].strip(), path
        assert metadata['name'] == path.parent.name
        assert metadata['name'] not in names
        names.add(metadata['name'])
        assert body.strip()


def test_marketplace_paths():
    marketplace = json.loads((ROOT / '.claude-plugin/marketplace.json').read_text())
    assert marketplace['name'] and marketplace['owner']['name']
    assert len(marketplace['plugins']) == 1
    plugin = marketplace['plugins'][0]
    assert plugin['name'] == 'easytpp-skills'
    assert plugin['description']
    source = ROOT / plugin['source']
    assert source.is_dir()
    assert len(plugin['skills']) == 2
    for skill in plugin['skills']:
        assert (source / skill / 'SKILL.md').is_file()


@pytest.mark.parametrize('script', [TRAIN, QUERY])
def test_cli_help(script):
    result = cli(script, '--help')
    assert 'usage:' in result.stdout
    assert '--seed' in result.stdout


@pytest.mark.parametrize('final_test', [False, True])
def test_train_then_query(tmp_path, final_test, local_datasets):
    from easy_tpp.simulation import HawkesProcess, write_splits

    process = HawkesProcess(mu=[3., 3.], alpha=[[.1, .02], [.02, .1]], beta=1.5)
    sequences = process.simulate(t_end=2., num_sequences=12, rng=42, max_events=5)
    records = [r for r in process.to_records(sequences) if len(r['type_event']) >= 2][:6]
    assert len(records) == 6
    paths = write_splits(records, tmp_path / 'data', splits={'train': 4, 'dev': 1, 'test': 1})
    out = tmp_path / 'out'
    overrides = {
        'model_config': {
            'hidden_size': 8, 'loss_integral_num_sample_per_step': 2,
            'thinning': {'num_sample': 2, 'num_exp': 8, 'num_samples_boundary': 3},
        },
        'trainer_config': {'batch_size': 4, 'metrics': [], 'use_tfb': False},
        'data_config': {'data_specs': {'rescale_time': True}},
    }
    result = cli(TRAIN, '--model', 'NHP', '--train', paths['train'],
                 '--valid', paths['dev'], '--test', paths['test'], '--num-event-types', 2,
                 '--out', out, '--max-epoch', 1, '--gpu', -1, '--seed', 42,
                 '--overrides', json.dumps(overrides),
                 *(['--final-test'] if final_test else []), cwd=tmp_path)
    report = json.loads((out / 'report.json').read_text())
    assert json.loads(result.stdout) == report
    assert ('test_metrics' in report) is final_test
    assert '(test)' not in result.stderr  # No test-scoring interval during training.
    expected_valid = len(records[4]['type_event']) - 1
    assert report['validation_metrics']['num_events'] == expected_valid
    assert math.isfinite(report['validation_metrics']['loglike'])
    if final_test:
        assert report['test_metrics']['num_events'] == len(records[5]['type_event']) - 1
        assert math.isfinite(report['test_metrics']['loglike'])
    assert report['seed'] == 42 and report['easy_tpp_version']
    assert report['best_epoch'] == 0 and report['wall_time_seconds'] > 0
    assert report['resolved_config']['data_config']['test_dir'] is None
    assert report['resolved_config']['trainer_config']['restore_best'] is True
    assert report['resolved_config']['model_config']['time_scale'] > 0
    checkpoint = Path(report['checkpoint_dir'])
    assert checkpoint.is_file()
    assert Path(str(checkpoint) + '.preprocessing.json').is_file()
    recipe_path = Path(report['checkpoint_config'])
    recipe = json.loads(recipe_path.read_text())
    assert recipe['overrides']['model_config']['hidden_size'] == 8
    assert recipe['overrides']['data_config']['test_dir'] == str(paths['test'])

    history = tmp_path / 'history.json'
    history.write_text(json.dumps({'times': [0., .2], 'types': [0, 1]}))
    answer = json.loads(cli(QUERY, '--checkpoint-config', recipe_path, '--history', history,
                            '--t0', .3, '--horizon', .1, '--num-paths', 4, '--seed', 42,
                            '--query', 'hitting', '--types', 0, 1, cwd=tmp_path).stdout)
    assert answer['time_units'] == 'original'
    estimate = answer['result']
    assert 0 <= estimate['probability'] <= 1
    assert math.isfinite(estimate['std_error']) and estimate['std_error'] >= 0
    assert estimate['num_paths'] == 4 and estimate['method'] == 'importance'


def load_script(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('final_test', [False, True])
def test_test_is_only_loaded_once_by_eval_runner(tmp_path, monkeypatch, final_test):
    """Guard leakage and call counts independently of model training behavior."""
    from easy_tpp.runner import Runner

    module = load_script(TRAIN)
    checkpoint = tmp_path / 'saved_model'
    checkpoint.touch()
    stages = []
    scores = []

    class FakeRunner:
        def __init__(self, config):
            self.config = config
            stages.append(config.base_config.stage)

        def train(self):
            assert self.config.base_config.stage == 'train'
            assert self.config.data_config.test_dir is None

        def evaluate(self, split='valid'):
            scores.append((self.config.base_config.stage, split))
            return {'loglike': -1., 'num_events': 4}

        def get_model_dir(self):
            return str(checkpoint)

    # Real preset composition, but no neural model or training in this control test.
    monkeypatch.setattr(Runner, 'build_from_config', FakeRunner)
    args = module.parser().parse_args([
        '--model', 'NHP', '--dataset', 'taxi', '--out', str(tmp_path / 'report'),
        '--max-epoch', '1', *(['--final-test'] if final_test else []),
    ])
    report = module.run(args)
    assert stages == (['train', 'eval'] if final_test else ['train'])
    assert scores == ([('train', 'valid'), ('eval', 'test')] if final_test else [('train', 'valid')])
    assert ('test_metrics' in report) is final_test


def test_dotlist_and_forecast_json_encoding():
    train = load_script(TRAIN)
    query = load_script(QUERY)
    expected = {'trainer_config': {'max_epoch': 1, 'gpu': -1}}
    assert train.parse_overrides(['trainer_config.max_epoch=1', 'trainer_config.gpu=-1']) == expected
    assert train.parse_overrides(['["trainer_config.max_epoch=1", "trainer_config.gpu=-1"]']) == expected
    assert query.json_safe({'waits': [math.inf], 'std_error': math.nan}) == {
        'waits': ['Infinity'], 'std_error': None}
