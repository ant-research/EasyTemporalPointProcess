"""Small, local-only fixtures shared by the contract tests."""
import copy
import json
from pathlib import Path

import pytest
import torch
import yaml

from easy_tpp.config_factory import DataConfig, ModelConfig
from easy_tpp.preprocess.dataset import TPPDataset, EventTokenizer
from easy_tpp.preprocess.data_collator import TPPDataCollator


@pytest.fixture(scope='session')
def contract_cpu():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def model_config_factory():
    with (Path(__file__).parents[1] / 'examples/configs/experiment_config.yaml').open() as stream:
        examples = yaml.safe_load(stream)

    def make(name):
        config = copy.deepcopy(examples.get(name + '_train', {}).get('model_config', {}))
        config.update(model_id=name, hidden_size=8, time_emb_size=4, num_layers=1,
                      num_heads=2, num_event_types=3, num_event_types_pad=4,
                      event_pad_index=3, gpu=-1, training=True, dropout_rate=0.,
                      use_mc_samples=False, loss_integral_num_sample_per_step=5,
                      mean_log_inter_time=0., std_log_inter_time=1., max_len=8)
        specs = config.setdefault('model_specs', {})
        specs.update(d_inner=12, d_k=8, d_v=16, P=4, dropout_rate=0.,
                     integration_method='trapezoid', query_chunk_size=16)
        config['thinning'] = dict(num_sample=2, num_exp=8, over_sample_rate=2,
                                  num_samples_boundary=3, dtime_max=1.,
                                  patience_counter=2, num_step_gen=2)
        return ModelConfig(**config)
    return make


@pytest.fixture
def tiny_records():
    with Path(__file__).with_name('synthetic_data.json').open() as stream:
        records = json.load(stream)[:2]
    for record, length in zip(records, (6, 5)):
        for key in ('time_since_start', 'time_since_last_event', 'type_event'):
            record[key] = record[key][:length]
        record['seq_len'] = length
        # The checked-in fixture contains inconsistent deltas; generated local
        # records use intervals derived from its absolute timestamps.
        times = record['time_since_start']
        record['time_since_last_event'] = [0.] + [b - a for a, b in zip(times, times[1:])]
    return records


@pytest.fixture
def data_config_factory():
    def make(path, rescale=False):
        return DataConfig.parse_from_yaml_config(dict(
            train_dir=str(path), valid_dir=str(path), test_dir=str(path),
            data_format=Path(path).suffix[1:], data_specs=dict(
                num_event_types=3, pad_token_id=3, padding_side='right',
                rescale_time=rescale)))
    return make


@pytest.fixture
def contract_batch(tiny_records, data_config_factory):
    data = {dest: [row[src] for row in tiny_records] for dest, src in (
        ('time_seqs', 'time_since_start'), ('time_delta_seqs', 'time_since_last_event'),
        ('type_seqs', 'type_event'))}
    dataset = TPPDataset(data)
    tokenizer = EventTokenizer(data_config_factory('unused.json').data_specs)
    return dict(TPPDataCollator(tokenizer)([dataset[i] for i in range(len(dataset))]))


def pytest_configure(config):
    config.addinivalue_line('markers', 'slow: one-epoch runner integration tests')


@pytest.fixture
def local_datasets(tmp_path, monkeypatch):
    """Keep the real JSON reader offline and its Arrow cache inside tmp_path."""
    monkeypatch.setenv('HF_HUB_OFFLINE', '1')
    monkeypatch.setenv('HF_DATASETS_OFFLINE', '1')
    import datasets.config
    monkeypatch.setattr(datasets.config, 'HF_DATASETS_CACHE', tmp_path / 'hf-cache')
    monkeypatch.setattr(datasets.config, 'HF_DATASETS_OFFLINE', True)


@pytest.fixture
def tiny_runner():
    from types import SimpleNamespace
    from unittest.mock import Mock

    from easy_tpp.config_factory.model_config import TrainerConfig
    from easy_tpp.runner.tpp_runner import TPPRunner
    from easy_tpp.utils import MetricsTracker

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
