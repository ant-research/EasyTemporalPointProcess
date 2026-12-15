"""Offline CPU coverage; importing tools/server does not require the MCP extra."""
import asyncio
import builtins
import copy
import importlib
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from easy_tpp.mcp import tools


@pytest.fixture
def simulated(tmp_path):
    from easy_tpp.simulation import PoissonProcess, write_splits
    process = PoissonProcess([3., 2.])
    records = process.to_records(process.simulate(2., 6, 283, max_events=6))
    return write_splits(records, tmp_path / 'data', {'train': 4, 'dev': 1, 'test': 1})


def test_inspect_validate(simulated, tmp_path):
    path = str(simulated['train'])
    assert tools.validate_records(path) == []
    stats = tools.inspect_dataset(path)
    assert stats['num_sequences'] == 4
    assert stats['num_events'] > 0
    assert stats['zero_gaps'] == 0
    assert sum(stats['event_types'].values()) == stats['num_events']
    assert stats['suggested_tie_policy'] == 'keep'
    assert tools.inspect_dataset(str(simulated['train'].parent)) == stats
    record = dict(dim_process=2, time_since_start=[0., 0., 500.],
                  time_since_last_event=[0., 0., 500.], type_event=[0, 1, 0])
    tied = tmp_path / 'tied.json'
    tied.write_text(json.dumps([record]))
    stats = tools.inspect_dataset(str(tied))
    assert stats['zero_gaps'] == 1  # The initial zero is not a tie.
    assert stats['suggested_rescale_time']
    assert stats['suggested_tie_policy'] == 'error'
    record['time_since_last_event'][-1] = -1
    tied.write_text(json.dumps([record]))
    assert tools.validate_records(str(tied))[0]['sequence'] == 0
    record['time_since_last_event'][-1] = 500.
    record.update(event_fields=[dict(name='amount', kind='continuous')], amount=[0.])
    tied.write_text(json.dumps([record]))
    assert 'amount' in tools.validate_records(str(tied))[0]['problem']


@pytest.fixture
def trained(simulated, tmp_path, monkeypatch):
    import torch
    from easy_tpp.config_factory import RunnerConfig
    from easy_tpp.runner import Runner
    from easy_tpp.utils import logger
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    config = dict(
        base_config=dict(stage='train', backend='torch', model_id='NHP', dataset_id='tiny',
                         runner_id='std_tpp', base_dir=str(tmp_path / 'runs'), exp_id='mcp'),
        data_config=dict(train_dir=str(simulated['train']), valid_dir=str(simulated['dev']),
                         test_dir=str(simulated['test']), data_format='json',
                         data_specs=dict(num_event_types=2, pad_token_id=2, padding_side='right', rescale_time=True)),
        model_config=dict(hidden_size=4, loss_integral_num_sample_per_step=2,
                          thinning=dict(num_sample=2, num_exp=4, over_sample_rate=2,
                                        num_samples_boundary=2, dtime_max=1., patience_counter=2)),
        trainer_config=dict(max_epoch=1, batch_size=4, gpu=-1, metrics=[], use_tfb=False,
                            run_report_path=str(tmp_path / 'report.json')))
    handlers = set(logger.handlers)
    try:
        runner = Runner.build_from_config(RunnerConfig.parse_from_yaml_config(config))
        monkeypatch.setattr(runner._data_loader, 'test_loader', Mock(side_effect=AssertionError('test accessed')))
        runner.train()
        yield tmp_path / 'report.json', runner
    finally:
        for handler in set(logger.handlers) - handlers:
            logger.removeHandler(handler)
            handler.close()
        torch.set_num_threads(previous_threads)


def test_training_reports_and_queries(trained, tmp_path):
    path, runner = trained
    report = tools.get_run_report(str(path))
    assert report['epochs_run'] == 1
    assert report['record_count'] == 1
    assert 'records' not in report
    assert 'test_during_training' not in report
    assert len(tools.get_run_report(str(path), True, 1)['records']) == 1
    assert tools.get_run_report(str(path), True, 0)['records'] == []
    assert tools.list_runs(str(tmp_path), 0) == []
    assert len(tools.list_runs(str(tmp_path), 1, model='NHP', dataset='tiny')) == 1
    assert tools.list_runs(str(tmp_path), model='other') == []
    assert tools.diagnose_run(str(path))['labels']
    checkpoint = report['checkpoint_path']
    history = dict(times=[0., .2], types=[0, 1])
    result = tools.forecast(str(path), None, checkpoint, history, .2, .1, 2, 283)
    assert result['time_units'] == 'original'
    assert len(result['sample_paths']) == 2
    assert result['grid'][0] == pytest.approx(.2)
    assert result['grid'][-1] == pytest.approx(.3)
    assert 'count_quantiles' in result
    hit = tools.hitting_probability(str(path), None, checkpoint, history, .2, .1, [0], 2, 283)
    assert 0 <= hit['probability'] <= 1
    assert hit['std_error'] >= 0
    before = tools.a_before_b(str(path), None, checkpoint, history, .2, .1, [0], [1], 2, 283)
    assert 0 <= before['probability'] <= 1
    json.dumps([result, hit, before], allow_nan=False)


def test_report_limits_all_histories(tmp_path):
    path = tmp_path / 'arbitrary-name.json'
    path.write_text(json.dumps(dict(model_id='NHP', dataset_id='tiny', config={},
                                   records=[dict(epoch=i) for i in range(10)],
                                   controller_actions=list(range(10)), test_during_training=list(range(10)))))
    report = tools.get_run_report(str(path), True, 2)
    assert len(report['records']) == len(report['controller_actions']) == len(report['test_during_training']) == 2
    assert report['records_truncated']
    assert len(tools.list_runs(str(tmp_path), 1)) == 1
    with pytest.raises(ValueError):
        tools.get_run_report(str(path), max_records=-1)


def test_training_launcher_and_worker_policy(tmp_path, monkeypatch):
    # Verify both policy gates without spawning a real process.
    from easy_tpp.config_factory import RunnerConfig
    from easy_tpp.runner import Runner
    config = dict(base_config={}, data_config={}, model_config={}, trainer_config=dict(evaluate_test_during_training=True))
    process = Mock(pid=283)
    process.poll.return_value = 0
    popen = Mock(return_value=process)
    monkeypatch.setattr(tools.subprocess, 'Popen', popen)
    monkeypatch.setattr(tools, '_PROCESSES', {})
    handle = tools.start_training(config, str(tmp_path / 'report.json'))
    args = popen.call_args.args[0]
    saved = json.loads(Path(args[-2]).read_text())
    assert saved['trainer_config']['evaluate_test_during_training'] is False
    assert config['trainer_config']['evaluate_test_during_training'] is True
    # Even a config changed after launch cannot enable test evaluation in the worker.
    saved['trainer_config']['evaluate_test_during_training'] = True
    Path(args[-2]).write_text(json.dumps(saved))
    parse = Mock(side_effect=lambda value: copy.deepcopy(value))
    runner = Mock()
    monkeypatch.setattr(RunnerConfig, 'parse_from_yaml_config', parse)
    monkeypatch.setattr(Runner, 'build_from_config', Mock(return_value=runner))
    tools._train_worker(args[-2], args[-1])
    assert parse.call_args.args[0]['trainer_config']['evaluate_test_during_training'] is False
    runner.train.assert_called_once_with()
    assert tools.training_status(handle)['state'] == 'completed'
    runner.train.side_effect = RuntimeError('broken')
    with pytest.raises(RuntimeError, match='broken'):
        tools._train_worker(args[-2], args[-1])
    assert tools.training_status(handle)['state'] == 'failed'


def test_server_import_without_sdk(monkeypatch):
    original = builtins.__import__

    def no_mcp(name, *args, **kwargs):
        if name == 'mcp' or name.startswith('mcp.'):
            raise ModuleNotFoundError('mcp blocked for test')
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', no_mcp)
    from easy_tpp.mcp import server
    importlib.reload(server)
    with pytest.raises(ImportError, match=r"pip install 'easy-tpp\[mcp\]'"):
        server.build_server()


@pytest.mark.parametrize('groups', [None, 'data', 'runs,predict', 'train', 'data,runs,predict,train', ''])
def test_server_groups(monkeypatch, groups):
    pytest.importorskip('mcp')
    from easy_tpp.mcp.server import build_server
    if groups is None:
        monkeypatch.delenv('EASYTPP_MCP_TOOLS', raising=False)
        selected = ['data', 'runs', 'predict']
    else:
        monkeypatch.setenv('EASYTPP_MCP_TOOLS', groups)
        selected = groups.split(',') if groups else []
    server = build_server()
    expected_by_group = {
        'data': {'inspect_dataset', 'validate_records'},
        'runs': {'list_runs', 'get_run_report', 'diagnose_run'},
        'predict': {'forecast', 'hitting_probability', 'a_before_b'},
        'train': {'start_training', 'training_status'},
    }

    async def registered_names():
        return {tool.name for tool in await server.list_tools()}

    assert asyncio.run(registered_names()) == {
        name for group in selected for name in expected_by_group[group]
    }
    with pytest.raises(ValueError, match='Unknown'):
        build_server('unknown')
