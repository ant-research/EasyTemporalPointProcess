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
    result = tools.forecast(str(path), None, checkpoint, history, .3, .1, 2, 283)
    assert result['time_units'] == 'original'
    assert len(result['sample_paths']) == 2
    assert result['grid'][0] == pytest.approx(.3)
    assert result['grid'][-1] == pytest.approx(.4)
    assert 'count_quantiles' in result
    hit = tools.hitting_probability(str(path), None, checkpoint, history, .3, .1, [0], 2, 283)
    assert 0 <= hit['probability'] <= 1
    assert hit['std_error'] >= 0
    before = tools.a_before_b(str(path), None, checkpoint, history, .3, .1, [0], [1], 2, 283)
    assert 0 <= before['probability'] <= 1
    json.dumps([result, hit, before], allow_nan=False)


def test_report_limits_all_histories(tmp_path):
    path = tmp_path / 'arbitrary-name.json'
    path.write_text(json.dumps(dict(model_id='NHP', dataset_id='tiny', config={},
                                   records=[dict(epoch=i) for i in range(10)],
                                   controller_actions=list(range(10)), test_during_training=list(range(10)))))
    report = tools.get_run_report(str(path), True, 2)
    assert len(report['records']) == len(report['controller_actions']) == 2
    assert 'test_during_training' not in report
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


@pytest.mark.parametrize('split', ['test', 'other'])
def test_inspection_rejects_test_split_before_loading(monkeypatch, split):
    load = Mock(side_effect=AssertionError('must not read test data'))
    monkeypatch.setattr(tools, '_records', load)
    with pytest.raises(ValueError, match='train or valid/dev/validation'):
        tools.inspect_dataset('unused', split=split)
    load.assert_not_called()


@pytest.mark.parametrize('split', ['train', 'valid', 'dev', 'validation'])
def test_inspection_accepts_training_validation_splits(tmp_path, split):
    path = tmp_path / 'empty.json'
    path.write_text('[]')
    assert tools.inspect_dataset(str(path), split=split)['num_sequences'] == 0


def test_status_omits_test_history(tmp_path, monkeypatch):
    path = tmp_path / 'report.json'
    path.write_text(json.dumps(dict(config={}, records=[], model_id='tiny', dataset_id='tiny',
                                   test_during_training=[dict(metrics={'loglike': 999})])))
    status = tmp_path / 'status.json'
    status.write_text(json.dumps(dict(state='completed')))
    monkeypatch.setattr(tools, '_PROCESSES', {})
    result = tools.training_status(dict(pid=283, status_path=str(status), report_path=str(path)))
    assert 'test_during_training' not in result['report']
    assert 'test_during_training' not in tools.get_run_report(str(path), True)


def test_training_outputs_confined_to_allocated_directory(tmp_path, monkeypatch):
    process = Mock(pid=283)
    process.poll.return_value = 0
    popen = Mock(return_value=process)
    monkeypatch.setattr(tools.subprocess, 'Popen', popen)
    monkeypatch.setattr(tools, '_PROCESSES', {})
    outside = tmp_path / 'outside'
    config = dict(base_config=dict(base_dir=str(outside), exp_id='../../escape', specs=dict(
        saved_model_dir=str(outside / 'model'), saved_log_dir=str(outside / 'log'),
        output_config_dir=str(outside / 'config'), tfb_train_dir=str(outside / 'tfb'))),
        data_config=dict(train_dir='input.json'), model_config=dict(pretrained_model_dir='input.pt'),
        trainer_config=dict(run_report_path=str(outside / 'report.json')))
    original = copy.deepcopy(config)
    handle = tools.start_training(config, str(tmp_path / 'report.json'))
    config_path = Path(popen.call_args.args[0][-2])
    saved = json.loads(config_path.read_text())
    directory = config_path.parent.resolve()
    assert Path(saved['base_config']['base_dir']).resolve() == directory
    assert all(Path(value).resolve().is_relative_to(directory)
               for value in saved['base_config']['specs'].values())
    assert saved['base_config']['exp_id'] == 'mcp'
    assert saved['trainer_config']['run_report_path'] == handle['report_path']
    assert saved['data_config'] == original['data_config']
    assert saved['model_config'] == original['model_config']
    assert not outside.exists()
    assert config == original


@pytest.mark.parametrize('tool', [tools.inspect_dataset, tools.validate_records])
@pytest.mark.parametrize('directory', [False, True])
def test_mcp_data_rejects_pickle_without_loading(tmp_path, monkeypatch, tool, directory):
    import easy_tpp.utils
    load = Mock(side_effect=AssertionError('pickle must never be loaded'))
    monkeypatch.setattr(easy_tpp.utils, 'load_pickle', load)
    path = tmp_path / 'train.pkl'
    path.write_bytes(b'not a pickle')
    with pytest.raises(ValueError, match='only reads JSON/JSONL and Hub datasets.*pickle can execute code'):
        tool(str(tmp_path if directory else path))
    load.assert_not_called()


@pytest.mark.parametrize('tool', [tools.inspect_dataset, tools.validate_records])
@pytest.mark.parametrize('suffix', ['json', 'jsonl'])
def test_data_record_and_byte_limits(tmp_path, tool, suffix):
    record = dict(dim_process=1, time_since_start=[0., 1.],
                  time_since_last_event=[0., 1.], type_event=[0, 0])
    path = tmp_path / ('train.' + suffix)
    path.write_text(json.dumps([record, record]) if suffix == 'json'
                    else '\n'.join([json.dumps(record)] * 2))
    with pytest.raises(ValueError, match='max_records=1'):
        tool(str(path), max_records=1)
    with pytest.raises(ValueError, match='max_bytes=1'):
        tool(str(path), max_bytes=1)
    # Exact bounds remain usable.
    result = tool(str(path), max_records=2, max_bytes=path.stat().st_size)
    if tool is tools.validate_records:
        assert result == []
    else:
        assert result['num_sequences'] == 2


def test_hub_record_limit_streams_and_stops(monkeypatch):
    import datasets
    seen = []

    def records():
        for i in range(100):
            seen.append(i)
            yield {}

    load = Mock(side_effect=lambda *a, **kw: records())
    monkeypatch.setattr(datasets, 'load_dataset', load)
    for tool in (tools.inspect_dataset, tools.validate_records):
        seen.clear()
        with pytest.raises(ValueError, match='max_records=1'):
            tool('owner/dataset', split='dev', max_records=1)
        assert seen == [0, 1]  # One lookahead establishes that the bound was exceeded.
        load.assert_called_with('owner/dataset', split='validation', streaming=True)


def test_report_byte_limit(tmp_path):
    path = tmp_path / 'report.json'
    path.write_text(json.dumps(dict(config={}, records=[], model_id='tiny', dataset_id='tiny')))
    with pytest.raises(ValueError, match='max_bytes=1'):
        tools.get_run_report(str(path), max_bytes=1)
    assert tools.get_run_report(str(path), max_bytes=path.stat().st_size)['record_count'] == 0


def test_list_runs_bounds_scan_before_sorting(tmp_path, monkeypatch):
    seen = []
    paths = [tmp_path / name for name in ('z.json', 'a.json', '0.json')]
    for path in paths:
        path.write_text(json.dumps(dict(config={}, records=[], model_id='tiny', dataset_id='tiny')))

    def scan(self, pattern):
        assert pattern == '*.json'
        for path in paths:
            seen.append(path)
            yield path

    monkeypatch.setattr(Path, 'rglob', scan)
    result = tools.list_runs(str(tmp_path), max_files=2)
    assert seen == paths[:2]
    assert [row['path'] for row in result] == [str(paths[1]), str(paths[0])]
    seen.clear()
    assert tools.list_runs(str(tmp_path), max_files=0) == []
    assert seen == []


def test_training_allows_only_one_active_worker(tmp_path, monkeypatch):
    process = Mock(pid=283)
    process.poll.return_value = None
    popen = Mock(return_value=process)
    monkeypatch.setattr(tools.subprocess, 'Popen', popen)
    monkeypatch.setattr(tools, '_PROCESSES', {})
    config = dict(base_config={}, data_config={}, model_config={}, trainer_config={})
    tools.start_training(config, str(tmp_path / 'first.json'))
    with pytest.raises(ValueError, match='only one active worker'):
        tools.start_training(config, str(tmp_path / 'second.json'))
    assert popen.call_count == 1
    process.poll.return_value = 0
    tools.start_training(config, str(tmp_path / 'second.json'))
    assert popen.call_count == 2


def test_dataset_array_streaming_across_read_boundaries(tmp_path):
    record = dict(dim_process=1, time_since_start=[0.], time_since_last_event=[0.],
                  type_event=[0], description='x' * 70000)
    path = tmp_path / 'train.json'
    path.write_text(json.dumps([record, record], indent=2))
    assert tools.validate_records(str(path), max_records=2) == []
    assert tools.inspect_dataset(str(path), max_records=2)['num_sequences'] == 2
    with pytest.raises(ValueError, match='max_records=1'):
        tools.inspect_dataset(str(path), max_records=1)
