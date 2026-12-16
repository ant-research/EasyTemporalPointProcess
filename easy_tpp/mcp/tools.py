"""JSON-facing EasyTPP tools, usable independently of the optional MCP SDK."""
import copy
import dataclasses
import json
from itertools import islice
import threading
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from collections import Counter
from numbers import Real


_MAX_ITEMS = 1000
_PROCESSES = {}
_TRAIN_LOCK = threading.Lock()
_MAX_RECORDS = 100000
_MAX_BYTES = 500 * 1024 * 1024
_MAX_FILES = 10000


class _DataPolicyError(ValueError):
    """A source or resource policy failure, not a record validation problem."""


def _bound(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise _DataPolicyError(f'{name} must be a nonnegative integer')
    return value


def _check_bytes(path, max_bytes):
    if Path(path).stat().st_size > _bound(max_bytes, 'max_bytes'):
        raise _DataPolicyError(f'file exceeds max_bytes={max_bytes}: {path}')


def _json_records(stream):
    """Stream a JSON array or JSONL without materializing an unbounded dataset."""
    first = stream.read(1)
    while first and first.isspace():
        first = stream.read(1)
    if not first:
        return
    if first != '[':
        yield json.loads(first + stream.readline())
        for line in stream:
            if line.strip():
                yield json.loads(line)
        return
    decoder, buffer, eof, initial = json.JSONDecoder(), '', False, True
    while True:
        buffer = buffer.lstrip()
        if not buffer and not eof:
            buffer += stream.read(65536)
            eof = not buffer
            continue
        if buffer.startswith(']'):
            if (buffer[1:] + stream.read()).strip():
                raise ValueError('unexpected content after JSON array')
            return
        if not initial:
            if not buffer.startswith(','):
                raise ValueError('expected comma in JSON array')
            buffer = buffer[1:].lstrip()
        while True:
            try:
                record, end = decoder.raw_decode(buffer)
                break
            except json.JSONDecodeError:
                chunk = stream.read(65536)
                if not chunk:
                    raise
                buffer += chunk
                buffer = buffer.lstrip()
        yield record
        buffer, initial = buffer[end:], False


def _limit(value):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError('limit must be a nonnegative integer')
    return min(value, _MAX_ITEMS)


def _json(value):
    if dataclasses.is_dataclass(value):
        return {f.name: _json(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {str(k): _json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json(v) for v in value]
    if hasattr(value, 'detach'):
        return _json(value.detach().cpu().tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def _records(path, split, max_records=_MAX_RECORDS, max_bytes=_MAX_BYTES):
    # Reuse the loader's local-first resolution and validation split aliases.
    from types import SimpleNamespace
    from easy_tpp.preprocess.data_loader import TPPDataLoader
    max_records = _bound(max_records, 'max_records')
    _bound(max_bytes, 'max_bytes')
    loader = TPPDataLoader.__new__(TPPDataLoader)
    loader.data_config = SimpleNamespace(source='auto')
    source, kind = loader._resolve_source(path, split)
    if kind == 'pkl':
        raise _DataPolicyError('The MCP server only reads JSON/JSONL and Hub datasets; '
                               'pickle can execute code.')

    def collect(records):
        result = list(islice(records, max_records))
        sentinel = object()
        if next(records, sentinel) is not sentinel:
            raise _DataPolicyError(f'dataset exceeds max_records={max_records} sequences')
        return result

    if kind == 'hub':
        from datasets import load_dataset
        split = 'validation' if split in ('dev', 'valid', 'validation') else split
        return collect(iter(load_dataset(source, split=split, streaming=True)))
    _check_bytes(source, max_bytes)
    with Path(source).open(encoding='utf-8') as stream:
        return collect(_json_records(stream))


def _validate(records):
    from easy_tpp.preprocess.event_fields import normalize_field, validate_event_fields
    from easy_tpp.preprocess.structured import resolve_type_alias
    problems, dimension = [], None
    for i, record in enumerate(records):
        try:
            if not isinstance(record, dict):
                raise ValueError('expected a sequence record object')
            k = record['dim_process']
            if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
                raise ValueError('dim_process must be a positive integer')
            if dimension is not None and k != dimension:
                raise ValueError('inconsistent dim_process')
            dimension = k
            times, gaps = record['time_since_start'], record['time_since_last_event']
            marks = resolve_type_alias(record.get('type_event'), record.get('type'), f'sequence {i}')
            if marks is None:
                marks = record.get('predicate')
            if not all(isinstance(v, list) for v in (times, gaps, marks)) or not len(times) == len(gaps) == len(marks):
                raise ValueError('time, gap and type columns must be equally sized lists')
            if any(isinstance(t, bool) or not isinstance(t, Real) or not math.isfinite(t) or t < 0 for t in times + gaps):
                raise ValueError('times and gaps must be finite and nonnegative')
            for j in range(1, len(times)):
                if times[j] < times[j - 1] or not math.isclose(gaps[j], times[j] - times[j - 1], abs_tol=1e-7):
                    raise ValueError(f'event {j}: decreasing time or inconsistent gap')
            for j, mark in enumerate(marks):
                values = mark if isinstance(mark, list) else [mark]
                if not values or any(isinstance(m, bool) or not isinstance(m, int) or not 0 <= m < k for m in values):
                    raise ValueError(f'event {j}: type outside [0, dim_process)')
            for name in ('score_mask', 'subject', 'predicate', 'object', 'text'):
                if name in record and (not isinstance(record[name], list) or len(record[name]) != len(times)):
                    raise ValueError(f'{name} must be aligned with events')
            for name in ('window_start', 'window_end', 'score_start'):
                value = record.get(name)
                if value is not None and (isinstance(value, bool) or not isinstance(value, Real)
                                          or not math.isfinite(value) or value < 0):
                    raise ValueError(f'{name} must be finite and nonnegative')
            if times and record.get('window_end') is not None and record['window_end'] < times[-1]:
                raise ValueError('window_end precedes last event')
            if times and record.get('window_start') is not None and record['window_start'] > times[0]:
                raise ValueError('window_start follows first event')
            fields = record.get('event_fields')
            validate_event_fields(fields)
            for spec in fields or ():
                normalize_field(record.get(spec['name']), spec, len(times), i)
        except (KeyError, TypeError, ValueError) as exc:
            problems.append(dict(sequence=i, problem=str(exc)))
            if len(problems) >= _MAX_ITEMS:
                break
    return problems


def validate_records(path: str, split: str = 'train', max_records: int = _MAX_RECORDS,
                     max_bytes: int = _MAX_BYTES) -> list:
    """Return up to 1000 record problems for a local file/directory or Hub split."""
    try:
        return _validate(_records(path, split, max_records, max_bytes))
    except _DataPolicyError:
        raise
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return [dict(problem=str(exc))]


def inspect_dataset(path: str, split: str = 'train', max_records: int = _MAX_RECORDS,
                    max_bytes: int = _MAX_BYTES) -> dict:
    """Summarize a local dataset or Hub id without rescaling or changing ties."""
    if split not in ('train', 'valid', 'dev', 'validation'):
        raise ValueError('inspect_dataset only accepts train or valid/dev/validation; '
                         'test-split recommendations are not allowed')
    from easy_tpp.preprocess.ties import tie_statistics
    records = _records(path, split, max_records, max_bytes)
    problems = _validate(records)
    if problems:
        return dict(problems=problems)
    normalized = [dict(r, type_event=r.get('type_event', r.get('type', r.get('predicate')))) for r in records]
    stats = tie_statistics(normalized)
    times = [t for r in records for t in r['time_since_start']]
    gaps = [b - a for r in records for a, b in zip(r['time_since_start'], r['time_since_start'][1:])]
    counts = Counter(m for r in normalized for mark in r['type_event'] for m in (mark if isinstance(mark, list) else [mark]))
    mean = statistics.fmean(gaps) if gaps else None
    stats.update(event_types=dict(sorted(counts.items())[:_MAX_ITEMS]),
                 event_types_truncated=len(counts) > _MAX_ITEMS,
                 time_span=dict(min=min(times) if times else None, max=max(times) if times else None),
                 gap_stats=dict(min=min(gaps) if gaps else None, max=max(gaps) if gaps else None, mean=mean),
                 suggested_rescale_time=bool(mean and mean > 100),
                 suggested_tie_policy='error' if stats['zero_gaps'] else 'keep')
    return _json(stats)


def _read_report(path, max_bytes=_MAX_BYTES):
    _check_bytes(path, max_bytes)
    report = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(report, dict) or not {'config', 'records', 'model_id', 'dataset_id'} <= report.keys():
        raise ValueError('not an EasyTPP run report')
    return report


def _truncate(value, limit):
    if isinstance(value, list):
        return [_truncate(v, limit) for v in value[:limit]]
    if isinstance(value, dict):
        return {k: _truncate(v, limit) for k, v in value.items()}
    return value


def get_run_report(path: str, include_records: bool = False, max_records: int = 50,
                   max_bytes: int = _MAX_BYTES) -> dict:
    """Read a bounded report; omit test history and cap every list at max_records."""
    limit = _limit(max_records)
    report = _read_report(path, max_bytes)
    report.pop('test_during_training', None)
    total = len(report['records'])
    if not include_records:
        report.pop('records')
    result = _truncate(report, limit)
    result.update(record_count=total, records_truncated=total > (limit if include_records else 0))
    return result


def list_runs(root: str, limit: int = 20, model: str | None = None, dataset: str | None = None,
              max_files: int = _MAX_FILES) -> list:
    """Find report JSON files recursively, filtering exact model/dataset ids; at most 1000."""
    limit = _limit(limit)
    if not limit:
        return []
    runs = []
    paths = islice(Path(root).rglob('*.json'), _bound(max_files, 'max_files'))
    for path in sorted(paths):
        try:
            report = _read_report(path)
        except (OSError, ValueError):
            continue
        if (model is not None and report['model_id'] != model) or (dataset is not None and report['dataset_id'] != dataset):
            continue
        row = {key: report.get(key) for key in ('model_id', 'dataset_id', 'best_epoch', 'best_valid_loglike',
                                               'epochs_run', 'stop_reason', 'checkpoint_path')}
        runs.append(dict(row, path=str(path)))
        if len(runs) == limit:
            break
    return runs


def diagnose_run(path: str) -> dict:
    """Diagnose the full training/validation curve; return only labels and evidence."""
    from easy_tpp.diagnostics import diagnose
    return _json(diagnose(_read_report(path)))


def _config(source):
    if isinstance(source, dict):
        config = copy.deepcopy(source)
    else:
        import yaml
        config = yaml.safe_load(Path(source).read_text(encoding='utf-8'))
    if isinstance(config, dict) and 'config' in config and 'records' in config:
        config = config['config']
    if not isinstance(config, dict) or not {'base_config', 'data_config', 'model_config', 'trainer_config'} <= config.keys():
        raise ValueError('supply a resolved runner config (four *_config sections), or a run report containing one')
    return config


@contextmanager
def _prediction_runner(model, dataset, checkpoint):
    from easy_tpp.config_factory import RunnerConfig
    from easy_tpp.runner import Runner
    config = _config(model)
    if isinstance(dataset, dict):
        config['data_config'] = copy.deepcopy(dataset)
    elif dataset is not None:
        for key in ('train_dir', 'valid_dir', 'test_dir'):
            config['data_config'][key] = dataset
    config['base_config']['stage'] = 'eval'
    config['model_config']['pretrained_model_dir'] = checkpoint
    config['trainer_config'].update(gpu=-1, use_tfb=False, run_report_path=None)
    # RunnerConfig and Runner write config/log files; isolate these temporary outputs.
    with tempfile.TemporaryDirectory(prefix='easytpp-mcp-eval-') as directory:
        config['base_config']['base_dir'] = directory
        try:
            runner = Runner.build_from_config(RunnerConfig.parse_from_yaml_config(config))
            runner.model.eval()
            yield runner
        finally:
            import logging
            from easy_tpp.utils import logger
            for handler in list(logger.handlers):
                if isinstance(handler, logging.FileHandler) and Path(handler.baseFilename).is_relative_to(directory):
                    logger.removeHandler(handler)
                    handler.close()


def forecast(model: str | dict, dataset: str | dict | None, checkpoint: str, history: dict,
             t0: float, horizon: float, num_paths: int = 100, seed: int = 0) -> dict:
    """Forecast from a resolved config/report and checkpoint. Original units; quantile uncertainty."""
    if isinstance(num_paths, bool) or not isinstance(num_paths, int) or not 1 <= num_paths <= _MAX_ITEMS:
        raise ValueError('num_paths must be in [1, 1000]')
    with _prediction_runner(model, dataset, checkpoint) as runner:
        result = _json(runner.model.forecast(history, t0, horizon, num_paths=num_paths, seed=seed))
    paths = result['sample_paths']
    result.update(num_paths=num_paths, time_units='original', sample_paths_truncated=len(paths) > 50)
    result['sample_paths'] = [[times[:50], marks[:50]] for times, marks in paths[:50]]
    result['sample_events_truncated'] = any(len(times) > 50 for times, _ in paths[:50])
    return result


def hitting_probability(model: str | dict, dataset: str | dict | None, checkpoint: str, history: dict,
                        t0: float, horizon: float, types: list[int], num_paths: int = 100, seed: int = 0) -> dict:
    """Estimate hitting probability and Monte Carlo standard error, in original units."""
    return _query('hitting_probability', model, dataset, checkpoint, history, t0, horizon, num_paths, seed, types=types)


def a_before_b(model: str | dict, dataset: str | dict | None, checkpoint: str, history: dict,
               t0: float, horizon: float, types_a: list[int], types_b: list[int],
               num_paths: int = 100, seed: int = 0) -> dict:
    """Estimate A-before-B probability and Monte Carlo standard error, in original units."""
    return _query('a_before_b_probability', model, dataset, checkpoint, history, t0, horizon, num_paths, seed,
                  types_a=types_a, types_b=types_b)


def _query(name, model, dataset, checkpoint, history, t0, horizon, num_paths, seed, **kwargs):
    if isinstance(num_paths, bool) or not isinstance(num_paths, int) or not 1 <= num_paths <= _MAX_ITEMS:
        raise ValueError('num_paths must be in [1, 1000]')
    with _prediction_runner(model, dataset, checkpoint) as runner:
        return _json(getattr(runner.model, name)(history, t0, horizon, num_paths=num_paths, seed=seed, **kwargs))


def start_training(config_path_or_dict: str | dict, run_report_path: str) -> dict:
    """Launch one isolated worker; disable test evaluation regardless of config."""
    with _TRAIN_LOCK:
        for pid, process in list(_PROCESSES.items()):
            if process.poll() is None:
                raise ValueError('A training process is still running; only one active worker is allowed')
            _PROCESSES.pop(pid, None)
        return _start_training(config_path_or_dict, run_report_path)


def _isolate_outputs(config, directory):
    """Discard configured output paths; retain data and pretrained checkpoint inputs."""
    directory = directory.resolve()
    config['base_config']['base_dir'] = str(directory)
    output_keys = {'log_folder', 'saved_model_dir', 'saved_log_dir', 'output_config_dir',
                   'tfb_train_dir', 'tfb_valid_dir', 'run_report_path', 'base_dir'}

    def rewrite(values, trail=()):
        for key, value in values.items():
            if key in output_keys or (key.startswith(('output_', 'saved_', 'checkpoint_'))
                                      and key.endswith(('_dir', '_path', '_folder'))):
                target = directory if key == 'base_dir' else directory.joinpath(*trail, key)
                target = target.resolve()
                if not target.is_relative_to(directory):
                    raise ValueError(f'output path must be inside allocated run directory: {key}')
                values[key] = str(target)
            elif isinstance(value, dict):
                rewrite(value, trail + (key,))
    rewrite(config)
    # exp_id becomes part of a generated output filename in RunnerConfig.
    if 'exp_id' in config['base_config']:
        config['base_config']['exp_id'] = 'mcp'


def _start_training(config_path_or_dict, run_report_path):
    """Launch background training. Always disable test-split evaluation, regardless of config."""
    config = _config(config_path_or_dict)
    report = Path(run_report_path).resolve()
    if report.exists():
        raise FileExistsError(f'report already exists: {report}')
    report.parent.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix='easytpp-mcp-train-', dir=report.parent))
    _isolate_outputs(config, directory)
    config['base_config']['stage'] = 'train'
    config['trainer_config'].update(evaluate_test_during_training=False, run_report_path=str(report))
    config_path, status, log = directory / 'config.json', directory / 'status.json', directory / 'train.log'
    config_path.write_text(json.dumps(config, allow_nan=False), encoding='utf-8')
    status.write_text(json.dumps(dict(state='starting')), encoding='utf-8')
    with log.open('wb') as stream:
        process = subprocess.Popen([sys.executable, '-m', 'easy_tpp.mcp.tools', str(config_path), str(status)],
                                   stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                   start_new_session=True)
    _PROCESSES[process.pid] = process
    return dict(pid=process.pid, report_path=str(report), log_path=str(log), status_path=str(status))


def training_status(handle: dict) -> dict:
    """Read worker state and a report summary with at most 50 entries per list."""
    state = json.loads(Path(handle['status_path']).read_text(encoding='utf-8'))
    process = _PROCESSES.get(handle['pid'])
    if process is not None:
        code = process.poll()
        if code is not None:
            _PROCESSES.pop(handle['pid'], None)
            state['returncode'] = code
            if state['state'] in ('starting', 'running'):
                state['state'] = 'exited'
    elif state['state'] in ('starting', 'running'):
        try:
            os.kill(handle['pid'], 0)
        except ProcessLookupError:
            state['state'] = 'exited'
        except PermissionError:
            pass
    path = Path(handle['report_path'])
    try:
        report = get_run_report(str(path)) if path.exists() else None
    except (ValueError, OSError):
        report = None  # A report may be mid-write while training is running.
    return dict(state, pid=handle['pid'], report=report)


def _train_worker(config_path, status_path):
    def status(**values):
        temporary = Path(status_path + '.tmp')
        temporary.write_text(json.dumps(values), encoding='utf-8')
        temporary.replace(status_path)
    try:
        status(state='running')
        from easy_tpp.config_factory import RunnerConfig
        from easy_tpp.runner import Runner
        config = _config(config_path)
        config['base_config']['stage'] = 'train'
        config['trainer_config']['evaluate_test_during_training'] = False
        Runner.build_from_config(RunnerConfig.parse_from_yaml_config(config)).train()
        status(state='completed', returncode=0)
    except BaseException as exc:
        status(state='failed', returncode=1, error=str(exc))
        raise


TOOL_GROUPS = dict(data=(inspect_dataset, validate_records), runs=(list_runs, get_run_report, diagnose_run),
                   predict=(forecast, hitting_probability, a_before_b), train=(start_training, training_status))


if __name__ == '__main__':
    _train_worker(*sys.argv[1:])
