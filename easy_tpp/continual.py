"""Streaming (continual) evaluation of point process models, as in PromptTPP (Xue et al., NeurIPS 2023).

``make_tasks`` cuts event sequences into consecutive time windows, one task per window, each with a chronological
train/valid/test split. ``run_stream`` trains a model task by task and reports how well it keeps what it learned
on earlier tasks. Modes:

* ``prompt``: PromptNHP; the first task is trained fully, later tasks continue from the previous weights and update
  the prompt pool (keys and prompts) only on epochs with ``epoch % refresh_every == 0``.
* ``finetune``: NHP (prompts off), each task continues from the previous weights.
* ``pretrained``: NHP trained on the first task only and evaluated on all later tasks.
* ``retrain``: NHP trained from scratch on every task.
"""
import copy
import json
import math
import tempfile
from pathlib import Path

from easy_tpp.preprocess.event_fields import field_names, normalize_field
from easy_tpp.preprocess.time_split import time_split
from easy_tpp.utils import RunnerPhase, logger

MODES = ('prompt', 'finetune', 'pretrained', 'retrain')
SELECTIONS = ('best_valid', 'last')
METRICS = ('loglike', 'rmse', 'acc')


def make_tasks(records, num_tasks, fractions=(0.7, 0.1, 0.2), event_fields=None):
    """Cut records into ``num_tasks`` consecutive time windows, each split chronologically.

    The time range of the data (first to last event over all sequences) is divided into ``num_tasks`` windows of
    equal width. A task holds, for every sequence, its events inside the window, with times counted from the
    window start and the observation window ending at the window end; sequences with fewer than two events in a
    window are dropped. Each task is split by time into train/valid/test with ``time_split`` at the cumulative
    ``fractions`` of the window (see ``time_split`` for the retained history and the score masks).

    Pass data_specs.event_fields as event_fields to retain generic attributes.

    Returns:
        list: one ``{'train': [...], 'valid': [...], 'test': [...]}`` dict of records per task.
    """
    if num_tasks < 1:
        raise ValueError('num_tasks must be a positive integer')
    if len(fractions) != 3 or any(f <= 0 for f in fractions) or not math.isclose(sum(fractions), 1.0, abs_tol=1e-6):
        raise ValueError('fractions must be three positive numbers that sum to 1')
    records = [r for r in records if len(r['time_since_start']) > 0]
    if not records:
        raise ValueError('make_tasks needs at least one non-empty sequence')
    for sequence_index, record in enumerate(records):
        for spec in event_fields or ():
            normalize_field(record.get(spec['name']), spec, len(record['type_event']), sequence_index)
    start = min(r['time_since_start'][0] for r in records)
    end = max(r['time_since_start'][-1] for r in records)
    width = (end - start) / num_tasks
    if not width > 0:
        raise ValueError('the events span no time, cannot cut them into tasks')
    train_end, valid_end = fractions[0] * width, (fractions[0] + fractions[1]) * width

    tasks = []
    for k in range(num_tasks):
        lo, hi = start + k * width, start + (k + 1) * width
        rows = []
        for record in records:
            keep = [i for i, t in enumerate(record['time_since_start'])
                    if t >= lo and (t < hi or (k == num_tasks - 1 and t <= hi))]
            if len(keep) < 2:
                continue
            times = [record['time_since_start'][i] - lo for i in keep]
            row = copy.deepcopy(record)
            row.update(time_since_start=times,
                       time_since_last_event=[0.] + [b - a for a, b in zip(times, times[1:])],
                       type_event=[record['type_event'][i] for i in keep],
                       seq_len=len(keep), window_end=max(width, times[-1]))  # rounding
            for key in ('subject', 'predicate', 'object', 'text', 'score_mask') + field_names(event_fields):
                if record.get(key) is not None:
                    row[key] = [record[key][i] for i in keep]
            rows.append(row)
        splits = (time_split(rows, train_end, valid_end, event_fields=event_fields)
                  if rows else {'train': [], 'valid': [], 'test': []})
        # a sequence needs a conditioning event, and two events to be trained on
        splits['train'] = [r for r in splits['train'] if len(r['type_event']) >= 2]
        splits['valid'] = [r for r in splits['valid'] if len(r['type_event']) >= 1]
        splits['test'] = [r for r in splits['test'] if len(r['type_event']) >= 1]
        tasks.append(splits)
    return tasks


def _write_task(task, directory):
    """Write the splits of a task as JSON files; the train split uses the plain likelihood of its events."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = {}
    for split, rows in task.items():
        if split == 'train':
            rows = [{k: v for k, v in r.items() if k not in ('score_mask', 'score_start', 'window_end')}
                    for r in rows]
        paths[split] = str(directory / f'{split}.json')
        Path(paths[split]).write_text(json.dumps(rows))
    return paths


def _task_config(config, mode, paths, base_dir):
    """A RunnerConfig like ``config`` for one task's data, with the model of the mode."""
    from easy_tpp.config_factory import RunnerConfig
    raw = copy.deepcopy(config.get_yaml_config())
    raw['base_config'].update(stage='train', model_id='PromptNHP' if mode == 'prompt' else 'NHP',
                              base_dir=str(base_dir))
    raw['data_config'].update(train_dir=paths['train'], valid_dir=paths['valid'], test_dir=paths['test'],
                              data_format='json', source='json')
    raw['model_config'].update(pretrained_model_dir=None)
    if mode == 'prompt':
        raw['model_config']['prompt'] = dict(raw['model_config'].get('prompt') or {}, enabled=True)
    return RunnerConfig.parse_from_yaml_config(raw, direct_parse=True)


def _train_task(runner, mode, first_task, selection='best_valid'):
    """Train one task and keep the weights of the best validation epoch (``best_valid``) or of the last epoch
    (``last``, no validation). Returns the best validation loglike (NaN for ``last``)."""
    model, trainer = runner.model, runner.runner_config.trainer_config
    train_loader, valid_loader = runner._data_loader.train_loader(), runner._data_loader.valid_loader()
    async_prompts = mode == 'prompt' and not first_task and model.prompts_enabled
    best, best_state = -math.inf, None
    for epoch in range(trainer.max_epoch):
        if async_prompts:
            # Alg. 1 of the paper: prompts and keys are refreshed every C epochs, the rest is trained every epoch
            (model.unfreeze_prompts if epoch % model.refresh_every == 0 else model.freeze_prompts)()
        runner.run_one_epoch(train_loader, RunnerPhase.TRAIN, epoch=epoch)
        if selection == 'best_valid' and epoch % trainer.valid_freq == 0:
            loglike = runner.run_one_epoch(valid_loader, RunnerPhase.VALIDATE)['loglike']
            if best_state is None or (not math.isnan(loglike) and (math.isnan(best) or loglike > best)):
                best, best_state = loglike, copy.deepcopy(model.state_dict())
    if hasattr(model, 'unfreeze_prompts'):
        model.unfreeze_prompts()
    if best_state is not None:
        model.load_state_dict(best_state)
    return best if selection == 'best_valid' else math.nan


def _scores(metrics):
    return {name: float(metrics[name]) for name in METRICS if name in metrics}


def _mean(rows):
    return {name: sum(r[name] for r in rows) / len(rows) for name in rows[0]} if rows else {}


def run_stream(config, tasks, mode, selection='best_valid'):
    """Train on a stream of tasks and measure forgetting.

    Args:
        config (RunnerConfig): model, trainer and data specs (num_event_types, ...); the data directories are
            replaced by the tasks. For ``prompt`` the model is PromptNHP (with ``model_config.prompt``), otherwise NHP.
        tasks (list): the output of ``make_tasks``.
        mode (str): ``prompt``, ``finetune``, ``pretrained`` or ``retrain``.
        selection (str): which weights a task's training keeps: ``best_valid`` (the epoch with the best validation
            log-likelihood) or ``last`` (the last epoch). Prefer ``last`` when the validation part of a task is not
            representative of its test part, e.g. a short burst of same-time events: selecting on it can pick an
            overconfident model.

    Returns:
        dict: ``tasks`` (per task: ``when_trained`` = test scores of the task right after its training,
        ``final`` = test scores of the final model, ``forgetting`` = when_trained - final), ``average`` (mean over
        tasks of the final scores and of the scores when trained) and ``forgetting`` (mean over tasks).
        Scores are ``loglike``, ``rmse`` and ``acc`` where the configured metrics provide them. For rmse a
        negative forgetting means the error grew.
    """
    from easy_tpp.runner import Runner
    if mode not in MODES:
        raise ValueError(f'mode must be one of {MODES}, not {mode!r}')
    if selection not in SELECTIONS:
        raise ValueError(f'selection must be one of {SELECTIONS}, not {selection!r}')
    if not tasks:
        raise ValueError('run_stream needs at least one task')
    original_handlers = set(logger.handlers)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            runners = []
            when_trained, state = [], None
            for index, task in enumerate(tasks):
                paths = _write_task(task, Path(tmp) / f'task{index}')
                runner = Runner.build_from_config(_task_config(config, mode, paths, Path(tmp) / f'run{index}'))
                runners.append(runner)
                train = mode != 'pretrained' or index == 0
                if state is not None and mode != 'retrain':
                    runner.model.load_state_dict(state)
                if train:
                    _train_task(runner, mode, first_task=index == 0 or mode == 'retrain', selection=selection)
                    state = copy.deepcopy(runner.model.state_dict())
                when_trained.append(_scores(runner.evaluate(split='test')))
            final = [when_trained[-1]]
            for index in range(len(tasks) - 1):
                runners[index].model.load_state_dict(state)
                final.insert(index, _scores(runners[index].evaluate(split='test')))
    finally:
        for handler in set(logger.handlers) - original_handlers:
            logger.removeHandler(handler)
            handler.close()
    rows = []
    for before, after in zip(when_trained, final):
        rows.append({'when_trained': before, 'final': after,
                     'forgetting': {name: before[name] - after[name] for name in before if name in after}})
    return {'mode': mode, 'selection': selection, 'tasks': rows,
            'average': {'when_trained': _mean(when_trained), 'final': _mean(final)},
            'forgetting': _mean([r['forgetting'] for r in rows])}
