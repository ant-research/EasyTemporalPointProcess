"""Streaming tasks and the continual training protocol."""
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from easy_tpp.config_factory import RunnerConfig
from easy_tpp.continual import MODES, make_tasks, run_stream
from easy_tpp.model import PromptNHP
from easy_tpp.utils import RunnerPhase, logger


def record(times, types, num_types=3):
    times = [float(t) for t in times]
    return dict(time_since_start=times, time_since_last_event=[0.] + [b - a for a, b in zip(times, times[1:])],
                type_event=list(types), dim_process=num_types, seq_len=len(times))


def hand_records():
    return [record(range(11), [0, 1, 2] * 3 + [0, 1]),
            record([0.5, 4.5, 9.5, 10.], [1, 2, 0, 1]),
            record([1., 7., 7.5], [2, 1, 0])]


def test_make_tasks_windows_and_splits():
    tasks = make_tasks(hand_records(), 2)
    assert len(tasks) == 2
    # window width 5: [0, 5) and [5, 10]; the lone event of the third sequence in the first window is dropped
    assert [len(t['test']) for t in tasks] == [2, 3]
    first = tasks[0]
    row = first['train'][0]
    assert row['time_since_start'] == [0., 1., 2., 3.]  # 70% of the window: events before 3.5
    assert first['valid'][0]['time_since_start'] == [0., 1., 2., 3.]  # 80%: events before 4.0
    test = first['test'][0]
    assert test['time_since_start'] == [0., 1., 2., 3., 4.]
    assert test['score_mask'] == [False, False, False, False, True]
    assert test['window_end'] == 5.
    # the second sequence has a single event before 70%: no training row, but history for the test
    assert len(first['train']) == 1
    assert first['test'][1]['time_since_start'] == [0.5, 4.5]
    # times count from the window start
    second_first = tasks[1]['train'][0]
    assert second_first['time_since_start'][0] == 0. and second_first['time_since_last_event'][0] == 0.
    assert tasks[1]['test'][0]['time_since_start'] == [0., 1., 2., 3., 4., 5.]


def test_make_tasks_scored_events_are_disjoint_and_chronological():
    rng = np.random.RandomState(0)
    # 80 events per sequence on a regular grid: every sequence has events in every split of every task
    records = [record(np.arange(80) * 0.5 + 0.01 * k, rng.randint(0, 3, 80)) for k in range(3)]
    tasks = make_tasks(records, 4)
    assert len(tasks) == 4
    for task in tasks:
        assert all(len(task[name]) == 3 for name in ('train', 'valid', 'test'))
        for index in range(3):
            parts = [[t for t, keep in zip(task[name][index]['time_since_start'],
                                           task[name][index]['score_mask']) if keep]
                     for name in ('train', 'valid', 'test')]
            assert all(parts)
            assert parts[0][-1] < parts[1][0] and parts[1][-1] < parts[2][0]  # chronological
            assert sum(parts, []) == task['test'][index]['time_since_start']  # disjoint, covering the window
            width = task['test'][index]['window_end']
            assert parts[0][-1] < 0.7 * width <= parts[1][0] and parts[1][-1] < 0.8 * width <= parts[2][0]
    # consecutive windows: all events are used once
    total = sum(len(task['test'][i]['type_event']) for task in tasks for i in range(3))
    assert total == 3 * 80
    widths = [task['test'][0]['window_end'] for task in tasks]
    assert max(widths) - min(widths) < 1e-9


def test_make_tasks_validates():
    with pytest.raises(ValueError):
        make_tasks(hand_records(), 0)
    with pytest.raises(ValueError):
        make_tasks(hand_records(), 2, fractions=(0.5, 0.5, 0.5))
    with pytest.raises(ValueError):
        make_tasks([], 2)


@pytest.fixture
def stream_config(tmp_path, model_config_factory, local_datasets, contract_cpu):
    original = set(logger.handlers)
    model = model_config_factory('PromptNHP')
    model.prompt = dict(pool_size=4, top_n=2, prompt_length=4, refresh_every=2)
    raw = dict(
        base_config=dict(stage='train', backend='torch', dataset_id='stream', runner_id='std_tpp',
                         model_id='PromptNHP', exp_id='stream', base_dir=str(tmp_path / 'runs')),
        data_config=dict(train_dir='unused', valid_dir='unused', test_dir='unused', data_format='json',
                         data_specs=dict(num_event_types=3, pad_token_id=3, padding_side='right')),
        model_config=model.get_yaml_config(),
        trainer_config=dict(batch_size=4, max_epoch=2, shuffle=False, gpu=-1, seed=5, use_tfb=False,
                            metrics=['rmse', 'acc']))
    yield RunnerConfig.parse_from_yaml_config(raw, direct_parse=True)
    for handler in set(logger.handlers) - original:
        logger.removeHandler(handler)
        handler.close()


@pytest.fixture
def stream_tasks():
    rng = np.random.RandomState(1)
    records = []
    for _ in range(6):
        times = np.sort(rng.uniform(0, 24, 40))
        records.append(record(times, rng.randint(0, 3, 40)))
    return make_tasks(records, 2)


@pytest.mark.parametrize('mode', MODES)
def test_run_stream_reports_scores_and_forgetting(mode, stream_config, stream_tasks):
    result = run_stream(stream_config, stream_tasks, mode)
    assert result['mode'] == mode and len(result['tasks']) == 2
    for row in result['tasks']:
        assert {'loglike', 'rmse', 'acc'} <= set(row['when_trained']) == set(row['final'])
        for name, value in row['forgetting'].items():
            assert math.isfinite(value)
            assert value == pytest.approx(row['when_trained'][name] - row['final'][name])
    last = result['tasks'][-1]
    assert last['when_trained']['loglike'] == pytest.approx(last['final']['loglike'])
    for key in ('when_trained', 'final'):
        assert result['average'][key]['loglike'] == pytest.approx(
            np.mean([r[key]['loglike'] for r in result['tasks']]))
    assert set(result['forgetting']) == {'loglike', 'rmse', 'acc'}
    if mode == 'pretrained':
        # one model for every task: nothing is forgotten (the likelihood is deterministic)
        assert all(abs(r['forgetting']['loglike']) < 1e-6 for r in result['tasks'])


def test_prompts_refresh_every_c_epochs(stream_config, stream_tasks, monkeypatch):
    calls = []
    for name in ('freeze_prompts', 'unfreeze_prompts'):
        original = getattr(PromptNHP, name)

        def spy(self, _name=name, _original=original):
            calls.append(_name)
            _original(self)
        monkeypatch.setattr(PromptNHP, name, spy)
    stream_config.trainer_config.max_epoch = 4
    run_stream(stream_config, stream_tasks, 'prompt')
    # task 0 is trained fully (only the final unfreeze); task 1 refreshes at epochs 0 and 2
    assert calls == ['unfreeze_prompts',
                     'unfreeze_prompts', 'freeze_prompts', 'unfreeze_prompts', 'freeze_prompts', 'unfreeze_prompts']


def test_make_tasks_with_same_time_events():
    """make_tasks works on data with ties (#225)."""
    from easy_tpp.continual import make_tasks
    rec = {'dim_process': 2, 'time_since_start': [0., 0.5, 0.5, 1.5, 2.5, 2.5, 3.5, 3.9],
           'time_since_last_event': [0., 0.5, 0., 1., 1., 0., 1., 0.4], 'type_event': [0, 1, 0, 1, 0, 1, 0, 1]}
    tasks = make_tasks([rec, dict(rec)], 2)
    assert len(tasks) == 2 and all(task['test'] for task in tasks)


class _CountingModel(torch.nn.Module):
    """A model whose single weight counts the training epochs."""
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(()))


def _fake_runner(max_epoch, valid_loglikes):
    model, calls = _CountingModel(), []

    def run_one_epoch(loader, phase, epoch=None):
        calls.append(phase)
        if phase == RunnerPhase.TRAIN:
            with torch.no_grad():
                model.weight += 1
            return {}
        return {'loglike': valid_loglikes[sum(c == RunnerPhase.TRAIN for c in calls) - 1]}
    loaders = SimpleNamespace(train_loader=lambda: 'train', valid_loader=lambda: 'valid')
    runner = SimpleNamespace(model=model, _data_loader=loaders, run_one_epoch=run_one_epoch,
                             runner_config=SimpleNamespace(trainer_config=SimpleNamespace(max_epoch=max_epoch,
                                                                                          valid_freq=1)))
    return runner, calls


@pytest.mark.parametrize('selection, kept, validations', [('best_valid', 1, 4), ('last', 4, 0)])
def test_train_task_selection(selection, kept, validations):
    """best_valid restores the best validation epoch (here the first); last keeps the last epoch, never validates."""
    from easy_tpp.continual import _train_task
    runner, calls = _fake_runner(4, [0.5, 0.1, -1.0, -2.0])
    best = _train_task(runner, 'finetune', first_task=True, selection=selection)
    assert runner.model.weight.item() == kept
    assert sum(c == RunnerPhase.VALIDATE for c in calls) == validations
    assert (best == 0.5) if selection == 'best_valid' else math.isnan(best)


def test_run_stream_last_epoch_selection(stream_config, stream_tasks):
    result = run_stream(stream_config, stream_tasks, 'finetune', selection='last')
    assert result['selection'] == 'last' and len(result['tasks']) == 2
    assert all(math.isfinite(r['final']['loglike']) for r in result['tasks'])
    with pytest.raises(ValueError, match='selection'):
        run_stream(stream_config, stream_tasks, 'finetune', selection='best')
