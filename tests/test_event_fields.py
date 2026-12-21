"""Offline coverage for model-independent event attributes (no model execution)."""
import copy
import json
import math
import pickle

import pytest
import torch

from easy_tpp.config_factory import DataConfig, DataSpecConfig
from easy_tpp.continual import make_tasks
from easy_tpp.preprocess.data_loader import TPPDataLoader
from easy_tpp.preprocess.time_split import time_split
from easy_tpp.preprocess.ties import apply_tie_policy


FIELDS = [dict(name='status', kind='categorical', num_classes=3),
          dict(name='amount', kind='continuous')]


def record(types=(0, 2, 1, 0), times=(0., 1., 1., 4.)):
    return dict(dim_process=3, seq_len=len(types), type_event=list(types),
                time_since_start=list(times),
                time_since_last_event=[0.] + [b - a for a, b in zip(times, times[1:])],
                status=[k for k in types], amount=[10. + k for k in types])


def _strict_json(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _strict_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_strict_json(item) for item in value]
    return value


def loader(tmp_path, rows, source='json', fields=FIELDS, **options):
    path = tmp_path / ('records.' + ('pkl' if source.startswith('pkl') else source))
    if source == 'pkl':
        # Historical pickle layout: one dictionary per event.
        sequences = [[{key: row[key][i] for key in (
            'time_since_start', 'time_since_last_event', 'type_event', 'status', 'amount')}
                      for i in range(len(row['type_event']))] for row in rows]
        path.write_bytes(pickle.dumps(dict(dim_process=3, train=sequences)))
    elif source == 'pkl_records':
        path.write_bytes(pickle.dumps(dict(dim_process=3, train=rows)))
    else:
        # JSON has no NaN; missing values are null (datasets>=5.2 rejects NaN tokens).
        path.write_text('\n'.join(json.dumps(_strict_json(row), allow_nan=False) for row in rows))
    tie_options = {key: options.pop(key) for key in list(options) if key.startswith('tie_')}
    specs = dict(num_event_types=3, pad_token_id=3, event_fields=fields, **options)
    cfg = DataConfig(train_dir=str(path), source='pkl' if source.startswith('pkl') else source,
                     data_specs=specs, **tie_options)
    return TPPDataLoader(cfg, batch_size=len(rows))


@pytest.mark.parametrize('source', ['json', 'jsonl', 'pkl', 'pkl_records'])
@pytest.mark.parametrize('side', ['left', 'right'])
def test_fields_dtype_padding_missing(tmp_path, source, side):
    long = record()
    short = record((1, 0), (0., 2.))
    short.update(status=[None, 0], amount=[None, float('nan')])
    batch = next(iter(loader(tmp_path, [long, short], source, padding_side=side).train_loader()))
    assert batch['field_status'].dtype == torch.long
    assert batch['field_amount'].dtype == torch.float32
    expected = [-1, 0, -1, -1] if side == 'right' else [-1, -1, -1, 0]
    assert batch['field_status'][1].tolist() == expected
    assert batch['field_amount'].shape == (2, 4)
    assert torch.isnan(batch['field_amount'][1]).all()
    assert batch['field_status'][0].tolist() == long['status']
    assert batch['field_amount'][0].tolist() == long['amount']


@pytest.mark.parametrize('padding_side', ['left', 'right'])
@pytest.mark.parametrize('truncation_side', ['left', 'right'])
def test_truncation(tmp_path, padding_side, truncation_side):
    row = record()
    batch = next(iter(loader(tmp_path, [row, record((1,), (0.,))],
                             padding_side=padding_side, truncation_side=truncation_side,
                             max_len=2, truncation_strategy='longest_first').train_loader()))
    retained = slice(0, 2) if truncation_side == 'right' else slice(-2, None)
    assert batch['field_status'][0].tolist() == row['status'][retained]
    assert batch['field_amount'][0].tolist() == row['amount'][retained]
    assert batch['type_seqs'][0].tolist() == row['type_event'][retained]
    assert batch['field_status'][1].tolist() == ([1, -1] if padding_side == 'right' else [-1, 1])


@pytest.mark.parametrize('field,values', [
    ('status', [0]), ('status', [0, 3, 1, 0]), ('status', [0, -1, 1, 0]),
    ('status', [0, 1.5, 1, 0]), ('status', [0, float('nan'), 1, 0]),
    ('amount', [0]), ('amount', [0., float('inf'), 1., 0.]),
    ('amount', ['bad', 0., 1., 0.]), ('amount', None),
])
def test_validation(tmp_path, field, values):
    rows = [record(), record()]
    rows[1][field] = values
    with pytest.raises(ValueError, match=f"sequence 1: event field '{field}'"):
        loader(tmp_path, rows, source='pkl_records').train_loader()


def test_absent_declared_field(tmp_path):
    row = record()
    del row['status']
    with pytest.raises(ValueError, match="sequence 0: event field 'status'"):
        loader(tmp_path, [row]).train_loader()


@pytest.mark.parametrize('policy', ['keep', 'jitter', 'epsilon'])
def test_ties(tmp_path, policy):
    row = record()
    options = dict(tie_policy=policy, tie_order='type')
    if policy == 'jitter':
        options['tie_resolution'] = .1
    if policy == 'epsilon':
        options['tie_epsilon'] = .01
    data = loader(tmp_path, [row], **options).build_input(
        str(tmp_path / 'records.json'), 'json', 'train')
    indices = {'keep': [0, 1, 2, 3], 'jitter': [0, 2, 1, 3],
               'epsilon': [0, 2, 1, 3]}[policy]
    assert data['field_status'][0] == [row['status'][i] for i in indices]
    assert data['field_amount'][0] == [row['amount'][i] for i in indices]
    assert data['field_status'][0] == data['type_seqs'][0]
    assert row == record()  # input stays unchanged


def test_group_rejected(tmp_path):
    with pytest.raises(NotImplementedError, match='event_fields'):
        loader(tmp_path, [record()], tie_policy='group').train_loader()
    with pytest.raises(NotImplementedError, match='event_fields'):
        apply_tie_policy([record((0,), (0.,))], 'group', event_fields=FIELDS)


def test_time_split_history_and_loading(tmp_path):
    row = record()
    splits = time_split([row], 1., 3., event_fields=FIELDS)
    for split, count in [('train', 1), ('valid', 3), ('test', 4)]:
        result = splits[split][0]
        assert result['status'] == row['status'][:count]
        assert result['amount'] == row['amount'][:count]
        assert result['time_since_start'] == row['time_since_start'][:count]
    assert splits['valid'][0]['score_mask'] == [False, True, True]
    batch = next(iter(loader(tmp_path, splits['valid']).train_loader()))
    assert batch['field_amount'][0].tolist() == row['amount'][:3]
    assert batch['score_mask'][0].tolist() == [False, True, True]


def test_continual_tasks():
    row = record((0, 1, 2, 0, 1, 2), (0., 1., 2., 4., 5., 6.))
    row['amount'] = list(row['time_since_start'])
    original = copy.deepcopy(row)
    tasks = make_tasks([row], 2, event_fields=FIELDS)
    for task_index, task in enumerate(tasks):
        for rows in task.values():
            for result in rows:
                assert result['status'] == result['type_event']
                assert result['amount'] == [t + task_index * 3 for t in result['time_since_start']]
    assert tasks[1]['test'][0]['amount'] == [4., 5., 6.]
    assert row == original


def test_bos(tmp_path):
    batch = next(iter(loader(tmp_path, [record()], prepend_bos=True).train_loader()))
    assert batch['field_status'][0].tolist() == [-1, 0, 2, 1, 0]
    assert torch.isnan(batch['field_amount'][0, 0])


def test_no_declaration_identical(tmp_path):
    rows = [record(), record((0,), (0.,))]
    absent = next(iter(loader(tmp_path, rows, fields=None).train_loader()))
    empty = next(iter(loader(tmp_path, rows, fields=[]).train_loader()))
    plain = [{k: v for k, v in row.items() if k not in ('status', 'amount')} for row in rows]
    baseline = next(iter(loader(tmp_path, plain, fields=None).train_loader()))
    assert set(absent.keys()) == set(empty.keys()) == set(baseline.keys())
    assert not any(key.startswith('field_') for key in absent.keys())
    for key in baseline.keys():
        assert torch.equal(absent[key], baseline[key])
        assert torch.equal(empty[key], baseline[key])


@pytest.mark.parametrize('fields', [
    [FIELDS[0], FIELDS[0]], [dict(name='a', kind='bad')],
    [dict(name='a', kind='continuous', num_classes=3)],
    [dict(name='score_mask', kind='continuous')],
    [dict(name='subject', kind='continuous')], [dict(name='bad-name', kind='continuous')],
    [dict(name='a', kind='categorical', num_classes=1)],
    [dict(name='a', kind='categorical', num_classes=True)],
    [dict(name='a', kind='categorical')],
])
def test_schema_errors(fields):
    with pytest.raises(ValueError):
        DataSpecConfig(event_fields=fields)


def test_config_round_trip():
    cfg = DataConfig(data_specs=dict(event_fields=FIELDS))
    assert cfg.copy().data_specs.event_fields == FIELDS
    assert DataSpecConfig().event_fields is None


def test_hub_columns_offline(monkeypatch):
    import datasets

    rows = [record()]
    columns = {key: [row[key] for row in rows] for key in rows[0]}
    monkeypatch.setattr(datasets, 'load_dataset', lambda *args, **kwargs: columns)
    cfg = DataConfig(train_dir='offline/events', source='hub',
                     data_specs=dict(num_event_types=3, pad_token_id=3, event_fields=FIELDS))
    batch = next(iter(TPPDataLoader(cfg, batch_size=1).train_loader()))
    assert batch['field_status'][0].tolist() == rows[0]['status']
    assert batch['field_amount'][0].tolist() == rows[0]['amount']
