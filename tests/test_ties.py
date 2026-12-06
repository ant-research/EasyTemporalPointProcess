import json
import logging

import pytest

from easy_tpp.config_factory import DataConfig, DataSpecConfig
from easy_tpp.preprocess.data_loader import TPPDataLoader
from easy_tpp.preprocess.ties import apply_tie_policy, tie_statistics


def rec(times, types=None, window_end=None, score_mask=None):
    types = types if types is not None else list(range(len(times)))
    deltas = [0.0] + [b - a for a, b in zip(times, times[1:])]
    out = {'time_since_start': list(times), 'type_event': list(types), 'time_since_last_event': deltas}
    if window_end is not None:
        out['window_end'] = window_end
    if score_mask is not None:
        out['score_mask'] = list(score_mask)
    return out


def tied_records():
    return [rec([0., 1., 2., 3.]),
            rec([0., 1., 1., 1., 4., 4., 6.], types=[0, 2, 1, 0, 1, 0, 2])]


def test_statistics():
    stats = tie_statistics(tied_records())
    assert stats['zero_gaps'] == 3
    assert stats['events_in_tie_groups'] == 5
    assert stats['sequences_with_ties'] == 1
    assert stats['largest_group'] == 3
    assert stats['min_positive_gap'] == 1.0
    assert stats['first_tied_sequence'] == 1
    clean = tie_statistics([rec([0., 0.5, 2.])])
    assert clean['zero_gaps'] == 0 and clean['largest_group'] == 1 and clean['min_positive_gap'] == 0.5


def test_keep_unchanged():
    records = tied_records()
    assert apply_tie_policy(records, 'keep') is records


def test_error_reports_first_sequence():
    with pytest.raises(ValueError, match='first offending sequence index 1'):
        apply_tie_policy(tied_records(), 'error')
    clean = [rec([0., 1.])]
    assert apply_tie_policy(clean, 'error') is clean


def test_group_merges_ties():
    out = apply_tie_policy(tied_records(), 'group')
    assert out[1]['time_since_start'] == [0., 1., 4., 6.]
    assert out[1]['type_event'] == [[0], [0, 1, 2], [0, 1], [2]]


def test_jitter_properties():
    kw = dict(policy='jitter', resolution=0.5, seed=3)
    a = apply_tie_policy(tied_records(), **kw)
    b = apply_tie_policy(tied_records(), **kw)
    assert a == b
    t = a[1]['time_since_start']
    assert all(y > x for x, y in zip(t, t[1:]))
    assert t[1] == 1.0 and 1.0 < t[2] < t[3] < 1.5   # within resolution
    assert 4.0 == t[4] and 4.0 < t[5] < 4.5 and t[3] < 4.0  # before next distinct time
    assert a[0] == tied_records()[0]
    deltas = a[1]['time_since_last_event']
    assert deltas[0] == 0.0 and all(abs(d - (y - x)) < 1e-12 for d, x, y in zip(deltas[1:], t, t[1:]))
    c = apply_tie_policy(tied_records(), policy='jitter', resolution=0.5, seed=4)
    assert c[1]['time_since_start'] != t


def test_jitter_clipped_by_next_gap():
    out = apply_tie_policy([rec([0., 0., 0., 0.1])], 'jitter', resolution=5.0)
    t = out[0]['time_since_start']
    assert t[0] == 0. and all(y > x for x, y in zip(t, t[1:])) and t[3] == 0.1 and t[2] < 0.1


def test_jitter_independent_of_other_sequences():
    full = apply_tie_policy(tied_records(), 'jitter', resolution=0.5)
    again = apply_tie_policy([tied_records()[0], tied_records()[1]], 'jitter', resolution=0.5)
    assert full[1] == again[1]


def test_epsilon_spacing_and_overflow():
    out = apply_tie_policy(tied_records(), 'epsilon', epsilon=0.25)
    assert out[1]['time_since_start'] == [0., 1., 1.25, 1.5, 4., 4.25, 6.]
    with pytest.raises(ValueError, match='tie_epsilon'):
        apply_tie_policy([rec([0., 0., 0., 0.1])], 'epsilon', epsilon=0.1)


def test_order_type_and_aligned_fields():
    records = [rec([0., 1., 1., 1., 2.], types=[0, 2, 0, 1, 0], score_mask=[False, True, False, True, True])]
    out = apply_tie_policy(records, 'epsilon', epsilon=0.1, order='type')[0]
    assert out['type_event'] == [0, 0, 1, 2, 0]
    assert out['score_mask'] == [False, False, True, True, True]
    kept = apply_tie_policy(records, 'epsilon', epsilon=0.1)[0]
    assert kept['type_event'] == [0, 2, 0, 1, 0]
    assert records[0]['type_event'] == [0, 2, 0, 1, 0]  # input not mutated


def test_window_end_check():
    ok = apply_tie_policy([rec([0., 1., 1.], window_end=2.)], 'epsilon', epsilon=0.5)
    assert ok[0]['time_since_start'][-1] == 1.5
    with pytest.raises(ValueError, match='window_end'):
        apply_tie_policy([rec([0., 1., 1.], window_end=1.2)], 'epsilon', epsilon=0.5)


@pytest.mark.parametrize('kwargs', [dict(policy='jitter', resolution=0.3), dict(policy='epsilon', epsilon=0.1),
                                    dict(policy='error'), dict(policy='keep'),
                                    dict(policy='epsilon', epsilon=0.1, order='type')])
def test_no_ties_unchanged(kwargs):
    records = [rec([0., 1., 2.5]), rec([0.])]
    assert apply_tie_policy(records, **kwargs) == records


def test_config_validation():
    assert DataConfig(train_dir='a.json').tie_policy == 'keep'
    for bad in (dict(tie_policy='nope'), dict(tie_policy='jitter'), dict(tie_policy='epsilon'),
                dict(tie_policy='jitter', tie_resolution=-1.), dict(tie_order='x'), dict(tie_seed=-1)):
        with pytest.raises(ValueError):
            DataConfig(train_dir='a.json', **bad)
    assert DataConfig(train_dir='a.json', tie_policy='group').tie_policy == 'group'
    cfg = DataConfig(train_dir='a.json', tie_policy='jitter', tie_resolution=0.1, tie_seed=5)
    again = DataConfig.parse_from_yaml_config(cfg.get_yaml_config())
    assert (again.tie_policy, again.tie_resolution, again.tie_seed) == ('jitter', 0.1, 5)


def write_splits(root):
    records = [{'dim_process': 3, 'time_since_start': [0., 1., 1., 2.],
                'time_since_last_event': [0., 1., 0., 1.], 'type_event': [0, 1, 2, 0]}]
    for name in ('train', 'dev', 'test'):
        (root / f'{name}.json').write_text(json.dumps(records), encoding='utf-8')


def make_loader(root, **kwargs):
    config = DataConfig(train_dir=str(root), valid_dir=str(root), test_dir=str(root),
                        specs=DataSpecConfig(num_event_types=3), **kwargs)
    return TPPDataLoader(config)


def test_loader_applies_policy_to_every_split(tmp_path, caplog):
    write_splits(tmp_path)
    loader = make_loader(tmp_path, tie_policy='epsilon', tie_epsilon=0.25)
    for split in ('train', 'dev', 'test'):
        data = loader.build_input(tmp_path, 'json', split)
        assert data['time_seqs'] == [[0., 1., 1.25, 2.]]
        assert data['time_delta_seqs'] == [[0., 1., 0.25, 0.75]]
    assert set(loader.tie_stats['splits']) == {'train', 'valid', 'test'}
    assert loader.tie_stats['policy'] == 'epsilon'
    assert loader.tie_stats['splits']['test']['zero_gaps'] == 1


def test_loader_keep_warns_once_and_error_raises(tmp_path, caplog):
    write_splits(tmp_path)
    loader = make_loader(tmp_path)
    with caplog.at_level(logging.WARNING):
        for _ in range(2):
            data = loader.build_input(tmp_path, 'json', 'train')
    assert data['time_seqs'] == [[0., 1., 1., 2.]]
    assert sum('simultaneous events' in r.getMessage() for r in caplog.records) <= 1
    with pytest.raises(ValueError, match='Simultaneous events'):
        make_loader(tmp_path, tie_policy='error').build_input(tmp_path, 'json', 'test')
