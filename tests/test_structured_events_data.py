"""Data format for structured and set-valued events (#155, phase 1: data only)."""
import json
from unittest import mock

import numpy as np
import pytest
import torch

from easy_tpp.config_factory import DataConfig, DataSpecConfig
from easy_tpp.model import BaseModel
from easy_tpp.preprocess import structured
from easy_tpp.preprocess.data_collator import TPPDataCollator
from easy_tpp.preprocess.data_loader import TPPDataLoader
from easy_tpp.preprocess.dataset import TPPDataset
from easy_tpp.preprocess.event_tokenizer import EventTokenizer
from easy_tpp.preprocess.structured import finalize_structured, group_tie_statistics, sort_event
from easy_tpp.preprocess.ties import apply_tie_policy
from easy_tpp.preprocess.time_split import time_split

SPEC = dict(num_event_types=3, pad_token_id=3, padding_side='right')


def specs(**kwargs):
    return DataSpecConfig(**{**SPEC, **kwargs})


def write_json(root, records, names=('train', 'dev', 'test')):
    for name in names:
        (root / f'{name}.json').write_text(json.dumps(records), encoding='utf-8')


def make_loader(root, data_specs=None, batch_size=2, **kwargs):
    config = DataConfig(train_dir=str(root), valid_dir=str(root), test_dir=str(root),
                        specs=data_specs or specs(), **kwargs)
    return TPPDataLoader(config, batch_size=batch_size)


def batch_of(loader, root, split='train'):
    return next(iter(loader.get_loader(split)))


@pytest.fixture(autouse=True)
def _offline(local_datasets):
    yield


FLAT = [{'dim_process': 3, 'time_since_start': [0., 1., 2.5], 'time_since_last_event': [0., 1., 1.5],
         'type_event': [0, 2, 1]},
        {'dim_process': 3, 'time_since_start': [0.5, 1.5], 'time_since_last_event': [0.5, 1.0],
         'type_event': [1, 0]}]


# ---------------------------------------------------------------- flat data unchanged
def test_flat_batch_is_bit_identical(tmp_path):
    write_json(tmp_path, FLAT)
    batch = batch_of(make_loader(tmp_path), tmp_path)
    assert list(batch.keys()) == ['time_seqs', 'time_delta_seqs', 'type_seqs', 'seq_non_pad_mask',
                                  'attention_mask']
    expected = {
        'time_seqs': torch.tensor([[0., 1., 2.5], [0.5, 1.5, 3.]], dtype=torch.float32),
        'time_delta_seqs': torch.tensor([[0., 1., 1.5], [0.5, 1.0, 3.]], dtype=torch.float32),
        'type_seqs': torch.tensor([[0, 2, 1], [1, 0, 3]], dtype=torch.int64),
        'seq_non_pad_mask': torch.tensor([[True, True, True], [True, True, False]]),
    }
    for key, value in expected.items():
        assert batch[key].dtype == value.dtype, key
        assert torch.equal(batch[key], value), key
    # padding id of the float fields is pad_token_id, as before
    assert batch['attention_mask'].dtype == torch.bool and batch['attention_mask'].shape == (2, 3, 3)


def test_flat_dataset_items_have_no_new_keys():
    data = {'time_seqs': [[0., 1.]], 'time_delta_seqs': [[0., 1.]], 'type_seqs': [[0, 1]]}
    assert set(TPPDataset(data)[0]) == {'time_seqs', 'time_delta_seqs', 'type_seqs'}


def test_flat_finalize_returns_same_object():
    data = {'time_seqs': [[0.]], 'time_delta_seqs': [[0.]], 'type_seqs': [[1]]}
    assert finalize_structured(data, specs(), 'type_event') is data


def test_time_split_flat_output_unchanged():
    record = {'dim_process': 3, 'time_since_start': [1., 2., 3.], 'time_since_last_event': [1., 1., 1.],
              'type_event': [0, 1, 2]}
    out = time_split([record], 1.5, 2.5)
    assert out['train'][0]['type_event'] == [0] and out['valid'][0]['type_event'] == [0, 1]
    assert 'subject' not in out['train'][0] and 'text' not in out['train'][0]


# ---------------------------------------------------------------- alias
def test_type_alias_and_conflict(tmp_path):
    alias = [dict({k: v for k, v in r.items() if k != 'type_event'}, type=r['type_event']) for r in FLAT]
    write_json(tmp_path, alias)
    batch = batch_of(make_loader(tmp_path), tmp_path)
    assert batch['type_seqs'].tolist() == [[0, 2, 1], [1, 0, 3]]
    both = [dict(r, type=list(r['type_event'])) for r in FLAT]
    write_json(tmp_path, both)
    assert batch_of(make_loader(tmp_path), tmp_path)['type_seqs'].tolist() == [[0, 2, 1], [1, 0, 3]]
    both[0]['type'] = [2, 2, 2]
    write_json(tmp_path, both)
    with pytest.raises(ValueError, match="alias 'type'"):
        make_loader(tmp_path).build_input(tmp_path, 'json', 'train')


# ---------------------------------------------------------------- scalar structured fields
SCALAR = [{'dim_process': 3, 'time_since_start': [0., 1., 2.], 'time_since_last_event': [0., 1., 1.],
           'type_event': [0, 1, 2], 'subject': [4, 0, 1], 'predicate': [1, 0, 2], 'object': [2, 3, 0],
           'text': ['a', 'b', 'c']},
          {'dim_process': 3, 'time_since_start': [0.5, 1.5], 'time_since_last_event': [0.5, 1.0],
           'type_event': [2, 1], 'subject': [3, 3], 'predicate': [3, 3], 'object': [1, 1],
           'text': ['d', 'e']}]
DIMS = dict(dim_subject=5, dim_object=4, dim_predicate=4)


def test_scalar_fields_pad_with_vocabulary_size(tmp_path):
    write_json(tmp_path, SCALAR)
    batch = batch_of(make_loader(tmp_path, specs(**DIMS)), tmp_path)
    assert batch['type_seqs'].tolist() == [[0, 1, 2], [2, 1, 3]]
    assert batch['subject_seqs'].tolist() == [[4, 0, 1], [3, 3, 5]]
    assert batch['predicate_seqs'].tolist() == [[1, 0, 2], [3, 3, 4]]
    assert batch['object_seqs'].tolist() == [[2, 3, 0], [1, 1, 4]]
    assert batch['subject_seqs'].dtype == torch.int64
    assert 'set_mask' not in batch and 'set_size' not in batch and 'type_set_seqs' not in batch
    assert batch['text'] == [['a', 'b', 'c'], ['d', 'e']]


def test_shared_entity_vocabulary_is_the_padding_id(tmp_path):
    write_json(tmp_path, SCALAR)
    batch = batch_of(make_loader(tmp_path, specs(dim_entity=6, dim_predicate=4)), tmp_path)
    assert batch['subject_seqs'][1, 2].item() == 6 and batch['object_seqs'][1, 2].item() == 6
    assert batch['predicate_seqs'][1, 2].item() == 4


def test_missing_vocabulary_and_out_of_range_raise(tmp_path):
    write_json(tmp_path, SCALAR)
    with pytest.raises(ValueError, match='dim_subject'):
        make_loader(tmp_path, specs(dim_object=4, dim_predicate=4)).build_input(tmp_path, 'json', 'train')
    with pytest.raises(ValueError, match='outside the vocabulary'):
        make_loader(tmp_path, specs(dim_subject=2, dim_object=4, dim_predicate=4)) \
            .build_input(tmp_path, 'json', 'train')


def test_left_padding(tmp_path):
    write_json(tmp_path, SCALAR)
    batch = batch_of(make_loader(tmp_path, specs(padding_side='left', **DIMS)), tmp_path)
    assert batch['subject_seqs'].tolist() == [[4, 0, 1], [5, 3, 3]]


def test_mark_projection_predicate_drives_type_seqs(tmp_path):
    write_json(tmp_path, SCALAR)
    batch = batch_of(make_loader(tmp_path, specs(mark_projection='predicate', **DIMS)), tmp_path)
    assert batch['type_seqs'].tolist() == [[1, 0, 2], [3, 3, 3]]  # padded with pad_token_id
    # no type_event and default projection: the predicate is the flat mark
    no_type = [{k: v for k, v in r.items() if k != 'type_event'} for r in SCALAR]
    write_json(tmp_path, no_type)
    data = make_loader(tmp_path, specs(**DIMS)).build_input(tmp_path, 'json', 'train')
    assert data['type_seqs'] == [[1, 0, 2], [3, 3]] and 'type_set_seqs' not in data
    write_json(tmp_path, [{k: v for k, v in r.items() if k != 'predicate'} for r in SCALAR])
    with pytest.raises(ValueError, match='predicate'):
        make_loader(tmp_path, specs(mark_projection='predicate', **DIMS)).build_input(tmp_path, 'json', 'train')


# ---------------------------------------------------------------- set-valued fields
SETS = [{'dim_process': 3, 'time_since_start': [0., 1., 2.], 'time_since_last_event': [0., 1., 1.],
         'type_event': [[2], [1, 0, 1], [0, 2]],
         'subject': [[1], [4, 3, 2], [0, 0]], 'predicate': [[1], [2, 0, 2], [3, 1]],
         'object': [[0], [1, 1, 0], [2, 2]],
         'text': [['x'], ['p', 'q', 'r'], ['s', 't']]},
        {'dim_process': 3, 'time_since_start': [0.5], 'time_since_last_event': [0.5],
         'type_event': [[1]], 'subject': [[2]], 'predicate': [[0]], 'object': [[3]], 'text': [['y']]}]


def test_set_valued_fields_masks_sizes_and_canonical_order(tmp_path):
    write_json(tmp_path, SETS)
    batch = batch_of(make_loader(tmp_path, specs(**DIMS)), tmp_path)
    # event 1 is sorted by (type, subject, object, predicate)
    assert batch['set_size'].tolist() == [[1, 3, 2], [1, 0, 0]]
    assert batch['set_mask'].shape == (2, 3, 3) and batch['set_mask'].dtype == torch.bool
    assert batch['set_mask'][0].tolist() == [[True, False, False], [True, True, True], [True, True, False]]
    assert not batch['set_mask'][1, 1:].any()
    assert batch['type_set_seqs'][0, 1].tolist() == [0, 1, 1]
    assert batch['type_set_seqs'][0, 2].tolist() == [0, 2, 3]  # pad id = num_event_types
    # elements move together: type 0 -> (s=3, p=0, o=1); the two type-1 elements sort by subject
    assert batch['subject_seqs'][0, 1].tolist() == [3, 2, 4]
    assert batch['predicate_seqs'][0, 1].tolist() == [0, 2, 2]
    assert batch['object_seqs'][0, 1].tolist() == [1, 0, 1]
    assert batch['subject_seqs'][1, 1].tolist() == [5, 5, 5] and batch['predicate_seqs'][1, 1, 0].item() == 4
    assert batch['text'][0] == [['x'], ['q', 'r', 'p'], ['s', 't']]
    # flat projection = first element after the sort; padded with pad_token_id
    assert batch['type_seqs'].tolist() == [[2, 0, 0], [1, 3, 3]]


def test_set_events_with_scalar_event_in_a_set_field_are_wrapped():
    data = {'time_seqs': [[0., 1.]], 'time_delta_seqs': [[0., 1.]], 'type_seqs': [[1, [2, 0]]]}
    out = finalize_structured(data, specs(), 'type_event')
    assert out['type_set_seqs'] == [[[1], [0, 2]]] and out['type_seqs'] == [[1, 0]]


def test_empty_set_and_unequal_lengths_raise():
    data = {'time_seqs': [[0.]], 'time_delta_seqs': [[0.]], 'type_seqs': [[[]]]}
    with pytest.raises(ValueError, match='non-empty'):
        finalize_structured(data, specs(), 'type_event')
    with pytest.raises(ValueError, match='equal lengths'):
        sort_event({'subject': [1, 2], 'predicate': [1]})


def test_max_set_size_truncates_with_one_warning():
    data = {'time_seqs': [[0., 1.]], 'time_delta_seqs': [[0., 1.]], 'type_seqs': [[[2, 1, 0, 0], [1]]],
            'text_seqs': [[['c', 'b', 'a1', 'a2'], 'z']]}
    with mock.patch.object(structured.logger, 'warning') as warn:
        out = finalize_structured(data, specs(max_set_size=2), 'type_event', 'train')
    assert warn.call_count == 1 and 'max_set_size=2' in warn.call_args[0][0]
    assert out['type_set_seqs'] == [[[0, 0], [1]]]
    assert out['text_seqs'] == [[['a1', 'a2'], ['z']]]


# ---------------------------------------------------------------- group policy
def grec(times, types, subject=None, predicate=None, obj=None, text=None, score_mask=None, window_end=None):
    deltas = [0.] + [b - a for a, b in zip(times, times[1:])]
    rec = {'time_since_start': list(times), 'type_event': list(types), 'time_since_last_event': deltas}
    for name, value in (('subject', subject), ('predicate', predicate), ('object', obj), ('text', text),
                        ('score_mask', score_mask), ('window_end', window_end)):
        if value is not None:
            rec[name] = value
    return rec


def test_group_keeps_multiplicities_and_sorts_canonically():
    rec = grec([0., 1., 1., 1., 3., 3.], [2, 1, 1, 0, 2, 2])
    out, = apply_tie_policy([rec], 'group')
    assert out['time_since_start'] == [0., 1., 3.]
    assert out['type_event'] == [[2], [0, 1, 1], [2, 2]]  # repeats kept, sorted
    assert out['time_since_last_event'] == [0., 1., 2.]   # recomputed
    assert rec['type_event'] == [2, 1, 1, 0, 2, 2]        # input untouched


def test_group_triples_sort_by_mark_subject_object_and_text_follows():
    rec = grec([0., 1., 1., 1.], [0, 0, 0, 0], subject=[1, 5, 2, 2], predicate=[1, 1, 0, 0],
               obj=[1, 3, 4, 4], text=['a', 'b', 'c', 'd'])
    out, = apply_tie_policy([rec], 'group', mark_key='predicate')
    assert out['predicate'] == [[1], [0, 0, 1]]
    assert out['subject'] == [[1], [2, 2, 5]] and out['object'] == [[1], [4, 4, 3]]
    assert out['text'] == [['a'], ['c', 'd', 'b']]      # text follows its element
    assert out['type_event'] == [[0], [0, 0, 0]]


def test_group_score_mask_is_any_and_window_end_unchanged():
    rec = grec([0., 1., 1., 2., 2.], [0, 1, 2, 0, 1], score_mask=[False, False, True, False, False],
               window_end=5.)
    out, = apply_tie_policy([rec], 'group')
    assert out['score_mask'] == [False, True, False] and out['window_end'] == 5.


def test_group_text_concatenated_in_event_order_when_not_per_element():
    rec = grec([0., 1., 1.], [0, 1, 2], text=['a', 'bb', 'c'])
    out, = apply_tie_policy([rec], 'group')
    assert out['text'] == [['a'], ['bb', 'c']]   # sorted with types 1, 2 (already in order)
    rec = grec([0., 1., 1.], [0, 2, 1], text=['a', 'two', 'one'])
    out, = apply_tie_policy([rec], 'group')
    assert out['text'] == [['a'], ['one', 'two']]


def test_group_without_ties_makes_singletons_and_keeps_gaps():
    rec = grec([0., 0.5, 2.], [1, 0, 2], text=['a', 'b', 'c'])
    out, = apply_tie_policy([rec], 'group')
    assert out['type_event'] == [[1], [0], [2]] and out['text'] == [['a'], ['b'], ['c']]
    assert out['time_since_last_event'] == rec['time_since_last_event']


def test_group_end_marker_stays_separate():
    rec = grec([0., 1., 1., 1.], [0, 1, 1, -1])
    out, = apply_tie_policy([rec], 'group')
    assert out['type_event'] == [[0], [1, 1], [-1]]


def test_group_tie_statistics_report_sizes_and_multiplicities():
    recs = [grec([0., 1., 1., 1., 2., 2.], [0, 1, 1, 0, 2, 3]), grec([0., 1.], [0, 1])]
    stats = group_tie_statistics(recs)
    assert stats['num_groups'] == 2 and stats['largest_group'] == 3 and stats['events_in_groups'] == 5
    assert stats['group_sizes'] == {2: 1, 3: 1}
    assert stats['groups_with_repeats'] == 1                    # {0, 1, 1}
    assert stats['multiplicities'] == {1: 3, 2: 1} and stats['max_multiplicity'] == 2
    assert group_tie_statistics([grec([0., 1.], [0, 1])])['num_groups'] == 0


# ---------------------------------------------------------------- loader level
def test_loader_group_policy_batches_multisets(tmp_path):
    records = [{'dim_process': 3, 'time_since_start': [0., 1., 1., 1., 2.],
                'time_since_last_event': [0., 1., 0., 0., 1.], 'type_event': [2, 1, 1, 0, 2],
                'subject': [0, 1, 1, 2, 0], 'predicate': [0, 1, 1, 0, 2], 'object': [1, 0, 0, 1, 1],
                'text': ['a', 'b', 'c', 'd', 'e']},
               {'dim_process': 3, 'time_since_start': [0.5, 1.5], 'time_since_last_event': [0.5, 1.0],
                'type_event': [1, 0], 'subject': [0, 0], 'predicate': [0, 1], 'object': [0, 0],
                'text': ['f', 'g']}]
    write_json(tmp_path, records)
    loader = make_loader(tmp_path, specs(dim_entity=3, dim_predicate=3), tie_policy='group')
    batch = batch_of(loader, tmp_path)
    assert batch['time_seqs'].tolist() == [[0., 1., 2.], [0.5, 1.5, 3.]]
    assert batch['time_delta_seqs'][0].tolist() == [0., 1., 1.]
    assert batch['set_size'].tolist() == [[1, 3, 1], [1, 1, 0]]
    assert batch['type_set_seqs'][0, 1].tolist() == [0, 1, 1]
    assert batch['predicate_seqs'][0, 1].tolist() == [0, 1, 1]
    assert batch['subject_seqs'][0, 1].tolist() == [2, 1, 1]
    assert batch['type_seqs'].tolist() == [[2, 0, 2], [1, 0, 3]]
    assert batch['text'][0] == [['a'], ['d', 'b', 'c'], ['e']]
    stats = loader.tie_stats['splits']['train']
    assert stats['groups']['group_sizes'] == {3: 1} and stats['groups']['max_multiplicity'] == 2


def test_loader_group_policy_on_flat_data(tmp_path):
    write_json(tmp_path, [{'dim_process': 3, 'time_since_start': [0., 1., 1.],
                           'time_since_last_event': [0., 1., 0.], 'type_event': [1, 2, 1]}])
    batch = batch_of(make_loader(tmp_path, tie_policy='group', batch_size=1), tmp_path)
    assert batch['type_seqs'].tolist() == [[1, 1]]
    assert batch['type_set_seqs'].tolist() == [[[1, 3], [1, 2]]]
    assert batch['set_mask'].tolist() == [[[True, False], [True, True]]]


def test_other_tie_policies_permute_structured_fields(tmp_path):
    write_json(tmp_path, [{'dim_process': 3, 'time_since_start': [0., 1., 1.],
                           'time_since_last_event': [0., 1., 0.], 'type_event': [0, 2, 1],
                           'subject': [0, 1, 2], 'predicate': [0, 1, 2], 'object': [2, 1, 0],
                           'text': ['a', 'b', 'c']}])
    loader = make_loader(tmp_path, specs(dim_entity=3, dim_predicate=3), tie_policy='epsilon',
                         tie_epsilon=0.1, tie_order='type', batch_size=1)
    data = loader.build_input(tmp_path, 'json', 'train')
    assert data['type_seqs'] == [[0, 1, 2]] and data['subject_seqs'] == [[0, 2, 1]]
    assert data['text_seqs'] == [['a', 'c', 'b']]


def test_time_split_slices_structured_fields():
    record = {'dim_process': 3, 'time_since_start': [1., 2., 3.], 'time_since_last_event': [1., 1., 1.],
              'type_event': [[0, 1], [2], [1]], 'subject': [[1, 2], [0], [3]], 'predicate': [[0, 0], [1], [2]],
              'object': [[0, 1], [1], [2]], 'text': [['a', 'b'], ['c'], ['d']]}
    out = time_split([record], 1.5, 2.5)
    assert out['train'][0]['type_event'] == [[0, 1]] and out['train'][0]['text'] == [['a', 'b']]
    assert out['valid'][0]['subject'] == [[1, 2], [0]]
    assert out['test'][0]['predicate'] == [[0, 0], [1], [2]]
    assert len(out['valid'][0]['score_mask']) == 2


def test_pkl_alias_and_structured(tmp_path):
    import pickle
    events = [[{'time_since_start': 0., 'time_since_last_event': 0., 'type': 1, 'subject': 0, 'predicate': 2,
                'object': 1},
               {'time_since_start': 1., 'time_since_last_event': 1., 'type': 0, 'subject': 1, 'predicate': 1,
                'object': 0}]]
    with open(tmp_path / 'train.pkl', 'wb') as handle:
        pickle.dump({'dim_process': 3, 'train': events}, handle)
    config = DataConfig(train_dir=str(tmp_path / 'train.pkl'), data_format='pkl',
                        specs=specs(dim_entity=2, dim_predicate=3))
    data = TPPDataLoader(config, batch_size=1).build_input(str(tmp_path / 'train.pkl'), 'pkl', 'train')
    assert data['type_seqs'] == [[1, 0]] and data['predicate_seqs'] == [[2, 1]]


# ---------------------------------------------------------------- config
def test_schema_validation_and_yaml_round_trip():
    with pytest.raises(ValueError, match='mutually exclusive'):
        DataSpecConfig(dim_entity=5, dim_subject=3)
    with pytest.raises(ValueError, match='mutually exclusive'):
        DataSpecConfig(dim_entity=5, dim_object=3)
    for bad in (dict(mark_projection='subject'), dict(dim_predicate=0), dict(max_set_size=-1),
                dict(dim_subject=1.5)):
        with pytest.raises(ValueError):
            DataSpecConfig(**bad)
    cfg = DataSpecConfig(dim_entity=5, dim_predicate=4, mark_projection='predicate', max_set_size=3)
    again = DataSpecConfig.parse_from_yaml_config(cfg.get_yaml_config())
    assert (again.dim_entity, again.dim_predicate, again.mark_projection, again.max_set_size) == (5, 4,
                                                                                                'predicate', 3)
    assert DataSpecConfig().mark_projection == 'type_event' and DataSpecConfig().dim_subject is None
    full = DataConfig(train_dir='a.json', tie_policy='group', specs=cfg)
    assert DataConfig.parse_from_yaml_config(full.get_yaml_config()).data_specs.dim_entity == 5


# ---------------------------------------------------------------- models ignore the extra keys
def test_model_loss_unchanged_by_structured_batch_keys(model_config_factory, contract_batch, contract_cpu):
    torch.manual_seed(5)
    model = BaseModel.generate_model_from_config(model_config_factory('NHP'))
    model.eval()
    batch = dict(contract_batch)
    with torch.no_grad():
        torch.manual_seed(1)
        loss, count = model.loglike_loss(**batch)
        shape = tuple(batch['type_seqs'].shape)
        extra = dict(batch, subject_seqs=torch.zeros(shape, dtype=torch.long),
                     predicate_seqs=torch.zeros(shape, dtype=torch.long),
                     object_seqs=torch.zeros(shape, dtype=torch.long),
                     type_set_seqs=torch.zeros(shape + (2,), dtype=torch.long),
                     set_mask=torch.ones(shape + (2,), dtype=torch.bool),
                     set_size=torch.full(shape, 2), text=[['a'] * shape[1]] * shape[0])
        torch.manual_seed(1)
        loss_extra, count_extra = model.loglike_loss(**extra)
        model.predict_one_step_at_every_event(**extra)
    assert count == count_extra and torch.equal(loss, loss_extra)


def test_batch_encoding_to_device_keeps_text(tmp_path):
    write_json(tmp_path, SCALAR)
    batch = batch_of(make_loader(tmp_path, specs(**DIMS)), tmp_path).to('cpu')
    assert batch['text'][1] == ['d', 'e'] and isinstance(batch['subject_seqs'], torch.Tensor)
