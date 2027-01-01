"""Opt-in beginning-of-stream (BOS) event (data_specs.prepend_bos)."""
import json

import pytest
import torch

from easy_tpp.config_factory import DataConfig, DataSpecConfig
from easy_tpp.model import BaseModel
from easy_tpp.preprocess.data_loader import TPPDataLoader

SPEC = dict(num_event_types=3, pad_token_id=3, padding_side='right')
BOS = 4

RECORDS = [
    {'dim_process': 3, 'time_since_start': [0.5, 1.0, 2.0, 2.5, 4.0],
     'time_since_last_event': [0.5, 0.5, 1.0, 0.5, 1.5], 'type_event': [0, 2, 1, 0, 1]},
    {'dim_process': 3, 'time_since_start': [0.0, 1.0, 3.0],
     'time_since_last_event': [0.0, 1.0, 2.0], 'type_event': [2, 2, 0]},
]


@pytest.fixture(autouse=True)
def _offline(local_datasets):
    yield


def write(root, records):
    for name in ('train', 'dev', 'test'):
        (root / f'{name}.json').write_text(json.dumps(records), encoding='utf-8')


def make_loader(root, bos=True, batch_size=2, tie_kwargs=None, **specs):
    data_specs = DataSpecConfig(**{**SPEC, 'prepend_bos': bos, **specs})
    config = DataConfig(train_dir=str(root), valid_dir=str(root), test_dir=str(root),
                        specs=data_specs, **(tie_kwargs or {}))
    return TPPDataLoader(config, batch_size=batch_size)


def first_batch(loader):
    return dict(next(iter(loader.get_loader('train'))))


# ------------------------------------------------------------------ config
def test_config_ids_and_defaults():
    off = DataSpecConfig(**SPEC)
    assert off.prepend_bos is False and off.num_event_types_pad == 4 and off.bos_token_id is None
    on = DataSpecConfig(**SPEC, prepend_bos=True)
    assert on.num_event_types_pad == 5 and on.bos_token_id == BOS
    assert on.pad_token_id == 3
    again = on.copy()
    assert again.prepend_bos and again.num_event_types_pad == 5 and again.bos_token_id == BOS


def test_config_validation():
    with pytest.raises(ValueError, match='num_event_types'):
        DataSpecConfig(pad_token_id=3, prepend_bos=True)
    with pytest.raises(ValueError, match='collides'):
        DataSpecConfig(num_event_types=3, pad_token_id=4, prepend_bos=True)
    with pytest.raises(ValueError, match="truncation_side='left'"):
        DataSpecConfig(**SPEC, prepend_bos=True, truncation_side='left')
    DataSpecConfig(**SPEC, prepend_bos=False, truncation_side='left')


# ------------------------------------------------------------------ batches
def test_off_is_unchanged(tmp_path):
    write(tmp_path, RECORDS)
    batch = first_batch(make_loader(tmp_path, bos=False))
    assert batch['time_seqs'].shape == (2, 5) and BOS not in batch['type_seqs']
    assert batch['type_seqs'].tolist() == [[0, 2, 1, 0, 1], [2, 2, 0, 3, 3]]
    assert batch['time_delta_seqs'][0].tolist() == [0.5, 0.5, 1.0, 0.5, 1.5]
    assert list(batch) == ['time_seqs', 'time_delta_seqs', 'type_seqs', 'seq_non_pad_mask', 'attention_mask']
    assert batch['seq_non_pad_mask'].sum(-1).tolist() == [5, 3]


def test_on_prepends_bos(tmp_path):
    write(tmp_path, RECORDS)
    batch = first_batch(make_loader(tmp_path))
    assert batch['time_seqs'].shape == (2, 6)  # one longer
    assert batch['type_seqs'][:, 0].tolist() == [BOS, BOS]
    assert batch['type_seqs'][0].tolist() == [BOS, 0, 2, 1, 0, 1]
    assert batch['type_seqs'][1].tolist() == [BOS, 2, 2, 0, 3, 3]
    assert batch['time_seqs'][0].tolist() == [0.0, 0.5, 1.0, 2.0, 2.5, 4.0]
    assert batch['time_seqs'][1, :4].tolist() == [0.0, 0.0, 1.0, 3.0]
    # first real gap = t_1 - window_start (0 by default); later gaps unchanged
    assert batch['time_delta_seqs'][0].tolist() == [0.0, 0.5, 0.5, 1.0, 0.5, 1.5]
    assert batch['time_delta_seqs'][1, :4].tolist() == [0.0, 0.0, 1.0, 2.0]
    assert batch['seq_non_pad_mask'].sum(-1).tolist() == [6, 4]
    assert not batch['attention_mask'][0, 0, 0] and batch['attention_mask'][0, 0, 1]


def test_window_start_column(tmp_path):
    records = [dict(RECORDS[0], window_start=0.25), dict(RECORDS[1], window_start=None)]
    write(tmp_path, records)
    batch = first_batch(make_loader(tmp_path))
    assert batch['time_seqs'][0, :2].tolist() == [0.25, 0.5]
    assert batch['time_delta_seqs'][0, :3].tolist() == [0.0, 0.25, 0.5]
    assert batch['time_seqs'][1, :2].tolist() == [0.0, 0.0]  # missing value defaults to 0
    assert 'window_start' not in batch


def test_window_start_after_first_event_raises(tmp_path):
    write(tmp_path, [dict(RECORDS[0], window_start=0.75)])
    with pytest.raises(ValueError, match='window_start'):
        first_batch(make_loader(tmp_path, batch_size=1))


def test_window_start_ignored_when_off(tmp_path):
    write(tmp_path, [dict(RECORDS[0], window_start=0.25)])
    batch = first_batch(make_loader(tmp_path, bos=False, batch_size=1))
    assert batch['time_seqs'][0].tolist() == RECORDS[0]['time_since_start']


def test_rescale_time_scales_bos_time(tmp_path):
    write(tmp_path, [dict(RECORDS[0], window_start=0.25)])
    loader = make_loader(tmp_path, batch_size=1, rescale_time=True, time_scale=0.5)
    batch = first_batch(loader)
    assert batch['time_seqs'][0, :3].tolist() == [0.5, 1.0, 2.0]
    assert batch['time_delta_seqs'][0, :3].tolist() == [0.0, 0.5, 1.0]


def test_automatic_time_scale_ignores_bos_gap(tmp_path):
    write(tmp_path, RECORDS)
    on = make_loader(tmp_path, rescale_time=True)
    off = make_loader(tmp_path, bos=False, rescale_time=True)
    first_batch(on), first_batch(off)
    assert on.time_scale == off.time_scale


def test_left_padding(tmp_path):
    write(tmp_path, RECORDS)
    batch = first_batch(make_loader(tmp_path, padding_side='left'))
    assert batch['type_seqs'][0].tolist() == [BOS, 0, 2, 1, 0, 1]
    assert batch['type_seqs'][1].tolist() == [3, 3, BOS, 2, 2, 0]
    assert batch['seq_non_pad_mask'][1].tolist() == [False, False, True, True, True, True]


def test_ties_apply_before_bos(tmp_path):
    tied = [{'dim_process': 3, 'time_since_start': [1.0, 1.0, 2.0],
             'time_since_last_event': [1.0, 0.0, 1.0], 'type_event': [0, 1, 2]}]
    write(tmp_path, tied)
    loader = make_loader(tmp_path, batch_size=1,
                         tie_kwargs=dict(tie_policy='epsilon', tie_epsilon=0.01))
    batch = first_batch(loader)
    times = batch['time_seqs'][0].tolist()
    assert times[0] == 0.0 and times[1] == 1.0
    assert times[2] == pytest.approx(1.01, abs=1e-5)  # the tie is separated, BOS is not a tie
    assert batch['type_seqs'][0].tolist() == [BOS, 0, 1, 2]
    assert batch['time_delta_seqs'][0, 1].item() == pytest.approx(1.0)
    assert loader.tie_stats['splits']['train']['zero_gaps'] == 1  # counted on real events only


def test_score_mask_gets_false_for_bos(tmp_path):
    records = [dict(RECORDS[0], score_mask=[False, False, True, True, True],
                    score_start=1.0, window_end=5.0)]
    write(tmp_path, records)
    batch = first_batch(make_loader(tmp_path, batch_size=1))
    assert batch['score_mask'][0].tolist() == [False, False, False, True, True, True]
    assert batch['time_seqs'].shape[1] == 6


def test_statistics_exclude_bos(tmp_path):
    write(tmp_path, RECORDS)
    stats = make_loader(tmp_path).get_statistics('train')
    assert BOS not in stats['event_type_distribution']
    assert sum(stats['event_type_distribution'].values()) == 8


# ------------------------------------------------------------------ structured fields
STRUCT = [{'dim_process': 3, 'time_since_start': [1.0, 2.0], 'time_since_last_event': [1.0, 1.0],
           'type_event': [0, 1], 'subject': [0, 1], 'object': [2, 0], 'predicate': [1, 0]},
          {'dim_process': 3, 'time_since_start': [0.5], 'time_since_last_event': [0.5],
           'type_event': [2], 'subject': [1], 'object': [1], 'predicate': [0]}]


def test_structured_fields_get_pad_ids(tmp_path):
    write(tmp_path, STRUCT)
    batch = first_batch(make_loader(tmp_path, dim_entity=3, dim_predicate=2))
    assert batch['subject_seqs'][:, 0].tolist() == [3, 3]
    assert batch['object_seqs'][:, 0].tolist() == [3, 3]
    assert batch['predicate_seqs'][:, 0].tolist() == [2, 2]
    assert batch['subject_seqs'].shape == batch['type_seqs'].shape
    assert batch['subject_seqs'][0, 1:].tolist() == [0, 1]


SETS = [{'dim_process': 3, 'time_since_start': [1.0, 2.0], 'time_since_last_event': [1.0, 1.0],
         'type_event': [[0, 1], [2]]},
        {'dim_process': 3, 'time_since_start': [0.5], 'time_since_last_event': [0.5],
         'type_event': [[1]]}]


def test_set_baseline_size_ignores_bos(tmp_path):
    from easy_tpp.model.baselines import build_count_tables, baseline_set_predictions

    # The two real groups have sizes 2 and 1. Their median rounds up to 2.
    write(tmp_path, SETS[:1])
    plain = build_count_tables(make_loader(tmp_path, bos=False).train_loader(), 3)
    batch = first_batch(make_loader(tmp_path))
    tables = build_count_tables([batch], 3)
    assert tables['median_group_size'] == plain['median_group_size'] == 2
    predictions = baseline_set_predictions(batch, tables, 3)
    assert predictions['train_frequent_types'].tolist() == [[[1, 1, 0], [1, 1, 0]]]


def test_set_valued_events_get_empty_bos_set(tmp_path):
    write(tmp_path, SETS)
    batch = first_batch(make_loader(tmp_path))
    assert batch['type_seqs'][:, 0].tolist() == [BOS, BOS]
    assert batch['set_size'][:, 0].tolist() == [0, 0]
    assert not batch['set_mask'][:, 0].any()
    assert batch['type_set_seqs'][:, 0].eq(3).all()  # pad id in every slot
    assert batch['set_size'][0, 1:3].tolist() == [2, 1]
    assert batch['type_set_seqs'][0, 1, :2].tolist() == [0, 1]


# ------------------------------------------------------------------ models
MODELS = ['NHP', 'THP', 'RMTPP', 'IntensityFree']


def build(factory, name, pad):
    config = factory(name)
    config.num_event_types_pad = pad
    torch.manual_seed(3)
    return BaseModel.generate_model_from_config(config)


@pytest.mark.parametrize('name', MODELS)
def test_every_real_event_is_scored(name, tmp_path, model_config_factory, contract_cpu):
    write(tmp_path, RECORDS)
    off = first_batch(make_loader(tmp_path, bos=False))
    on = first_batch(make_loader(tmp_path))
    model_off = build(model_config_factory, name, 4)
    model_on = build(model_config_factory, name, 5)
    model_off.eval(), model_on.eval()
    loss_off, n_off = model_off.loglike_loss(**off)
    loss_on, n_on = model_on.loglike_loss(**on)
    real_events = sum(len(r['type_event']) for r in RECORDS)
    assert n_off == real_events - 2          # first event of each sequence only conditions
    assert n_on == real_events               # BOS conditions, every real event is scored
    assert n_on == n_off + len(RECORDS)
    assert torch.isfinite(loss_off) and torch.isfinite(loss_on)


@pytest.mark.parametrize('name', ['NHP', 'THP'])
def test_bos_training_step_is_finite(name, tmp_path, model_config_factory, contract_cpu):
    write(tmp_path, RECORDS)
    on = first_batch(make_loader(tmp_path))
    model = build(model_config_factory, name, 5)
    model.train()
    loss, count = model.loglike_loss(**on)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert count == int(on['seq_non_pad_mask'][:, 1:].sum())


@pytest.mark.parametrize('name', ['NHP', 'THP'])
def test_predictions_never_output_bos(name, tmp_path, model_config_factory, contract_cpu):
    write(tmp_path, RECORDS)
    on = first_batch(make_loader(tmp_path))
    model = build(model_config_factory, name, 5)
    model.eval()
    with torch.no_grad():
        dtimes, types = model.predict_one_step_at_every_event(**on)[:2]
    assert types.max() < model.num_event_types and types.min() >= 0
    assert dtimes.shape == (2, 5)
    # labels (positions 1:) are the real events, never the BOS id
    assert (on['type_seqs'][:, 1:] != BOS).all()
