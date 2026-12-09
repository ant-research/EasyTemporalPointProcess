"""Ranking metrics: MRR, Hits@k (types, subjects, objects) and NDCG@k (groups) (#211)."""
import json
import math

import numpy as np
import pytest
import torch
import yaml

import easy_tpp.default_registers.register_metrics as metrics_module
from easy_tpp.config_factory import RunnerConfig
from easy_tpp.model import BaseModel
from easy_tpp.model.ranking import _rank, rank_true_marks
from easy_tpp.runner import Runner
from easy_tpp.utils import MetricsHelper, logger

from tests.test_structured_marks import DIMS, NUM_O, NUM_P, NUM_S, make_records
from tests.test_structured_marks import batch as structured_batch  # noqa: F401  (fixture)
from tests.test_structured_marks import build as build_structured
from tests.test_structured_sets import build as build_groups
from tests.test_structured_sets import day_records, groups  # noqa: F401  (fixture)


@pytest.fixture(autouse=True)
def _offline(local_datasets):
    yield


def test_rank_with_ties_and_exclusions():
    scores = torch.tensor([[0.1, 0.5, 0.5, 0.9], [3.0, 1.0, 2.0, 0.0]])
    target = torch.tensor([1, 2])
    assert _rank(scores, target).tolist() == [2.5, 2.0]          # tie with one other: average of ranks 2 and 3
    exclude = torch.tensor([[False, False, True, True], [True, False, False, False]])
    assert _rank(scores, target, exclude).tolist() == [1.0, 1.0]


def test_ndcg_hand_example():
    scores = np.array([[0.9, 0.1, 0.5], [0.1, 0.2, 0.3]])
    counts = np.array([[2, 0, 1], [1, 0, 0]])
    # event 1: order 0, 2, 1 -> ideal; event 2: order 2, 1, 0 -> 1 / log2(4) over ideal 1
    assert metrics_module.ndcg(scores, counts, 3) == pytest.approx((1 + 1 / math.log2(4)) / 2)
    assert metrics_module.ndcg(scores, counts, 1) == pytest.approx(0.5)


def test_rank_metrics_from_ranks():
    ranks = {'type': np.array([1., 2., 4., 20.]), 'subject': np.array([1., 1.])}
    fn = MetricsHelper.get_metrics_callback_from_names(
        ['mrr', 'hits_at_1', 'hits_at_3', 'hits_at_10', 'subject_mrr', 'object_mrr'])
    out = fn(None, None, ranks=ranks)
    assert out['mrr'] == pytest.approx(np.mean([1, .5, .25, .05]))
    assert out['hits_at_1'] == .25 and out['hits_at_3'] == .5 and out['hits_at_10'] == .75
    assert out['subject_mrr'] == 1.0 and 'object_mrr' not in out     # no object ranks -> None


def test_type_ranks_match_the_intensities(model_config_factory, contract_batch, contract_cpu):
    config = model_config_factory('NHP')
    torch.manual_seed(0)
    model = BaseModel.generate_model_from_config(config).eval()
    ranks = rank_true_marks(model, contract_batch)['type']
    b = contract_batch
    with torch.no_grad():
        lam = model.compute_intensities_at_sample_times(
            b['time_seqs'][:, :-1], b['time_delta_seqs'][:, :-1], b['type_seqs'][:, :-1],
            b['time_delta_seqs'][:, 1:, None], max_steps=b['type_seqs'].size(1) - 1)[:, :, 0, :model.num_event_types]
    mask = b['seq_non_pad_mask'].bool()
    valid = mask[:, :-1] & mask[:, 1:]
    expected = []
    for row, step in valid.nonzero().tolist():
        s = lam[row, step]
        t = b['type_seqs'][row, step + 1]
        expected.append(float((s > s[t]).sum()) + 1 + float((s == s[t]).sum() - 1) / 2)
    assert ranks.tolist() == expected


def test_left_padding_gives_the_same_ranks(model_config_factory, tmp_path, contract_cpu):
    from tests.test_structured_events_data import make_loader, specs, write_json
    write_json(tmp_path, make_records())
    batches = {}
    for side in ('right', 'left'):
        loader = make_loader(tmp_path, specs(**{**DIMS, 'padding_side': side}), batch_size=3)
        batches[side] = dict(next(iter(loader.get_loader('train'))))
    model = build_structured(model_config_factory, 'NHP')
    right, left = rank_true_marks(model, batches['right']), rank_true_marks(model, batches['left'])
    for key in ('type', 'subject', 'object'):
        torch.testing.assert_close(right[key].sort().values, left[key].sort().values)


def test_structured_ranks_are_teacher_forced(model_config_factory, structured_batch, contract_cpu):  # noqa: F811
    model = build_structured(model_config_factory, 'THP')
    ranks = rank_true_marks(model, structured_batch)
    s_logits, o_logits, _ = model.structured_heads(
        model.layer_type_emb, structured_batch['type_seqs'], structured_batch['subject_seqs'],
        structured_batch['object_seqs'], structured_batch['time_delta_seqs'], structured_batch['predicate_seqs'],
        structured_batch['seq_non_pad_mask'])
    mask = structured_batch['seq_non_pad_mask'].bool()
    valid = mask[:, :-1] & mask[:, 1:]
    s_true, o_true = structured_batch['subject_seqs'][:, 1:], structured_batch['object_seqs'][:, 1:]
    torch.testing.assert_close(ranks['subject'], _rank(s_logits[valid].detach(), s_true[valid]))
    torch.testing.assert_close(ranks['object'], _rank(o_logits[valid].detach(), o_true[valid]))
    assert ranks['subject'].min() >= 1 and ranks['subject'].max() <= NUM_S


def test_group_ranks_are_filtered(model_config_factory, groups, contract_cpu):  # noqa: F811
    """Other true subjects/objects of the same group are removed; ranks never exceed the raw ranks."""
    model = build_groups(model_config_factory, 'NHP')
    ranks = rank_true_marks(model, groups)
    assert {'group_scores', 'group_counts', 'subject', 'object'} <= set(ranks)
    assert ranks['group_scores'].shape == ranks['group_counts'].shape and ranks['group_scores'].shape[-1] == NUM_P
    heads, marks = model.structured_heads, model.layer_type_emb
    types, deltas, mask = groups['type_seqs'], groups['time_delta_seqs'], groups['seq_non_pad_mask']
    with torch.no_grad(), marks.bind_set(types, groups['predicate_seqs'], groups['set_mask'],
                                         subject=groups['subject_seqs'], obj=groups['object_seqs']):
        h = heads.history_from_embeddings(marks(types[:, :-1]), deltas, mask)
        valid = mask[:, 1:].bool() & mask[:, :-1].bool()
        el = groups['set_mask'][:, 1:].bool() & valid[..., None]
        rows, steps, _ = el.nonzero(as_tuple=True)
        p, s, o = (groups[k][:, 1:][el] for k in ('predicate_seqs', 'subject_seqs', 'object_seqs'))
        raw_s = _rank(heads.subject_logits(marks, h[rows, steps], p), s)
        raw_o = _rank(heads.object_logits(marks, h[rows, steps], p, s), o)
    assert len(ranks['subject']) == len(raw_s)
    assert (ranks['subject'] <= raw_s).all() and (ranks['object'] <= raw_o).all()
    # the data have a group with two elements of predicate 0 and different subjects: some rank improves or ties
    same_group_same_p = 0
    for r, st in set(zip(rows.tolist(), steps.tolist())):
        sel = (rows == r) & (steps == st)
        same_group_same_p += int(len(set(zip(p[sel].tolist(), s[sel].tolist()))) < sel.sum().item()
                                 or len(set(p[sel].tolist())) < sel.sum().item())
    assert same_group_same_p > 0


def test_runner_reports_ranking_metrics(tmp_path, monkeypatch, model_config_factory, contract_cpu):
    monkeypatch.chdir(tmp_path)
    data_path = tmp_path / 'data.json'
    data_path.write_text(json.dumps(day_records()))
    model_config = model_config_factory('THP').get_yaml_config()
    model_config.update(structured_marks=True, set_marks=True)
    names = ['ndcg_at_5', 'ndcg_at_10', 'subject_mrr', 'object_hits_at_1', 'object_hits_at_10']
    raw = dict(
        base_config=dict(stage='train', backend='torch', dataset_id='local', runner_id='std_tpp',
                         model_id='THP', exp_id='rank', base_dir=str(tmp_path / 'runs')),
        data_config=dict(train_dir=str(data_path), valid_dir=str(data_path), test_dir=str(data_path),
                         data_format='json', tie_policy='group',
                         data_specs=dict(num_event_types=NUM_P, pad_token_id=NUM_P, padding_side='right', **DIMS)),
        model_config=model_config,
        trainer_config=dict(batch_size=2, max_epoch=1, shuffle=False, gpu=-1, seed=71, use_tfb=False, metrics=names))
    original = set(logger.handlers)
    try:
        runner = Runner.build_from_config(RunnerConfig.parse_from_yaml_config(yaml.safe_load(yaml.safe_dump(raw)),
                                                                              direct_parse=True))
        assert not runner.model_wrapper.needs_prediction and runner.model_wrapper.needs_ranks
        runner.train()
        out = runner.evaluate()
        for name in names:
            assert 0 <= out[name] <= 1, name
        assert out['object_hits_at_1'] <= out['object_hits_at_10']
    finally:
        for handler in set(logger.handlers) - original:
            logger.removeHandler(handler)
