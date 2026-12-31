"""Count baselines: hand-computed ranks and integration checks (CPU only)."""
import numpy as np
import pytest
import torch

from easy_tpp.model.baselines import build_count_tables, baseline_ranks, baseline_set_predictions
from easy_tpp.model.ranking import rank_true_marks
from easy_tpp.utils import MetricsHelper
from tests.test_runner_evaluate import tiny_runner_config
from tests.test_structured_marks import build as build_structured
from tests.test_set_marks import build as build_set


def batch(types, **fields):
    types = torch.tensor(types, dtype=torch.long)
    times = torch.arange(types.shape[1], dtype=torch.float).expand_as(types)
    return dict(type_seqs=types, time_seqs=times, time_delta_seqs=torch.ones_like(times),
                seq_non_pad_mask=types.lt(3),
                **{key: torch.tensor(value) for key, value in fields.items()})


def test_frequency_average_ties_and_training_only():
    train = batch([[0, 0, 1, 1]])
    held_out = batch([[0, 2, 1, 0]])
    tables = build_count_tables([train], 3)
    assert tables['type'].tolist() == [2, 2, 0]
    ranks = baseline_ranks(held_out, tables, 3)['train_frequency']['type']
    assert ranks.tolist() == [3, 1.5, 1.5]
    assert tables['type'][2] == 0  # held-out type never enters the training table


def test_conditional_bos_keeps_first_target_and_score_mask():
    tables = build_count_tables([batch([[0, 1, 0, 0]])], 3)
    held_out = batch([[4, 1, 0, 2]], score_mask=[[0, 1, 1, 0]])
    held_out['seq_non_pad_mask'] = held_out['type_seqs'].ne(3)  # BOS (4) is not padding (3).
    ranks = baseline_ranks(held_out, tables, 3)['train_conditional']['type']
    assert ranks.tolist() == [2, 1]


def test_ranking_baselines_after_bos(tmp_path):
    from easy_tpp.config_factory import DataSpecConfig
    from easy_tpp.runner import Runner

    config = tiny_runner_config(tmp_path)
    config.data_config.data_specs = DataSpecConfig(num_event_types=2, pad_token_id=2, prepend_bos=True)
    config.trainer_config.metrics = ['mrr', 'hits_at_1']
    config.trainer_config.report_baselines = True
    config.update_config()
    baselines = Runner.build_from_config(config).evaluate()['baselines']

    # Each sequence is BOS, 0, 1, 0. Marginals rank 0 first and 1 second.
    assert baselines['train_frequency']['mrr'] == pytest.approx((1 + 0.5 + 1) / 3)
    # Use the marginal for the first real event and the two learned bigrams thereafter.
    assert baselines['train_conditional']['hits_at_1'] == pytest.approx(1.0)


def test_bigram_and_structured_backoff():
    train = batch([[0, 1, 0, 1]], subject_seqs=[[0, 0, 0, 0]],
                  predicate_seqs=[[0, 0, 0, 0]], object_seqs=[[0, 1, 1, 1]])
    tables = build_count_tables([train], 3, 2, 3, 2)
    test = batch([[0, 1, 0, 2]], subject_seqs=[[0, 0, 1, 1]],
                 predicate_seqs=[[0, 0, 0, 1]], object_seqs=[[0, 1, 1, 1]])
    out = baseline_ranks(test, tables, 3)['train_conditional']
    assert out['type'].tolist() == [1, 1, 2.5]
    # The unseen predicate backs off to global subject frequency.
    assert out['subject'].tolist() == [1, 2, 2]
    # Observed (p,s), unseen (p,s) -> p, unseen p -> global: object 1 wins in all cases.
    assert out['object'].tolist() == [1, 1, 1]
    assert tables['object_predicate_subject'][(0, 0)].tolist() == [1, 3, 0]
    assert (0, 1) not in tables['object_predicate_subject']
    assert 1 not in tables['object_predicate']

    # Add a different predicate whose objects dominate globally. The unseen pair
    # must still prefer predicate 0's object 1; an unseen predicate prefers global 0.
    extra = batch([[1, 1, 1, 1]], subject_seqs=[[1, 1, 1, 1]],
                  predicate_seqs=[[1, 1, 1, 1]], object_seqs=[[0, 0, 0, 0]])
    tables = build_count_tables([train, extra], 3, 2, 3, 3)
    test['predicate_seqs'][0, -1] = 2
    out = baseline_ranks(test, tables, 3)['train_conditional']
    assert out['object'].tolist() == [1, 1, 2]


def test_unbatched_dataset_items():
    sample = {'type_seqs': [0, 1, 0]}
    tables = build_count_tables([sample], 3)
    assert tables['type'].tolist() == [2, 1, 0]
    assert tables['bigram'].tolist() == [[0, 1, 0], [1, 0, 0], [0, 0, 0]]


def grouped():
    return batch([[0, 0, 1, 3]], type_set_seqs=[[[0, 3], [0, 1], [1, 3], [3, 3]]],
                 set_mask=[[[1, 0], [1, 1], [1, 0], [0, 0]]])


def test_set_predictions_and_training_median():
    b = grouped()
    tables = build_count_tables([b], 3)
    assert tables['type'].tolist() == [2, 2, 0]
    assert tables['median_group_size'] == 1
    preds = baseline_set_predictions(b, tables, 3)
    assert preds['repeat_previous'].tolist() == [[[1, 0, 0], [1, 1, 0]]]
    assert preds['train_frequent_types'].tolist() == [[[1, 0, 0], [1, 0, 0]]]
    labels = (None, None, np.array([[[1, 1, 0], [0, 1, 0]]]))
    scores = MetricsHelper.get_metrics_callback_from_names(['set_f1'])(
        (None, None, preds['repeat_previous'].numpy()), labels)
    assert scores['set_f1'] == pytest.approx(2 / 3)
    ranks = baseline_ranks(b, tables, 3)
    assert ranks['train_conditional']['group_scores'].shape == (2, 3)
    assert ranks['train_frequency']['group_counts'].tolist() == labels[-1][0].tolist()


@pytest.mark.parametrize('kind', ['flat', 'structured', 'set', 'structured_set'])
@pytest.mark.parametrize('left', [False, True])
def test_positions_match_model(model_config_factory, kind, left):
    b = batch([[0, 1, 2, 3], [0, 1, 2, 0]],
              score_mask=[[0, 1, 0, 1], [0, 0, 1, 1]])
    structured = kind in ('structured', 'structured_set')
    is_set = kind in ('set', 'structured_set')
    if structured:
        b.update(subject_seqs=torch.zeros(2, 4, dtype=torch.long),
                 predicate_seqs=b['type_seqs'].clone(), object_seqs=torch.ones(2, 4, dtype=torch.long))
    if is_set:
        b['type_set_seqs'] = b['type_seqs'][..., None].expand(-1, -1, 2).clone()
        b['set_mask'] = b['seq_non_pad_mask'][..., None].expand(-1, -1, 2).clone()
        if structured:
            for key in ('subject_seqs', 'predicate_seqs', 'object_seqs'):
                b[key] = b[key][..., None].expand(-1, -1, 2).clone()
            # Two different true answers exercise time-aware filtering.
            b['subject_seqs'][..., 1] = 1
            b['object_seqs'][..., 1] = 2
    if left:
        for key in b:
            b[key][0] = torch.roll(b[key][0], 1, 0)
    if is_set:
        kwargs = dict(structured_marks=True, structured=dict(num_subjects=4, num_objects=5,
                                                             num_predicates=3)) if structured else {}
        model = build_set(model_config_factory, **kwargs)
    else:
        model = build_structured(model_config_factory, name='NHP', on=structured)
    tables = build_count_tables([b], 3, 4 if structured else None, 5 if structured else None, 3)
    expected = rank_true_marks(model, b)
    for out in baseline_ranks(b, tables, 3).values():
        assert out.keys() == expected.keys()
        for key in expected:
            assert out[key].shape == expected[key].shape
        if is_set:
            assert torch.equal(out['group_counts'], expected['group_counts'])


def test_group_filtering_removes_other_true_answers():
    b = grouped()
    b.update(subject_seqs=torch.tensor([[[0, 0], [0, 1], [1, 1], [2, 2]]]),
             predicate_seqs=b['type_set_seqs'].clone(),
             object_seqs=torch.tensor([[[0, 0], [0, 1], [1, 1], [2, 2]]]))
    # Both elements in the second group have the same predicate.
    b['predicate_seqs'][0, 1] = 0
    tables = build_count_tables([b], 3, 2, 2, 3)
    out = baseline_ranks(b, tables, 3)['train_frequency']
    assert out['subject'].tolist() == [1, 1, 1.5]


@pytest.mark.parametrize('enabled', [True, False])
def test_runner_ranking_baselines(tmp_path, enabled):
    from easy_tpp.runner import Runner
    config = tiny_runner_config(tmp_path)
    config.trainer_config.metrics = ['mrr', 'hits_at_1']
    config.trainer_config.report_baselines = enabled
    runner = Runner.build_from_config(config)
    metrics = runner.evaluate()
    if enabled:
        assert set(metrics['baselines']) == {'train_frequency', 'train_conditional'}
        for name in metrics['baselines']:
            assert set(metrics['baselines'][name]) == {'mrr', 'hits_at_1'}
            assert 0 < metrics['baselines'][name]['mrr'] <= 1
        assert runner._training_count_tables() is runner._count_tables
        # Turning reporting off on the same runner must not reuse enabled collection.
        config.trainer_config.report_baselines = False
        assert 'baselines' not in runner.evaluate()
    else:
        assert 'baselines' not in metrics


def test_baseline_tables_are_cleared_after_evaluate(tmp_path):
    from easy_tpp.runner import Runner
    config = tiny_runner_config(tmp_path)
    config.trainer_config.metrics = ['mrr', 'hits_at_1']
    config.trainer_config.report_baselines = True
    runner = Runner.build_from_config(config)

    runner.evaluate()

    assert runner.model_wrapper.baseline_tables is None
    assert runner.model_wrapper._baseline_ranks == []
