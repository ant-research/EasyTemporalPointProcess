"""Suffix scoring keeps history while integrating only the scored time span."""
import copy
import json
import math
from types import SimpleNamespace

import pytest
import torch

from easy_tpp.config_factory.model_config import TrainerConfig
from easy_tpp.model import BaseModel
from easy_tpp.model_wrapper import ModelWrapper
from easy_tpp.preprocess import EventTokenizer, TPPDataLoader, TPPDataset, time_split
from easy_tpp.utils import RunnerPhase


def record():
    return dict(time_since_start=[0., 1., 3., 4., 5., 7.],
                time_since_last_event=[0., 1., 2., 1., 1., 2.],
                type_event=[0, 1, 2, 0, 1, 2], dim_process=3, window_end=8.)


def encode(records, data_config_factory, **kwargs):
    examples = [dict(time_seqs=r['time_since_start'],
                     time_delta_seqs=r['time_since_last_event'], type_seqs=r['type_event'],
                     **{k: r[k] for k in ('score_mask', 'score_start', 'window_end') if k in r})
                for r in records]
    return EventTokenizer(data_config_factory('unused.json').data_specs).pad(
        examples, return_tensors='pt', **kwargs)


def poisson_model(model_config_factory):
    model = BaseModel.generate_model_from_config(model_config_factory('NHP'))
    model.eps = 0.

    def intensity(times, deltas, types, offsets, **kwargs):
        # Mark intensity one: log(event intensity)=0 must still count events.
        return torch.ones(*offsets[:, -1:].shape, 3, device=offsets.device)

    model.compute_intensities_at_sample_times = intensity
    return model


def test_time_split_disjoint_scores_preserves_history():
    original = record()
    untouched = copy.deepcopy(original)
    splits = time_split([original], 3., 5.)
    assert original == untouched
    scored = []
    for name, expected in (('train', [0., 1.]), ('valid', [3., 4.]), ('test', [5., 7.])):
        row = splits[name][0]
        assert row['time_since_last_event'] == original['time_since_last_event'][:len(row['type_event'])]
        selected = [t for t, keep in zip(row['time_since_start'], row['score_mask']) if keep]
        assert selected == expected
        scored.extend(selected)
    assert scored == original['time_since_start']
    assert splits['valid'][0]['time_since_start'] == [0., 1., 3., 4.]
    assert splits['test'][0]['time_since_start'] == original['time_since_start']
    assert [splits[k][0]['window_end'] for k in splits] == [3., 5., 8.]
    assert [splits[k][0]['score_start'] for k in splits] == [0., 3., 5.]


@pytest.mark.parametrize('side', ['left', 'right'])
@pytest.mark.parametrize('mc', [False, True])
def test_poisson_suffix_analytic_span(side, mc, model_config_factory, data_config_factory):
    rows = time_split([record()], 2., 4.5)
    model = poisson_model(model_config_factory)
    model.use_mc_samples = mc
    tokenizer = EventTokenizer(data_config_factory('unused.json').data_specs)
    tokenizer.padding_side = side
    for name, span, count in (('train', 2., 1), ('valid', 2.5, 2), ('test', 3.5, 2)):
        r = rows[name][0]
        batch = encode([r], data_config_factory)
        # Test padding on either side with poisoned padded values.
        pad = 2
        for key in ('time_seqs', 'time_delta_seqs', 'type_seqs', 'seq_non_pad_mask', 'score_mask'):
            fill = 3 if key == 'type_seqs' else (False if 'mask' in key else float('inf'))
            extra = batch[key].new_full((1, pad), fill)
            batch[key] = torch.cat((extra, batch[key]), 1) if side == 'left' else torch.cat((batch[key], extra), 1)
        loss, num_events = model.loglike_loss(**batch)
        assert num_events == count
        assert loss.item() == pytest.approx(3. * span, abs=1e-6)
        mapping_loss, mapping_count = model.loglike_loss(batch)
        torch.testing.assert_close(loss, mapping_loss)
        assert mapping_count == count


def test_boundary_inside_interval_queries_actual_elapsed_time(model_config_factory, data_config_factory):
    model = poisson_model(model_config_factory)

    def age_intensity(times, deltas, types, offsets, **kwargs):
        assert times[0, -1] <= 7.
        return offsets[:, -1:, :, None].expand(-1, -1, -1, 3)

    model.compute_intensities_at_sample_times = age_intensity
    row = time_split([record()], 2., 4.5)['valid'][0]
    loss, count = model.loglike_loss(**encode([row], data_config_factory))
    # Boundary 2 lies between events at 1 and 3. Integrate age from 1 to 2,
    # then 0..1 (3 to 4), then 0...5 (4 to 4.5), with three marks.
    expected = 3 * ((2 ** 2 - 1 ** 2) / 2 + .5 + .5 ** 2 / 2) - math.log(2.)
    assert count == 2
    assert loss.item() == pytest.approx(expected, abs=1e-6)


def test_no_events_in_scored_span_still_integrates(model_config_factory, data_config_factory):
    row = time_split([record()], 1.1, 2.9)['valid'][0]
    assert not any(row['score_mask'])
    loss, count = poisson_model(model_config_factory).loglike_loss(**encode([row], data_config_factory))
    assert count == 0
    assert loss.item() == pytest.approx(3 * 1.8, abs=1e-6)


@pytest.mark.parametrize('name', ['NHP', 'AttNHP', 'FullyNN', 'ITHP', 'IntensityFree',
                                  'ODETPP', 'RMTPP', 'S2P2', 'SAHP', 'THP', 'WSMTHP', 'PromptNHP'])
def test_all_model_suffix_routes_and_default_unchanged(
        name, model_config_factory, data_config_factory, contract_cpu, monkeypatch):
    model = BaseModel.generate_model_from_config(model_config_factory(name)).eval()
    row = time_split([record()], 2., 4.5)['valid'][0]
    batch = encode([row], data_config_factory)
    loss, count = model.loglike_loss(**batch)
    assert count == 2 and torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None for p in model.parameters())
    default = {key: value for key, value in batch.items()
               if key not in ('score_mask', 'score_start', 'window_end')}
    torch.manual_seed(33)
    before, before_count = model.loglike_loss(**default)

    def unexpected(*args, **kwargs):
        raise AssertionError('default batches must use their original objective')

    monkeypatch.setattr(model, 'compute_scored_loglike_loss', unexpected)
    torch.manual_seed(33)
    after, after_count = model.loglike_loss(**default)
    assert before_count == after_count
    torch.testing.assert_close(before, after, rtol=0, atol=0)


@pytest.mark.parametrize('side', ['left', 'right'])
def test_score_metadata_padding_truncation(side, data_config_factory):
    tokenizer = EventTokenizer(data_config_factory('unused.json').data_specs)
    tokenizer.padding_side = tokenizer.truncation_side = side
    examples = [dict(time_seqs=[0., 1., 3., 4.], time_delta_seqs=[0., 1., 2., 1.],
                     type_seqs=[0, 1, 2, 0], score_mask=[False, False, True, True],
                     score_start=2., window_end=5.),
                dict(time_seqs=[0.], time_delta_seqs=[0.], type_seqs=[0])]
    out = tokenizer.pad(examples, truncation=True, max_length=3, return_tensors='pt')
    assert out['score_mask'].dtype == torch.bool
    assert out['score_mask'][0].tolist() == ([False, False, True] if side == 'right' else [False, True, True])
    assert out['score_mask'][1].tolist() == ([True, False, False] if side == 'right' else [False, False, True])
    assert out['score_start'].tolist() == [2., 0.]
    assert out['window_end'][0] == (3. if side == 'right' else 5.)


def test_truncation_before_scored_suffix(model_config_factory, data_config_factory):
    row = time_split([record()], 2., 4.5)['valid'][0]
    batch = encode([row], data_config_factory, truncation=True, max_length=2)
    assert batch['score_start'].item() == batch['window_end'].item() == 1.
    loss, count = poisson_model(model_config_factory).loglike_loss(**batch)
    assert count == 0 and loss == 0


@pytest.mark.parametrize('scores, start, count, loss', [
    ([False, False, True], 1., 1, 6.),
    ([False, False, False], 3., 0, 0.),
    ([True, True, True], 0., 2, 9.),
])
def test_mixed_batch_infers_each_missing_score_start(
        scores, start, count, loss, model_config_factory, data_config_factory):
    row = dict(time_since_start=[0., 1., 3.], time_since_last_event=[0., 1., 2.],
               type_event=[0, 1, 2], score_mask=scores)
    explicit = dict(row, score_mask=[False, False, True], score_start=2.)
    model = poisson_model(model_config_factory)
    alone_loss, alone_count = model.loglike_loss(**encode([row], data_config_factory))
    batch = encode([row, explicit], data_config_factory)
    assert batch['score_start'].tolist() == [start, 2.]
    mixed_loss, mixed_count = model.loglike_loss(**batch)
    assert alone_count == count and alone_loss.item() == pytest.approx(loss)
    assert mixed_count == count + 1
    assert mixed_loss.item() == pytest.approx(loss + 3.)


@pytest.mark.parametrize('end', ['absent', None])
def test_right_truncation_caps_start_without_observation_end(
        end, model_config_factory, data_config_factory):
    row = dict(time_since_start=[0., 1., 3.], time_since_last_event=[0., 1., 2.],
               type_event=[0, 1, 2], score_mask=[False, False, True], score_start=2.)
    if end is None:
        row['window_end'] = None
    batch = encode([row], data_config_factory, truncation=True, max_length=2)
    assert batch['score_start'].item() == 1.
    assert batch['score_mask'].tolist() == [[False, False]]
    loss, count = poisson_model(model_config_factory).loglike_loss(**batch)
    assert count == 0 and loss.item() == 0.


@pytest.mark.parametrize('mapping', [False, True])
def test_wsm_survival_suffix_requires_explicit_horizon(
        mapping, model_config_factory, data_config_factory):
    config = model_config_factory('WSMTHP')
    config.model_specs.update(with_survival=True, max_observed_time=None, T_mode='batch')
    model = BaseModel.generate_model_from_config(config)
    row = time_split([record()], 2., 4.5)['valid'][0]
    batch = encode([row], data_config_factory)
    with pytest.raises(NotImplementedError, match='score_mask likelihood.*max_observed_time'):
        model.loglike_loss(batch) if mapping else model.loglike_loss(**batch)


def test_loader_dataset_score_metadata_rescale(tmp_path, model_config_factory, data_config_factory, local_datasets):
    row = time_split([record()], 2., 4.5)['valid'][0]
    path = tmp_path / 'valid.json'
    path.write_text(json.dumps([row]))
    config = data_config_factory(path, rescale=True)
    config.data_specs.time_scale = 2.
    batch = next(iter(TPPDataLoader(config, batch_size=1).valid_loader()))
    assert batch['score_start'].item() == 1.
    assert batch['window_end'].item() == 2.25
    assert batch['score_mask'].tolist() == [[False, False, True, True]]
    torch.testing.assert_close(batch['time_seqs'], torch.tensor([[0., .5, 1.5, 2.]]))
    dataset = TPPDataset(dict(time_seqs=[[0., 1.]], time_delta_seqs=[[0., 1.]],
                              type_seqs=[[0, 1]], score_mask=[[False, True]], score_start=[.5]))
    assert dataset[0]['score_mask'] == [False, True] and dataset[0]['score_start'] == .5


def test_metrics_only_score_suffix(model_config_factory, data_config_factory, monkeypatch):
    model = poisson_model(model_config_factory)
    config = model_config_factory('NHP')
    wrapper = ModelWrapper(model, SimpleNamespace(model_id='NHP'), config,
                           TrainerConfig(metrics=['rmse', 'acc']))
    monkeypatch.setattr(model, 'predict_one_step_at_every_event',
                        lambda **batch: (batch['time_delta_seqs'][:, 1:], batch['type_seqs'][:, 1:]))
    row = time_split([record()], 2., 4.5)['valid'][0]
    result = wrapper.run_batch(encode([row], data_config_factory), RunnerPhase.VALIDATE)
    assert result[1] == 2
    assert result[-1][0].tolist() == [[False, True, True]]


@pytest.mark.parametrize('mask', [[True], [False, True, False, True]])
def test_invalid_score_masks(mask, model_config_factory, data_config_factory):
    row = time_split([record()], 2., 4.5)['valid'][0]
    row['score_mask'] = mask
    with pytest.raises(ValueError, match='score_mask'):
        poisson_model(model_config_factory).loglike_loss(**encode([row], data_config_factory))


def test_time_split_boundaries_and_observation_end():
    for bounds in ((3., 3.), (-1., 2.), (0., float('inf'))):
        with pytest.raises(ValueError, match='train_end'):
            time_split([record()], *bounds)
    shortened = dict(record(), window_end=8.)
    splits = time_split([shortened], 9., 10.)
    assert all(rows[0]['window_end'] == 8. for rows in splits.values())
    assert not any(splits['valid'][0]['score_mask'])
    no_end = record()
    del no_end['window_end']
    assert time_split([no_end], 2., 4.5)['test'][0]['window_end'] == 7.
    nullable = dict(record(), window_end=None)
    assert time_split([nullable], 9., 10.)['valid'][0]['window_end'] == 10.
    with pytest.raises(ValueError, match='one interval per event'):
        time_split([dict(record(), time_since_last_event=[])], 2., 4.5)


def test_poisson_marked_event_terms(model_config_factory, data_config_factory):
    model = poisson_model(model_config_factory)
    rates = torch.tensor([.7, 1., 2.])

    def intensity(times, deltas, types, offsets, **kwargs):
        return rates.expand(*offsets[:, -1:].shape, 3)

    model.compute_intensities_at_sample_times = intensity
    row = time_split([record()], 2., 4.5)['valid'][0]
    loss, count = model.loglike_loss(**encode([row], data_config_factory))
    # Scored marks are 2 and 0, with two distinct marked intensity terms.
    assert count == 2
    assert loss.item() == pytest.approx(3.7 * 2.5 - math.log(2.) - math.log(.7))


def test_zero_event_training_batch_is_finite(model_config_factory, data_config_factory):
    config = model_config_factory('NHP')
    model = BaseModel.generate_model_from_config(config)
    wrapper = ModelWrapper(model, SimpleNamespace(model_id='NHP'), config,
                           TrainerConfig(metrics=[]))
    row = time_split([record()], 1.1, 2.9)['valid'][0]
    result = wrapper.run_batch(encode([row], data_config_factory), RunnerPhase.TRAIN)
    assert result[1] == 0 and math.isfinite(result[0])


def test_suffix_without_boundaries_and_unit_rate_counts(model_config_factory, data_config_factory):
    row = time_split([record()], 2., 4.5)['valid'][0]
    del row['score_start'], row['window_end']
    loss, count = poisson_model(model_config_factory).loglike_loss(**encode([row], data_config_factory))
    # Inferred start is the preceding event at 1; end is the final event at 4.
    assert loss == 9. and count == 2


def test_evaluate_empty_scored_epoch(tmp_path, local_datasets):
    from easy_tpp.runner import Runner
    from tests.test_runner_evaluate import tiny_runner_config

    config = tiny_runner_config(tmp_path)
    path = tmp_path / 'valid.json'
    row = dict(time_since_start=[0., 1.], time_since_last_event=[0., 1.],
               type_event=[0, 1], dim_process=2, score_mask=[False, False],
               score_start=1.5, window_end=2.)
    path.write_text(json.dumps([row]))
    config.data_config.valid_dir = str(path)
    config.trainer_config.metrics = []
    runner = Runner.build_from_config(config)
    metrics = runner.evaluate()
    assert metrics['num_events'] == 0
    assert math.isnan(metrics['loglike'])


def test_time_split_accepts_same_time_events():
    """Data kept with tie_policy keep (#225): ties are allowed and never separated by a split boundary."""
    tied = {'dim_process': 3, 'time_since_start': [0., 1., 2., 2., 2., 3., 4.],
            'time_since_last_event': [0., 1., 1., 0., 0., 1., 1.], 'type_event': [0, 1, 2, 0, 1, 2, 0]}
    splits = time_split([tied], 2., 3.5)
    train, valid, test = (splits[s][0] for s in ('train', 'valid', 'test'))
    assert train['time_since_start'] == [0., 1.]
    # the three events at t = 2 are all in the validation period (2 <= t < 3.5)
    assert valid['time_since_start'] == [0., 1., 2., 2., 2., 3.]
    assert valid['score_mask'] == [False, False, True, True, True, True]
    assert test['score_mask'][-1] and test['time_since_start'][-1] == 4.
    decreasing = dict(tied, time_since_start=[0., 2., 1., 3., 4., 5., 6.])
    with pytest.raises(ValueError, match='non-decreasing'):
        time_split([decreasing], 2., 3.5)


def test_simulation_events_stay_strict():
    from easy_tpp.simulation.base import events
    with pytest.raises(ValueError, match='strictly increasing'):
        events([0., 1., 1.], [0, 0, 0], 1)
    assert events([0., 1., 1.], [0, 0, 0], 1, allow_ties=True)[0].tolist() == [0., 1., 1.]
