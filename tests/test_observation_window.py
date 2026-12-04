"""Conditional likelihood through a per-sequence observation boundary."""
import json
import math
import pickle
import warnings

import pytest
import torch

from easy_tpp.config_factory import ModelConfig
from easy_tpp.model import BaseModel
from easy_tpp.preprocess import TPPDataLoader
from easy_tpp.preprocess.dataset import TPPDataset
from easy_tpp.preprocess.event_tokenizer import EventTokenizer
from easy_tpp.simulation import PoissonProcess, to_records, write_splits
from tests.test_model_contract import MODELS
from tests.test_model_properties import _ConstantPoisson, _double_batch, _model


def _last_times(batch):
    return batch['time_seqs'].masked_fill(~batch['seq_non_pad_mask'], -float('inf')).max(-1).values


@pytest.mark.parametrize('mc', [False, True], ids=['trapezoid', 'mc'])
def test_poisson_observation_window(mc, model_config_factory, contract_cpu):
    config = model_config_factory('NHP')
    config.loglike_window = 'observation'
    config.use_mc_samples = mc
    rate = .7
    model = _ConstantPoisson(config, rate)
    # EasyTPP conditions on event 1: score events 2..n, and integrate from
    # t_1 (not zero) through T, including the final gap without an event term.
    batch = dict(
        time_seqs=torch.tensor([[2., 2.5, 3., 0.], [1., 1.5, 2., 3.]], dtype=torch.float64),
        time_delta_seqs=torch.tensor([[0., .5, .5, 0.], [0., .5, .5, 1.]], dtype=torch.float64),
        type_seqs=torch.tensor([[0, 0, 0, 3], [0, 0, 0, 0]]),
        seq_non_pad_mask=torch.tensor([[True, True, True, False], [True, True, True, True]]),
        window_end=torch.tensor([4., 5.], dtype=torch.float64))
    for row in range(2):
        sequence = {key: value[row:row + 1].clone() for key, value in batch.items()}
        loss, count = model.loglike_loss(**sequence)
        expected_count = int(sequence['seq_non_pad_mask'].sum()) - 1
        expected = expected_count * math.log(rate) - rate * (
            sequence['window_end'][0] - sequence['time_seqs'][0, 0])
        assert count == expected_count
        torch.testing.assert_close(-loss, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize('name', MODELS)
@pytest.mark.parametrize('mc', [False, True], ids=['trapezoid', 'mc'])
def test_all_models_observation_window(name, mc, model_config_factory, contract_batch, contract_cpu):
    model = _model(name, model_config_factory).eval()
    model.use_mc_samples = mc
    if name == 'ITHP':
        model.integration_method = 'mc' if mc else 'trapezoid'
    batch = _double_batch(contract_batch)
    last = _last_times(batch)

    def evaluate(ends=None):
        inputs = _double_batch(batch)
        if ends is not None:
            inputs['window_end'] = ends.clone()
        torch.manual_seed(17)
        return model.loglike_loss(**inputs)

    baseline, count = evaluate()
    baseline_rng = torch.random.get_rng_state().clone()
    # Providing metadata alone never changes the default objective.
    ignored, ignored_count = evaluate(last + .75)
    torch.testing.assert_close(ignored, baseline, rtol=0, atol=0)
    assert ignored_count == count
    model.loglike_window = 'observation'
    zero_gap, zero_count = evaluate(last)
    torch.testing.assert_close(zero_gap, baseline, rtol=0, atol=0)
    assert torch.equal(torch.random.get_rng_state(), baseline_rng)
    extended, extended_count = evaluate(last + .75)
    assert torch.isfinite(extended) and extended > baseline
    assert count == zero_count == extended_count
    # Metadata can be absent even with observation mode enabled.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        absent, absent_count = evaluate()
        repeated, _ = evaluate()
    assert len(caught) == 1 and 'missing window_end' in str(caught[0].message)
    assert absent_count == count
    torch.testing.assert_close(absent, baseline, rtol=0, atol=0)
    torch.testing.assert_close(repeated, baseline, rtol=0, atol=0)


@pytest.mark.parametrize('name', MODELS)
def test_final_compensator_padding_and_gradients(name, model_config_factory, contract_batch, contract_cpu):
    model = _model(name, model_config_factory).eval()
    model.loglike_window = 'observation'
    batch = _double_batch(contract_batch)
    batch['window_end'] = _last_times(batch) + .75
    reference = model.compute_window_loss(**batch)
    assert reference > 0 and torch.isfinite(reference)
    reference.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert any(g.abs().sum() > 0 for g in grads)
    # Gather real histories identically for left or right padding, including
    # the final observed mark. Padding time values must never reach the model.
    shifted = _double_batch(batch)
    for row, mask in enumerate(batch['seq_non_pad_mask']):
        positions = torch.cat(((~mask).nonzero().flatten(), mask.nonzero().flatten()))
        for key in ('time_seqs', 'time_delta_seqs', 'type_seqs', 'seq_non_pad_mask'):
            shifted[key][row] = batch[key][row, positions]
    for key in ('time_seqs', 'time_delta_seqs'):
        shifted[key].masked_fill_(~shifted['seq_non_pad_mask'], float('inf'))
    result = model.compute_window_loss(**shifted)
    torch.testing.assert_close(result, reference, rtol=0, atol=0)
    # A missing end skips only that sequence and emits a single warning.
    batch['window_end'][1] = float('nan')
    with pytest.warns(UserWarning, match='missing window_end'):
        mixed = model.compute_window_loss(**batch)
    single = {key: value[:1].clone() for key, value in batch.items()}
    torch.testing.assert_close(mixed, model.compute_window_loss(**single), rtol=0, atol=0)


@pytest.mark.parametrize('mc', [False, True])
def test_final_interval_uses_configured_samples(mc, model_config_factory, monkeypatch, contract_cpu):
    config = model_config_factory('NHP')
    config.loglike_window = 'observation'
    config.use_mc_samples = mc
    config.loss_integral_num_sample_per_step = 7
    model = BaseModel(config)
    model.eps = 0.
    queries = []

    def intensity(times, deltas, types, samples, **kwargs):
        assert kwargs['compute_last_step_only']
        assert times.tolist() == [[1., 2., 3.]]
        assert types.tolist() == [[0, 1, 2]]
        assert samples.shape == (1, 3, 7)
        assert (samples >= 0).all() and (samples <= 2).all()
        queries.append(samples[:, -1:].clone())
        return samples[:, -1:, :, None].square()

    monkeypatch.setattr(model, 'compute_intensities_at_sample_times', intensity, raising=False)
    value = model.compute_window_loss(
        time_seqs=torch.tensor([[1., 2., 3.]]), time_delta_seqs=torch.tensor([[0., 1., 1.]]),
        type_seqs=torch.tensor([[0, 1, 2]]), window_end=torch.tensor([5.]))
    nodes = queries[0].square()
    expected = (nodes.mean(-1) if mc else ((nodes[..., 1:] + nodes[..., :-1]) / 2).mean(-1)) * 2
    torch.testing.assert_close(value, expected.sum(), rtol=0, atol=0)


@pytest.mark.parametrize('subtract_zero', [False, True])
def test_fullynn_final_hazard_removes_origin(subtract_zero, model_config_factory, monkeypatch, contract_cpu):
    config = model_config_factory('FullyNN')
    config.loglike_window = 'observation'
    config.model_specs['subtract_zero_hazard'] = subtract_zero
    model = BaseModel.generate_model_from_config(config)

    def affine_hazard(hidden, gaps):
        hazard = (11. + 2. * gaps)[..., None].expand(-1, -1, model.num_event_types)
        return hazard, torch.full_like(hazard, 2.)

    monkeypatch.setattr(model.layer_intensity, 'forward', affine_hazard)
    value = model.compute_window_loss(
        time_seqs=torch.tensor([[1., 2.]]), time_delta_seqs=torch.tensor([[0., 1.]]),
        type_seqs=torch.tensor([[0, 1]]), window_end=torch.tensor([2.75]))
    # The arbitrary origin H(0)=11 must not contribute, even in legacy mode.
    torch.testing.assert_close(value, torch.tensor(2. * .75 * model.num_event_types), rtol=0, atol=0)


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('gap', [.25, 1., math.e, math.exp(10)])
def test_intensity_free_final_log_survival(gap, dtype, model_config_factory, contract_cpu):
    config = model_config_factory('IntensityFree')
    config.loglike_window = 'observation'
    model = BaseModel.generate_model_from_config(config).to(dtype=dtype)
    # Identical mixture components reduce to a standard lognormal, whose
    # survival probability has an independent closed form.
    with torch.no_grad():
        model.linear.weight.zero_()
        model.linear.bias.zero_()
    value = model.compute_window_loss(
        time_seqs=torch.tensor([[0., 1.]], dtype=dtype),
        time_delta_seqs=torch.tensor([[0., 1.]], dtype=dtype),
        type_seqs=torch.tensor([[0, 1]]), window_end=torch.tensor([1. + gap], dtype=dtype))
    expected = -math.log(.5 * math.erfc(math.log(gap) / math.sqrt(2)))
    tolerance = 1e-6 if dtype == torch.float32 else 1e-12
    torch.testing.assert_close(value, value.new_tensor(expected), rtol=tolerance, atol=tolerance)
    value.backward()
    assert torch.isfinite(model.linear.bias.grad).all()
    if gap == math.exp(10):
        # d[-log S]/d[component location] remains nonzero in the extreme tail.
        assert model.linear.bias.grad[:model.num_mix_components].abs().sum() > 1.


def test_ithp_fixed_grid_final_interval(model_config_factory, contract_batch, contract_cpu):
    config = model_config_factory('ITHP')
    config.loglike_window = 'observation'
    config.model_specs.update(integration_method='fixed_grid', grid_step=.1)
    model = BaseModel.generate_model_from_config(config).eval()
    batch = {key: value[:1, :5].clone() for key, value in contract_batch.items()
             if key != 'attention_mask'}
    gap = batch['time_seqs'].new_tensor([[.75]])
    batch['window_end'] = batch['time_seqs'][:, -1] + gap[:, 0]
    baseline, count = model.loglike_loss(**dict(batch, window_end=batch['time_seqs'][:, -1]))
    extended, extended_count = model.loglike_loss(**batch)
    intervals = torch.zeros_like(batch['time_seqs'])
    intervals[:, -1] = gap[:, 0]
    final_mask = intervals.gt(0)
    expected = model._integrate_fixed_grid(
        batch['time_seqs'], batch['type_seqs'], batch['seq_non_pad_mask'], intervals, final_mask).sum()
    assert extended_count == count and extended > baseline
    torch.testing.assert_close(extended - baseline, expected, rtol=1e-5, atol=1e-6)


def test_wsm_training_final_interval(model_config_factory, contract_batch, contract_cpu):
    model = _model('WSMTHP', model_config_factory).train()
    batch = _double_batch(contract_batch)
    baseline, count = model.loglike_loss(**_double_batch(batch))
    batch['window_end'] = _last_times(batch) + .75
    model.loglike_window = 'observation'
    extended, extended_count = model.loglike_loss(**_double_batch(batch))
    compensator = model.compute_window_loss(**_double_batch(batch))
    assert extended_count == count and extended > baseline
    torch.testing.assert_close(extended - baseline, compensator, rtol=1e-10, atol=1e-10)
    extended.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_simulation_window_end_loads_and_rescales(tmp_path, data_config_factory, local_datasets):
    process = PoissonProcess([2., 1., 1.])
    sequences = process.simulate(4., 2, 71)
    records = process.to_records(sequences)
    assert all(row['window_end'] == 4. for row in records)
    assert to_records(sequences, dim_process=3) == records
    path = write_splits(records, tmp_path, {'train': 2})['train']
    raw = next(iter(TPPDataLoader(data_config_factory(path), batch_size=2).train_loader()))
    assert raw['window_end'].shape == (2,) and raw['window_end'].is_floating_point()
    torch.testing.assert_close(raw['window_end'], torch.full((2,), 4.), rtol=0, atol=0)
    config = data_config_factory(path, rescale=True)
    config.data_specs.time_scale = 2.
    scaled = next(iter(TPPDataLoader(config, batch_size=2).train_loader()))
    for key in ('time_seqs', 'time_delta_seqs'):
        mask = raw['seq_non_pad_mask']
        torch.testing.assert_close(scaled[key][mask], raw[key][mask] / 2., rtol=0, atol=0)
    torch.testing.assert_close(scaled['window_end'], raw['window_end'] / 2., rtol=0, atol=0)


def test_missing_record_windows(tmp_path, tiny_records, data_config_factory, local_datasets):
    records = [dict(tiny_records[0], window_end=tiny_records[0]['time_since_start'][-1] + 1),
               dict(tiny_records[1])]
    path = tmp_path / 'mixed.json'
    path.write_text(json.dumps(records))
    batch = next(iter(TPPDataLoader(data_config_factory(path), batch_size=2).train_loader()))
    assert torch.isfinite(batch['window_end'][0]) and torch.isnan(batch['window_end'][1])


@pytest.mark.parametrize('side', ['left', 'right'])
def test_truncated_window_ends_at_last_retained_event(side, data_config_factory):
    specs = data_config_factory('unused.json').data_specs
    specs.truncation_side = side
    tokenizer = EventTokenizer(specs)
    examples = [dict(time_seqs=[1., 2., 3.], time_delta_seqs=[0., 1., 1.],
                     type_seqs=[0, 1, 2], window_end=4.),
                dict(time_seqs=[1., 2.], time_delta_seqs=[0., 1.],
                     type_seqs=[0, 1], window_end=4.)]
    batch = tokenizer.pad(examples, truncation=True, max_length=2, return_tensors='pt')
    retained = [1., 2.] if side == 'right' else [2., 3.]
    assert batch['time_seqs'][0].tolist() == retained
    assert batch['window_end'].tolist() == ([2., 4.] if side == 'right' else [4., 4.])


@pytest.mark.parametrize('side', ['left', 'right'])
def test_window_metadata_survives_tokenizer_truncation(side, data_config_factory):
    specs = data_config_factory('unused.json').data_specs
    specs.padding_side = specs.truncation_side = side
    tokenizer = EventTokenizer(specs)
    examples = [dict(time_seqs=[1., 2., 3.], time_delta_seqs=[0., 1., 1.], type_seqs=[0, 1, 2]),
                dict(time_seqs=[1., 2.], time_delta_seqs=[0., 1.], type_seqs=[1, 2], window_end=4.)]
    batch = tokenizer.pad(examples, truncation=True, max_length=2, return_tensors='pt')
    assert batch['window_end'].shape == (2,)
    assert torch.isnan(batch['window_end'][0]) and batch['window_end'][1] == 4.
    assert batch['time_seqs'].shape == (2, 2)


@pytest.mark.parametrize('end', [-1., 2., float('inf')])
def test_invalid_record_window(end, data_config_factory):
    tokenizer = EventTokenizer(data_config_factory('unused.json').data_specs)
    with pytest.raises(ValueError, match='window_end'):
        tokenizer.pad([dict(time_seqs=[1., 3.], time_delta_seqs=[0., 2.],
                            type_seqs=[0, 1], window_end=end)])


@pytest.mark.parametrize('end', [2., float('inf')])
def test_invalid_model_window(end, model_config_factory, contract_cpu):
    config = model_config_factory('NHP')
    config.loglike_window = 'observation'
    model = BaseModel(config)
    with pytest.raises(ValueError, match='window_end'):
        model.compute_window_loss(time_seqs=torch.tensor([[1., 3.]]),
                                  time_delta_seqs=torch.tensor([[0., 2.]]),
                                  type_seqs=torch.tensor([[0, 1]]), window_end=torch.tensor([end]))


def test_window_config_and_unsupported_mode(model_config_factory, contract_cpu):
    assert ModelConfig().loglike_window == 'last_event'
    with pytest.raises(ValueError, match='model_config.loglike_window'):
        ModelConfig(loglike_window='invalid')
    config = model_config_factory('WSMTHP')
    config.loglike_window = 'observation'
    config.model_specs['with_survival'] = True
    with pytest.raises(NotImplementedError, match="loglike_window='observation'.*with_survival"):
        BaseModel.generate_model_from_config(config)
    config = model_config_factory('NHP')
    config.loglike_window = 'observation'
    with pytest.raises(NotImplementedError, match="loglike_window='observation'"):
        BaseModel(config).compute_window_loss(
            time_seqs=torch.tensor([[1.]]), time_delta_seqs=torch.tensor([[0.]]),
            type_seqs=torch.tensor([[0]]), window_end=torch.tensor([2.]))


def test_default_intensity_free_accepts_intervals_without_absolute_times(
        model_config_factory, contract_batch, contract_cpu):
    model = _model('IntensityFree', model_config_factory).eval()
    full = _double_batch(contract_batch)
    baseline, count = model.loglike_loss(**full)
    del full['time_seqs']
    intervals_only, intervals_count = model.loglike_loss(**full)
    assert intervals_count == count
    torch.testing.assert_close(intervals_only, baseline, rtol=0, atol=0)


def test_plain_and_capped_simulation_windows():
    assert to_records([([1.], [0])])[0]['window_end'] == 1.
    assert to_records([([1.], [0])], t_end=3.)[0]['window_end'] == 3.
    assert to_records([([], [])], dim_process=1, t_end=3.)[0]['window_end'] == 3.
    with pytest.raises(ValueError, match='t_end'):
        to_records([([1.], [0])], t_end=.5)
    process = PoissonProcess([1.])
    capped = process.simulate(100., 1, 71, max_events=2)
    assert process.to_records(capped)[0]['window_end'] == capped[0][0][-1]
    assert process.to_records(pickle.loads(pickle.dumps(capped))) == process.to_records(capped)
    assert process.to_records(process.simulate(3., 1, 71, max_events=0))[0]['window_end'] == 0.


def test_dataset_window_count_validation():
    with pytest.raises(ValueError, match='window_end'):
        TPPDataset(dict(time_seqs=[[0.]], time_delta_seqs=[[0.]], type_seqs=[[0]], window_end=[]))
