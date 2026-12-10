"""PromptNHP: retrieval prompts on NHP's hidden state (PromptTPP)."""
import math

import pytest
import torch

from easy_tpp.config_factory import ModelConfig
from easy_tpp.model import BaseModel, ForecastResult, PromptNHP
from easy_tpp.model.prompt_nhp import CtRetroPromptPool
from easy_tpp.preprocess import EventTokenizer

TINY = dict(pool_size=5, top_n=2, prompt_length=4)


def make(factory, name='PromptNHP', **prompt):
    config = factory(name)
    if name == 'PromptNHP':
        config.prompt = dict(TINY, **prompt)
    torch.manual_seed(3)
    return BaseModel.generate_model_from_config(config)


def keyword_batch(batch):
    return {k: v for k, v in batch.items()}


def sample_dtimes(batch, samples=3):
    dts = batch['time_delta_seqs']
    return dts[:, :, None] * torch.linspace(0.2, 1.0, samples)[None, None, :]


def test_registered_and_exported(model_config_factory):
    assert isinstance(make(model_config_factory), PromptNHP)
    assert model_config_factory('PromptNHP').model_id == 'PromptNHP'


@pytest.mark.parametrize('prompt', [dict(pool_size=0), dict(enabled=False)])
def test_without_prompts_equals_nhp(prompt, model_config_factory, contract_batch):
    nhp = make(model_config_factory, 'NHP')
    config = model_config_factory('PromptNHP')
    config.prompt = prompt
    model = BaseModel.generate_model_from_config(config)
    assert not model.prompts_enabled
    model.load_state_dict(nhp.state_dict())  # same parameter names: no extra parameters
    loss_a, count_a = nhp.loglike_loss(**contract_batch)
    loss_b, count_b = model.loglike_loss(**contract_batch)
    assert count_a == count_b
    torch.testing.assert_close(loss_a, loss_b, rtol=0, atol=0)
    samples = sample_dtimes(contract_batch)
    args = (contract_batch['time_seqs'], contract_batch['time_delta_seqs'], contract_batch['type_seqs'], samples)
    torch.testing.assert_close(nhp.compute_intensities_at_sample_times(*args),
                               model.compute_intensities_at_sample_times(*args), rtol=0, atol=0)


def test_unsupported_options_raise(model_config_factory):
    for option in ('structured_marks', 'set_marks'):
        with pytest.raises(ValueError):
            ModelConfig(model_id='PromptNHP', **{option: True})
    for option in ('structured_marks', 'set_marks', 'tie_head'):
        config = model_config_factory('PromptNHP')
        setattr(config, option, True)
        with pytest.raises(ValueError):
            BaseModel.generate_model_from_config(config)
    with pytest.raises(ValueError):
        ModelConfig(model_id='PromptNHP', prompt=dict(prompt_length=3))
    with pytest.raises(ValueError):
        ModelConfig(model_id='PromptNHP', prompt=dict(pool_size=-1))


def test_shapes(model_config_factory, contract_batch):
    model = make(model_config_factory)
    batch = contract_batch
    B, L = batch['type_seqs'].shape
    left, right = model.forward((batch['time_seqs'], batch['time_delta_seqs'], batch['type_seqs'], None, None))
    keys, values, distance = model.retrieve_prompts(right, batch['time_seqs'], batch['time_delta_seqs'])
    assert keys.shape == values.shape == (B, L, 2 * 2, model.hidden_size)  # N * Lp / 2 rows
    assert distance.shape == (B, L, 2)
    intensity = model.compute_intensities_at_sample_times(
        batch['time_seqs'], batch['time_delta_seqs'], batch['type_seqs'], sample_dtimes(batch))
    assert intensity.shape == (B, L, 3, 3) and (intensity > 0).all()
    last = model.compute_intensities_at_sample_times(
        batch['time_seqs'], batch['time_delta_seqs'], batch['type_seqs'], sample_dtimes(batch),
        compute_last_step_only=True)
    assert last.shape == (B, 1, 3, 3)
    torch.testing.assert_close(last, intensity[:, -1:], rtol=1e-5, atol=1e-6)
    loss, count = model.loglike_loss(**batch)
    assert torch.isfinite(loss) and count == 9
    loss.backward()
    assert model.prompt_pool.prompts.grad is not None and model.prompt_attention.query.weight.grad is not None


def test_top_n_selection_per_event():
    pool = CtRetroPromptPool(hidden_size=4, time_emb_size=2, pool_size=3, top_n=2, prompt_length=4)
    with torch.no_grad():
        pool.keys.copy_(torch.tensor([[1., 0, 0, 0], [0, 1., 0, 0], [1., 1., 0, 0]]))
    query = torch.tensor([[[2., 0, 0, 0], [0, 3., 0, 0], [1., 1., 0, 0]]])
    index, distance = pool.select(query)
    assert index.tolist() == [[[0, 2], [1, 2], [2, 0]]]
    root = 1 - 1 / math.sqrt(2)
    expected = torch.tensor([[[0., root], [0., root], [0., root]]])
    torch.testing.assert_close(distance, expected, rtol=0, atol=1e-6)


def test_top_n_larger_than_pool_is_clamped():
    pool = CtRetroPromptPool(hidden_size=4, time_emb_size=2, pool_size=2, top_n=4, prompt_length=2)
    assert pool.select(torch.randn(1, 3, 4))[0].shape == (1, 3, 2)


def test_key_loss_value_and_gradient(model_config_factory, contract_batch):
    batch = contract_batch
    model = make(model_config_factory, key_loss_weight=0.0)
    base, _ = model.loglike_loss(**batch)
    model.key_loss_weight = 0.5
    with_keys, _ = model.loglike_loss(**batch)
    _, right = model.forward((batch['time_seqs'], batch['time_delta_seqs'], batch['type_seqs'], None, None))
    _, _, distance = model.retrieve_prompts(right[:, :-1], batch['time_seqs'][:, :-1], batch['time_delta_seqs'][:, :-1])
    scored = batch['seq_non_pad_mask'][:, 1:].float()
    expected = 0.5 * (distance.sum(-1) * scored).sum()
    assert expected > 0
    torch.testing.assert_close(with_keys - base, expected.detach(), rtol=1e-5, atol=1e-6)
    # no key loss when evaluating
    model.eval()
    torch.testing.assert_close(model.loglike_loss(**batch)[0], base, rtol=1e-5, atol=1e-6)
    # the gradient of the key term reaches the keys, not the encoder through the query
    model.zero_grad()
    expected.backward()
    assert model.prompt_pool.keys.grad is not None and model.prompt_pool.keys.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.rnn_cell.parameters())
    assert all(p.grad is None for p in model.layer_type_emb.parameters())


def changed_future(batch, j):
    other = {k: v.clone() for k, v in batch.items()}
    mask = other['seq_non_pad_mask'].bool()
    future = mask.clone()
    future[:, :j + 1] = False
    other['type_seqs'][future] = (other['type_seqs'][future] + 1) % 3
    other['time_seqs'][future] += 0.37
    other['time_delta_seqs'][:, j + 1] += 0.37
    return other


def test_causality(model_config_factory, contract_batch):
    model = make(model_config_factory)
    j = 2
    other = changed_future(contract_batch, j)
    assert not torch.equal(other['time_seqs'], contract_batch['time_seqs'])

    def run(batch):
        args = (batch['time_seqs'], batch['time_delta_seqs'], batch['type_seqs'])
        samples = sample_dtimes(contract_batch)
        _, right = model.forward(args + (None, None))
        return (model.compute_intensities_at_sample_times(*args, samples),
                model.retrieve_prompts(right, batch['time_seqs'], batch['time_delta_seqs']))
    a, (ka, va, da) = run(contract_batch)
    b, (kb, vb, db) = run(other)
    torch.testing.assert_close(a[:, :j + 1], b[:, :j + 1], rtol=0, atol=0)
    for x, y in ((ka, kb), (va, vb), (da, db)):
        torch.testing.assert_close(x[:, :j + 1], y[:, :j + 1], rtol=0, atol=0)
    assert not torch.equal(a[:, j + 1:], b[:, j + 1:])


def test_temporal_prompt_uses_only_past_gaps():
    times = torch.tensor([[0., 1., 3., 4.]])
    gaps = torch.tensor([[0., 1., 2., 1.]])
    expected = torch.tensor([[0., 2., 4.5, 4. + 4. / 3.]])
    torch.testing.assert_close(PromptNHP.prompt_times(times, gaps), expected)
    later = gaps.clone()
    later[0, 3] = 9.
    torch.testing.assert_close(PromptNHP.prompt_times(times, later)[:, :3], expected[:, :3])


@pytest.mark.parametrize('side', ['left', 'right'])
def test_loss_does_not_depend_on_padding_side(side, model_config_factory, tiny_records, data_config_factory):
    model = make(model_config_factory)
    examples = [dict(time_seqs=r['time_since_start'], time_delta_seqs=r['time_since_last_event'],
                     type_seqs=r['type_event']) for r in tiny_records]
    tokenizer = EventTokenizer(data_config_factory('unused.json').data_specs)
    reference = tokenizer.pad(examples, return_tensors='pt')
    tokenizer.padding_side = side
    batch = tokenizer.pad(examples, return_tensors='pt')
    expected = model.loglike_loss(**dict(reference))
    actual = model.loglike_loss(**dict(batch))
    assert actual[1] == expected[1]
    torch.testing.assert_close(actual[0], expected[0], rtol=1e-5, atol=1e-6)


def test_freeze_and_unfreeze(model_config_factory, contract_batch):
    model = make(model_config_factory)
    model.freeze_prompts()
    assert not model.prompt_pool.keys.requires_grad and not model.prompt_pool.prompts.requires_grad
    assert model.prompt_attention.query.weight.requires_grad and model.rnn_cell.linear_layer.weight.requires_grad
    loss, _ = model.loglike_loss(**contract_batch)
    loss.backward()
    assert model.prompt_pool.keys.grad is None and model.prompt_pool.prompts.grad is None
    assert model.rnn_cell.linear_layer.weight.grad is not None
    model.unfreeze_prompts()
    assert model.prompt_pool.keys.requires_grad and model.prompt_pool.prompts.requires_grad
    # nothing to freeze without prompts
    config = model_config_factory('PromptNHP')
    config.prompt = dict(pool_size=0)
    BaseModel.generate_model_from_config(config).freeze_prompts()


@pytest.mark.parametrize('predictor', ['thinning', 'quadrature'])
def test_prediction_and_forecast_are_finite(predictor, model_config_factory, contract_batch):
    model = make(model_config_factory).eval()
    model.gen_config.one_step_predictor = predictor
    with torch.no_grad():
        dtimes, types, *_ = model.predict_one_step_at_every_event(**contract_batch)[:2]
        assert torch.isfinite(dtimes.float()).all() and types.min() >= 0
        result = model.forecast({'times': [0., 0.5, 1.2], 'types': [0, 1, 2]}, 1.5, 1.0, num_paths=4, seed=1)
    assert isinstance(result, ForecastResult)
    assert torch.isfinite(result.intensity).all() and torch.isfinite(result.expected_count).all()
