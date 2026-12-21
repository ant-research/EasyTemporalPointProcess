"""Offline FIM-PP contracts; no OpenFIM import, checkpoint, or network access."""
from copy import deepcopy
import json
import math
import pickle
from types import SimpleNamespace

import pytest
import torch

from easy_tpp.config_factory import ModelConfig
from easy_tpp.model import BaseModel, FIMPP
from easy_tpp.model.fimpp_net import FIMHawkesNet

# Released config at 9b43be14fc922bb389c873bf242fa9dd642662a5, embedded so
# the read-only reference directory is not required after implementation.
RELEASED_CONFIG = json.loads(r'''
{
  "alpha_decoder": {
    "hidden_act": {
      "name": "torch.nn.GELU"
    },
    "hidden_layers": [
      256,
      256
    ],
    "name": "fim.models.blocks.base.MLP"
  },
  "architectures": [
    "FIMHawkes"
  ],
  "auto_map": {
    "AutoConfig": "configuration_hawkes.FIMHawkesConfig",
    "AutoModel": "modeling_hawkes.FIMHawkes"
  },
  "beta_decoder": {
    "hidden_act": {
      "name": "torch.nn.GELU"
    },
    "hidden_layers": [
      256,
      256
    ],
    "name": "fim.models.blocks.base.MLP"
  },
  "context_summary_encoder": {
    "encoder_layer": {
      "batch_first": true,
      "dropout": 0.0,
      "name": "torch.nn.TransformerEncoderLayer",
      "nhead": 4
    },
    "name": "torch.nn.TransformerEncoder",
    "num_layers": 2
  },
  "context_summary_pooling": {
    "attention": {
      "nhead": 4
    },
    "name": "fim.models.blocks.neural_operators.AttentionOperator",
    "num_res_layers": 1,
    "paths_block_attention": false
  },
  "context_ts_encoder": {
    "encoder_layer": {
      "batch_first": true,
      "dropout": 0.0,
      "name": "torch.nn.TransformerEncoderLayer",
      "nhead": 4
    },
    "name": "torch.nn.TransformerEncoder",
    "num_layers": 4
  },
  "decoder_ts": {
    "decoder_layer": {
      "batch_first": true,
      "dropout": 0.0,
      "name": "torch.nn.TransformerDecoderLayer",
      "nhead": 4
    },
    "name": "torch.nn.TransformerDecoder",
    "num_layers": 4
  },
  "delta_time_encoder": {
    "name": "fim.models.blocks.positional_encodings.SineTimeEncoding",
    "out_features": 256
  },
  "evaluation_mark_encoder": {
    "name": "torch.nn.Linear"
  },
  "hidden_act": {
    "name": "torch.nn.GELU"
  },
  "hidden_dim": 256,
  "loss_weights": {
    "alpha": 0.0,
    "mu": 0.0,
    "nll": 1.0,
    "relative_spike": 0.0,
    "smape": 0.0
  },
  "mark_encoder": {
    "name": "torch.nn.Linear",
    "out_features": 256
  },
  "mark_fusion_attention": null,
  "max_num_marks": 22,
  "mu_decoder": {
    "hidden_act": {
      "name": "torch.nn.GELU"
    },
    "hidden_layers": [
      256,
      256
    ],
    "name": "fim.models.blocks.base.MLP"
  },
  "nll": {
    "method": "monte_carlo",
    "num_integration_points": 200
  },
  "normalize_by_max_time": false,
  "normalize_times": true,
  "thinning": null,
  "time_encoder": {
    "name": "fim.models.blocks.positional_encodings.SineTimeEncoding",
    "out_features": 256
  },
  "torch_dtype": "float32",
  "transformers_version": "4.46.0",
  "model_type": "fimhawkes"
}
''')

# Independent checkpoint schema derived from H.__create_modules and the
# released model_architecture.txt. No names are taken from a live model.
ENCODER_KEYS = (
    'self_attn.in_proj_weight', 'self_attn.in_proj_bias',
    'self_attn.out_proj.weight', 'self_attn.out_proj.bias',
    'linear1.weight', 'linear1.bias', 'linear2.weight', 'linear2.bias',
    'norm1.weight', 'norm1.bias', 'norm2.weight', 'norm2.bias',
)
DECODER_KEYS = ENCODER_KEYS + (
    'multihead_attn.in_proj_weight', 'multihead_attn.in_proj_bias',
    'multihead_attn.out_proj.weight', 'multihead_attn.out_proj.bias',
    'norm3.weight', 'norm3.bias',
)
POOL_KEYS = (
    'attn.in_proj_weight', 'attn.in_proj_bias', 'attn.out_proj.weight', 'attn.out_proj.bias',
    'linear1.weight', 'linear1.bias', 'linear2.weight', 'linear2.bias',
    'norm1.weight', 'norm1.bias', 'norm2.weight', 'norm2.bias',
)
EXPECTED_KEYS = frozenset((
    'path_summary_query', 'mark_one_hot',
    'mark_encoder.weight', 'mark_encoder.bias',
    'evaluation_mark_encoder.weight', 'evaluation_mark_encoder.bias',
    'time_encoder.linear_embedding.weight', 'time_encoder.linear_embedding.bias',
    'time_encoder.periodic_embedding.0.weight', 'time_encoder.periodic_embedding.0.bias',
    'delta_time_encoder.linear_embedding.weight', 'delta_time_encoder.linear_embedding.bias',
    'delta_time_encoder.periodic_embedding.0.weight', 'delta_time_encoder.periodic_embedding.0.bias',
    'input_layernorm.weight', 'input_layernorm.bias',
) + tuple(f'{prefix}.layers.{i}.{suffix}'
          for prefix, count in (('context_ts_encoder', 4), ('context_summary_encoder', 2))
          for i in range(count) for suffix in ENCODER_KEYS)
  + tuple(f'ts_decoder.layers.{i}.{suffix}' for i in range(4) for suffix in DECODER_KEYS)
  + tuple(f'context_summary_pooling.res_layers.0.{suffix}' for suffix in POOL_KEYS)
  + tuple(f'{head}.layers.{layer}.{suffix}'
          for head in ('mu_decoder', 'alpha_decoder', 'beta_decoder')
          for layer in ('linear_0', 'linear_1', 'output') for suffix in ('weight', 'bias')))

TINY = deepcopy(RELEASED_CONFIG)
TINY['hidden_dim'] = 16
for name in ('time_encoder', 'delta_time_encoder', 'mark_encoder'):
    TINY[name]['out_features'] = 16
for name in ('context_ts_encoder', 'context_summary_encoder', 'decoder_ts'):
    key = 'decoder_layer' if name == 'decoder_ts' else 'encoder_layer'
    TINY[name]['num_layers'] = 1
    TINY[name][key].update(nhead=2, dim_feedforward=32)
TINY['context_summary_pooling']['attention'].update(nhead=2, dim_feedforward=32, dropout=0.0)
for name in ('mu_decoder', 'alpha_decoder', 'beta_decoder'):
    TINY[name]['hidden_layers'] = [16]

CONTEXT = [
    dict(time_seqs=[0., 1., 3., 4.], type_seqs=[0, 1, 2, 0]),
    dict(time_seqs=[0., 0.8, 2., 3.], type_seqs=[2, 0, 1, 0]),
    dict(time_seqs=[0., 0.4, 1.2, 2.], type_seqs=[1, 2, 0, 1]),
]


@pytest.fixture(autouse=True)
def fast_cpu(contract_cpu):
    pass


def make_model(factory, *, scale=1., finetune=False, **options):
    config = factory('FIMPP')
    config.fimpp = dict(checkpoint=None, arch=deepcopy(TINY), finetune=finetune,
                        context_size=3, **options)
    torch.manual_seed(19)
    with pytest.warns(UserWarning):
        model = BaseModel.generate_model_from_config(config)
    records = deepcopy(CONTEXT)
    for row in records:
        row['time_seqs'] = [t * scale for t in row['time_seqs']]
    with pytest.warns(UserWarning, match='400'):
        model.set_context(records)
    model.eval()
    return model


def batch(scale=1.):
    times = torch.tensor([[0., 0.6, 1.8, 2.7], [0., 0.7, 2.1, 0.]]) * scale
    types = torch.tensor([[0, 2, 1, 0], [1, 0, 2, 3]])
    mask = types.ne(3)
    deltas = torch.diff(times, dim=1, prepend=times[:, :1]).masked_fill(~mask, 0)
    return dict(time_seqs=times, time_delta_seqs=deltas, type_seqs=types,
                seq_non_pad_mask=mask)


def intensity(model, inputs, offsets, **kwargs):
    return model.compute_intensities_at_sample_times(
        inputs['time_seqs'], inputs['time_delta_seqs'], inputs['type_seqs'], offsets, **kwargs)


def test_released_state_dict_schema_and_shapes():
    net = FIMHawkesNet.from_config(RELEASED_CONFIG)
    state = net.state_dict()
    assert set(state) == EXPECTED_KEYS
    assert sum(x.numel() for x in state.values()) == 16_126_695
    assert sum(x.numel() for x in net.parameters()) == 16_126_211
    assert state['mark_one_hot'].shape == (22, 22)
    torch.testing.assert_close(state['mark_one_hot'], torch.eye(22))
    assert state['path_summary_query'].shape == (1, 256)
    assert state['time_encoder.periodic_embedding.0.weight'].shape == (255, 1)
    assert state['mu_decoder.layers.linear_0.weight'].shape == (256, 512)
    assert state['context_ts_encoder.layers.0.linear1.weight'].shape == (2048, 256)
    assert state['context_summary_pooling.res_layers.0.linear1.weight'].shape == (2048, 256)
    assert state['ts_decoder.layers.0.self_attn.in_proj_weight'].shape == (768, 256)
    # Strict round trip catches nonpersistent/extra state entries as well.
    net.load_state_dict(state, strict=True)


def test_causality_and_left_limits(model_config_factory):
    model = make_model(model_config_factory)
    inputs = batch()
    net = model.fim
    memory, c = net.encode_context(model.context_times, model.context_types, model.context_lengths)
    assert memory.shape == (1, 3, 16) and c.shape == (1,)
    torch.testing.assert_close(c, torch.tensor([2.]))
    t = inputs['time_seqs'][None, ..., None]
    k = inputs['type_seqs'][None, ..., None]
    lengths = inputs['seq_non_pad_mask'].sum(-1)[None]
    first = net.decode(t, k, lengths, memory, c, 3)
    changed_t, changed_k = t.clone(), k.clone()
    changed_t[0, 0, -1, 0] += 2
    changed_k[0, 0, -1, 0] = 2
    second = net.decode(changed_t, changed_k, lengths, memory, c, 3)
    for a, b in zip(first, second):
        assert a.shape == (1, 3, 2, 4)
        torch.testing.assert_close(a[..., :3], b[..., :3])
    queries = inputs['time_seqs'][None, :, 1:3]
    values = net.evaluate(queries, t[..., 0] / c[:, None, None], lengths, first, c)
    for j in range(2):
        gap = (queries[:, :, j] - t[:, :, j, 0]) / c[:, None]
        mu, alpha, beta = (x[..., j] for x in first)
        expected = (mu + (alpha - mu) * torch.exp(-beta * gap[:, None])) / c[:, None, None]
        torch.testing.assert_close(values[..., j], expected)


def test_time_scale_invariance(model_config_factory):
    scale = 7.0
    a = make_model(model_config_factory)
    b = make_model(model_config_factory, scale=scale)
    offsets = torch.full((2, 4, 3), 0.35)
    torch.testing.assert_close(intensity(b, batch(scale), offsets * scale),
                               intensity(a, batch(), offsets) / scale, rtol=2e-5, atol=2e-6)
    loss_a, count_a = a.loglike_loss(**batch())
    loss_b, count_b = b.loglike_loss(**batch(scale))
    assert count_a == count_b == 5
    torch.testing.assert_close(-loss_b / count_b, -loss_a / count_a - math.log(scale))


def test_exact_compensator_against_trapezoids(model_config_factory):
    model = make_model(model_config_factory)
    inputs = batch()
    params, c, _ = model._parameters_at_events(inputs['time_seqs'], inputs['type_seqs'])
    valid = inputs['seq_non_pad_mask'][:, 1:]
    gaps = torch.where(valid, inputs['time_seqs'][:, 1:] - inputs['time_seqs'][:, :-1], 0)
    # Grid only affects intensity arithmetic, not transformer sequence length.
    grid = torch.linspace(0., 1., 4001)
    offsets = torch.cat((gaps, gaps.new_zeros(2, 1)), -1)[..., None] * grid
    values = intensity(model, inputs, offsets).sum(-1)[:, :-1]
    numerical = torch.trapz(values, dx=1. / 4000, dim=-1) * gaps
    exact = model._integral(tuple(x[:, :-1] for x in params), gaps[..., None] / c)
    torch.testing.assert_close(exact[valid], numerical[valid], rtol=1e-4, atol=2e-6)


def test_padding_last_step_and_no_mutation(model_config_factory):
    model = make_model(model_config_factory)
    inputs = batch()
    saved = {key: value.clone() for key, value in inputs.items()}
    context = tuple(x.clone() for x in (model.context_times, model.context_types, model.context_lengths))
    total, count = model.loglike_loss(**inputs)
    individual = []
    for row, length in ((0, 4), (1, 3)):
        one = {key: value[row:row + 1, :length] for key, value in inputs.items()}
        loss, n = model.loglike_loss(**one)
        assert n == length - 1
        individual.append(loss)
    torch.testing.assert_close(total, sum(individual))
    assert count == 5
    offsets = torch.full((2, 4, 2), 0.3)
    before_offsets = offsets.clone()
    all_values = intensity(model, inputs, offsets)
    last = intensity(model, inputs, offsets, compute_last_step_only=True)
    assert last.shape == (2, 1, 2, 3)
    torch.testing.assert_close(last[:, 0], all_values[torch.arange(2), torch.tensor([3, 2])])
    for key in inputs:
        torch.testing.assert_close(inputs[key], saved[key], rtol=0, atol=0)
    torch.testing.assert_close(offsets, before_offsets, rtol=0, atol=0)
    for a, b in zip(context, (model.context_times, model.context_types, model.context_lengths)):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    # BaseModel aligns left padding for likelihood; intensity API rejects it.
    left = {key: value.clone() for key, value in inputs.items()}
    for value in left.values():
        value[1] = value[1].roll(1)
    loss_left, n = model.loglike_loss(**left)
    torch.testing.assert_close(loss_left, total)
    assert n == count
    with pytest.raises(ValueError, match='right padded'):
        intensity(model, left, offsets)


def test_padded_batch_intensities_match_unpadded_sequences(model_config_factory):
    model = make_model(model_config_factory)
    inputs = batch()
    offsets = torch.linspace(0.05, 0.9, 24).reshape(2, 4, 3)
    padded = intensity(model, inputs, offsets)
    for row, length in ((0, 4), (1, 3)):
        one = {key: value[row:row + 1, :length] for key, value in inputs.items()}
        single = intensity(model, one, offsets[row:row + 1, :length])
        torch.testing.assert_close(single[0], padded[row, :length])
    changed = {key: value.clone() for key, value in inputs.items()}
    changed['time_seqs'][1, 3:] = 9.
    # Keep the padding type and zero deltas used by batch().
    changed['type_seqs'][1, 3:] = 3
    after = intensity(model, changed, offsets)
    torch.testing.assert_close(after[0], padded[0], rtol=0, atol=0)
    torch.testing.assert_close(after[1, :3], padded[1, :3])


def test_hand_example_loglike_equals_event_logs_minus_integral(model_config_factory):
    model = make_model(model_config_factory)
    inputs = batch()
    # Obtain event-left intensities via the public prefix interface.
    gaps = torch.where(inputs['seq_non_pad_mask'][:, 1:],
                       inputs['time_seqs'][:, 1:] - inputs['time_seqs'][:, :-1], 0)
    offsets = torch.cat((gaps, gaps.new_zeros(2, 1)), -1)[..., None]
    values = intensity(model, inputs, offsets)[:, :-1, 0]
    valid = inputs['seq_non_pad_mask'][:, 1:]
    marks = inputs['type_seqs'][:, 1:].masked_fill(~valid, 0)
    event_sum = values.gather(-1, marks[..., None]).squeeze(-1)[valid].log().sum()
    # Independently integrate with scalar expressions for every scored gap/mark.
    params, c, _ = model._parameters_at_events(inputs['time_seqs'], inputs['type_seqs'])
    comp = 0.
    for row, length in ((0, 4), (1, 3)):
        for i in range(length - 1):
            delta = gaps[row, i] / c
            for mark in range(3):
                mu, alpha, beta = (p[row, i, mark] for p in params)
                comp = comp + mu * delta + (alpha - mu) * (1 - torch.exp(-beta * delta)) / beta
    loss, count = model.loglike_loss(**inputs)
    assert count == 5
    torch.testing.assert_close(-loss, event_sum - comp)


def test_mark_limit_before_loading(model_config_factory, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('must reject marks before constructing/loading network')
    monkeypatch.setattr(FIMHawkesNet, 'from_config', forbidden)
    config = model_config_factory('FIMPP')
    config.num_event_types = 23
    with pytest.raises(ValueError, match='22'):
        FIMPP(config)


@pytest.mark.parametrize('with_score_mask', [False, True])
def test_score_start_uses_event_times(model_config_factory, with_score_mask):
    model = make_model(model_config_factory)
    inputs = batch()
    inputs['score_start'] = torch.tensor([1.2, 1.4])
    if with_score_mask:
        inputs['score_mask'] = torch.tensor([[False, False, True, True],
                                            [False, False, True, False]])
    params, scale, _ = model._parameters_at_events(inputs['time_seqs'], inputs['type_seqs'])
    expected = inputs['time_seqs'].new_zeros(())
    count = 0
    for row, length in ((0, 4), (1, 3)):
        for i in range(1, length):
            if inputs['time_seqs'][row, i] < inputs['score_start'][row]:
                continue
            gap = (inputs['time_seqs'][row, i] - inputs['time_seqs'][row, i - 1]) / scale
            lower = (inputs['score_start'][row] - inputs['time_seqs'][row, i - 1]).clamp_min(0) / scale
            for mark in range(3):
                mu, alpha, beta = (p[row, i - 1, mark] for p in params)
                expected += mu * (gap - lower) + (alpha - mu) * (
                    torch.exp(-beta * lower) - torch.exp(-beta * gap)) / beta
                if mark == inputs['type_seqs'][row, i]:
                    expected -= ((mu + (alpha - mu) * torch.exp(-beta * gap)) / scale).log()
            count += 1
    loss, scored = model.loglike_loss(**inputs)
    assert scored == count == 3
    torch.testing.assert_close(loss, expected)


@pytest.mark.parametrize('window_mode', ['last_event', 'observation'])
@pytest.mark.parametrize('as_mapping', [False, True])
@pytest.mark.parametrize('times, scores, start, end, span, count', [
    ([0., 2., 4.], [False, False, True], 3., None, 1., 1),
    ([0., 2., 4.], None, 3., None, 1., 1),
    ([0., 2., 4.], [False, False, True], None, None, 2., 1),
    ([0., 2., 4.], [False, False, True], 3., 5., 2., 1),
    ([0., 2.], [False, False], 3., 4., 1., 0),
    ([0., 2.], [False, False], None, 4., 2., 0),
    ([0., 2., 4.], [False, False, False], 3., 3.5, .5, 0),
    ([0., 2., 4.], [False, False, True], 3., 3.5, .5, 0),
    ([0., 2., 4.], [False, False, True], 4., 4., 0., 1),
    ([0.], [False], 3., 4., 1., 0),
    ([0., 2.], [False, False], 2., 2., 0., 0),
    ([0., 2., 4.], [False, False, True], 3., float('nan'), 1., 1),
])
def test_scored_window_constant_rate(monkeypatch, window_mode, as_mapping,
                                     times, scores, start, end, span, count):
    # Stub only the decoded parameters: no network, checkpoint, or context bank.
    model = FIMPP.__new__(FIMPP)
    torch.nn.Module.__init__(model)
    model.options = SimpleNamespace(finetune=False)
    model.structured_marks = False
    model.set_marks = False
    model.pad_token_id = 3
    model.loglike_window = window_mode
    model._warned_missing_window_end = False

    def parameters_at_events(ts, ks):
        scale = ts.new_tensor(2.)
        rate = ts.new_full((*ts.shape, 3), 2.) * scale
        return (rate, rate, torch.ones_like(rate)), scale, ks.ne(3).sum(-1)

    monkeypatch.setattr(model, '_parameters_at_events', parameters_at_events)
    # Poison right padding to ensure it contributes neither hazard nor events.
    ts = torch.tensor([times + [0.]])
    ks = torch.tensor([[0] * len(times) + [3]])
    inputs = dict(time_seqs=ts, type_seqs=ks, seq_non_pad_mask=ks.ne(3),
                  time_delta_seqs=torch.diff(ts, prepend=ts[:, :1]))
    if scores is not None:
        inputs['score_mask'] = torch.tensor([scores + [True]])
    if start is not None:
        inputs['score_start'] = torch.tensor([start])
    if end is not None:
        inputs['window_end'] = torch.tensor([end])
    loss, scored = model.loglike_loss(inputs) if as_mapping else model.loglike_loss(**inputs)
    assert scored == count
    # Three marks of rate two: total compensator is 6 * window duration.
    assert loss.item() == pytest.approx(6. * span - count * math.log(2.), abs=1e-6)


def test_time_origin_invariance(model_config_factory):
    model = make_model(model_config_factory)
    inputs = batch()
    shifted = {key: value.clone() for key, value in inputs.items()}
    shifted['time_seqs'] += 8.
    saved_times = shifted['time_seqs'].clone()
    offsets = torch.full((2, 4, 2), 0.25)
    loss, count = model.loglike_loss(**inputs)
    shifted_loss, shifted_count = model.loglike_loss(**shifted)
    assert count == shifted_count == 5
    torch.testing.assert_close(loss, shifted_loss)
    torch.testing.assert_close(intensity(model, inputs, offsets), intensity(model, shifted, offsets))
    torch.testing.assert_close(shifted['time_seqs'], saved_times, rtol=0, atol=0)
    context = deepcopy(CONTEXT)
    for row, record in enumerate(context):
        record['time_seqs'] = [t + 8. * (row + 1) for t in record['time_seqs']]
    saved_context = deepcopy(context)
    original_context = model.context_times.clone()
    with pytest.warns(UserWarning, match='400'):
        model.set_context(context)
    assert context == saved_context
    torch.testing.assert_close(model.context_times, original_context)
    torch.testing.assert_close(model.loglike_loss(**inputs)[0], loss)


def test_runner_evaluate_initializes_training_context(tmp_path):
    from easy_tpp.config_factory import BaseConfig, DataConfig, DataSpecConfig, RunnerConfig
    from easy_tpp.config_factory.model_config import TrainerConfig
    from easy_tpp.runner import Runner

    def events(times):
        return [dict(time_since_start=t, time_since_last_event=t - times[i - 1] if i else 0.,
                     type_event=i % 2) for i, t in enumerate(times)]

    train = [events([0., 1., 2.5])] * 3
    dev = [events([0., 2., 4.])] * 2
    path = tmp_path / 'events.pkl'
    with path.open('wb') as stream:
        pickle.dump(dict(dim_process=2, train=train, dev=dev, test=dev), stream)
    config = RunnerConfig(
        BaseConfig(stage='train', backend='torch', dataset_id='tiny', runner_id='std_tpp',
                   model_id='FIMPP', exp_id='fimpp_context', base_dir=str(tmp_path / 'output')),
        ModelConfig(fimpp=dict(checkpoint=None, arch=deepcopy(TINY), context_size=3)),
        DataConfig(str(path), str(path), str(path), 'pkl',
                   DataSpecConfig(num_event_types=2, pad_token_id=2)),
        TrainerConfig(batch_size=2, max_epoch=1, gpu=-1, seed=1, metrics=[]))
    with pytest.warns(UserWarning):
        runner = Runner.build_from_config(config)
    assert runner.model.context_times is None
    with pytest.warns(UserWarning, match='400'):
        metrics = runner.evaluate()
    assert math.isfinite(metrics['loglike'])
    assert metrics['num_events'] == 4
    torch.testing.assert_close(runner.model.context_times[0, :, :, 0],
                               torch.tensor([[0., 1., 2.5]] * 3))


def test_schema_registration_context_policy_and_cache(model_config_factory):
    config = ModelConfig(model_id='FIMPP', fimpp=dict(context_size=2, context_policy='random'))
    assert config.fimpp['context_policy'] == 'random'
    with pytest.raises(ValueError, match='context_policy'):
        ModelConfig(model_id='FIMPP', fimpp=dict(context_policy='invalid'))
    a = make_model(model_config_factory, context_policy='random', context_seed=2)
    b = make_model(model_config_factory, context_policy='random', context_seed=2)
    assert isinstance(a, FIMPP)
    torch.testing.assert_close(a.context_times, b.context_times)
    a.loglike_loss(**batch())
    memory = a._memory
    changed = batch()
    changed['type_seqs'][0, -1] = 2
    a.loglike_loss(**changed)
    assert a._memory is memory
    assert all(not p.requires_grad for p in a.fim.parameters())
    a.train()
    assert not a.fim.training


def test_finetune_backward(model_config_factory):
    model = make_model(model_config_factory, finetune=True)
    model.train()
    loss, n = model.loglike_loss(**batch())
    assert n == 5 and loss.requires_grad
    loss.backward()
    assert model.fim.mu_decoder.layers.output.weight.grad is not None
