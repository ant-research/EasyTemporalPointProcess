"""Offline CPU event-field contracts. No reference imports, downloads or training."""
import copy
import io
import math
import types
from types import SimpleNamespace

import pytest
import torch

from easy_tpp.config_factory import ModelConfig
from easy_tpp.model.flextpp import FlexTPP, compute_field_statistics
from tests.test_flextpp import OFFICIAL_KEYS, quadrature

pytestmark = pytest.mark.usefixtures('contract_cpu')


FIELDS = [dict(name='status', kind='categorical', num_classes=3),
          dict(name='kind', kind='categorical', num_classes=4),
          dict(name='amount', kind='continuous')]


def build(fields=FIELDS, **flex):
    torch.manual_seed(37)
    cfg = ModelConfig(model_id='FlexTPP', hidden_size=16, num_heads=2,
                      num_layers=1, num_event_types=3, num_event_types_pad=4,
                      pad_token_id=3, max_len=24, gpu=-1, event_fields=fields,
                      flextpp=dict(num_bins=5, dim_ff=24, **flex),
                      thinning=dict(num_sample=8, dtime_max=5, num_step_gen=2))
    model = FlexTPP(cfg).eval()
    if fields and any(f['kind'] == 'continuous' for f in fields):
        model.set_field_statistics({'amount': (3., 2.)})
    return model


@pytest.fixture
def batch():
    ds = torch.tensor([[0., .4, 1.2], [0., .7, .3]])
    return dict(time_seqs=ds.cumsum(-1), time_delta_seqs=ds,
                type_seqs=torch.tensor([[0, 1, 2], [2, 0, 1]]),
                seq_non_pad_mask=torch.ones(2, 3, dtype=torch.bool),
                field_status=torch.tensor([[0, 2, 1], [1, 1, 0]]),
                field_kind=torch.tensor([[3, 0, 1], [2, 2, 2]]),
                field_amount=torch.tensor([[1.5, -.3, 2.], [.1, 4., -1.2]]))


def fields(batch):
    return {f['name']: batch['field_' + f['name']] for f in FIELDS}


def unzero_heads(model):
    # A zero-initialised continuous head cannot reveal causal dependence yet.
    with torch.no_grad():
        for head in [model.cont_parameter_net, model.field_head['amount']]:
            head[-1].weight.normal_(std=.03)


def legacy_tokens(self, x, k, extra=False, fields=None):
    """Frozen pre-fields token construction, independent of the new implementation."""
    b, l = k.shape
    valid = (k >= 0) & (k < self.num_event_types)
    cont = self.cont_embedding(torch.nan_to_num(x)[..., None])
    cont = torch.where((valid & torch.isfinite(x))[..., None], cont, self.nan_placeholder)
    disc = self.disc_embedding(k.clamp(0, self.num_event_types - 1))
    disc = torch.where(valid[..., None], disc, self.nan_placeholder)
    values = torch.stack((cont, disc), 2).reshape(b, 2 * l, -1)
    start = self.disc_embedding.weight[0].expand(b, 1, -1)
    shifted = torch.cat((start, values), 1) if extra else torch.cat((start, values[:, :-1]), 1)
    pos = torch.arange(shifted.size(1), device=k.device)
    return shifted + self.type_embedding(pos % 2) + self.dim_embedding(pos)


def test_no_fields_identity(batch):
    model, absent = build([]), build(None)
    reference = copy.deepcopy(absent)
    reference._tokens = types.MethodType(legacy_tokens, reference)
    assert set(model.state_dict()) == set(absent.state_dict()) == set(OFFICIAL_KEYS)
    for name, value in model.state_dict().items():
        assert torch.equal(value, absent.state_dict()[name])
    for other in (absent, reference):
        assert torch.equal(model.loglike_loss(batch)[0], other.loglike_loss(batch)[0])
        for a, b in zip(model.event_log_probs(batch), other.event_log_probs(batch)):
            assert torch.equal(a, b)
        for a, b in zip(model.predict_one_step_at_every_event(batch), other.predict_one_step_at_every_event(batch)):
            assert torch.equal(a, b)
        ds, ks = batch['time_delta_seqs'], batch['type_seqs']
        draws = [m.sample_next_waits(ds, ks, generator=torch.Generator().manual_seed(12))
                 for m in (model, other)]
        assert all(torch.equal(a, b) for a, b in zip(*draws))
        query = torch.full((2, 3, 2), .5)
        args = (batch['time_seqs'], ds, ks, query)
        assert torch.equal(model.compute_intensities_at_sample_times(*args), other.compute_intensities_at_sample_times(*args))
    assert not hasattr(model, 'last_loss_parts')


def test_causality(batch):
    model = build()
    unzero_heads(model)
    before = model.event_log_probs(batch)
    f_before = model.field_log_probs(batch)
    changed = copy.deepcopy(batch)
    changed['field_status'][0, 1] = 0
    after = model.event_log_probs(changed)
    for a, b in zip(before, after):
        torch.testing.assert_close(a[:, :2], b[:, :2], atol=1e-6, rtol=0)
        assert not torch.allclose(a[0, 2:], b[0, 2:])
    assert not torch.allclose(f_before[0, 1, 2], model.field_log_probs(changed)[0, 1, 2])
    changed = copy.deepcopy(batch)
    changed['field_amount'][0, 1] += 2
    f_after = model.field_log_probs(changed)
    torch.testing.assert_close(f_before[:, :1], f_after[:, :1])
    torch.testing.assert_close(f_before[0, 1, :2], f_after[0, 1, :2])


@pytest.mark.parametrize('perturb', [False, True])
def test_field_normalisation(batch, perturb):
    model = build().double()
    out = model._encode_all(batch['time_delta_seqs'].double(), batch['type_seqs'], fields=fields(batch))
    for j, spec in enumerate(FIELDS[:2]):
        logits = model.field_head[spec['name']](out[:, 2 + j::5])
        assert logits.size(-1) == spec['num_classes']
        torch.testing.assert_close(logits.softmax(-1).sum(-1), torch.ones_like(logits[..., 0]))
    params = torch.zeros(16, dtype=torch.float64)
    if perturb:
        params = torch.randn_like(params) * .1
    def density(v):
        z = (v - model.field_loc.amount) / model.field_scale.amount
        return (model.field_flow['amount'].log_prob(z, params.expand(v.numel(), -1))
                - model.field_scale.amount.log()).exp()
    torch.testing.assert_close(quadrature(density, -40, 46), torch.tensor(1., dtype=torch.float64), atol=1e-3, rtol=0)


def test_hand_likelihood_and_missing(batch):
    model = build(field_weights={'amount': .5})
    t, k = model.event_log_probs(batch)
    f = model.field_log_probs(batch)
    loss, count = model.loglike_loss(batch)
    expected = -(t + k + f[..., 0] + f[..., 1] + .5 * f[..., 2])[:, 1:].sum()
    torch.testing.assert_close(loss, expected)
    assert count == 4
    parts = model.last_loss_parts
    assert set(parts) == {'time', 'type', 'base', 'field_status', 'field_kind', 'field_amount'}
    assert parts['base'] == pytest.approx(parts['time'] + parts['type'])
    assert float(loss) == pytest.approx(parts['base'] + parts['field_status'] + parts['field_kind'] + .5 * parts['field_amount'])
    missing = copy.deepcopy(batch)
    missing['field_status'][0, 1] = -1
    missing['field_amount'][1, 2] = float('nan')
    lp = model.field_log_probs(missing)
    assert lp[0, 1, 0] == 0 and lp[1, 2, 2] == 0
    loss, _ = model.loglike_loss(missing)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    token = model._tokens(model._log_time(missing['time_delta_seqs']), missing['type_seqs'], fields=fields(missing))
    # Input for predicted slot 3 is the missing preceding status token.
    pos = 5 + 3
    expected_token = model.nan_placeholder + model.type_embedding.weight[1] + model.dim_embedding.weight[pos]
    torch.testing.assert_close(token[0, pos], expected_token)
    missing['field_amount'][:] = float('nan')
    model.loglike_loss(missing)
    assert model.last_loss_parts['field_amount'] == 0
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.field_head['amount'].parameters())


def pad(batch, left, garbage=False):
    result = {}
    for name, v in batch.items():
        fill = 3 if name == 'type_seqs' else (-1 if name in ('field_status', 'field_kind') else 0)
        if name == 'field_amount':
            fill = 1000. if garbage else float('nan')
        p = v.new_full((v.size(0), 2), fill)
        result[name] = torch.cat((p, v) if left else (v, p), 1)
    return result


@pytest.mark.parametrize('left', [False, True])
def test_padding(batch, left):
    model = build()
    loss, count = model.loglike_loss(batch)
    parts = model.last_loss_parts.copy()
    for garbage in (False, True):
        actual, n = model.loglike_loss(pad(batch, left, garbage))
        torch.testing.assert_close(loss, actual)
        assert count == n
        assert model.last_loss_parts == pytest.approx(parts)
    predicted = model.predict_fields_at_every_event(batch)
    padded_predictions = model.predict_fields_at_every_event(pad(batch, left))
    for name, value in predicted.items():
        torch.testing.assert_close(value, padded_predictions[name][:, 2:4] if left else padded_predictions[name][:, :2])
    multi = model.predict_multi_step_since_last_event(pad(batch, left), forward=True, return_fields=True)
    assert all(v.shape == (2, 2) for v in multi[:4])
    assert all(v.shape == (2, 2) for v in multi[4].values())


def test_statistics_and_checkpoint(batch):
    model = build()
    model.field_stats_ready.fill_(False)
    with pytest.raises(ValueError, match='set_field_statistics'):
        model.loglike_loss(batch)
    rows = [{key: value[i] for key, value in batch.items()} for i in range(2)]
    stats = compute_field_statistics(SimpleNamespace(dataset=rows), FIELDS, 3)
    expected = batch['field_amount'].double()
    assert stats['amount'] == pytest.approx((float(expected.mean()), float(expected.std(unbiased=False))))
    rows[0]['field_amount'] = torch.full((3,), float('nan'))
    rows[1]['field_amount'] = torch.full((3,), float('nan'))
    with pytest.raises(ValueError, match='amount'):
        compute_field_statistics(SimpleNamespace(dataset=rows), FIELDS)
    model.set_field_statistics(stats)
    stream = io.BytesIO()
    torch.save(model.state_dict(), stream)
    stream.seek(0)
    restored = build()
    restored.load_state_dict(torch.load(stream, weights_only=True), strict=True)
    assert bool(restored.field_stats_ready)
    assert torch.equal(model.field_loc.amount, restored.field_loc.amount)
    assert torch.equal(model.field_scale.amount, restored.field_scale.amount)
    assert torch.equal(model.loglike_loss(batch)[0], restored.loglike_loss(batch)[0])
    ds, ks, fs = batch['time_delta_seqs'], batch['type_seqs'], fields(batch)
    samples = [m.sample_next_fields(ds, ks, fs, ds[:, -1], ks[:, -1], deterministic=True)
               for m in (model, restored)]
    assert all(torch.equal(samples[0][name], samples[1][name]) for name in fs)
    for schema in (list(reversed(FIELDS)), [dict(FIELDS[0], num_classes=5), *FIELDS[1:]]):
        with pytest.raises(RuntimeError, match='schema/order'):
            build(schema).load_state_dict(model.state_dict())


def test_generation_and_forecast(batch):
    model = build()
    ds, ks, fs = batch['time_delta_seqs'], batch['type_seqs'], fields(batch)
    for deterministic in (False, True):
        sampled = model.sample_next_fields(ds, ks, fs, ds[:, -1], ks[:, -1], deterministic=deterministic,
                                           generator=torch.Generator().manual_seed(10))
        for spec in FIELDS[:2]:
            v = sampled[spec['name']]
            assert v.dtype == torch.long
            assert ((v >= 0) & (v < spec['num_classes'])).all()
        assert torch.isfinite(sampled['amount']).all()
        if deterministic:
            torch.testing.assert_close(sampled['amount'], torch.full((2,), 3.))
    predicted = model.predict_fields_at_every_event(batch)
    assert all(v.shape == (2, 2) for v in predicted.values())
    history = {k: v[:1] for k, v in batch.items()}
    t0 = float(history['time_seqs'][0, -1]) + .01
    forecast = model.forecast(history, t0, 1., num_paths=8, seed=14, grid=torch.linspace(t0, t0 + 1, 3))
    for path in forecast.sample_paths:
        assert set(path['fields']) == {'status', 'kind', 'amount'}
        assert len(path['times']) == len(path['types']) == len(path['fields']['amount'])
        assert all(0 <= v < 3 for v in path['fields']['status'])
        assert all(0 <= v < 4 for v in path['fields']['kind'])
    for method in ('naive', 'importance'):
        result = model.hitting_probability(history, t0, .1, [0], num_paths=2, num_nodes=4, method=method, seed=15)
        assert math.isfinite(result.probability)
        result = model.a_before_b_probability(history, t0, .1, [0], [1], num_paths=2, num_nodes=4, method=method, seed=16)
        assert math.isfinite(result.probability)


def test_histories_and_intensity(batch):
    model = build()
    ds, ks, fs = batch['time_delta_seqs'], batch['type_seqs'], fields(batch)
    candidate = torch.full((2, 3, 2), .4)
    p = model.mark_probs_at_times(ds, ks, candidate, fields=fs)
    ht, _ = model._encode(ds, ks, extra=True, fields=fs)
    params = model.cont_parameter_net(ht[:, 1:])[:, :, None].expand(2, 3, 2, -1)
    x = model._log_time(candidate)
    hazard = (model.monotonic_network.log_prob(x, params) - x - model.monotonic_network.log_sf(x, params)).exp()
    intensity = model.compute_intensities_at_sample_times(batch['time_seqs'], ds, ks, candidate, fields=fs)
    torch.testing.assert_close(intensity, hazard[..., None] * p)
    appended_ds = torch.cat((ds, candidate[:, -1, :1]), 1)
    appended_ks = torch.cat((ks, torch.zeros_like(ks[:, :1])), 1)
    pending = {name: torch.cat((v, v[:, :1]), 1) for name, v in fs.items()}
    _, hm = model._encode(appended_ds, appended_ks, fields=pending)
    torch.testing.assert_close(p[:, -1, 0], model.disc_parameter_net(hm[:, -1]).softmax(-1))
    for spec in FIELDS:
        missing = {k: v[:1] for k, v in batch.items() if k != 'field_' + spec['name']}
        for fn in (lambda: model.loglike_loss(missing),
                   lambda: model.forecast(missing, 2., .1, num_paths=1),
                   lambda: model.hitting_probability(missing, 2., .1, [0], num_paths=1),
                   lambda: model.a_before_b_probability(missing, 2., .1, [0], [1], num_paths=1)):
            with pytest.raises(ValueError, match=spec['name']):
                fn()


def test_window_and_scored_suffix(batch):
    model = build()
    model.loglike_window = 'observation'
    b = dict(batch, window_end=batch['time_seqs'][:, -1] + .5)
    loss, n = model.loglike_loss(b)
    assert torch.isfinite(loss) and n == 4
    parts = model.last_loss_parts
    assert parts['base'] == pytest.approx(parts['time'] + parts['type'])
    scored = dict(b, score_mask=torch.tensor([[False, False, True]]).expand(2, -1))
    loss, n = model.loglike_loss(scored)
    assert torch.isfinite(loss) and n == 2
    f = model.field_log_probs(batch)
    for j, spec in enumerate(FIELDS):
        assert model.last_loss_parts['field_' + spec['name']] == pytest.approx(float(-f[:, 2, j].sum()))


def test_config_and_positions(batch):
    for cfg in (dict(field_weights={'unknown': 1}), dict(field_weights={'status': -1}),
                dict(field_weights={'status': float('nan')}), dict(position_mode='bad'), dict(max_positions=4)):
        with pytest.raises(ValueError):
            build(**cfg)
    with pytest.raises(ValueError, match='needs .* token positions'):
        build(max_positions=5).loglike_loss(batch)
    absolute, event = build(), build(position_mode='event', max_positions=5)
    assert event.dim_embedding.num_embeddings == 5
    assert torch.isfinite(event.loglike_loss(batch)[0])
    ds, ks = batch['time_delta_seqs'], batch['type_seqs']
    a = absolute._tokens(absolute._log_time(ds), ks, fields=fields(batch))
    b = event._tokens(event._log_time(ds), ks, fields=fields(batch))
    assert not torch.equal(a, b)
    long = {name: value.repeat(1, 12) for name, value in batch.items()}
    assert torch.isfinite(event.loglike_loss(long)[0])
    ignored = dict(batch, field_unknown=torch.ones_like(ds))
    assert torch.equal(absolute.loglike_loss(batch)[0], absolute.loglike_loss(ignored)[0])



def test_sampling_moments_and_statistics_frozen(batch):
    model = build()
    n = 1024
    ds = batch['time_delta_seqs'][:1].expand(n, -1)
    ks = batch['type_seqs'][:1].expand(n, -1)
    fs = {name: v[:1].expand(n, -1) for name, v in fields(batch).items()}
    with torch.no_grad():
        v = model.sample_next_fields(ds, ks, fs, ds[:, -1], ks[:, -1],
                                     generator=torch.Generator().manual_seed(19))
    assert abs(float(v['amount'].mean()) - 3) < .2
    assert abs(float(v['amount'].std(unbiased=False)) - 2) < .2
    from easy_tpp.runner.tpp_runner import _ensure_field_statistics
    runner = SimpleNamespace(model=model)
    # Restored statistics must skip the loader completely.
    _ensure_field_statistics(runner, None)
    torch.testing.assert_close(model.field_loc.amount, torch.tensor(3.))
    model.field_stats_ready.fill_(False)
    rows = [{key: value[i] for key, value in batch.items()} for i in range(2)]
    _ensure_field_statistics(runner, SimpleNamespace(dataset=rows))
    torch.testing.assert_close(model.field_loc.amount, batch['field_amount'].mean())


def test_time_rescaling_does_not_scale_fields(batch):
    model = build()
    # Remove conditioning on the time value to isolate the units transformation.
    with torch.no_grad():
        model.cont_embedding.weight.zero_()
    original = model.field_log_probs(batch)
    scaled = copy.deepcopy(batch)
    scale = 10.
    scaled['time_seqs'] /= scale
    scaled['time_delta_seqs'] /= scale
    model.time_scale = scale
    torch.testing.assert_close(original, model.field_log_probs(scaled))
    time, _ = model.event_log_probs(batch)
    scaled_time, _ = model.event_log_probs(scaled)
    x, y = model._log_time(batch['time_delta_seqs']), model._log_time(scaled['time_delta_seqs'])
    # Identity log-time flow: Gaussian change plus the log-time density Jacobian.
    torch.testing.assert_close(scaled_time - time, -.5 * (y.square() - x.square()) - y + x,
                               atol=1e-5, rtol=1e-5)


def test_field_names_may_match_module_attributes():
    schema = [dict(name='items', kind='categorical', num_classes=2),
              dict(name='training', kind='continuous')]
    cfg = ModelConfig(model_id='FlexTPP', hidden_size=8, num_heads=2,
                      num_layers=1, num_event_types=3, num_event_types_pad=4,
                      pad_token_id=3, gpu=-1, event_fields=schema,
                      flextpp=dict(num_bins=5, dim_ff=12))
    model = FlexTPP(cfg).eval()
    model.set_field_statistics({'training': (2., 1.)})
    assert 'field_embedding.items.weight' in model.state_dict()
    assert 'field_loc.training' in model.state_dict()
