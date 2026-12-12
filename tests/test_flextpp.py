"""Offline CPU regression suite. No reference source imports or downloads.

The state layout below is transcribed from FlexTPPModel.__init__, Transformer
and MultiHeadAttention; the unused ordinal head is excluded by design.
"""
import copy
import math

import numpy as np
import pytest
import torch

from easy_tpp.config_factory import ModelConfig
from easy_tpp.model import BaseModel, FlexTPP
from easy_tpp.model.basemodel import BaseModel as Base
from easy_tpp.model.flextpp import Flow1D
from easy_tpp.model.queries import _direct


OFFICIAL_KEYS = (
    'nan_placeholder', 'cont_embedding.weight', 'cont_embedding.bias',
    'disc_embedding.weight', 'dim_embedding.weight', 'type_embedding.weight',
    'transformer.attn_norm_0.weight', 'transformer.attn_norm_0.bias',
    'transformer.ff_norm_0.weight', 'transformer.ff_norm_0.bias',
    'transformer.block_0.q.weight', 'transformer.block_0.q.bias',
    'transformer.block_0.k.weight', 'transformer.block_0.k.bias',
    'transformer.block_0.v.weight', 'transformer.block_0.v.bias',
    'transformer.block_0.out_proj.weight', 'transformer.block_0.out_proj.bias',
    'transformer.ff_0.0.weight', 'transformer.ff_0.0.bias',
    'transformer.ff_0.2.weight', 'transformer.ff_0.2.bias',
    'monotonic_network.spline.bins', 'monotonic_network.spline.min_bin_sizes',
    'monotonic_network.spline.default_domain', 'monotonic_network.spline.identity_tails',
    'monotonic_network.spline.default_width',
    'cont_parameter_net.0.weight', 'cont_parameter_net.0.bias',
    'cont_parameter_net.2.weight', 'cont_parameter_net.2.bias',
    'disc_parameter_net.0.weight', 'disc_parameter_net.0.bias',
    'disc_parameter_net.2.weight', 'disc_parameter_net.2.bias',
)


@pytest.fixture
def model(contract_cpu):
    torch.manual_seed(37)
    config = ModelConfig(model_id='FlexTPP', hidden_size=16, num_heads=2,
                         num_layers=1, num_event_types=3, num_event_types_pad=4,
                         pad_token_id=3, max_len=24, gpu=-1,
                         flextpp=dict(num_bins=5, dim_ff=24),
                         thinning=dict(num_sample=64, dtime_max=5, num_step_gen=2))
    return BaseModel.generate_model_from_config(config).eval()


@pytest.fixture
def batch():
    ds = torch.tensor([[0., .4, 1.2], [0., .7, .3]])
    return dict(time_seqs=ds.cumsum(-1), time_delta_seqs=ds,
                type_seqs=torch.tensor([[0, 1, 2], [2, 0, 1]]),
                seq_non_pad_mask=torch.ones(2, 3, dtype=torch.bool))


def quadrature(fn, low, high, n=1024):
    nodes, weights = np.polynomial.legendre.leggauss(n)
    x = torch.tensor((nodes + 1) * (high - low) / 2 + low, dtype=torch.float64)
    return (fn(x) * torch.tensor(weights, dtype=x.dtype)).sum() * (high - low) / 2


@pytest.mark.parametrize('perturb', [False, True])
def test_density_cdf_and_log_jacobian(perturb):
    torch.manual_seed(103)
    flow = Flow1D(5).double()
    params = torch.randn(16, dtype=torch.float64) * (.15 if perturb else 0.)
    lo = math.log(1e-5)
    def density_x(x):
        return flow.log_prob(x, params.expand(x.numel(), -1)).exp()
    integral = quadrature(density_x, lo, 25)
    f0 = flow.log_cdf(torch.tensor(lo), params).exp()
    tail = flow.log_sf(torch.tensor(25.), params).exp()
    torch.testing.assert_close(integral + tail, 1 - f0, atol=1e-4, rtol=0)
    # Under tau=exp(x)-eps, f_tau d_tau = f_x dx.
    for bound in (-1., .5, 2.):
        mass = quadrature(density_x, lo, bound)
        expected = flow.log_cdf(torch.tensor(bound), params).exp() - f0
        torch.testing.assert_close(mass, expected, atol=1e-4, rtol=0)
    x = torch.linspace(-8, 8, 257, dtype=torch.float64, requires_grad=True)
    p = params.expand(x.numel(), -1)
    z, jac = flow.spline(x, p)
    reverse = flow.sample(z, p)
    torch.testing.assert_close(reverse, x, atol=1e-10, rtol=1e-10)
    derivative = torch.autograd.grad(z.sum(), x)[0]
    torch.testing.assert_close(jac, derivative.log(), atol=1e-10, rtol=1e-10)
    if not perturb:
        torch.testing.assert_close(z, x, atol=1e-7, rtol=1e-7)


def test_causality_and_hand_likelihood(model, batch):
    original = copy.deepcopy(batch)
    before = model.event_log_probs(batch)
    for field in ('time_delta_seqs', 'type_seqs'):
        changed = copy.deepcopy(batch)
        changed[field][:, 1] += 1
        after = model.event_log_probs(changed)
        torch.testing.assert_close(before[0][:, :1], after[0][:, :1])
        torch.testing.assert_close(before[1][:, :1], after[1][:, :1])
        if field == 'type_seqs':
            # Event 1's time law precedes its type, but its type log-probability
            # is evaluated at the changed target type and can legitimately change.
            torch.testing.assert_close(before[0][:, :2], after[0][:, :2])
    ht, hm = model._encode(batch['time_delta_seqs'], batch['type_seqs'])
    ds = batch['time_delta_seqs'].clone()
    ds[:, 1] += 2
    ht2, hm2 = model._encode(ds, batch['type_seqs'])
    torch.testing.assert_close(ht[:, :2], ht2[:, :2])
    assert not torch.allclose(hm[:, 1], hm2[:, 1])
    x = model._log_time(batch['time_delta_seqs'])
    # Equal bins and unit interior derivatives are an explicit identity spline.
    expected_time = -.5 * x.square() - .5 * math.log(2 * math.pi) - x
    expected_type = model.disc_parameter_net(hm).log_softmax(-1).gather(-1, batch['type_seqs'][..., None]).squeeze(-1)
    torch.testing.assert_close(before[0], expected_time, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(before[1], expected_type)
    loss, count = model.loglike_loss(batch)
    torch.testing.assert_close(loss, -(expected_time + expected_type)[:, 1:].sum())
    assert count == 4
    model.flex.score_first_event = True
    loss, count = model.loglike_loss(batch)
    torch.testing.assert_close(loss, -(expected_time + expected_type).sum())
    assert count == 6
    for key in batch:
        assert torch.equal(batch[key], original[key])


def padded(batch, left):
    result = {}
    for key, tensor in batch.items():
        pad = tensor.new_full((2, 2), 3 if key == 'type_seqs' else 0)
        result[key] = torch.cat((pad, tensor) if left else (tensor, pad), 1)
    return result


def test_padding_and_prediction(model, batch):
    loss, count = model.loglike_loss(batch)
    for left in (False, True):
        pb = padded(batch, left)
        other, n = model.loglike_loss(pb)
        assert count == n
        torch.testing.assert_close(loss, other)
    torch.manual_seed(19)
    pred = model.predict_one_step_at_every_event(batch)
    torch.manual_seed(19)
    pr = model.predict_one_step_at_every_event(padded(batch, False))
    for a, b in zip(pred, pr):
        torch.testing.assert_close(a, b[:, :2])
    torch.manual_seed(19)
    pl = model.predict_one_step_at_every_event(padded(batch, True))
    for a, b in zip(pred, pl):
        torch.testing.assert_close(a, b[:, 2:4])


def test_window_and_scored_suffix(model, batch):
    model.loglike_window = 'observation'
    full = dict(batch, window_end=batch['time_seqs'][:, -1] + .8)
    base, _ = model.loglike_loss(batch)
    actual, _ = model.loglike_loss(full)
    ht, _ = model._encode(batch['time_delta_seqs'], batch['type_seqs'], extra=True)
    params = model.cont_parameter_net(ht[:, -1])
    expected = -model._log_sf(torch.full((2,), .8), params).sum()
    torch.testing.assert_close(actual - base, expected)
    # A suffix starting within the preceding gap retains the conditional-survival term.
    full['score_mask'] = torch.tensor([[False, False, True]]).expand(2, -1)
    full['score_start'] = batch['time_seqs'][:, 1] + .1
    exact, count = model.loglike_loss(full)
    tl, kl = model.event_log_probs(batch)
    p = model.cont_parameter_net(ht)
    brute = -(tl[:, 2] + kl[:, 2]).sum() + model._log_sf(torch.full((2,), .1), p[:, 2]).sum() + expected
    torch.testing.assert_close(exact, brute)
    assert count == 2
    # Compare the shared MC compensator implementation independently.
    model.loss_integral_num_sample_per_step = 20000
    torch.manual_seed(109)
    mc, nc = Base.compute_scored_loglike_loss(model, full)
    assert nc == count
    torch.testing.assert_close(mc, exact, atol=.05, rtol=.02)


def test_sampling_ks_and_truncation(model, batch):
    n = 20000
    def assert_ks(cdf):
        ranks = torch.arange(1, n + 1, device=cdf.device, dtype=cdf.dtype) / n
        statistic = torch.maximum((ranks - cdf).max(), (cdf - (ranks - 1 / n)).max())
        assert statistic < 1.63 / math.sqrt(n)

    ds, ks = batch['time_delta_seqs'][:1], batch['type_seqs'][:1]
    # Fixed conditional law; expand the history, avoiding any reference imports.
    with torch.no_grad():
        tau, _, probs = model.sample_next_waits(ds.expand(n, -1), ks.expand(n, -1),
                                               generator=torch.Generator().manual_seed(567), with_probs=True)
    with torch.no_grad():
        ht, _ = model._encode(ds, ks, extra=True)
        params = model.cont_parameter_net(ht[:, -1])
        def cdf(values):
            return model.monotonic_network.log_cdf(model._log_time(values), params.expand(values.numel(), -1)).exp()
        assert_ks(cdf(tau.sort().values))
    x = model._log_time(tau)
    assert abs(x.mean()) < .03 and abs(x.std(unbiased=False) - 1) < .03
    torch.testing.assert_close(probs.sum(-1), torch.ones(n))
    with torch.no_grad():
        trunc, _ = model.sample_next_waits(ds.expand(n, -1), ks.expand(n, -1), min_wait=2.,
                                           generator=torch.Generator().manual_seed(568))
    with torch.no_grad():
        f0 = cdf(trunc.new_tensor([2.]))
        assert_ks((cdf(trunc.sort().values) - f0) / (1 - f0))
    assert (trunc >= 2).all()
    # Fix the drawn time by replacing only the inverse primitive.
    def fixed(z, params):
        return torch.full_like(z, math.log(.7 + 1e-5))
    model.monotonic_network.sample = fixed
    with torch.no_grad():
        _, kinds, p = model.sample_next_waits(ds.expand(n, -1), ks.expand(n, -1), with_probs=True,
                                             generator=torch.Generator().manual_seed(569))
    frequencies = torch.bincount(kinds, minlength=3) / n
    torch.testing.assert_close(frequencies, p[0], atol=.015, rtol=0)


def test_reference_mark_primitive_and_hazard(model, batch):
    ds, ks = batch['time_delta_seqs'], batch['type_seqs']
    candidate = torch.tensor([.2, .8, 2.])[None, None].expand(2, 3, -1)
    p = model.mark_probs_at_times(ds, ks, candidate)
    torch.testing.assert_close(p.sum(-1), torch.ones(2, 3, 3))
    ht, _ = model._encode(ds, ks, extra=True)
    params = model.cont_parameter_net(ht[:, 1:])[:, :, None].expand(2, 3, 3, -1)
    x = model._log_time(candidate)
    hazard = (model.monotonic_network.log_prob(x, params) - x - model.monotonic_network.log_sf(x, params)).exp()
    intensity = model.compute_intensities_at_sample_times(batch['time_seqs'], ds, ks, candidate)
    torch.testing.assert_close(intensity, hazard[..., None] * p)
    torch.testing.assert_close(intensity.sum(-1), hazard)
    last = model.compute_intensities_at_sample_times(batch['time_seqs'], ds, ks, candidate[:, -1:], compute_last_step_only=True)
    torch.testing.assert_close(last, intensity[:, -1:])
    for col in range(3):
        changed = torch.cat((ds[:, :col + 1], candidate[:, col, :1]), 1)
        kinds = torch.cat((ks[:, :col + 1], torch.zeros(2, 1, dtype=ks.dtype)), 1)
        _, hm = model._encode(changed, kinds)
        torch.testing.assert_close(p[:, col, 0], model.disc_parameter_net(hm[:, -1]).softmax(-1))


def test_prediction_median_mean_and_modes(model, batch):
    model.gen_config.predict_median = True
    model.event_sampler.num_sample = 20000
    torch.manual_seed(997)
    mean, _, median = model.predict_one_step_at_every_event(batch)
    torch.testing.assert_close(median, torch.full_like(median, 1. - 1e-5))
    window = model._next_event_window(batch['time_delta_seqs'][:, :-1])
    # Numerical E[min(tau,window)] for the identity flow.
    for row in range(2):
        for col in range(2):
            w = float(window[row, col])
            expected = quadrature(lambda x: (x.exp() - 1e-5).clamp_min(0).clamp_max(w) * (-.5*x.square() - .5*math.log(2*math.pi)).exp(), -12, 12)
            assert abs(float(mean[row, col]) - float(expected)) < .06
    with torch.no_grad():
        model.cont_embedding.weight.zero_()
    marks = []
    for mode in ('predicted_time', 'marginal', 'true_time'):
        model.flex.mark_prediction = mode
        marks.append(model.predict_one_step_at_every_event(batch)[1])
    assert torch.equal(marks[0], marks[1]) and torch.equal(marks[1], marks[2])


def test_configuration_and_checkpoint(model, tmp_path):
    assert isinstance(model, FlexTPP)
    state = model.state_dict()
    assert set(state) == set(OFFICIAL_KEYS)
    # Official shapes, not shapes inferred from our own constructor.
    expected_shapes = {
        'cont_embedding.weight': (16, 1), 'disc_embedding.weight': (3, 16),
        'dim_embedding.weight': (50, 16), 'type_embedding.weight': (3, 16),
        'cont_parameter_net.0.weight': (32, 16), 'cont_parameter_net.2.weight': (16, 32),
        'disc_parameter_net.0.weight': (32, 16), 'disc_parameter_net.2.weight': (3, 32),
    }
    for key, shape in expected_shapes.items():
        assert state[key].shape == shape
    official_layout = {key: value.clone() for key, value in state.items()}
    model.load_state_dict(official_layout, strict=True)
    path = tmp_path / 'flex.pt'
    torch.save(official_layout, path)
    model.load_state_dict(torch.load(path, weights_only=True), strict=True)
    for flag in ('set_marks', 'structured_marks', 'tie_head'):
        with pytest.raises(ValueError, match=flag):
            ModelConfig(model_id='FlexTPP', **{flag: True})
    with pytest.warns(FutureWarning, match='flextpp.unknown'):
        config = ModelConfig(model_id='FlexTPP', flextpp={'unknown': 1, 'num_bins': 5})
    assert config.flextpp['num_bins'] == 5
    with pytest.raises(ValueError, match='mark_prediction'):
        ModelConfig(model_id='FlexTPP', flextpp=dict(mark_prediction='bad'))
    # Direct importance assumes independence and must never handle this model.
    assert not _direct(model)


def test_forecast_queries_and_multistep(model, batch):
    history = {k: v[:1] for k, v in batch.items()}
    t0 = float(history['time_seqs'][0, -1]) + .05
    original = copy.deepcopy(history)
    # Total hazard is independent of history at zero-initialised flow head.
    horizon = .25
    result = model.forecast(history, t0, horizon, num_paths=256, seed=904,
                            grid=torch.linspace(t0, t0 + horizon, 3))
    assert len(result.sample_paths) == 256
    naive = model.hitting_probability(history, t0, horizon, [0, 1, 2],
                                      num_paths=256, method='naive', seed=905)
    importance = model.hitting_probability(history, t0, horizon, [0, 1, 2],
                                           num_paths=256, num_nodes=256, method='importance', seed=906)
    elapsed = t0 - float(history['time_seqs'][0, -1])
    f0 = torch.special.ndtr(torch.tensor(math.log(elapsed + 1e-5)))
    f1 = torch.special.ndtr(torch.tensor(math.log(elapsed + horizon + 1e-5)))
    expected = float((f1 - f0) / (1 - f0))
    assert abs(naive.probability - expected) < 4 * naive.std_error + .02
    assert abs(importance.probability - expected) < .02
    brute = sum(len(times) > 0 for times, _ in result.sample_paths) / 256
    assert abs(brute - naive.probability) < .1
    for forward in (False, True):
        outputs = model.predict_multi_step_since_last_event(batch, forward=forward)
        assert all(v.shape == (2, 2) for v in outputs)
        assert all(torch.isfinite(v).all() for v in outputs)
        torch.testing.assert_close(outputs[2], batch['time_delta_seqs'][:, -2:])
    for key in history:
        assert torch.equal(history[key], original[key])


def test_deep_tail_and_allowed_types(model, batch):
    ds, ks = batch['time_delta_seqs'], batch['type_seqs']
    with torch.no_grad():
        tau, kind, p = model.sample_next_waits(ds, ks, min_wait=math.exp(12),
                                              allowed=torch.tensor([False, True, False]),
                                              generator=torch.Generator().manual_seed(312), with_probs=True)
    assert torch.isfinite(tau).all() and (tau >= math.exp(12)).all()
    assert (kind == 1).all()
    assert (p[:, 0] > 0).all()  # with_probs remains unrestricted


def test_no_mutation_and_eval_dropout(model, batch):
    before = copy.deepcopy(batch)
    for block in model.transformer.modules():
        if hasattr(block, 'dropout') and isinstance(block.dropout, float):
            block.dropout = .4
    first = model.event_log_probs(batch)
    second = model.event_log_probs(batch)
    for a, b in zip(first, second):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    with torch.no_grad():
        model.predict_one_step_at_every_event(batch)
        model.predict_multi_step_since_last_event(batch)
        model.compute_intensities_at_sample_times(batch['time_seqs'], batch['time_delta_seqs'],
                                                  batch['type_seqs'], torch.ones(2, 3, 2))
    for key in batch:
        assert torch.equal(batch[key], before[key])
