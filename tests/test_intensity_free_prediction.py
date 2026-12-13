"""IntensityFree one-step prediction: window-truncated mean and the exact mixture median."""
import math
from statistics import NormalDist

import pytest
import torch

from easy_tpp.model import BaseModel


def _build(factory, median=False, tie_head=False, seed=5):
    config = factory('IntensityFree')
    config.tie_head = tie_head
    config.thinning.predict_median = median
    config.thinning.num_sample = 64
    torch.manual_seed(seed)
    return BaseModel.generate_model_from_config(config).eval()


def _inputs(batch):
    return {k: batch[k] for k in ('time_seqs', 'time_delta_seqs', 'type_seqs', 'seq_non_pad_mask')}


def _heavy_tails(model):
    """Push every mixture component to the largest scale and a large location."""
    with torch.no_grad():
        k = model.num_mix_components
        model.linear.weight.zero_()
        model.linear.bias.zero_()
        model.linear.bias[:k] = 3.0          # locations (standardised log time)
        model.linear.bias[k:2 * k] = 3.0     # log scales at their upper clamp


def test_mean_is_window_truncated(model_config_factory, contract_batch, contract_cpu):
    model = _build(model_config_factory)
    _heavy_tails(model)
    batch = _inputs(contract_batch)
    with torch.no_grad():
        dtimes, types = model.predict_one_step_at_every_event(**batch)
    window = model._next_event_window(batch['time_delta_seqs'][:, :-1])
    assert torch.isfinite(dtimes).all()
    assert (dtimes <= window + 1e-6).all()
    assert (dtimes >= 0).all()


def test_median_solves_the_mixture_cdf(model_config_factory, contract_batch, contract_cpu):
    model = _build(model_config_factory, median=True)
    batch = _inputs(contract_batch)
    with torch.no_grad():
        out = model.predict_one_step_at_every_event(**batch)
        assert len(out) == 3
        median = out[2]
        context = model.forward(batch['time_delta_seqs'][:, :-1], batch['type_seqs'][:, :-1])
        locs, log_scales, log_weights = model._mixture_params(context)
        from easy_tpp.model.intensity_free import LogNormalMixtureDistribution
        dist = LogNormalMixtureDistribution(locs=locs, log_scales=log_scales, log_weights=log_weights,
                                            mean_log_inter_time=model.mean_log_inter_time,
                                            std_log_inter_time=model.std_log_inter_time)
        window = model._next_event_window(batch['time_delta_seqs'][:, :-1])
        inside = median < window - 1e-6
        cdf = dist.log_cdf(median.clamp_min(1e-30)).exp()
    assert inside.any()
    torch.testing.assert_close(cdf[inside], torch.full_like(cdf[inside], 0.5), atol=1e-4, rtol=0)
    # beyond the window the median is reported at the window, where the CDF is below 1/2
    assert (dist.log_cdf(window).exp()[~inside] <= 0.5 + 1e-4).all()


def test_median_with_tie_head(model_config_factory, contract_batch, contract_cpu):
    model = _build(model_config_factory, median=True, tie_head=True)
    batch = _inputs(contract_batch)
    with torch.no_grad():
        model.tie_linear.weight.zero_()
        model.tie_linear.bias.fill_(2.0)      # P(tie) = sigmoid(2) > 1/2: median is 0
        out = model.predict_one_step_at_every_event(**batch)
        assert torch.equal(out[2], torch.zeros_like(out[2]))
        model.tie_linear.bias.fill_(-2.0)     # P(tie) < 1/2: positive median from the continuous part
        out = model.predict_one_step_at_every_event(**batch)
    assert (out[2] > 0).all()


def test_default_output_has_two_tensors(model_config_factory, contract_batch, contract_cpu):
    model = _build(model_config_factory)
    with torch.no_grad():
        out = model.predict_one_step_at_every_event(**_inputs(contract_batch))
    assert len(out) == 2


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('loc,scale,mean,std,log_wait', [
    (0., 1., 0., 1., 6.),       # CDF already rounds to one in float32
    (0., 1., 0., 1., 12.),      # CDF rounds to one even in float64
    (0., 5., 2., 1., 62.),      # elapsed wait exceeds the old exp(40) bound
    (50., 5., 2., 1., 62.),     # upper bracket must expand beyond the elapsed wait
    (0., 1., -65., 2., -60.),   # non-default affine transform and tiny positive wait
])
def test_conditional_tail_quantiles(model_config_factory, monkeypatch, contract_cpu,
                                    dtype, loc, scale, mean, std, log_wait):
    config = model_config_factory('IntensityFree')
    config.model_specs['num_mix_components'] = 1
    model = BaseModel.generate_model_from_config(config).eval().to(dtype=dtype)
    fractions = torch.tensor([0.01, 0.25, 0.5, 0.9], dtype=dtype)
    context = torch.zeros(4, 1, model.hidden_size, dtype=dtype)
    monkeypatch.setattr(model, 'forward', lambda *args: context)
    # Fix the uniform survival fractions so these are quantile checks, not statistical tests.
    monkeypatch.setattr(torch, 'rand', lambda *args, **kwargs: fractions.clone())
    with torch.no_grad():
        model.linear.weight.zero_()
        model.linear.bias.copy_(torch.tensor([loc, math.log(scale), 0.], dtype=dtype))
        model.mean_log_inter_time.fill_(mean)
        model.std_log_inter_time.fill_(std)
        minimum = torch.full((4,), math.exp(log_wait), dtype=dtype)
        waits, _ = model.sample_next_waits(None, None, min_wait=minimum,
                                         generator=torch.Generator().manual_seed(261))

    # S(t) = u S(w); invert the standard normal survival analytically using its
    # lower-tail inverse, avoiding the cancellation in 1 - u S(w).
    z = ((math.log(minimum[0].item()) - mean) / std - loc) / scale
    survival = 0.5 * math.erfc(z / math.sqrt(2))
    expected = torch.tensor([
        math.exp(mean + std * (loc - scale * NormalDist().inv_cdf(float(u) * survival)))
        for u in fractions
    ], dtype=dtype)
    assert torch.isfinite(waits).all()
    assert (waits > minimum).all()
    torch.testing.assert_close(waits, expected, rtol=2e-5, atol=0.)


def test_conditional_mixture_tail_and_zero_wait_ties(model_config_factory, monkeypatch, contract_cpu):
    model = _build(model_config_factory, tie_head=True)
    context = torch.zeros(4, 1, model.hidden_size)
    fractions = torch.tensor([0., 0.25, 0.5, 0.9])
    monkeypatch.setattr(model, 'forward', lambda *args: context)
    monkeypatch.setattr(torch, 'rand', lambda *args, **kwargs: fractions.clone())
    k = model.num_mix_components
    with torch.no_grad():
        model.linear.weight.zero_()
        model.linear.bias.zero_()
        model.linear.bias[:k] = torch.linspace(-1., 1., k)
        model.tie_linear.weight.zero_()
        model.tie_linear.bias.fill_(100.)
        minimum = torch.tensor([math.exp(12.), math.exp(12.), math.exp(12.), 0.])
        waits, _ = model.sample_next_waits(None, None, min_wait=minimum)
    assert torch.isfinite(waits).all()
    assert (waits[:3] > minimum[:3]).all()  # positive conditioning excludes ties, even for u=0
    assert waits[3] == 0.                 # zero conditioning still permits a tie
    # Independently evaluate the equal-weight mixture survival using erfc.
    def log_survival(wait):
        return math.log(sum(0.5 * math.erfc((math.log(wait) - loc) / math.sqrt(2))
                            for loc in torch.linspace(-1., 1., k).tolist()) / k)
    for index in (1, 2):
        actual = log_survival(waits[index].item()) - log_survival(minimum[index].item())
        assert actual == pytest.approx(math.log(fractions[index].item()), abs=2e-5)


def test_unconditional_sampling_below_old_lower_bracket(model_config_factory, monkeypatch, contract_cpu):
    model = _build(model_config_factory)
    context = torch.zeros(1, 1, model.hidden_size)
    monkeypatch.setattr(model, 'forward', lambda *args: context)
    monkeypatch.setattr(torch, 'rand', lambda *args, **kwargs: torch.tensor([0.5]))
    with torch.no_grad():
        model.linear.weight.zero_()
        model.linear.bias.zero_()
        model.linear.bias[:model.num_mix_components] = -60.
        waits, _ = model.sample_next_waits(None, None)
        zero_waits, _ = model.sample_next_waits(None, None, min_wait=torch.zeros(1))
    expected = torch.tensor([math.exp(-60.)])
    torch.testing.assert_close(waits, expected, rtol=1e-5, atol=0.)
    torch.testing.assert_close(zero_waits, expected, rtol=1e-5, atol=0.)
