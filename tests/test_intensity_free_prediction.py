"""IntensityFree one-step prediction: window-truncated mean and the exact mixture median."""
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
