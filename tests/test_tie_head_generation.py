"""IntensityFree tie head: P(tie), multi-step generation and forecast() (#193)."""
import pytest
import torch

import easy_tpp.model.forecast as forecast_module
from easy_tpp.model.intensity_free import LogNormalMixtureDistribution

from tests.test_tie_head import _build, _force_logit, _inputs, _with_ties


def test_tie_probability(model_config_factory, contract_batch, contract_cpu):
    model = _build(model_config_factory, True).eval()
    batch = _inputs(contract_batch)
    with torch.no_grad():
        pi = model.tie_probability(**batch)
        context = model.forward(batch['time_delta_seqs'][:, :-1], batch['type_seqs'][:, :-1])
        expected = torch.sigmoid(model.tie_logit(context))
    assert pi.shape == batch['type_seqs'][:, 1:].shape
    torch.testing.assert_close(pi, expected)
    with pytest.raises(ValueError, match='tie_head'):
        _build(model_config_factory, False).tie_probability(**batch)


def _generate(model, batch, **kwargs):
    with torch.no_grad():
        return model.predict_multi_step_since_last_event(**_inputs(batch), **kwargs)


def test_generation_first_step_is_the_one_step_median(model_config_factory, contract_batch, contract_cpu):
    model = _build(model_config_factory, True).eval()
    model.gen_config.predict_median = True
    batch = _with_ties(contract_batch)
    pred_dtimes, pred_types, label_dtimes, label_types = _generate(model, batch)
    steps = model.gen_config.num_step_gen
    with torch.no_grad():
        one_step = model.predict_one_step_at_every_event(**_inputs(batch))
    lengths = batch['seq_non_pad_mask'].sum(-1)
    for row in range(lengths.numel()):
        anchor = int(lengths[row]) - steps - 1          # last history event
        torch.testing.assert_close(pred_dtimes[row, 0], one_step[2][row, anchor])
        assert pred_types[row, 0] == one_step[1][row, anchor]
        n = int(lengths[row])
        torch.testing.assert_close(label_dtimes[row], batch['time_delta_seqs'][row, n - steps:n])
        assert torch.equal(label_types[row], batch['type_seqs'][row, n - steps:n])


@pytest.mark.parametrize('logit, tie', [(50.0, True), (-50.0, False)])
def test_generation_appends_same_time_events(logit, tie, model_config_factory, contract_batch, contract_cpu):
    model = _build(model_config_factory, True).eval()
    model.gen_config.predict_median = True
    _force_logit(model, logit)
    pred_dtimes = _generate(model, contract_batch)[0]
    assert torch.isfinite(pred_dtimes).all()
    assert bool((pred_dtimes == 0).all()) is tie
    if not tie:
        assert (pred_dtimes > 0).all()


def test_generation_without_tie_head_is_unchanged(model_config_factory, contract_batch, contract_cpu):
    model = _build(model_config_factory, False).eval()
    torch.manual_seed(0)
    a = _generate(model, contract_batch)
    torch.manual_seed(0)
    with torch.no_grad():
        b = super(type(model), model).predict_multi_step_since_last_event(**_inputs(contract_batch))
    for x, y in zip(a, b):
        torch.testing.assert_close(x, y, equal_nan=True)


def _single_history(model, rows):
    deltas = torch.tensor([[0., 0.4, 0.7]]).expand(rows, -1)
    types = torch.tensor([[0, 1, 0]]).expand(rows, -1)
    with torch.no_grad():
        context = model.forward(deltas, types)[:1, -1]
        locs, log_scales, log_weights = model._mixture_params(context)
        dist = LogNormalMixtureDistribution(locs=locs, log_scales=log_scales, log_weights=log_weights,
                                            mean_log_inter_time=model.mean_log_inter_time,
                                            std_log_inter_time=model.std_log_inter_time)
    return deltas, types, context, dist


def test_sampler_matches_the_distribution(model_config_factory, contract_cpu):
    model = _build(model_config_factory, True).eval()
    _force_logit(model, 0.4)
    rows = 40000
    deltas, types, context, dist = _single_history(model, rows)
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        waits, kinds = model.sample_next_waits(deltas, types, generator=generator)
        pi = torch.sigmoid(model.tie_logit(context))[0].item()
        median = model._mixture_quantile(dist, torch.tensor([0.5]))[0]
        marks = torch.softmax(model.mark_linear(context), -1)[0]
    tol = 4 * (0.25 / rows) ** 0.5
    assert abs((waits == 0).float().mean().item() - pi) < tol
    positive = waits[waits > 0]
    assert abs((positive <= median).float().mean().item() - 0.5) < 2 * tol
    freq = torch.bincount(kinds, minlength=marks.numel()).float() / rows
    assert (freq - marks).abs().max() < tol


def test_sampler_conditions_on_survival(model_config_factory, contract_cpu):
    model = _build(model_config_factory, True).eval()
    _force_logit(model, 3.0)                       # ties are likely, but excluded by survival
    rows = 40000
    deltas, types, context, dist = _single_history(model, rows)
    a = torch.full((rows,), 0.3)
    generator = torch.Generator().manual_seed(1)
    with torch.no_grad():
        waits, _ = model.sample_next_waits(deltas, types, min_wait=a, generator=generator)
        low = dist.log_cdf(torch.tensor([0.3])).exp()
        middle = model._mixture_quantile(dist, low + (1 - low) / 2)[0]
    assert (waits >= 0.3).all() and not (waits == 0).any()
    assert abs((waits <= middle).float().mean().item() - 0.5) < 4 * (0.25 / rows) ** 0.5


def test_forecast_samples_same_time_events(model_config_factory, contract_cpu):
    model = _build(model_config_factory, True).eval()
    _force_logit(model, 1.0)                       # P(tie) ~ 0.73
    history = {'times': [0.0, 0.5, 0.5, 1.0], 'types': [0, 1, 2, 0]}   # a tied history is accepted
    result = model.forecast(history, 1.2, 3.0, num_paths=200, seed=3)
    again = model.forecast(history, 1.2, 3.0, num_paths=200, seed=3)
    assert again.sample_paths == result.sample_paths
    ties = 0
    totals = torch.zeros(model.num_event_types)
    for times, marks in result.sample_paths:
        if times:
            assert times[0] > 1.2 and all(b >= a for a, b in zip(times, times[1:]))
            assert times[-1] < 1.2 + 3.0
        ties += sum(b == a for a, b in zip(times, times[1:]))
        for k in marks:
            totals[k] += 1
    assert ties > 0
    torch.testing.assert_close(result.expected_count.float(), totals / 200)
    assert (result.intensity is None) is (not model.forecast_intensity)


def test_forecast_caps_consecutive_ties(model_config_factory, contract_cpu, monkeypatch):
    model = _build(model_config_factory, True).eval()
    _force_logit(model, 50.0)                      # every later event is a tie
    monkeypatch.setattr(forecast_module, 'MAX_CONSECUTIVE_TIES', 5)
    with pytest.warns(RuntimeWarning, match='consecutive'):
        result = model.forecast({'times': [0.0, 1.0], 'types': [0, 1]}, 1.1, 1e6, num_paths=8, seed=0)
    for times, _ in result.sample_paths:
        assert len(times) <= 6 and len(set(times)) <= 1
