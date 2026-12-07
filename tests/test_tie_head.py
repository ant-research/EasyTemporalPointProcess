"""Optional zero-inflated tie head of IntensityFree (model_config.tie_head)."""
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch.distributions import Normal

from easy_tpp.config_factory import ModelConfig
from easy_tpp.model import BaseModel
from easy_tpp.preprocess.dataset import TPPDataset


def _with_ties(batch):
    """Zero two real gaps (after the first event) and keep times consistent."""
    out = {k: v.clone() for k, v in batch.items()}
    deltas = out['time_delta_seqs']
    deltas[0, 2] = 0.
    deltas[1, 3] = 0.
    out['time_delta_seqs'] = deltas
    out['time_seqs'] = deltas.cumsum(-1) * out['seq_non_pad_mask']
    return out


def _build(factory, tie_head, seed=5, **extra):
    config = factory('IntensityFree')
    config.tie_head = tie_head
    for key, value in extra.items():
        setattr(config, key, value)
    torch.manual_seed(seed)
    return BaseModel.generate_model_from_config(config)


def _inputs(batch):
    return {k: batch[k] for k in ('time_seqs', 'time_delta_seqs', 'type_seqs', 'seq_non_pad_mask')}


def _mixture_log_density(model, context, tau):
    locs, log_scales, log_weights = model._mixture_params(context)
    log_tau = tau.log()
    z = (log_tau - model.mean_log_inter_time) / model.std_log_inter_time
    comp = Normal(locs, log_scales.exp()).log_prob(z.unsqueeze(-1))
    log_f_z = torch.logsumexp(log_weights + comp, dim=-1)
    # change of variables log tau = mean + std * z
    return log_f_z - model.std_log_inter_time.log() - log_tau


def test_default_is_bit_identical(model_config_factory, contract_batch, contract_cpu):
    batch = _with_ties(contract_batch)
    plain = _build(model_config_factory, False)
    explicit = _build(model_config_factory, False, tie_tolerance=0.0)
    assert not plain.tie_head and not hasattr(plain, 'tie_linear')
    assert not any('tie' in key for key in plain.state_dict())
    loss_a, n_a = plain.loglike_loss(**_inputs(batch))
    loss_b, n_b = explicit.loglike_loss(**_inputs(batch))
    assert n_a == n_b and torch.equal(loss_a, loss_b)
    # Reference value: the original clamped mixture density plus marks.
    context = plain.forward(batch['time_delta_seqs'][:, :-1], batch['type_seqs'][:, :-1])
    tau = batch['time_delta_seqs'][:, 1:].clamp(min=1e-5)
    mask = batch['seq_non_pad_mask'][:, 1:].bool() & (batch['type_seqs'][:, 1:] != plain.pad_token_id)
    marks = torch.log_softmax(plain.mark_linear(context), -1)
    mark_ll = marks.gather(-1, batch['type_seqs'][:, 1:].masked_fill(~mask, 0).unsqueeze(-1)).squeeze(-1)
    expected = -((_mixture_log_density(plain, context, tau) + mark_ll) * mask).sum()
    torch.testing.assert_close(loss_a, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize('tolerance', [0.0, 0.05])
def test_zero_inflated_loglikelihood(tolerance, model_config_factory, contract_batch, contract_cpu):
    batch = _with_ties(contract_batch)
    if tolerance:  # a tiny positive gap also counts as a tie
        batch['time_delta_seqs'][0, 4] = 0.01
        batch['time_seqs'] = batch['time_delta_seqs'].cumsum(-1) * batch['seq_non_pad_mask']
    model = _build(model_config_factory, True, tie_tolerance=tolerance)
    model.eval()
    loss, count = model.loglike_loss(**_inputs(batch))

    deltas, types = batch['time_delta_seqs'], batch['type_seqs']
    context = model.forward(deltas[:, :-1], types[:, :-1])
    logit = model.tie_linear(context).squeeze(-1)
    pi = torch.sigmoid(logit)
    tau = deltas[:, 1:]
    is_tie = tau <= tolerance
    assert is_tie.any() and (~is_tie).any()
    mask = batch['seq_non_pad_mask'][:, 1:].bool() & (types[:, 1:] != model.pad_token_id)
    marks = torch.log_softmax(model.mark_linear(context), -1)
    mark_ll = marks.gather(-1, types[:, 1:].masked_fill(~mask, 0).unsqueeze(-1)).squeeze(-1)
    log_f = _mixture_log_density(model, context, tau.clamp(min=1e-5))
    time_ll = torch.where(is_tie, pi.log(), (1 - pi).log() + log_f)
    expected = -((time_ll + mark_ll) * mask).sum()
    assert count == int(mask.sum())
    torch.testing.assert_close(loss, expected, rtol=1e-5, atol=1e-5)


def test_gradient_reaches_tie_head(model_config_factory, contract_batch, contract_cpu):
    model = _build(model_config_factory, True)
    loss, _ = model.loglike_loss(**_inputs(_with_ties(contract_batch)))
    loss.backward()
    for parameter in model.tie_linear.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0


def test_observation_window_uses_no_tie_survival(model_config_factory, contract_batch, contract_cpu):
    model = _build(model_config_factory, True)
    model.eval()
    times, deltas, types = (contract_batch[k][:1, :4] for k in ('time_seqs', 'time_delta_seqs', 'type_seqs'))
    gaps = torch.tensor([[0.7]])
    compensator = model._window_compensator(times, deltas, types, gaps)
    context = model.forward(deltas, types)[:, -1:]
    pi = torch.sigmoid(model.tie_linear(context).squeeze(-1))
    model.tie_head = False
    plain = model._window_compensator(times, deltas, types, gaps)
    torch.testing.assert_close(compensator, plain - (1 - pi).log(), rtol=1e-5, atol=1e-6)


def _force_logit(model, value):
    with torch.no_grad():
        model.tie_linear.weight.zero_()
        model.tie_linear.bias.fill_(value)


def test_sampling_and_mean_prediction(model_config_factory, contract_batch, contract_cpu):
    model = _build(model_config_factory, True)
    model.eval()
    batch = contract_batch
    context = model.forward(batch['time_delta_seqs'][:, :-1], batch['type_seqs'][:, :-1])
    _force_logit(model, 50.)
    assert (model.sample_inter_times(context, (200,)) == 0).all()
    _force_logit(model, -50.)
    assert (model.sample_inter_times(context, (200,)) > 0).all()

    # Mean prediction is (1 - pi) * E[tau | no tie] with the same mixture draws.
    _force_logit(model, 0.4)
    pi = torch.sigmoid(torch.tensor(0.4))
    torch.manual_seed(11)
    dtimes, types = model.predict_one_step_at_every_event(**_inputs(batch))
    torch.manual_seed(11)
    locs, log_scales, log_weights = model._mixture_params(context)
    from easy_tpp.model.intensity_free import LogNormalMixtureDistribution
    dist = LogNormalMixtureDistribution(locs, log_scales, log_weights,
                                        model.mean_log_inter_time, model.std_log_inter_time)
    window = model._next_event_window(batch['time_delta_seqs'][:, :-1])
    draws = torch.minimum(dist.sample((model.event_sampler.num_sample,)), window[None])  # window-truncated
    manual = draws.mean(0) * (1 - pi)
    torch.testing.assert_close(dtimes, manual, rtol=1e-5, atol=1e-6)
    assert types.shape == dtimes.shape

    _force_logit(model, 50.)
    assert (model.predict_one_step_at_every_event(**_inputs(batch))[0].abs() < 1e-6).all()


def test_unsupported_paths_raise(model_config_factory, contract_batch, contract_cpu):
    model = _build(model_config_factory, True)
    with pytest.raises(NotImplementedError, match='tie_head'):
        model.predict_multi_step_since_last_event(**_inputs(contract_batch))
    from easy_tpp.model.forecast import forecast
    with pytest.raises(NotImplementedError, match='forecast with tie_head'):
        forecast(model, {'times': [0.5, 1.0], 'types': [0, 1]}, 1.0, 1.0, 2, (0.5,), None, None, 0)


def test_config_validation():
    base = dict(model_id='IntensityFree', hidden_size=8, num_event_types=3,
                num_event_types_pad=4, event_pad_index=3, gpu=-1)
    config = ModelConfig.parse_from_yaml_config(dict(base))
    assert config.tie_head is False and config.tie_tolerance == 0.0
    config = ModelConfig.parse_from_yaml_config(dict(base, tie_head=True, tie_tolerance=1e-6))
    assert config.tie_head is True and config.tie_tolerance == 1e-6
    with pytest.raises(ValueError, match='tie_tolerance'):
        ModelConfig.parse_from_yaml_config(dict(base, tie_head=True, tie_tolerance=-1.0))
    with pytest.raises(ValueError):
        ModelConfig.parse_from_yaml_config(dict(base, tie_head='maybe'))


@pytest.mark.parametrize('name', ['RMTPP', 'NHP', 'THP', 'FullyNN'])
def test_other_models_reject_tie_head(name, model_config_factory):
    with pytest.raises(ValueError, match='tie_head'):
        ModelConfig.parse_from_yaml_config(dict(
            model_id=name, hidden_size=8, num_event_types=3, num_event_types_pad=4,
            event_pad_index=3, gpu=-1, tie_head=True))
    config = model_config_factory(name)
    config.tie_head = True
    with pytest.raises(ValueError, match='tie_head'):
        BaseModel.generate_model_from_config(config)


def test_dt_stats_exclude_ties():
    data = {'time_seqs': [[0., 0., 1., 3.], [0., 0.5, 0.5]],
            'time_delta_seqs': [[0., 0., 1., 2.], [0., 0.5, 0.]],
            'type_seqs': [[0, 1, 0, 1], [1, 0, 1]]}
    dataset = TPPDataset(data)
    all_dts = np.array([0., 1., 2., 0.5, 0.])
    mean, std, _, _ = dataset.get_dt_stats()
    log_all = np.log(np.clip(all_dts, 1e-5, None))
    assert np.isclose(mean, log_all.mean()) and np.isclose(std, log_all.std())
    mean, std, min_dt, _ = dataset.get_dt_stats(exclude_ties=True)
    kept = np.log(np.array([1., 2., 0.5]))
    assert np.isclose(mean, kept.mean()) and np.isclose(std, kept.std()) and min_dt == 0.5
    mean, _, _, _ = dataset.get_dt_stats(exclude_ties=True, tie_tolerance=0.6)
    assert np.isclose(mean, np.log([1., 2.]).mean())
