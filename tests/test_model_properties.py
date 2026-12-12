"""V4--V6 properties: units, parameter derivatives, and scored events.

Only the data pipeline and an analytic process are time-scale equivariant;
fixed neural weights need not be. All neural integrals use fixed trapezoid nodes.
"""
import json
import math
from types import SimpleNamespace

import pytest
import numpy as np
import torch

from easy_tpp.config_factory import BaseConfig
from easy_tpp.config_factory.model_config import TrainerConfig
from easy_tpp.model import BaseModel
from easy_tpp.model_wrapper import ModelWrapper
from easy_tpp.preprocess import TPPDataLoader
from easy_tpp.runner import TPPRunner
from easy_tpp.utils import MetricsHelper, RunnerPhase
from tests.test_model_contract import MODELS


def _double_batch(batch):
    # FullyNN enables gradients on interval inputs in-place: isolate every call.
    return {key: value.detach().clone().double() if value.is_floating_point()
            else value.clone() for key, value in batch.items()}


def _model(name, model_config_factory):
    torch.manual_seed(71)
    config = model_config_factory(name)
    if name == 'S2P2':
        # The complex SSM explicitly casts inputs to complex64, even after
        # model.double(). Its supported real-state LLH recurrence permits a
        # genuine float64 finite difference without replacing production ops.
        config.model_specs.update(complex_values=False, simple_mark=True,
                                  int_forward_variant=False,
                                  int_backward_variant=False, for_loop=True)
    model = BaseModel.generate_model_from_config(config).double()
    assert not model.use_mc_samples
    return model


def test_v4_time_rescaling_pipeline(tmp_path, tiny_records, data_config_factory,
                                   model_config_factory, local_datasets,
                                   monkeypatch, contract_cpu):
    path = tmp_path / 'events.json'
    # Binary-exact intervals make division by the inferred mean (2) exact.
    records = []
    for row, length in zip(tiny_records, (4, 3)):
        row = dict(row, seq_len=length,
                   window_end=2. * length,
                   time_since_start=[2. * i for i in range(length)],
                   time_since_last_event=[0.] + [2.] * (length - 1),
                   type_event=row['type_event'][:length])
        records.append(row)
    path.write_text(json.dumps(records))
    raw = TPPDataLoader(data_config_factory(path), batch_size=2)
    scaled = TPPDataLoader(data_config_factory(path, rescale=True), batch_size=2)
    raw_batch = next(iter(raw.train_loader()))
    scaled_batch = next(iter(scaled.train_loader()))
    assert scaled.time_scale == 2.
    torch.testing.assert_close(raw_batch['window_end'], scaled_batch['window_end'] * 2,
                               rtol=0, atol=0)
    real = raw_batch['seq_non_pad_mask']  # padding values are not time quantities
    for key in ('time_seqs', 'time_delta_seqs'):
        torch.testing.assert_close(raw_batch[key][real], scaled_batch[key][real] * scaled.time_scale,
                                   rtol=0, atol=0)
    for key in ('type_seqs', 'seq_non_pad_mask', 'attention_mask'):
        torch.testing.assert_close(raw_batch[key], scaled_batch[key], rtol=0, atol=0)

    torch.manual_seed(71)
    config = model_config_factory('NHP')
    config.is_training = False
    model = BaseModel.generate_model_from_config(config)
    calls = []

    def predict(**batch):
        calls.append(True)
        return batch['time_delta_seqs'][:, 1:] + .25, batch['type_seqs'][:, 1:]

    monkeypatch.setattr(model, 'predict_one_step_at_every_event', predict)
    # Exercise the real wrapper and epoch metric path, without runner setup,
    # checkpoint I/O, training statistics, or thinning draws.
    runner = TPPRunner.__new__(TPPRunner)
    runner.runner_config = SimpleNamespace(data_config=scaled.data_config)
    runner.model_wrapper = ModelWrapper(
        model, BaseConfig(model_id='NHP', backend='torch'), config,
        TrainerConfig(gpu=-1, metrics=['rmse'], use_tfb=False))
    runner.metric_functions = MetricsHelper.get_metrics_callback_from_names(['rmse'])
    runner._data_loader = scaled
    reported = runner.run_one_epoch([scaled_batch], RunnerPhase.VALIDATE)
    mask = scaled_batch['seq_non_pad_mask'][:, 1:]
    labels = scaled_batch['time_delta_seqs'][:, 1:]
    predictions, _ = predict(**scaled_batch)
    scaled_rmse = ((predictions - labels)[mask].square().mean().sqrt().item())
    assert calls == [True, True]
    assert scaled_rmse == .25
    assert reported['rmse'] == pytest.approx(scaled_rmse * scaled.time_scale)
    assert reported['num_events'] == int(mask.sum())

    # The same wrapper/batch without the unit conversion reports scaled RMSE.
    runner._data_loader = raw
    unconverted = runner.run_one_epoch([scaled_batch], RunnerPhase.VALIDATE)
    assert unconverted['rmse'] == pytest.approx(scaled_rmse)


class _ConstantPoisson(BaseModel):
    """One-mark analytic process; no epsilon perturbation of its exact rate."""

    def __init__(self, config, rate):
        super().__init__(config)
        self.rate = rate
        self.eps = 0.

    def loglike_loss(self, **batch):
        intervals = batch['time_delta_seqs'][:, 1:]
        mask = batch['seq_non_pad_mask'][:, 1:]
        intensities = intervals.new_full((*intervals.shape, 1), self.rate)
        samples = intensities.unsqueeze(-2).expand(-1, -1, 5, -1)
        # Collapse marks to the single Poisson type, preserving PAD targets.
        types = torch.zeros_like(batch['type_seqs'][:, 1:]).masked_fill(~mask, self.pad_token_id)
        event, integral, count = self.compute_loglikelihood(
            intervals, intensities, samples, mask, types)
        return -(event - integral).sum() + self.compute_window_loss(**batch), count

    def compute_intensities_at_sample_times(self, times, deltas, types, samples, **kwargs):
        return samples.new_full((*samples.shape, 1), self.rate)


@pytest.mark.parametrize('c', [.5, 2.])
def test_v4_poisson_time_scale(c, model_config_factory, contract_batch, contract_cpu):
    torch.manual_seed(71)
    batch = _double_batch(contract_batch)
    stretched = _double_batch(batch)
    for key in ('time_seqs', 'time_delta_seqs'):
        stretched[key] *= c
    rate = .7
    original = _ConstantPoisson(model_config_factory('NHP'), rate)
    transformed = _ConstantPoisson(model_config_factory('NHP'), rate / c)
    loss, count = original.loglike_loss(**batch)
    scaled_loss, scaled_count = transformed.loglike_loss(**stretched)
    mask = batch['type_seqs'][:, 1:] != original.pad_token_id
    expected_count = int(mask.sum())
    assert count == scaled_count == expected_count
    exact_ll = expected_count * math.log(rate) - rate * batch['time_delta_seqs'][:, 1:][mask].sum()
    torch.testing.assert_close(-loss, exact_ll, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(-scaled_loss, -loss - expected_count * math.log(c),
                               rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize('name', MODELS)
def test_v5_parameter_gradients(name, model_config_factory, contract_batch, contract_cpu):
    model = _model(name, model_config_factory)
    # Keep training mode: WSMTHP checks its score-matching derivatives, and
    # ITHP includes its auxiliary type loss. Fixture dropout is zero.
    model.train()

    def loss():
        value, _ = model.loglike_loss(**_double_batch(contract_batch))
        assert value.ndim == 0 and value.dtype == torch.float64
        assert torch.isfinite(value)
        return value

    named_params = [(key, p) for key, p in model.named_parameters() if p.requires_grad]
    baseline = loss()
    grads = torch.autograd.grad(baseline, [p for _, p in named_params], allow_unused=True)
    torch.testing.assert_close(loss().detach(), baseline.detach(), rtol=0, atol=0)
    candidates = []
    for (key, parameter), gradient in zip(named_params, grads):
        if gradient is None:
            continue
        assert torch.isfinite(gradient).all(), key
        # Avoid an uninformative check of unused embeddings or zero gradients.
        eligible = gradient.detach().abs() > 1e-7
        if name == 'FullyNN' and key.startswith('layer_intensity.'):
            # Stay inside the positive-weight constraint; a projection at its
            # boundary has no two-sided derivative.
            eligible &= parameter.detach() > model.layer_intensity.params_eps + 2e-6
        indices = eligible.reshape(-1).nonzero().flatten()
        if indices.numel():
            candidates.append((key, parameter, gradient.detach().clone(), indices))
    assert len(candidates) >= 3
    generator = torch.Generator().manual_seed(913)
    choices = torch.randperm(len(candidates), generator=generator)[:3].tolist()
    eps = 1e-6
    for choice in choices:
        key, parameter, gradient, indices = candidates[choice]
        index = indices[torch.randint(indices.numel(), (), generator=generator)].item()
        coordinate = tuple(int(i) for i in np.unravel_index(index, tuple(parameter.shape)))  # torch.unravel_index needs torch>=2.2
        original = parameter.detach()[coordinate].item()
        try:
            with torch.no_grad():
                parameter[coordinate] = original + eps
            plus = loss().detach()
            with torch.no_grad():
                parameter[coordinate] = original - eps
            minus = loss().detach()
        finally:
            with torch.no_grad():
                parameter[coordinate] = original
        numerical = (plus - minus) / (2 * eps)
        torch.testing.assert_close(numerical, gradient.reshape(-1)[index],
                                   rtol=1e-4, atol=1e-7,
                                   msg=f'{name}: {key}[{index}]')


def _scored_mask(batch, pad_token_id):
    # Event 1 is observed context, events 2..L are scored. Derive this from
    # marks/positions independently of the mask passed into loglike_loss.
    positions = torch.arange(batch['type_seqs'].shape[1])[None, :]
    return ((positions > 0) & (batch['type_seqs'] != pad_token_id))[:, 1:]


@pytest.mark.parametrize('name', MODELS)
def test_v6_scored_events(name, model_config_factory, contract_batch,
                          contract_cpu, monkeypatch):
    model = _model(name, model_config_factory).eval()
    batch = _double_batch(contract_batch)
    expected = _scored_mask(batch, model.pad_token_id)
    assert expected.any() and (~expected).any()
    captured = []
    compute_loglikelihood = model.compute_loglikelihood

    def capture(*args, **kwargs):
        result = compute_loglikelihood(*args, **kwargs)
        captured.append(tuple(value.detach().clone() for value in result[:2]))
        return result

    monkeypatch.setattr(model, 'compute_loglikelihood', capture)
    loss, count = model.loglike_loss(**batch)
    assert torch.isfinite(loss)
    assert isinstance(count, int) and count == int(expected.sum())
    if name not in ('FullyNN', 'IntensityFree', 'FlexTPP'):
        # These models expose their unreduced likelihood through the base
        # helper (WSMTHP does so in evaluation rather than training mode).
        assert len(captured) == 1
        event_ll, non_event_ll = captured[0]
        assert event_ll.shape == non_event_ll.shape == expected.shape
        assert torch.isfinite(event_ll).all() and torch.isfinite(non_event_ll).all()
        assert torch.equal(event_ll.ne(0), expected)
        assert torch.equal((event_ll - non_event_ll).ne(0), expected)
        assert torch.count_nonzero(non_event_ll[~expected]) == 0
    else:
        # FullyNN and IntensityFree reduce locally without exposing per-event
        # terms. Extend just one sequence with padding and check its count.
        assert not captured
        single = {key: value[1:2].clone() for key, value in batch.items()}
        single_loss, single_count = model.loglike_loss(**_double_batch(single))
        padded = dict(single)
        for key in ('time_seqs', 'time_delta_seqs', 'type_seqs', 'seq_non_pad_mask'):
            fill = model.pad_token_id if key == 'type_seqs' else 0
            padded[key] = torch.cat((single[key], single[key].new_full((1, 2), fill)), dim=1)
        length = padded['type_seqs'].shape[1]
        padded['attention_mask'] = (torch.ones(length, length, dtype=torch.bool).triu(1)[None]
                                    | ~padded['seq_non_pad_mask'][:, None, :])
        padded_loss, padded_count = model.loglike_loss(**_double_batch(padded))
        assert single_count == padded_count == int(expected[1].sum())
        assert int(_scored_mask(padded, model.pad_token_id).sum()) == single_count
        torch.testing.assert_close(padded_loss, single_loss, rtol=1e-10, atol=1e-10)
