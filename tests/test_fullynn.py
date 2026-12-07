from pathlib import Path

import torch
import pytest
import yaml

from easy_tpp.config_factory import ModelConfig
from easy_tpp.model import FullyNN


def make_model_config():
    return ModelConfig.parse_from_yaml_config({
        'model_id': 'FullyNN',
        'hidden_size': 4,
        'num_layers': 1,
        'rnn_type': 'LSTM',
        'num_event_types': 3,
        'num_event_types_pad': 4,
        'event_pad_index': 3,
        'gpu': -1,
        'model_specs': {'num_mlp_layers': 2},
    })


def test_missing_proper_marked_intensities_defaults_to_false():
    torch.manual_seed(23)
    config = make_model_config()
    assert 'proper_marked_intensities' not in config.model_specs
    model = FullyNN(config)
    assert model.layer_intensity.proper_marked_intensities is False
    dtimes = torch.tensor([[0.0, 0.4, 0.6]])
    types = torch.tensor([[0, 1, 2]])
    loss, count = model.loglike_loss(
        time_seqs=dtimes.cumsum(dim=-1),
        time_delta_seqs=dtimes,
        type_seqs=types,
        seq_non_pad_mask=torch.ones_like(types, dtype=torch.bool),
    )

    assert torch.isfinite(loss)
    assert count == 2
    loss.backward()
    assert torch.isfinite(model.layer_intensity.layer_dense_1.weight.grad).all()


def test_shipped_fullynn_train_model_config():
    config_path = Path(__file__).resolve().parents[1] / 'examples/configs/experiment_config.yaml'
    with config_path.open() as stream:
        section = yaml.safe_load(stream)['FullyNN_train']
    config = ModelConfig.parse_from_yaml_config({
        **section['model_config'],
        'model_id': section['base_config']['model_id'],
        'num_event_types': 3,
        'num_event_types_pad': 4,
        'event_pad_index': 3,
        'gpu': -1,
    })

    assert config.model_specs['proper_marked_intensities'] is True
    model = FullyNN(config)
    assert model.layer_intensity.proper_marked_intensities is True


@pytest.mark.parametrize('subtract_zero_hazard', [None, True, False])
def test_non_event_term_uses_hazard_difference(subtract_zero_hazard):
    config = make_model_config()
    if subtract_zero_hazard is not None:
        config.model_specs['subtract_zero_hazard'] = subtract_zero_hazard
    model = FullyNN(config)
    # Fixed positive weights keep both H(0) and its derivative well away from zero.
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.fill_(0.1)
    dtimes = torch.tensor([[0.0, 0.4, 0.7]])
    types = torch.tensor([[0, 1, 2]])
    times = dtimes.cumsum(-1)
    hidden = model(times[:, :-1], dtimes[:, :-1], types[:, :-1])
    hazard, intensity = model.layer_intensity(hidden, dtimes[:, 1:].clone())
    zero_hazard, _ = model.layer_intensity(hidden, torch.zeros_like(dtimes[:, 1:]))
    event_ll = (intensity + model.eps).log().gather(-1, types[:, 1:, None]).sum()
    loss, count = model.loglike_loss(
        time_seqs=times, time_delta_seqs=dtimes, type_seqs=types,
        seq_non_pad_mask=torch.ones_like(types, dtype=torch.bool),
    )
    expected = hazard if subtract_zero_hazard is False else hazard - zero_hazard
    torch.testing.assert_close(loss + event_ll, expected.sum())
    assert zero_hazard.sum() > 1
    assert count == 2
    loss.backward()
    assert torch.isfinite(model.layer_intensity.layer_dense_1.weight.grad).all()


@pytest.mark.parametrize('proper_marked_intensities', [False, True])
def test_predict_one_step_inside_no_grad(proper_marked_intensities):
    torch.manual_seed(31)
    config = make_model_config()
    config.model_specs['proper_marked_intensities'] = proper_marked_intensities
    config = ModelConfig.parse_from_yaml_config({
        **config.get_yaml_config(),
        'thinning': {'num_sample': 2, 'num_exp': 4, 'dtime_max': 1},
    })
    model = FullyNN(config).eval()
    dtimes = torch.tensor([[0.0, 0.4, 0.7]])
    types = torch.tensor([[0, 1, 2]])
    with torch.no_grad():
        prediction = model.predict_one_step_at_every_event(
            time_seqs=dtimes.cumsum(-1), time_delta_seqs=dtimes,
            type_seqs=types, seq_non_pad_mask=torch.ones_like(types, dtype=torch.bool),
        )
        intensities = model.compute_intensities_at_sample_times(
            dtimes.cumsum(-1), dtimes, types, torch.ones(1, 3, 2))
    for value in (*prediction, intensities):
        assert torch.isfinite(value).all()
        assert not value.requires_grad
    assert prediction[0].shape == prediction[1].shape == (1, 2)


def test_multi_step_first_step_uses_one_step_intensity_and_window(monkeypatch):
    torch.manual_seed(5)
    config = ModelConfig.parse_from_yaml_config({
        **make_model_config().get_yaml_config(),
        'thinning': {'num_sample': 2, 'num_exp': 4, 'dtime_max': 3, 'num_step_gen': 1},
    })
    model = FullyNN(config).eval()
    dtimes = torch.tensor([[0.0, 0.4, 1.7, 0.9]])
    times = dtimes.cumsum(-1)
    types = torch.tensor([[0, 1, 2, 1]])
    mask = torch.ones_like(types, dtype=torch.bool)
    captured = {}
    real = model.compute_intensities_at_sample_times

    def spy(t, d, k, samples, **kwargs):
        captured.setdefault('calls', []).append((t.shape[1], kwargs.get('compute_last_step_only')))
        return real(t, d, k, samples, **kwargs)

    def spy_draw(t, d, k, boundary, fn, compute_last_step_only, **kw):
        captured['window'] = boundary[:, -1].clone()
        captured['history'] = (t.clone(), d.clone(), k.clone())
        out = boundary[:, -1:, None].expand(-1, -1, 2) * 0.1
        return out, torch.full_like(out, 0.5)

    monkeypatch.setattr(model.event_sampler, 'draw_next_time_one_step', spy_draw)
    model.compute_intensities_at_sample_times = spy
    with torch.no_grad():
        model.predict_multi_step_since_last_event(
            time_seqs=times, time_delta_seqs=dtimes, type_seqs=types, seq_non_pad_mask=mask)
        # The anchor of the first generated step is event index 2 (history 0..2).
        t, d, k = captured['history']
        assert t.shape[1] == 3
        probe = torch.tensor([[[0.05, 0.3, 1.0, 2.5]]])
        one = real(times[:, :3], dtimes[:, :3], types[:, :3], probe.expand(1, 3, 4).clone())
        last_only = real(t, d, k, probe, compute_last_step_only=True)
    torch.testing.assert_close(last_only[:, -1], one[:, -1])
    torch.testing.assert_close(captured['window'], model._next_event_window(dtimes[:, :3])[:, -1])
    # Same window as one-step prediction at that event (dt * dtime_max > dt + dtime_max here).
    expected = torch.max(dtimes[:, 2] * 3, dtimes[:, 2] + 3)
    torch.testing.assert_close(captured['window'], expected)


def test_preset_models_marks():
    """The packaged preset gives each event type its own hazard, so type predictions can vary."""
    from easy_tpp.config_factory import Config
    config = Config.preset('FullyNN', 'taxi')
    assert config.model_config.model_specs['proper_marked_intensities'] is True


@pytest.mark.parametrize('proper', [False, True])
def test_marked_intensities_are_uniform_only_without_proper_marks(proper):
    config = make_model_config()
    config.model_specs['proper_marked_intensities'] = proper
    torch.manual_seed(0)
    model = FullyNN(config)
    with torch.no_grad():
        for p in model.layer_intensity.layer_dense_3.parameters():
            p.normal_()  # make the per-type hazard outputs differ
    times = torch.tensor([[0.0, 0.4, 1.1, 1.5]])
    types = torch.tensor([[0, 1, 2, 1]])
    lam = model.compute_intensities_at_sample_times(
        times, torch.diff(times, prepend=times[:, :1]), types, torch.full((1, 4, 3), 0.3))
    spread = (lam.max(-1).values - lam.min(-1).values).abs().max().item()
    if proper:
        assert spread > 1e-6           # per-type intensities differ
        assert (lam >= 0).all()        # each per-type hazard is non-decreasing in time
    else:
        assert spread < 1e-6           # the total is split equally among types
