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

    assert config.model_specs['proper_marked_intensities'] is False
    model = FullyNN(config)
    assert model.layer_intensity.proper_marked_intensities is False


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
