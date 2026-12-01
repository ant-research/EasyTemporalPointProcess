from pathlib import Path

import torch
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
