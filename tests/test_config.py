from copy import deepcopy
from unittest.mock import patch

import pytest
from omegaconf import OmegaConf

from easy_tpp.config_factory import Config, DataConfig, DataSpecConfig, ModelConfig
from easy_tpp.config_factory.model_config import TrainerConfig, ThinningConfig


@pytest.mark.parametrize('value', [0, False, '', None])
def test_get_pop_preserve_values(value):
    config = Config()
    config.set('value', value)
    assert config.get('value', 7) is value
    assert config.pop('value', 7) is value
    assert config.get('value', 7) == 7
    assert config.pop('value', 7) == 7


def nondefault_configs():
    specs = DataSpecConfig(
        num_event_types=7, pad_token_id=0, padding_side='left', truncation_side='left',
        padding_strategy='max_length', truncation_strategy='longest_first', max_len=13,
        model_input_names=['times', 'deltas', 'types', 'mask', 'attention'],
        rescale_time=True, time_scale=3.5)
    thinning = ThinningConfig(num_seq=3, num_sample=4, num_exp=17, look_ahead_time=2,
                              patience_counter=8, over_sample_rate=9, num_samples_boundary=11,
                              dtime_max=12, num_step_gen=6)
    return [
        specs,
        DataConfig('train.pkl', 'valid.pkl', 'test.pkl', 'json', specs=specs),
        TrainerConfig(seed=1, gpu=0, batch_size=3, max_epoch=2, shuffle=True,
                      optimizer='sgd', learning_rate=0.2, valid_freq=3, use_tfb=True,
                      metrics=['rmse']),
        thinning,
        ModelConfig(rnn_type='GRU', hidden_size=7, time_emb_size=3, num_layers=5,
                    num_heads=4, sharing_param_layer=True, use_mc_samples=False,
                    loss_integral_num_sample_per_step=6, dropout_rate=0.3, use_ln=True,
                    thinning=thinning.get_yaml_config(), training=True,
                    num_event_types_pad=8, num_event_types=7, event_pad_index=0,
                    model_id='NHP', pretrained_model_dir='/tmp/model', gpu=0,
                    model_specs={'setting': [1, 2]}, max_len=13,
                    mean_log_inter_time=0.4, std_log_inter_time=0.7, time_scale=3.5),
    ]


def state(config):
    return {key: state(value) if isinstance(value, Config) else value
            for key, value in vars(config).items()}


@pytest.mark.parametrize('config', nondefault_configs(), ids=lambda c: type(c).__name__)
def test_all_fields_roundtrip_and_copy(config):
    expected = deepcopy(state(config))
    yaml = OmegaConf.to_yaml(OmegaConf.create(config.get_yaml_config()))
    parsed = type(config).parse_from_yaml_config(OmegaConf.create(yaml))
    assert state(parsed) == expected
    copied = config.copy()
    assert state(copied) == expected
    # Copies must also isolate nested mutable values.
    for value in vars(copied).values():
        if isinstance(value, (list, dict)):
            value.clear()
        elif isinstance(value, Config):
            value.set('pad_token_id', 99)
    assert state(config) == expected


def test_model_alias_and_unknown_keys():
    with patch('easy_tpp.config_factory.model_config.logger.warning') as warning:
        assert ModelConfig(dropout=0.4).dropout_rate == 0.4
        assert ModelConfig(dropout=0.4, dropout_rate=0.0).dropout_rate == 0.0
        ModelConfig(typo=1)
    assert any('deprecated' in str(call) for call in warning.call_args_list)
    assert any('typo' in str(call) for call in warning.call_args_list)


def test_model_copy_with_thinning_object():
    config = ModelConfig(thinning=ThinningConfig(num_sample=3))
    assert config.copy().thinning.num_sample == 3
