import ast
from copy import deepcopy
from pathlib import Path
import warnings
from unittest.mock import patch

import pytest
from omegaconf import OmegaConf

from easy_tpp.config_factory import (Config, DataConfig, DataSpecConfig, ModelConfig,
                                     RunnerConfig, BaseConfig, HPOConfig, apply_overrides)
from easy_tpp.config_factory.model_config import TrainerConfig, ThinningConfig
from easy_tpp.config_factory.hpo_config import HPORunnerConfig


CONFIG_WARNING_PREFIX = r"^Unknown key '"


def test_config_annotations_are_deferred():
    """PEP 604 unions must not be evaluated when importing on older Python."""
    factory = Path(__file__).parents[1] / 'easy_tpp/config_factory'
    for path in factory.glob('*.py'):
        tree = ast.parse(path.read_text(encoding='utf-8'))
        annotations = [node.annotation for node in ast.walk(tree)
                       if isinstance(node, (ast.arg, ast.AnnAssign)) and node.annotation is not None]
        annotations.extend(node.returns for node in ast.walk(tree)
                           if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                           and node.returns is not None)
        if any(isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr)
               for annotation in annotations for node in ast.walk(annotation)):
            assert any(isinstance(node, ast.ImportFrom) and node.module == '__future__'
                       and any(alias.name == 'annotations' for alias in node.names)
                       for node in tree.body), path.name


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
        BaseConfig(stage='train', backend='torch', dataset_id='taxi',
                   runner_id='std_tpp', model_id='NHP', exp_id='test',
                   base_dir='checkpoints', specs={'custom': [1, 2]}),
        HPOConfig(framework_id='optuna', storage_uri='sqlite:///study.db',
                  is_continuous=False, num_trials=3, num_jobs=2),
        specs,
        DataConfig('train.pkl', 'valid.pkl', 'test.pkl', 'json', specs=specs),
        TrainerConfig(seed=1, gpu=0, batch_size=3, max_epoch=2, early_stopping_patience=3, shuffle=True,
                      optimizer='sgd', learning_rate=0.2, valid_freq=3, use_tfb=True,
                      metrics=['rmse']),
        thinning,
        ModelConfig(rnn_type='GRU', hidden_size=7, time_emb_size=3, num_layers=5,
                    loglike_window='observation',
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
        with pytest.warns(FutureWarning, match=r'model_config.typo.*future release'):
            ModelConfig(typo=1)
    assert any('deprecated' in str(call) for call in warning.call_args_list)


def test_model_copy_with_thinning_object():
    config = ModelConfig(thinning=ThinningConfig(num_sample=3))
    assert config.copy().thinning.num_sample == 3


def test_model_specs_none_roundtrip_and_copy():
    config = ModelConfig(model_specs=None)
    assert config.model_specs is None
    assert config.get_yaml_config()['model_specs'] is None
    assert config.copy().model_specs is None
    assert ModelConfig.parse_from_yaml_config(
        OmegaConf.create(config.get_yaml_config())).model_specs is None
    assert ModelConfig().model_specs == {}


@pytest.mark.parametrize('key', ['training', 'is_training'])
@pytest.mark.parametrize('value', [None, False, True])
def test_model_training_nullability_roundtrip_and_copy(key, value):
    config = ModelConfig(**{key: value})
    assert config.is_training is value
    assert config.get_yaml_config()['training'] is value
    assert config.copy().is_training is value
    assert ModelConfig.parse_from_yaml_config(
        OmegaConf.create(config.get_yaml_config())).is_training is value


def test_thinning_boundary_default():
    assert ThinningConfig().num_samples_boundary == 21


MODELS = ('RMTPP', 'NHP', 'FullyNN', 'IntensityFree', 'ODETPP', 'SAHP',
          'THP', 'AttNHP', 'S2P2', 'ITHP', 'WSMTHP')
DATASETS = {'taxi': 10, 'taobao': 17, 'amazon': 16, 'retweet': 3, 'stackoverflow': 22, 'gdelt': 20,
            'amazon_text': 24}
EXAMPLE_PATH = Path(__file__).parents[1] / 'examples/configs/experiment_config.yaml'
EXAMPLES = OmegaConf.load(EXAMPLE_PATH)
EXPERIMENTS = [key for key in EXAMPLES if key.endswith(('_train', '_gen', '_eval'))]


@pytest.mark.parametrize('cls,values,path,suggestion', [
    (TrainerConfig, {'batch_szie': 2}, 'trainer_config.batch_szie', 'batch_size'),
    (ThinningConfig, {'num_sampel': 2}, 'model_config.thinning.num_sampel', 'num_sample'),
    (ModelConfig, {'hidden_szie': 2}, 'model_config.hidden_szie', 'hidden_size'),
    (ModelConfig, {'thinning': {'num_sampel': 2}},
     'model_config.thinning.num_sampel', 'num_sample'),
    (DataConfig, {'data_specs': {'num_event_typs': 3}},
     'data_config.data_specs.num_event_typs', 'num_event_types'),
    (BaseConfig, {'backend': 'torch', 'datset_id': 'taxi'},
     'base_config.datset_id', 'dataset_id'),
    (HPOConfig, {'num_trals': 3}, 'hpo.num_trals', 'num_trials'),
])
def test_schema_unknown_key_suggestions(cls, values, path, suggestion):
    with pytest.warns(FutureWarning) as caught:
        cls(**values)
    assert len(caught) == 1
    message = str(caught[0].message)
    assert path in message
    assert f"did you mean '{suggestion}'" in message
    assert 'errors in a future release' in message


def test_schema_coercion():
    assert TrainerConfig().early_stopping_patience is None
    assert TrainerConfig().early_stopping_unit == 'validations'
    assert TrainerConfig(early_stopping_unit='epochs').early_stopping_unit == 'epochs'
    with pytest.raises(ValueError, match='early_stopping_unit'):
        TrainerConfig(early_stopping_unit='steps')
    trainer = TrainerConfig(learning_rate='1e-3', max_epoch='5', shuffle='true',
                            early_stopping_patience='2')
    assert trainer.learning_rate == 0.001
    assert isinstance(trainer.learning_rate, float)
    assert trainer.max_epoch == 5
    assert trainer.shuffle is True
    assert trainer.early_stopping_patience == 2
    assert ModelConfig(hidden_size='64', thinning={'num_sample': '3'}).thinning.num_sample == 3
    assert DataSpecConfig(num_event_types='10').num_event_types_pad == 11


@pytest.mark.parametrize('cls,values,path', [
    (TrainerConfig, {'learning_rate': 'abc'}, 'trainer_config.learning_rate'),
    (ModelConfig, {'hidden_size': []}, 'model_config.hidden_size'),
    (ModelConfig, {'thinning': 'invalid'}, 'model_config.thinning'),
    (ModelConfig, {'thinning': {'num_sample': 'abc'}}, 'model_config.thinning.num_sample'),
    (DataConfig, {'data_specs': {'time_scale': 'abc'}}, 'data_config.data_specs.time_scale'),
])
def test_schema_type_errors(cls, values, path):
    with pytest.raises(ValueError, match=path.replace('.', r'\.')):
        cls(**values)


@pytest.fixture
def runner_config_setup(monkeypatch):
    """Exercise real config setup on CPU without fetching WSM training data."""
    monkeypatch.setattr('easy_tpp.config_factory.runner_config.is_torch_gpu_available', lambda: True)
    monkeypatch.setattr(RunnerConfig, '_maybe_set_max_observed_time', lambda self: None)


@pytest.mark.parametrize('model', MODELS)
@pytest.mark.parametrize('dataset', DATASETS)
def test_every_preset(model, dataset, tmp_path, runner_config_setup):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        warnings.filterwarnings('error', message=CONFIG_WARNING_PREFIX, category=FutureWarning)
        config = Config.preset(model, dataset, base_dir=str(tmp_path))
        assert isinstance(config, RunnerConfig)
        assert config.base_config.model_id == model
        assert config.base_config.dataset_id == dataset
        assert config.model_config.num_event_types == DATASETS[dataset]
        assert config.model_config.pad_token_id == DATASETS[dataset]
        assert config.data_config.train_dir == f'easytpp/{dataset}'
        assert config.data_config.data_specs.padding_side == 'right'
        assert config.data_config.data_specs.truncation_side == 'right'
        assert config.data_config.data_specs.rescale_time == (dataset in ('retweet', 'amazon_text'))
        assert config.trainer_config.max_epoch == 100
        assert config.trainer_config.early_stopping_patience == 10
        assert config.trainer_config.gpu == -1
        assert config.model_config.thinning is not None
        assert config.model_config.thinning.num_samples_boundary == 21
        assert config.model_config.thinning.num_sample == 20
        if f'{model}_train' in EXAMPLES:
            expected = EXAMPLES[f'{model}_train']
            trainer_values = OmegaConf.to_container(expected.trainer_config, resolve=True)
            trainer_values.update(max_epoch=100, early_stopping_patience=10, gpu=-1)
            if model == 'ODETPP':
                trainer_values.update(learning_rate=1e-3, shuffle=True)
            assert config.trainer_config.get_yaml_config() == TrainerConfig(
                **trainer_values).get_yaml_config()
            values = OmegaConf.to_container(expected.model_config, resolve=True)
            if model == 'ODETPP':
                values['model_specs'] = dict(
                    ode_num_sample_per_step=2, ode_dynamics='tanh',
                    ode_max_step=0.5, ode_max_substeps=64)
            # Presets use the new boundary default; legacy examples retain 5.
            if values.get('thinning') is not None:
                values['thinning']['num_samples_boundary'] = 21
            else:
                values['thinning'] = ThinningConfig().get_yaml_config()
            # Presets average 20 thinning draws; legacy examples use one.
            values['thinning']['num_sample'] = 20
            expected_model = ModelConfig(**values).get_yaml_config()
            for key in ('training', 'event_pad_index', 'num_event_types',
                        'num_event_types_pad', 'model_id', 'gpu', 'max_len'):
                expected_model.pop(key, None)
            actual_model = config.model_config.get_yaml_config()
            for key in set(actual_model) - set(expected_model):
                actual_model.pop(key)
            assert actual_model == expected_model


@pytest.mark.parametrize('overrides', [
    {'trainer_config': {'max_epoch': 5, 'gpu': -1},
     'model_config': {'thinning': {'num_sample': 7}}},
    ['trainer_config.max_epoch=5', 'trainer_config.gpu=-1',
     'model_config.thinning.num_sample=7'],
])
def test_preset_overrides(overrides, tmp_path, runner_config_setup):
    config = Config.preset('NHP', 'taxi', overrides=overrides, base_dir=str(tmp_path))
    assert config.trainer_config.max_epoch == 5
    assert config.model_config.thinning.num_sample == 7


def test_apply_overrides_is_non_mutating():
    raw = {'trainer_config': {'max_epoch': 10, 'metrics': ['acc', 'rmse']}}
    expected = deepcopy(raw)
    updated = apply_overrides(raw, ['trainer_config.max_epoch=5',
                                    'trainer_config.metrics=[rmse]'])
    assert updated['trainer_config'] == {'max_epoch': 5, 'metrics': ['rmse']}
    assert raw == expected


@pytest.mark.parametrize('experiment', EXPERIMENTS)
def test_shipped_example_parses(experiment, tmp_path, runner_config_setup):
    raw = deepcopy(EXAMPLES)
    raw[experiment].base_config.base_dir = str(tmp_path)
    original = OmegaConf.to_container(raw, resolve=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('ignore')
        warnings.filterwarnings('always', message=CONFIG_WARNING_PREFIX, category=FutureWarning)
        config = RunnerConfig.parse_from_yaml_config(raw, experiment_id=experiment)
    assert isinstance(config, RunnerConfig)
    assert not caught
    assert OmegaConf.to_container(raw, resolve=True) == original
    if experiment == 'NHP_gen':
        assert config.model_config.hidden_size == 64
        assert config.trainer_config.max_epoch == 20


@pytest.mark.parametrize('direct_parse', [False, True])
@pytest.mark.parametrize('as_omegaconf', [False, True])
def test_runner_resolves_interpolations_before_splitting(
        direct_parse, as_omegaconf, tmp_path, runner_config_setup):
    runner = {
        'base_config': {'stage': 'train', 'backend': 'torch', 'model_id': 'ITHP',
                        'dataset_id': 'taxi', 'exp_id': 'interpolation',
                        'base_dir': str(tmp_path)},
        'data_config': {'data_specs': {'num_event_types': 10}},
        'model_config': {'hidden_size': 48, 'model_specs': {}},
        'trainer_config': {'batch_size': 7},
    }
    prefix = '' if direct_parse else 'experiment.'
    runner['model_config']['model_specs'] = {
        'd_inner': '${' + prefix + 'model_config.hidden_size}',
        'nested': {'batch_size': '${' + prefix + 'trainer_config.batch_size}'},
    }
    if direct_parse:
        raw = runner
    else:
        data = runner.pop('data_config')
        raw = {'data': {'taxi': data}, 'experiment': runner}
    if as_omegaconf:
        raw = OmegaConf.create(raw)
    original = deepcopy(raw)
    config = RunnerConfig.parse_from_yaml_config(
        raw, direct_parse=direct_parse, experiment_id='experiment')
    assert config.model_config.model_specs == {'d_inner': 48, 'nested': {'batch_size': 7}}
    assert raw == original


def test_runner_roundtrip(tmp_path, runner_config_setup):
    config = Config.preset('NHP', 'retweet', base_dir=str(tmp_path))
    raw = config.get_yaml_config()
    # Run paths intentionally get regenerated; stabilize the run ID to test
    # exact YAML values while still exercising normal setup and serialization.
    run_id = Path(raw['base_config']['specs']['log_folder']).name
    with patch('easy_tpp.config_factory.runner_config.get_unique_id', return_value=run_id):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            warnings.filterwarnings('error', message=CONFIG_WARNING_PREFIX, category=FutureWarning)
            parsed = RunnerConfig.parse_from_yaml_config(OmegaConf.create(raw))
    assert parsed.get_yaml_config() == raw


def test_runtime_fields_and_free_model_specs():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        warnings.filterwarnings('error', message=CONFIG_WARNING_PREFIX, category=FutureWarning)
        config = ModelConfig(num_event_types=3, num_event_types_pad=4, pad_token_id=3,
                             max_len=10, mean_log_inter_time=0.1, std_log_inter_time=0.2,
                             time_scale=2., gpu=-1, seed=2019, model_id='NHP',
                             pretrained_model_dir='model', training=True,
                             model_specs={'custom_option': {'arbitrary': [1, 'x']}})
        assert config.copy().get_yaml_config() == config.get_yaml_config()
        base = BaseConfig(backend='torch', specs={'saved_model_dir': 'path'})
        assert base.copy().get_yaml_config() == base.get_yaml_config()
        assert HPOConfig(num_trials='3').copy().num_trials == 3


@pytest.mark.parametrize('stage', ['train', 'eval', 'gen'])
def test_preset_stage_and_model_specs_overrides(stage, tmp_path, runner_config_setup):
    config = RunnerConfig.preset('ITHP', 'taobao', stage=stage, base_dir=str(tmp_path),
                                 overrides=['model_config.model_specs.custom_option=hello',
                                            'trainer_config.learning_rate=1e-3'])
    assert config.base_config.stage == stage
    assert config.model_config.is_training == (stage == 'train')
    assert config.model_config.model_specs['custom_option'] == 'hello'
    assert config.model_config.model_specs['d_inner'] == 128
    assert config.trainer_config.learning_rate == 0.001


def test_preset_override_validation(tmp_path, runner_config_setup):
    with pytest.warns(FutureWarning, match=r'trainer_config.batch_szie.*batch_size'):
        Config.preset('NHP', 'taxi', base_dir=str(tmp_path),
                      overrides=['trainer_config.batch_szie=3'])
    with pytest.raises(ValueError, match=r'trainer_config.max_epoch'):
        Config.preset('NHP', 'taxi', base_dir=str(tmp_path),
                      overrides={'trainer_config': {'max_epoch': 'invalid'}})


@pytest.mark.parametrize('model', MODELS)
def test_every_preset_on_cpu(model, tmp_path, monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(torch.backends.mps, 'is_available', lambda: False)
    monkeypatch.setattr(RunnerConfig, '_maybe_set_max_observed_time', lambda self: None)
    config = Config.preset(model, 'taxi', base_dir=str(tmp_path))
    assert config.trainer_config.gpu == -1
    assert config.model_config.gpu == -1
    assert config.trainer_config.max_epoch == 100
    assert config.trainer_config.early_stopping_patience == 10
    assert config.model_config.thinning is not None


def test_hpo_resolves_plain_dict_interpolation(tmp_path, runner_config_setup):
    raw = {
        'data': {'taxi': {'data_specs': {'num_event_types': 10}}},
        'experiment': {
            'base_config': {'stage': 'train', 'backend': 'torch', 'model_id': 'NHP',
                            'dataset_id': 'taxi', 'exp_id': 'hpo', 'base_dir': str(tmp_path)},
            'model_config': {},
            'trainer_config': {'max_epoch': 17},
        },
        'hpo': {'num_trials': '${experiment.trainer_config.max_epoch}'},
    }
    original = deepcopy(raw)
    config = HPORunnerConfig.parse_from_yaml_config(raw, experiment_id='experiment')
    assert config.hpo_config.num_trials == 17
    assert config.runner_config.trainer_config.max_epoch == 17
    assert raw == original


@pytest.mark.parametrize('source', ['preset', 'yaml', 'model_factory'])
def test_removed_model_reports_alternatives(source):
    message = 'ANHN was removed in EasyTPP 0.6.0; use AttNHP or another supported model'
    with pytest.raises(ValueError) as caught:
        if source == 'preset':
            Config.preset('ANHN', 'taxi')
        elif source == 'yaml':
            BaseConfig.parse_from_yaml_config(
                OmegaConf.create({'backend': 'torch', 'model_id': 'ANHN'}))
        else:
            from easy_tpp.model import BaseModel
            BaseModel.generate_model_from_config(ModelConfig(model_id='ANHN'))
    assert str(caught.value) == message


def test_amazon_text_preset_rescales_time():
    config = Config.preset('NHP', 'amazon_text')
    assert config.data_config.data_specs.rescale_time is True
