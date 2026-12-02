"""Packaged experiment presets and script-friendly overrides."""
from importlib.resources import files

from omegaconf import OmegaConf

from easy_tpp.config_factory.config import validate_model_id


def apply_overrides(config_dict, dotlist):
    """Return a fresh plain dictionary merged with OmegaConf CLI overrides."""
    return OmegaConf.to_container(OmegaConf.merge(
        OmegaConf.create(config_dict), OmegaConf.from_dotlist(dotlist or [])), resolve=True)


def preset(model, dataset, stage='train', overrides=None, base_dir='./checkpoints/'):
    """Build a RunnerConfig with the same setup behavior as YAML loading.

    Model/trainer settings come from the training examples. Evaluation and
    generation callers can override pretrained_model_dir and thinning settings.
    """
    from easy_tpp.config_factory.runner_config import RunnerConfig

    validate_model_id(model)
    root = files('easy_tpp').joinpath('configs')

    def load(group, name):
        # Restrict names to packaged presets, including for filesystem installs.
        directory = root.joinpath(group)
        available = {entry.name[:-5]: entry for entry in directory.iterdir()
                     if entry.name.endswith('.yaml')}
        if name not in available:
            raise ValueError(f'Unknown {group} preset {name!r}; choose from {sorted(available)}')
        with available[name].open('r', encoding='utf-8') as stream:
            return OmegaConf.load(stream)

    config = OmegaConf.merge(
        {'base_config': dict(stage=stage, backend='torch', dataset_id=dataset,
                             runner_id='std_tpp', model_id=model,
                             exp_id=f'{model}_{stage}', base_dir=base_dir),
         'data_config': load('data', dataset),
         'trainer_config': load('trainer', 'default')},
        load('model', model))
    if isinstance(overrides, dict):
        config = OmegaConf.merge(config, overrides)
    elif overrides is not None and not isinstance(overrides, list):
        raise TypeError('overrides must be a nested dict or a list of dotlist strings')
    config = apply_overrides(OmegaConf.to_container(config, resolve=True),
                             overrides if isinstance(overrides, list) else [])
    return RunnerConfig.parse_from_yaml_config(config, direct_parse=True)
