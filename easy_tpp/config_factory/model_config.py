from copy import deepcopy

from easy_tpp.config_factory import schema

from easy_tpp.config_factory.config import Config, validate_model_id

from easy_tpp.utils.const import Backend
from easy_tpp.utils import logger


class TrainerConfig(Config):

    def __init__(self, **kwargs):
        """Initialize the Config class.
        """
        vars(self).update(schema.validate(schema.TrainerConfig, kwargs, 'trainer_config'))

    def get_yaml_config(self):
        return deepcopy(vars(self))

    @staticmethod
    def parse_from_yaml_config(yaml_config):
        """Parse from the yaml to generate the config object.

        Args:
            yaml_config (dict): configs from yaml file.

        Returns:
            EasyTPP.TrainerConfig: Config class for trainer specs.
        """
        return TrainerConfig(**(yaml_config or {}))

    def copy(self):
        return TrainerConfig.parse_from_yaml_config(deepcopy(self.get_yaml_config()))


class ThinningConfig(Config):
    def __init__(self, **kwargs):
        """Initialize the Config class.
        """
        vars(self).update(schema.validate(schema.ThinningConfig, kwargs, 'model_config.thinning'))

    def get_yaml_config(self):
        return deepcopy(vars(self))

    @staticmethod
    def parse_from_yaml_config(yaml_config):
        """Parse from the yaml to generate the config object.

        Args:
            yaml_config (dict): configs from yaml file.

        Returns:
            EasyTPP.ThinningConfig: Config class for thinning algorithms.
        """
        return ThinningConfig(**yaml_config) if yaml_config is not None else None

    def copy(self):
        return ThinningConfig.parse_from_yaml_config(deepcopy(self.get_yaml_config()))


class BaseConfig(Config):
    def __init__(self, **kwargs):
        """Initialize the Config class.
        """
        vars(self).update(schema.validate(schema.BaseConfig, kwargs, 'base_config'))
        validate_model_id(self.model_id)
        self.backend = self.set_backend(self.backend)

    @staticmethod
    def set_backend(backend):
        if backend is not None and backend.lower() in ['torch', 'pytorch']:
            return Backend.Torch
        else:
            raise ValueError(
                f"Backend should be 'torch' or 'pytorch', current value: {backend}"
            )

    def get_yaml_config(self):
        """Return the config in dict (yaml compatible) format.

        Returns:
            dict: config of the base config specs in dict format.
        """
        return {'stage': self.stage,
                'backend': str(self.backend),
                'dataset_id': self.dataset_id,
                'runner_id': self.runner_id,
                'model_id': self.model_id,
                'exp_id': self.exp_id,
                'base_dir': self.base_dir,
                'specs': self.specs}

    @staticmethod
    def parse_from_yaml_config(yaml_config):
        """Parse from the yaml to generate the config object.

        Args:
            yaml_config (dict): configs from yaml file.

        Returns:
            BaseConfig: Config class for trainer specs.
        """
        return BaseConfig(**yaml_config)

    def copy(self):
        """Copy the config.

        Returns:
            BaseConfig: a copy of current config.
        """
        return BaseConfig(stage=self.stage,
                          backend=self.backend,
                          dataset_id=self.dataset_id,
                          runner_id=self.runner_id,
                          model_id=self.model_id,
                          exp_id=self.exp_id,
                          base_dir=self.base_dir,
                          specs=deepcopy(self.specs))


class ModelConfig(Config):
    def __init__(self, **kwargs):
        """Initialize the Config class.
        """
        if 'dropout' in kwargs:
            logger.warning("Model config 'dropout' is deprecated; use 'dropout_rate'.")
        kwargs = dict(kwargs)
        if isinstance(kwargs.get('thinning'), ThinningConfig):
            kwargs['thinning'] = kwargs['thinning'].get_yaml_config()
        values = schema.validate(schema.ModelConfig, kwargs, 'model_config')
        if 'dropout_rate' not in kwargs and 'dropout' in kwargs:
            values['dropout_rate'] = values['dropout']
        values.pop('dropout')
        training = values.pop('training')
        if 'is_training' not in kwargs:
            values['is_training'] = training
        event_pad_index = values.pop('event_pad_index')
        if 'event_pad_index' in kwargs:
            values['pad_token_id'] = event_pad_index
        values['thinning'] = ThinningConfig.parse_from_yaml_config(values['thinning'])
        for key in ('max_len', 'mean_log_inter_time', 'std_log_inter_time', 'time_scale'):
            if key not in kwargs:
                values.pop(key)
        vars(self).update(values)

    def get_yaml_config(self):
        """Return the config in dict (yaml compatible) format.

        Returns:
            dict: config of the model config specs in dict format.
        """
        config = deepcopy(vars(self))
        config['training'] = config.pop('is_training')
        config['event_pad_index'] = config.pop('pad_token_id')
        config['thinning'] = None if self.thinning is None else self.thinning.get_yaml_config()
        return config

    @staticmethod
    def parse_from_yaml_config(yaml_config):
        """Parse from the yaml to generate the config object.

        Args:
            yaml_config (dict): configs from yaml file.

        Returns:
            ModelConfig: Config class for trainer specs.
        """
        return ModelConfig(**(yaml_config or {}))

    def copy(self):
        return ModelConfig.parse_from_yaml_config(deepcopy(self.get_yaml_config()))
