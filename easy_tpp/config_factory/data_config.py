from copy import deepcopy

from easy_tpp.config_factory import schema

from easy_tpp.config_factory.config import Config


class DataSpecConfig(Config):
    def __init__(self, **kwargs):
        """Initialize the Config class.
        """
        vars(self).update(schema.validate(schema.DataSpecs, kwargs, 'data_config.data_specs'))
        if self.num_event_types is not None:
            # [PAD] = num_event_types; the optional [BOS] = num_event_types + 1
            self.num_event_types_pad = self.num_event_types + 1 + int(self.prepend_bos)
        self.bos_token_id = None if self.num_event_types is None or not self.prepend_bos \
            else self.num_event_types + 1

        if self.padding_side is not None and self.padding_side not in ["right", "left"]:
            raise ValueError(
                f"Padding side should be selected between 'right' and 'left', current value: {self.padding_side}"
            )

        if self.truncation_side is not None and self.truncation_side not in ["right", "left"]:
            raise ValueError(
                f"Truncation side should be selected between 'right' and 'left', current value: {self.truncation_side}"
            )

    def get_yaml_config(self):
        """Return the config in dict (yaml compatible) format.

        Returns:
            dict: config of the data specs in dict format.
        """
        return {
            'num_event_types': self.num_event_types,
            'pad_token_id': self.pad_token_id,
            'padding_side': self.padding_side,
            'truncation_side': self.truncation_side,
            'padding_strategy': self.padding_strategy,
            'truncation_strategy': self.truncation_strategy,
            'max_len': self.max_len,
            'num_event_types_pad': self.num_event_types_pad,
            'rescale_time': self.rescale_time,
            'model_input_names': deepcopy(self.model_input_names),
            'time_scale': self.time_scale,
            'prepend_bos': self.prepend_bos,
            'dim_subject': self.dim_subject,
            'dim_object': self.dim_object,
            'dim_entity': self.dim_entity,
            'dim_predicate': self.dim_predicate,
            'mark_projection': self.mark_projection,
            'max_set_size': self.max_set_size,
            'event_fields': deepcopy(self.event_fields),
        }

    @staticmethod
    def parse_from_yaml_config(yaml_config):
        """Parse from the yaml to generate the config object.

        Args:
            yaml_config (dict): configs from yaml file.

        Returns:
            DataSpecConfig: Config class for data specs.
        """
        return DataSpecConfig(**(yaml_config or {}))

    def copy(self):
        return DataSpecConfig.parse_from_yaml_config(deepcopy(self.get_yaml_config()))


@Config.register('data_config')
class DataConfig(Config):
    def __init__(self, train_dir=None, valid_dir=None, test_dir=None, data_format=None, specs=None, **kwargs):
        """Initialize the DataConfig object.

        Args:
            train_dir (str): dir of tran set.
            valid_dir (str): dir of valid set.
            test_dir (str): dir of test set.
            specs (dict, optional): specs of dataset. Defaults to None.
        """
        raw_specs = specs if specs is not None else kwargs.pop('data_specs', None)
        if isinstance(raw_specs, DataSpecConfig):
            raw_specs = raw_specs.get_yaml_config()
        values = schema.validate(schema.DataConfig, dict(
            kwargs, train_dir=train_dir, valid_dir=valid_dir, test_dir=test_dir,
            data_format=data_format,
            data_specs={} if raw_specs is None else raw_specs), 'data_config')
        values.pop('specs')
        self.data_specs = DataSpecConfig(**values.pop('data_specs'))
        vars(self).update(values)

    def get_yaml_config(self):
        """Return the config in dict (yaml compatible) format.

        Returns:
            dict: config of the data in dict format.
        """
        return {
            'train_dir': self.train_dir,
            'valid_dir': self.valid_dir,
            'test_dir': self.test_dir,
            'data_format': self.data_format,
            'source': self.source,
            'tie_policy': self.tie_policy,
            'tie_resolution': self.tie_resolution,
            'tie_epsilon': self.tie_epsilon,
            'tie_order': self.tie_order,
            'tie_seed': self.tie_seed,
            'data_specs': self.data_specs.get_yaml_config(),
        }

    @staticmethod
    def parse_from_yaml_config(yaml_config):
        """Parse from the yaml to generate the config object.

        Args:
            yaml_config (dict): configs from yaml file.

        Returns:
            EasyTPP.DataConfig: Config class for data.
        """
        return DataConfig(**(yaml_config or {}))

    def copy(self):
        return DataConfig.parse_from_yaml_config(deepcopy(self.get_yaml_config()))

    def get_data_dir(self, split):
        """Get the dir of the source raw data.

        Args:
            split (str): dataset split notation, 'train', 'dev' or 'valid', 'test'.

        Returns:
            str: dir of the source raw data file.
        """
        split = split.lower()
        if split == 'train':
            return self.train_dir
        elif split in ['dev', 'valid']:
            return self.valid_dir
        else:
            return self.test_dir
