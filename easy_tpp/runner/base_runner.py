import logging
import math
from abc import abstractmethod

from easy_tpp.preprocess import TPPDataLoader
from easy_tpp.utils import Registrable, Timer, logger, get_unique_id, LogConst, get_stage, RunnerPhase


class Runner(Registrable):
    """Registrable Base Runner class.
    """

    def __init__(
            self,
            runner_config,
            unique_model_dir=False,
            **kwargs):
        """Initialize the base runner.

        Args:
            runner_config (RunnerConfig): config for the runner.
            unique_model_dir (bool, optional): whether to give unique dir to save the model. Defaults to False.
        """
        self.runner_config = runner_config
        # re-assign the model_dir
        if unique_model_dir:
            runner_config.model_dir = runner_config.base_config.specs['saved_model_dir'] + '_' + get_unique_id()

        self.save_log()

        # build data reader
        data_config = self.runner_config.data_config
        backend = self.runner_config.base_config.backend
        kwargs = self.runner_config.trainer_config.get_yaml_config()
        self._data_loader = TPPDataLoader(
            data_config=data_config,
            backend=backend,
            **kwargs
        )

        model_config = runner_config.model_config
        pretrain_dir = model_config.pretrained_model_dir
        is_training = get_stage(runner_config.base_config.stage) == RunnerPhase.TRAIN
        if not is_training and model_config.get('time_scale', None) is not None:
            self._data_loader.time_scale = model_config.get('time_scale', None)

        needs_statistics = (
            runner_config.base_config.model_id == 'IntensityFree'
            and any(model_config.get(key, None) is None for key in
                    ('mean_log_inter_time', 'std_log_inter_time'))
        )
        # A pretrained IntensityFree can supply its statistics during restoration.
        if is_training or (needs_statistics and pretrain_dir is None):
            self._compute_training_statistics()
        self.timer = Timer()

    def _compute_training_statistics(self):
        """Use the historical training calculation, only when statistics are needed."""
        runner_config = self.runner_config
        model_config_tie_head = runner_config.model_config.get('tie_head', False)
        model_config_tie_tolerance = runner_config.model_config.get('tie_tolerance', 0.0)
        mean_log_inter_time, std_log_inter_time, min_dt, max_dt = (
            self._data_loader.train_loader().dataset.get_dt_stats(
                exclude_ties=bool(model_config_tie_head),
                tie_tolerance=float(model_config_tie_tolerance)))
        runner_config.model_config.set("mean_log_inter_time", float(mean_log_inter_time))
        runner_config.model_config.set("std_log_inter_time", float(std_log_inter_time))
        runner_config.model_config.set('time_scale', getattr(self._data_loader, 'time_scale', None) or 1.0)
        if (not getattr(self._data_loader, 'rescale_time', False)
                and mean_log_inter_time > math.log(100)):
            logger.warning(
                "Inter-event times are large; consider enabling data_specs.rescale_time "
                "to improve training stability (see issue #55)."
            )

    @staticmethod
    def build_from_config(runner_config, unique_model_dir=False, **kwargs):
        """Build up the runner from runner config.

        Args:
            runner_config (RunnerConfig): config for the runner.
            unique_model_dir (bool, optional): whether to give unique dir to save the model. Defaults to False.

        Returns:
            Runner: the corresponding runner class.
        """
        runner_cls = Runner.by_name(runner_config.base_config.runner_id)
        return runner_cls(runner_config, unique_model_dir=unique_model_dir, **kwargs)

    def get_config(self):
        return self.runner_config

    def set_model_dir(self, model_dir):
        self.runner_config.base_config.specs['saved_model_dir'] = model_dir

    def get_model_dir(self):
        return self.runner_config.base_config.specs['saved_model_dir']

    def get_run_report(self):
        """Return a detached copy of the latest training report, or None before training."""
        import copy
        return copy.deepcopy(getattr(self, 'run_report', None))

    def add_controller(self, controller):
        """Register a controller for subsequent train calls, in registration order."""
        if not hasattr(self, '_controllers'):
            self._controllers = []
        self._controllers.append(controller)
        return self

    def train(
            self,
            train_loader=None,
            valid_loader=None,
            test_loader=None,
            controllers=None,
            **kwargs
    ):
        """Train the model.

        Args:
            train_loader (EasyTPP.DataLoader, optional): data loader for train set. Defaults to None.
            valid_loader (EasyTPP.DataLoader, optional): data loader for valid set. Defaults to None.
            test_loader (EasyTPP.DataLoader, optional): test loader; used only when
                trainer_config.evaluate_test_during_training is True. Defaults to None.
            controllers (optional): ordered validation controllers for this call, after
                any controllers registered with add_controller().

        Returns:
            model: _description_
        """
        # no train and valid loader from outside
        if train_loader is None and valid_loader is None:
            train_loader = self._data_loader.train_loader()
            valid_loader = self._data_loader.valid_loader()

        evaluate_test = getattr(self.runner_config.trainer_config, 'evaluate_test_during_training', False)
        if not evaluate_test:
            test_loader = None
        elif test_loader is None and self.runner_config.data_config.test_dir is not None:
            test_loader = self._data_loader.test_loader()

        logger.info(f'Data \'{self.runner_config.base_config.dataset_id}\' loaded...')

        timer = self.timer
        timer.start()
        model_id = self.runner_config.base_config.model_id
        logger.info(f'Start {model_id} training...')
        if controllers is not None:
            kwargs['controllers'] = controllers
        model = self._train_model(
            train_loader,
            valid_loader,
            test_loader=test_loader,
            **kwargs
        )
        logger.info(f'End {model_id} train! Cost time: {timer.end()}')
        return model

    def evaluate(self, valid_loader=None, split='valid', **kwargs):
        """Evaluate the model on one data split and return its metrics.

        Args:
            valid_loader (optional): a data loader to evaluate on; overrides ``split``.
            split (str): ``'valid'`` (default; also ``'dev'`` or ``'validation'``), ``'test'`` or ``'train'``.
        """
        if valid_loader is None:
            loaders = {'valid': self._data_loader.valid_loader, 'dev': self._data_loader.valid_loader,
                       'validation': self._data_loader.valid_loader, 'test': self._data_loader.test_loader,
                       'train': self._data_loader.train_loader}
            if split not in loaders:
                raise ValueError(f"split must be one of {sorted(loaders)}, not {split!r}")
            valid_loader = loaders[split]()

        logger.info(f'Data \'{self.runner_config.base_config.dataset_id}\' loaded...')

        timer = self.timer
        timer.start()
        model_id = self.runner_config.base_config.model_id
        logger.info(f'Start {model_id} evaluation...')

        metric = self._evaluate_model(
            valid_loader,
            **kwargs
        )
        logger.info(f'End {model_id} evaluation! Cost time: {timer.end()}')
        return metric

    def gen(self, gen_loader=None, **kwargs):
        if gen_loader is None:
            gen_loader = self._data_loader.test_loader()

        logger.info(f'Data \'{self.runner_config.base_config.dataset_id}\' loaded...')

        timer = self.timer
        timer.start()
        model_name = self.runner_config.base_config.model_id
        logger.info(f'Start {model_name} evaluation...')

        model = self._gen_model(
            gen_loader,
            **kwargs
        )
        logger.info(f'End {model_name} generation! Cost time: {timer.end()}')
        return model

    @abstractmethod
    def _train_model(self, train_loader, valid_loader, **kwargs):
        pass

    @abstractmethod
    def _evaluate_model(self, data_loader, **kwargs):
        pass

    @abstractmethod
    def _gen_model(self, data_loader, **kwargs):
        pass

    @abstractmethod
    def _save_model(self, model_dir, **kwargs):
        pass

    @abstractmethod
    def _load_model(self, model_dir, **kwargs):
        pass

    def save_log(self):
        """Save log to local files
        """
        log_dir = self.runner_config.base_config.specs['saved_log_dir']
        fh = logging.FileHandler(log_dir)
        fh.setFormatter(logging.Formatter(LogConst.DEFAULT_FORMAT_LONG))
        logger.addHandler(fh)
        logger.info(f'Save the log to {log_dir}')
        return

    def save(
            self,
            model_dir=None,
            **kwargs
    ):
        return self._save_model(model_dir, **kwargs)

    def run(self, **kwargs):
        """Start the runner.

        Args:
            **kwargs (dict): optional params.

        Returns:
            EasyTPP.BaseModel, dict: the results of the process.
        """
        current_stage = get_stage(self.runner_config.base_config.stage)
        if current_stage == RunnerPhase.TRAIN:
            return self.train(**kwargs)
        elif current_stage == RunnerPhase.VALIDATE:
            return self.evaluate(**kwargs)
        else:
            return self.gen(**kwargs)
