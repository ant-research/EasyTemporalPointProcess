from collections import OrderedDict
import copy
import json
import math
import random
from contextlib import contextmanager
import time
from pathlib import Path

import numpy as np

from easy_tpp.runner.base_runner import Runner
from easy_tpp.utils import RunnerPhase, logger, MetricsHelper, MetricsTracker, concat_element, save_pickle
from easy_tpp.utils.const import Backend, PredOutputIndex
from easy_tpp.utils.metrics import compute_baseline_stats



@contextmanager
def _preserve_test_rng():
    """Isolate optional test evaluation from subsequent training/validation randomness."""
    import torch
    cpu = torch.get_rng_state()
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    numpy_state, python_state = np.random.get_state(), random.getstate()
    try:
        yield
    finally:
        torch.set_rng_state(cpu)
        if cuda is not None:
            torch.cuda.set_rng_state_all(cuda)
        np.random.set_state(numpy_state)
        random.setstate(python_state)


def input_time_scale(data_loader):
    """The scale the data loader divided event times by, or None when times are not rescaled."""
    scale = getattr(data_loader, 'time_scale', None)
    if data_loader is None or not getattr(data_loader, 'rescale_time', False) or scale is None or scale == 1:
        return None
    return float(scale)


def ensure_model_context(runner):
    """Initialize context-dependent models from the training split only."""
    model = getattr(runner, 'model', None)
    set_context = getattr(model, 'set_context', None)
    data_loader = getattr(runner, '_data_loader', None)
    if callable(set_context) and getattr(model, 'context_times', None) is None and data_loader is not None:
        set_context(data_loader.train_loader().dataset)
        logger.info('Initialized model context from the training split')


def _runner_model(runner):
    model = getattr(runner, 'model', None)
    if model is None:
        model = getattr(getattr(runner, 'model_wrapper', None), 'model', None)
    return model


def _ensure_field_statistics(runner, loader):
    model = _runner_model(runner)
    if (model is None or not getattr(model, 'event_fields', None)
            or bool(getattr(model, 'field_stats_ready', False))):
        return
    from easy_tpp.model.flextpp import compute_field_statistics
    model.set_field_statistics(compute_field_statistics(
        loader, model.event_fields, model.pad_token_id))


@Runner.register(name='std_tpp')
class TPPRunner(Runner):
    """Standard TPP runner
    """

    def __init__(self, runner_config, unique_model_dir=False, **kwargs):
        super(TPPRunner, self).__init__(runner_config, unique_model_dir, **kwargs)

        self.metrics_tracker = MetricsTracker()
        if self.runner_config.trainer_config.metrics is not None:
            self.metric_functions = self.runner_config.get_metric_functions()

        self._init_model()

        pretrain_dir = self.runner_config.model_config.pretrained_model_dir
        if pretrain_dir is not None:
            self._load_model(pretrain_dir)

    def _init_model(self):
        """Initialize the model.
        """
        self.use_torch = self.runner_config.base_config.backend == Backend.Torch

        if self.use_torch:
            from easy_tpp.utils import set_seed
            from easy_tpp.model.basemodel import BaseModel
            from easy_tpp.model_wrapper import ModelWrapper
            from easy_tpp.utils import count_model_params
            set_seed(self.runner_config.trainer_config.seed)

            self.model = BaseModel.generate_model_from_config(model_config=self.runner_config.model_config)
            self.model_wrapper = ModelWrapper(self.model,
                                                   self.runner_config.base_config,
                                                   self.runner_config.model_config,
                                                   self.runner_config.trainer_config)
            num_params = count_model_params(self.model)

        else:
            from easy_tpp.utils.tf_utils import set_seed
            from easy_tpp.model.tf_model.tf_basemodel import TfBaseModel
            from easy_tpp.tf_wrapper import TfModelWrapper
            from easy_tpp.utils.tf_utils import count_model_params
            set_seed(self.runner_config.trainer_config.seed)

            self.model = TfBaseModel.generate_model_from_config(model_config=self.runner_config.model_config)
            self.model_wrapper = TfModelWrapper(self.model,
                                                self.runner_config.base_config,
                                                self.runner_config.model_config,
                                                self.runner_config.trainer_config)
            num_params = count_model_params()

        info_msg = f'Num of model parameters {num_params}'
        logger.info(info_msg)

    def _save_model(self, model_dir, **kwargs):
        """Save the model.

        Args:
            model_dir (str): the dir for model to save.
        """
        if model_dir is None:
            model_dir = self.runner_config.base_config.specs['saved_model_dir']
        self.model_wrapper.save(model_dir)
        time_scale = getattr(self._data_loader, 'time_scale', None) or 1.0
        with open(str(model_dir) + '.preprocessing.json', 'w') as stream:
            json.dump({'time_scale': time_scale}, stream)
        logger.info(f'Save model to {model_dir}')
        return

    def _load_model(self, model_dir, **kwargs):
        """Load the model from the dir.

        Args:
            model_dir (str): the dir for model to load.
        """
        self.model_wrapper.restore(model_dir)
        model_config = self.runner_config.model_config
        metadata_path = Path(str(model_dir) + '.preprocessing.json')
        if metadata_path.exists():
            with metadata_path.open() as stream:
                time_scale = json.load(stream)['time_scale']
            self._data_loader.time_scale = time_scale
            model_config.set('time_scale', time_scale)
            self.model.time_scale = time_scale
        missing_stats = getattr(self.model, '_missing_inter_time_stats', ())
        if any(model_config.get(name, None) is None for name in missing_stats):
            self._compute_training_statistics()
            for name in missing_stats:
                getattr(self.model, name).fill_(model_config.get(name, None))
        logger.info(f'Load model from {model_dir}')
        return

    def _train_model(self, train_loader, valid_loader, **kwargs):
        """Train the model.

        Divergence-guard recovery retains RNG state to resume with fresh randomness.

        Args:
            train_loader (EasyTPP.DataLoader): data loader for the train set.
            valid_loader (EasyTPP.DataLoader): data loader for the valid set.
        """
        from easy_tpp.runner.run_report import new_report, json_value, write_report
        selection_metric = getattr(self.runner_config.trainer_config, 'selection_metric', 'loglike')
        maximize = True
        if selection_metric != 'loglike':
            # Ensure built-in registrations are loaded before consulting the registry.
            from easy_tpp.default_registers import register_metrics  # noqa: F401
            if not MetricsHelper.is_registered_metric(selection_metric):
                raise ValueError(f'trainer_config.selection_metric {selection_metric!r} is not registered; '
                                 f'registered metrics: {MetricsHelper.get_registered_metric_names()}')
            maximize = MetricsHelper.get_metric_direction(selection_metric) == MetricsHelper.MAXIMIZE
        initial_best = float('-inf') if maximize else float('inf')
        started = time.monotonic()
        self.run_report = report = new_report(self)
        if selection_metric != 'loglike':
            report.update(selection_metric=selection_metric, best_valid_selection=None)
        controllers = list(getattr(self, '_controllers', ())) + list(kwargs.get('controllers') or ())
        if controllers and not getattr(self, 'use_torch', True):
            raise ValueError('training controllers require the torch backend')
        controller_best = None
        _ensure_field_statistics(self, train_loader)
        start_epoch = 0
        probe_options = getattr(self.runner_config.trainer_config, 'lr_probe', None)
        if probe_options is not None:
            if not getattr(self, 'use_torch', True):
                raise ValueError('trainer_config.lr_probe requires the torch backend')
            ensure_model_context(self)
            from easy_tpp.runner.training_control import run_lr_probe
            start_epoch = run_lr_probe(self, train_loader, valid_loader, probe_options)
            self._save_model(self.runner_config.base_config.specs['saved_model_dir'])
        test_loader = (kwargs.get('test_loader') if getattr(
            self.runner_config.trainer_config, 'evaluate_test_during_training', False) else None)
        patience = getattr(self.runner_config.trainer_config, 'early_stopping_patience', None)
        unit = getattr(self.runner_config.trainer_config, 'early_stopping_unit', 'validations')
        validations_without_improvement = 0
        last_improvement_epoch = start_epoch - 1
        restore_best = getattr(self.runner_config.trainer_config, 'restore_best', True)
        best_state, best_epoch = None, None
        scheduler = None
        scheduler_options = getattr(self.runner_config.trainer_config, 'lr_scheduler', None)
        grace_remaining = 0
        if scheduler_options is not None:
            if not getattr(self, 'use_torch', True):
                raise ValueError('trainer_config.lr_scheduler requires the torch backend')
            from easy_tpp.runner.training_control import PlateauScheduler
            scheduler = PlateauScheduler(self.model_wrapper.opt, scheduler_options)
            self.lr_history = []
            lr_grace = getattr(self.runner_config.trainer_config, 'early_stopping_lr_grace', 5)
        guard = getattr(self.runner_config.trainer_config, 'divergence_guard', None)
        if guard is not None:
            if not getattr(self, 'use_torch', True):
                raise ValueError('trainer_config.divergence_guard requires the torch backend')
            from easy_tpp.config_factory.schema import divergence_options
            from easy_tpp.runner.training_control import TrainingDiverged, finite_training_snapshot
            guard = divergence_options(guard)
            self.divergence_events = []

            def snapshot(epoch):
                state = finite_training_snapshot(self.model, self.model_wrapper.opt, scheduler)
                if state is not None:
                    state.update(epoch=epoch, stalled=validations_without_improvement,
                                 last_improvement=last_improvement_epoch, grace=grace_remaining)
                return state

            recovery_state = snapshot(start_epoch - 1)
            if recovery_state is None:
                raise ValueError('divergence_guard requires a finite initial training state')
        report['epochs_run'] = start_epoch
        for i in range(start_epoch, self.runner_config.trainer_config.max_epoch):
            report['epochs_run'] = i + 1
            if guard is None:
                train_metrics = self.run_one_epoch(train_loader, RunnerPhase.TRAIN, epoch=i)
            else:
                try:
                    train_metrics = self.run_one_epoch(train_loader, RunnerPhase.TRAIN, epoch=i)
                except TrainingDiverged as error:
                    if len(self.divergence_events) >= guard['max_retries']:
                        error.args = (f'{error}; divergence_guard max_retries={guard["max_retries"]} exhausted',)
                        raise
                    # load_state_dict can retain tensor references: never expose the saved snapshot.
                    current_lrs = [group['lr'] for group in self.model_wrapper.opt.param_groups]
                    state = copy.deepcopy(recovery_state)
                    self.model.load_state_dict(state['model'])
                    self.model_wrapper.opt.load_state_dict(state['optimizer'])
                    self.model_wrapper.opt.zero_grad()
                    if scheduler is not None:
                        scheduler.scheduler.load_state_dict(state['scheduler'])
                    lrs = []
                    for index, group in enumerate(self.model_wrapper.opt.param_groups):
                        floor = scheduler.scheduler.min_lrs[index] if scheduler is not None else 0.
                        group['lr'] = max(floor, min(current_lrs[index], group['lr']) * guard['lr_factor'])
                        lrs.append(group['lr'])
                    # Discard patience/grace consumed since the snapshot. Absolute epochs still advance.
                    validations_without_improvement = state['stalled']
                    last_improvement_epoch = state['last_improvement'] + i - state['epoch']
                    grace_remaining = state['grace']
                    event = dict(epoch=error.epoch, batch=error.batch, reason=error.reason,
                                 restored_from_epoch=state['epoch'],
                                 new_lr=lrs[0] if len(lrs) == 1 else lrs)
                    self.divergence_events.append(event)
                    logger.info(f'Divergence guard recovery: {event}')
                    continue

            message = f"[ Epoch {i} (train) ]: train " + MetricsHelper.metrics_dict_to_str(train_metrics)
            logger.info(message)

            self.model_wrapper.write_summary(i, train_metrics, RunnerPhase.TRAIN)

            # evaluate model
            if i % self.runner_config.trainer_config.valid_freq == 0:
                valid_metrics = self.run_one_epoch(valid_loader, RunnerPhase.VALIDATE)

                self.model_wrapper.write_summary(i, valid_metrics, RunnerPhase.VALIDATE)

                message = f"[ Epoch {i} (valid) ]:  valid " + MetricsHelper.metrics_dict_to_str(valid_metrics)
                grace_active = False
                if scheduler is not None:
                    reduced, lrs = scheduler.step(valid_metrics['loglike'])
                    lr = lrs[0] if len(lrs) == 1 else lrs
                    self.lr_history.append((i, lr))
                    message += f', lr={lr}'
                    if reduced:
                        grace_remaining = lr_grace
                        logger.info(f'Learning rate reduced at epoch {i}: lr={lr}')
                    # Protect this reduction check and the next lr_grace validations.
                    grace_active = reduced or grace_remaining > 0
                    if not reduced and grace_remaining > 0:
                        grace_remaining -= 1
                logger.info(message)

                candidate = None
                selection_value = valid_metrics.get(selection_metric)
                current_best = self.metrics_tracker.current_best.get(selection_metric, initial_best)
                selection_improved = (selection_value is not None and math.isfinite(selection_value)
                                      and (selection_value > current_best if maximize
                                           else selection_value < current_best))
                if (guard is not None and math.isfinite(valid_metrics['loglike'])
                        and selection_improved):
                    candidate = snapshot(i)
                # Keep the default tracker call compatible with existing integrations.
                updated = ((guard is None or candidate is not None)
                           and self.metrics_tracker.update_best(
                               selection_metric, selection_value, i,
                               **({} if selection_metric == 'loglike' else {'maximize': maximize})))
                validations_without_improvement = 0 if updated else validations_without_improvement + 1

                message_valid = "current best {} on valid set is {:.4f} (updated at epoch-{})".format(
                    selection_metric, self.metrics_tracker.current_best.get(selection_metric, initial_best),
                    self.metrics_tracker.episode_best)

                if updated:
                    last_improvement_epoch = i
                    message_valid += f", best updated at this epoch"
                    self._save_model(self.runner_config.base_config.specs['saved_model_dir'])
                    if restore_best:
                        best_state, best_epoch = copy.deepcopy(self.model.state_dict()), i
                    if controllers:
                        optimizer = getattr(self.model_wrapper, 'opt', None)
                        controller_best = dict(model=copy.deepcopy(self.model.state_dict()),
                                               optimizer=copy.deepcopy(optimizer.state_dict())
                                               if optimizer is not None else None,
                                               scheduler=copy.deepcopy(scheduler.scheduler.state_dict())
                                               if scheduler is not None else None,
                                               epoch=i, stalled=validations_without_improvement,
                                               last_improvement=last_improvement_epoch, grace=grace_remaining)
                    if guard is not None:
                        candidate.update(stalled=validations_without_improvement,
                                         last_improvement=last_improvement_epoch, grace=grace_remaining)
                        recovery_state = candidate

                record = dict(epoch=i, train=json_value(train_metrics), valid=json_value(valid_metrics))
                if scheduler is not None:
                    record['lr'] = json_value(lr)
                report['records'].append(record)
                if updated:
                    report.update(best_epoch=i, best_valid_loglike=json_value(valid_metrics['loglike']))
                    if selection_metric != 'loglike':
                        report['best_valid_selection'] = json_value(selection_value)

                report['wall_time'] = time.monotonic() - started
                if scheduler is not None:
                    report['lr_history'] = json_value(self.lr_history)
                controller_stop = False
                if controllers:
                    from dataclasses import asdict
                    from easy_tpp.runner.training_control import Action, readonly_snapshot
                    optimizer = getattr(self.model_wrapper, 'opt', None)
                    for controller in controllers:
                        # Keep train/validation curves, excluding test observations and probe internals.
                        view = copy.deepcopy(report)
                        view.pop('test_during_training', None)
                        for name in ('lr_probe_report', 'divergence_events'):
                            view.pop(name, None)
                        lrs = [g['lr'] for g in optimizer.param_groups] if optimizer is not None else []
                        state = readonly_snapshot(dict(epoch=i, validation_metrics=json_value(valid_metrics),
                                                       best_epoch=report['best_epoch'],
                                                       best_valid_loglike=report['best_valid_loglike'],
                                                       lr=lrs[0] if len(lrs) == 1 else lrs,
                                                       report=view))
                        action = controller.on_validation_end(state)
                        if not isinstance(action, Action):
                            raise TypeError('on_validation_end must return an Action')
                        if action.kind == 'continue':
                            continue
                        event = dict(epoch=i, controller=type(controller).__name__, **asdict(action))
                        if action.kind == 'set_lr':
                            if optimizer is None:
                                raise ValueError('set_lr requires an optimizer')
                            for group in optimizer.param_groups:
                                group['lr'] = action.value
                        elif action.kind == 'restore_best':
                            event['restored'] = controller_best is not None
                            if controller_best is not None:
                                self.model.load_state_dict(copy.deepcopy(controller_best['model']))
                                if optimizer is not None and controller_best['optimizer'] is not None:
                                    optimizer.load_state_dict(copy.deepcopy(controller_best['optimizer']))
                                if scheduler is not None:
                                    scheduler.scheduler.load_state_dict(copy.deepcopy(controller_best['scheduler']))
                                validations_without_improvement = controller_best['stalled']
                                last_improvement_epoch = (controller_best['last_improvement']
                                                          + i - controller_best['epoch'])
                                grace_remaining = controller_best['grace']
                                grace_active = grace_remaining > 0
                        elif action.kind == 'stop':
                            controller_stop = True
                            report['stop_reason'] = 'controller'
                        report['controller_actions'].append(json_value(event))
                        if controller_stop:
                            break

                if test_loader is not None:
                    with _preserve_test_rng():
                        test_metrics = self.run_one_epoch(test_loader, RunnerPhase.VALIDATE)
                    report.setdefault('test_during_training', []).append(
                        dict(epoch=i, metrics=json_value(test_metrics)))

                    message = f"[ Epoch {i} (test) ]: test " + MetricsHelper.metrics_dict_to_str(test_metrics)
                    logger.info(message)

                logger.info(message_valid)
                if controller_stop:
                    break
                if unit == 'epochs':
                    stalled = i - last_improvement_epoch
                else:
                    stalled = validations_without_improvement
                if patience is not None and stalled >= patience and not updated and not grace_active:
                    logger.info(
                        f"Early stopping at epoch {i}: validation {selection_metric} has not improved "
                        f"for {validations_without_improvement} consecutive validations "
                        f"({i - last_improvement_epoch} epochs since the last improvement; "
                        f"patience {patience} {unit})."
                    )
                    report['stop_reason'] = 'early_stopping'
                    break

        self.model_wrapper.close_summary()
        if best_state is not None:
            # the saved checkpoint and the model in memory are then the same model
            self.model.load_state_dict(best_state)
            logger.info(f'Restored the weights of the best validation epoch ({best_epoch}).')

        for name, enabled in (('lr_history', scheduler_options is not None),
                              ('divergence_events', guard is not None),
                              ('lr_probe_report', probe_options is not None)):
            if enabled:
                report[name] = json_value(getattr(self, name))
        report['wall_time'] = time.monotonic() - started
        write_report(self)
        return

    def _evaluate_model(self, data_loader, **kwargs):
        """Evaluate the model on the valid dataset.

        Args:
            data_loader (EasyTPP.DataLoader): data loader for the valid set

        Returns:
            dict: metrics dict.
        """

        report_baselines = bool(getattr(self.runner_config.trainer_config, 'report_baselines', False))
        eval_metrics = self.run_one_epoch(data_loader, RunnerPhase.VALIDATE, with_baselines=report_baselines)
        baselines = eval_metrics.pop('baselines', None)

        self.model_wrapper.write_summary(0, eval_metrics, RunnerPhase.VALIDATE)

        self.model_wrapper.close_summary()

        message = f"Evaluation result: " + MetricsHelper.metrics_dict_to_str(eval_metrics)

        logger.info(message)
        if baselines is not None:
            eval_metrics['baselines'] = baselines
            for name, values in baselines.items():
                logger.info(f"Baseline {name}: " + MetricsHelper.metrics_dict_to_str(values))

        return eval_metrics

    def _gen_model(self, data_loader, **kwargs):
        """Generation of the TPP, one-step and multi-step are both supported.
        """

        test_result = self.run_one_epoch(data_loader, RunnerPhase.PREDICT)

        # For the moment we save it to a pkl

        message = f'Save the prediction to pickle file pred.pkl'

        logger.info(message)

        save_pickle('pred.pkl', test_result)

        return

    def _training_baseline_stats(self):
        """Baseline constants from the training split only, in original units; cached."""
        if getattr(self, '_baseline_stats', None) is None:
            dataset = self._data_loader.train_loader().dataset
            stats = compute_baseline_stats(dataset.time_delta_seqs, dataset.type_seqs)
            if getattr(self._data_loader, 'rescale_time', False) \
                    and getattr(self._data_loader, 'time_scale', None) is not None:
                for key in ('mean_dtime', 'median_dtime'):
                    stats[key] *= self._data_loader.time_scale
            self._baseline_stats = stats
        return self._baseline_stats

    def _training_count_tables(self):
        """Cached tables from the training loader, using the model's vocabularies."""
        if getattr(self, '_count_tables', None) is None:
            from easy_tpp.model.baselines import build_count_tables
            heads = getattr(self.model, 'structured_heads', None)
            self._count_tables = build_count_tables(
                self._data_loader.train_loader(), self.model.num_event_types,
                getattr(heads, 'num_subjects', None), getattr(heads, 'num_objects', None),
                getattr(heads, 'num_predicates', None))
        return self._count_tables

    def _baseline_metrics(self, epoch_label, epoch_mask):
        """Score constant training-split predictors with the configured metrics at the same positions."""
        if getattr(self, 'metric_functions', None) is None:
            return {}
        stats = self._training_baseline_stats()
        time_label = epoch_label[PredOutputIndex.TimePredIndex]
        type_label = epoch_label[PredOutputIndex.TypePredIndex]
        constants = {
            'train_mean': (stats['mean_dtime'], None),
            'train_median': (stats['median_dtime'], None),
            'train_mode_type': (None, stats['mode_type']),
        }
        result = {}
        for name, (dtime, mark) in constants.items():
            if dtime is None and mark is None:
                continue
            # A finite placeholder time for the type baseline: NaN marks a terminated stream.
            preds = [np.full(np.shape(time_label), stats['mean_dtime'] if dtime is None else dtime),
                     np.full(np.shape(type_label), -1 if mark is None else mark)]
            scores = self.metric_functions(preds, epoch_label, seq_mask=epoch_mask)
            keep = ('acc',) if dtime is None else ('rmse', 'mae', 'medae')
            scores = {key: value for key, value in scores.items() if key in keep}
            if scores:
                result[name] = scores
        return result

    def _ensure_model_context(self):
        """Initialize context-dependent models from the training split only."""
        ensure_model_context(self)

    def run_one_epoch(self, data_loader, phase, epoch=None, with_baselines=False):
        """Run one complete epoch.

        Args:
            data_loader: data loader object defined in model runner
            phase: enum, [train, dev, test]
            epoch: optional zero-based training epoch for error context

        Returns:
            a dict of metrics
        """
        ensure_model_context(self)
        model = _runner_model(self)
        if phase == RunnerPhase.TRAIN:
            _ensure_field_statistics(self, data_loader)
        total_base_loss = 0.
        total_loss = 0
        total_num_event = 0
        epoch_label = []
        epoch_pred = []
        epoch_mask = []
        pad_index = self.runner_config.data_config.data_specs.pad_token_id
        metrics_dict = OrderedDict()
        track_grad_norm = (
            phase == RunnerPhase.TRAIN and self.use_torch
            and getattr(self.runner_config.trainer_config, 'grad_clip_norm', None) is not None
        )
        grad_norm_max = 0.0
        count_baselines = with_baselines and self.use_torch and phase == RunnerPhase.VALIDATE
        set_baselines = {}
        set_truth = []
        requested = []
        set_names = []
        try:
            if count_baselines:
                self.model_wrapper.baseline_tables = self._training_count_tables()
                requested = getattr(self.runner_config.trainer_config, 'metrics', None) or []
                set_names = [name for name in requested if name in ('set_f1', 'set_jaccard', 'set_exact')]
            if phase in [RunnerPhase.TRAIN, RunnerPhase.VALIDATE]:
                for batch_index, batch in enumerate(data_loader):
                    if count_baselines and set_names:
                        from easy_tpp.model.baselines import baseline_set_predictions, _positions, _groups
                        tables = self.model_wrapper.baseline_tables
                        ntypes = self.model.num_event_types
                        predictions = baseline_set_predictions(batch, tables, ntypes)
                        if predictions:
                            b, valid = _positions(batch, ntypes)
                            counts, _ = _groups(b, ntypes)
                            keep = valid & counts[:, 1:].sum(-1).gt(0)
                            set_truth.append(counts[:, 1:][keep].numpy())
                            for name, counts in predictions.items():
                                set_baselines.setdefault(name, []).append(counts[0].numpy())
                    batch_context = (
                        {'epoch': epoch, 'batch_index': batch_index}
                        if phase == RunnerPhase.TRAIN and self.use_torch else {}
                    )
                    batch_loss, batch_num_event, batch_pred, batch_label, batch_mask = \
                        self.model_wrapper.run_batch(batch, phase=phase, **batch_context)

                    if track_grad_norm:
                        grad_norm_max = max(grad_norm_max, self.model_wrapper.last_grad_norm)

                    loss_parts = getattr(model, 'last_loss_parts', None)
                    if getattr(model, 'event_fields', None) and loss_parts is not None:
                        total_base_loss += loss_parts.get('base', 0.)
                    total_loss += batch_loss
                    total_num_event += batch_num_event
                    epoch_pred.append(batch_pred)
                    epoch_label.append(batch_label)
                    epoch_mask.append(batch_mask)

                # A time split can observe survival without any scored events;
                # per-event likelihood is undefined for such an entire epoch.
                avg_loss = total_loss / total_num_event if total_num_event else float('nan')

                loglike = -avg_loss
                time_scale = input_time_scale(getattr(self, '_data_loader', None))
                if time_scale is not None:
                    # the model saw times divided by time_scale: a density per rescaled unit is time_scale times the
                    # density per original unit, so report the log-likelihood per event in original units (#232)
                    metrics_dict['loglike_rescaled'] = loglike
                    loglike = loglike - math.log(time_scale)
                metrics_dict.update({'loglike': loglike, 'num_events': total_num_event})
                if (getattr(model, 'event_fields', None)
                        and getattr(model, 'last_loss_parts', None) is not None):
                    base = -total_base_loss / total_num_event if total_num_event else float('nan')
                    metrics_dict['loglike_time_type'] = base - (math.log(time_scale) if time_scale is not None else 0.)
                if track_grad_norm:
                    metrics_dict['grad_norm_max'] = grad_norm_max
                    logger.info(f'[ Epoch {epoch} (train) ]: grad_norm_max={grad_norm_max:.6g} (before clipping)')

            else:
                for batch in data_loader:
                    batch_pred, batch_label = self.model_wrapper.run_batch(batch, phase=phase)
                    epoch_pred.append(batch_pred)
                    epoch_label.append(batch_label)

            # we need to improve the code here
            # classify batch_output to list
            pred_exists, label_exists = False, False
            if epoch_pred[0][0] is not None:
                epoch_pred = concat_element(epoch_pred, pad_index)
                pred_exists = True
            if len(epoch_label) > 0 and epoch_label[0][0] is not None:
                epoch_label = concat_element(epoch_label, pad_index)
                label_exists = True
                if len(epoch_mask):
                    epoch_mask = concat_element(epoch_mask, False)[0]  # retrieve the first element of concat array
                    epoch_mask = epoch_mask.astype(bool)

            data_loader_rescales_time = (
                hasattr(self, '_data_loader')
                and getattr(self._data_loader, 'rescale_time', False)
                and getattr(self._data_loader, 'time_scale', None) is not None
            )
            if pred_exists and label_exists and data_loader_rescales_time:
                time_scale = self._data_loader.time_scale
                epoch_pred[PredOutputIndex.TimePredIndex] = \
                    epoch_pred[PredOutputIndex.TimePredIndex] * time_scale
                # Structured marks append (subject, object), set marks the predicted counts, to predictions and labels.
                n_struct = len(epoch_label) - 2
                if len(epoch_pred) - n_struct > 2:
                    # Optional quadrature median is another interval prediction.
                    epoch_pred[2] = epoch_pred[2] * time_scale
                epoch_label[PredOutputIndex.TimePredIndex] = \
                    epoch_label[PredOutputIndex.TimePredIndex] * time_scale

            pop_ranks = getattr(self.model_wrapper, 'pop_ranks', None)
            ranks = pop_ranks() if pop_ranks is not None and phase == RunnerPhase.VALIDATE else {}
            if pred_exists and label_exists:
                metrics_dict.update(self.metric_functions(epoch_pred, epoch_label, seq_mask=epoch_mask, ranks=ranks))
            elif ranks:
                # only ranking metrics were requested: no predictions are made
                from easy_tpp.default_registers.register_metrics import RANKING_METRICS
                names = [name for name in self.runner_config.trainer_config.metrics if name in RANKING_METRICS]
                metrics_dict.update(MetricsHelper.get_metrics_callback_from_names(names)(None, None, ranks=ranks))
            if with_baselines and label_exists:
                # constant training-split predictors scored at the same positions as the model (#233)
                metrics_dict['baselines'] = self._baseline_metrics(epoch_label, epoch_mask)
            if count_baselines:
                pop_baselines = getattr(self.model_wrapper, 'pop_baseline_ranks', None)
                baseline_ranks = pop_baselines() if pop_baselines is not None else {}
                if count_baselines:
                    from easy_tpp.default_registers.register_metrics import RANKING_METRICS
                    names = [name for name in requested if name in RANKING_METRICS]
                    callback = MetricsHelper.get_metrics_callback_from_names(names)
                    for name, ranks in baseline_ranks.items():
                        scores = callback(None, None, ranks=ranks)
                        if scores:
                            metrics_dict.setdefault('baselines', {})[name] = scores
                    if set_truth:
                        callback = MetricsHelper.get_metrics_callback_from_names(set_names)
                        labels = (None, None, np.concatenate(set_truth)[None])
                        for name, counts in set_baselines.items():
                            preds = (None, None, np.concatenate(counts)[None])
                            metrics_dict.setdefault('baselines', {})[name] = callback(preds, labels)

            if phase == RunnerPhase.PREDICT:
                metrics_dict.update({'pred': epoch_pred, 'label': epoch_label})

            return metrics_dict
        finally:
            if count_baselines:
                self.model_wrapper.baseline_tables = None
