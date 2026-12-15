""" Initialize a Pytorch model wrapper that feed into Model Runner   """

import math

import torch
from torch.utils.tensorboard import SummaryWriter

from easy_tpp.model.set_marks import set_counts
from easy_tpp.utils import MetricsHelper, RunnerPhase, set_optimizer, set_device


class ModelWrapper:
    def __init__(self, model, base_config, model_config, trainer_config):
        """A wrapper class for Torch backends.

        Args:
            model (BaseModel): a TPP model.
            base_config (EasyTPP.Config): basic configs.
            model_config (EasyTPP.ModelConfig): model spec configs.
            trainer_config (EasyTPP.TrainerConfig): trainer spec configs.
        """
        self.model = model
        self.base_config = base_config
        self.model_config = model_config
        self.trainer_config = trainer_config
        self.last_grad_norm = None
        from easy_tpp.default_registers.register_metrics import RANKING_METRICS
        requested = list(getattr(trainer_config, 'metrics', None) or [])
        self.needs_prediction = any(
            MetricsHelper.is_registered_metric(name) and name not in RANKING_METRICS for name in requested)
        # ranking metrics use the ranks of the true marks (easy_tpp.model.ranking), not the predictions
        self.needs_ranks = any(name in RANKING_METRICS for name in requested)
        self._ranks = []
        self.baseline_tables = None
        self._baseline_ranks = []
        
        self.model_id = self.base_config.model_id
        # Sometimes PyTorch may not switch the active device context for all operations
        # This causes illegal memory access error
        self.device = set_device(self.trainer_config.gpu)
        if self.device.type == 'cuda':
            torch.cuda.set_device(self.device)

        self.model.to(self.device)

        if self.model_config.is_training:
            # set up optimizer
            optimizer = self.trainer_config.optimizer
            self.learning_rate = self.trainer_config.learning_rate
            self.opt = set_optimizer(optimizer, self.model.parameters(), self.learning_rate)

        # set up tensorboard
        self.train_summary_writer, self.valid_summary_writer = None, None
        if self.trainer_config.use_tfb:
            self.train_summary_writer = SummaryWriter(log_dir=self.base_config.specs['tfb_train_dir'])
            self.valid_summary_writer = SummaryWriter(log_dir=self.base_config.specs['tfb_valid_dir'])

    def pop_ranks(self):
        """Ranks of the true marks collected since the last call, concatenated per key (numpy arrays)."""
        collected, self._ranks = self._ranks, []
        keys = {key for item in collected for key in item}
        return {key: torch.cat([item[key] for item in collected if key in item]).numpy() for key in keys}

    def pop_baseline_ranks(self):
        """Collected count-predictor ranks, concatenated per predictor and key."""
        collected, self._baseline_ranks = self._baseline_ranks, []
        names = {name for item in collected for name in item}
        return {name: {key: torch.cat([item[name][key] for item in collected
                                      if key in item[name]]).numpy()
                       for key in {key for item in collected for key in item[name]}}
                for name in names}

    def restore(self, ckpt_dir):
        """Load the checkpoint to restore the model.

        Args:
            ckpt_dir (str): path for the checkpoint.
        """

        # map to this wrapper's device, so GPU checkpoints load on CPU; a checkpoint must match the configured
        # model (older IntensityFree checkpoints are completed by the model's own load hook)
        state = torch.load(ckpt_dir, map_location=self.device)
        result = self.model.load_state_dict(state, strict=False)
        if result.missing_keys or result.unexpected_keys:
            raise ValueError(
                f'checkpoint {ckpt_dir} does not match the configured {type(self.model).__name__}: '
                f'missing keys {list(result.missing_keys)}, unexpected keys {list(result.unexpected_keys)}. '
                'Check model_id and model_config (e.g. use_ln, prompt, structured_marks, set_marks); to load '
                'matching weights only, call model.load_state_dict(torch.load(path), strict=False) yourself.')

    def save(self, ckpt_dir):
        """Save the checkpoint for the model.

        Args:
            ckpt_dir (str): path for the checkpoint.
        """
        torch.save(self.model.state_dict(), ckpt_dir)

    def write_summary(self, epoch, kv_pairs, phase):
        """Write the kv_paris into the tensorboard

        Args:
            epoch (int): epoch index in the training.
            kv_pairs (dict): metrics dict.
            phase (RunnerPhase): a const that defines the stage of model runner.
        """
        if self.trainer_config.use_tfb:
            summary_writer = None
            if phase == RunnerPhase.TRAIN:
                summary_writer = self.train_summary_writer
            elif phase == RunnerPhase.VALIDATE:
                summary_writer = self.valid_summary_writer
            elif phase == RunnerPhase.PREDICT:
                pass

            if summary_writer is not None:
                for k, v in kv_pairs.items():
                    if k != 'num_events':
                        summary_writer.add_scalar(k, v, epoch)

                summary_writer.flush()
        return

    def close_summary(self):
        """Close the tensorboard summary writer.
        """
        if self.train_summary_writer is not None:
            self.train_summary_writer.close()

        if self.valid_summary_writer is not None:
            self.valid_summary_writer.close()
        return

    def run_batch(self, batch, phase, epoch=None, batch_index=None):
        """Run one batch.

        Args:
            batch (EasyTPP.BatchEncoding): preprocessed batch data that go into the model.
            phase (RunnerPhase): a const that defines the stage of model runner.
            epoch (int, optional): zero-based training epoch for error context.
            batch_index (int, optional): zero-based batch index for error context.

        Returns:
            tuple: for training and validation we return loss, prediction and labels;
            for prediction we return prediction.
        """

        if hasattr(batch, 'to'):
            batch = batch.to(self.device)
        else:
            batch = {key: value.to(self.device) if hasattr(value, 'to') else value
                     for key, value in batch.items()}
        if phase in (RunnerPhase.TRAIN, RunnerPhase.VALIDATE):
            # set mode to train
            is_training = (phase == RunnerPhase.TRAIN)
            self.model.train(is_training)

            # FullyRNN needs grad event in validation stage
            grad_flag = is_training if not self.model_id == 'FullyNN' else True
            # run model
            with torch.set_grad_enabled(grad_flag):
                loss, num_event = self.model.loglike_loss(**batch)

            # Assume we dont do prediction on train set
            label_dtime, label_type, mask = None, None, None
            label_extra = ()
            predictions = (None, None)

            # update grad
            if is_training:
                guard_enabled = (getattr(self.trainer_config, 'divergence_guard', None) is not None
                                 or getattr(self, '_lr_probe_active', False))
                self.last_grad_norm = None
                if not torch.isfinite(loss).all().item():
                    if guard_enabled:
                        from easy_tpp.runner.training_control import TrainingDiverged
                        raise TrainingDiverged(epoch, batch_index, 'non-finite training loss')
                    context = f' at epoch {epoch}' if epoch is not None else ''
                    raise FloatingPointError(
                        f'Non-finite training loss for model {self.model_id}{context}, '
                        f'batch index {batch_index}. Try lowering learning_rate '
                        f'or enabling grad_clip_norm.'
                    )
                self.opt.zero_grad()
                (loss / max(num_event, 1)).backward()
                grad_clip_norm = getattr(self.trainer_config, 'grad_clip_norm', None)
                if guard_enabled:
                    from easy_tpp.runner.training_control import TrainingDiverged
                    # Infinity measures the norm without clipping when clipping is disabled.
                    self.last_grad_norm = torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), grad_clip_norm if grad_clip_norm is not None else float('inf'),
                        error_if_nonfinite=False).item()
                    if not math.isfinite(self.last_grad_norm):
                        raise TrainingDiverged(epoch, batch_index, 'non-finite gradient norm')
                elif grad_clip_norm is not None:
                    self.last_grad_norm = torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), grad_clip_norm,
                        error_if_nonfinite=True).item()
                self.opt.step()
            else:  # by default we do not do evaluation on train set which may take a long time
                if self.needs_ranks:
                    from easy_tpp.model.ranking import rank_true_marks
                    self.model.eval()
                    self._ranks.append(rank_true_marks(self.model, batch))
                    if self.baseline_tables is not None:
                        from easy_tpp.model.baselines import baseline_ranks
                        self._baseline_ranks.append(baseline_ranks(
                            batch, self.baseline_tables, self.model.num_event_types))
                if self.model.event_sampler and self.needs_prediction:
                    self.model.eval()
                    with torch.no_grad():
                        if batch['time_delta_seqs'] is not None and batch['type_seqs'] is not None:
                            label_dtime = batch['time_delta_seqs'][:, 1:].cpu().numpy()
                            label_type = batch['type_seqs'][:, 1:].cpu().numpy()
                            if (getattr(self.model, 'structured_marks', False)
                                    and batch.get('subject_seqs') is not None
                                    and batch.get('object_seqs') is not None):
                                # predictions then end with (subject, object); see BaseModel
                                label_extra = (batch['subject_seqs'][:, 1:].cpu().numpy(),
                                               batch['object_seqs'][:, 1:].cpu().numpy())
                            group = (self.model._structured_group(batch)
                                     if getattr(self.model, 'set_marks', False) else None)
                            type_set = batch.get('type_set_seqs')
                            if type_set is None:
                                predicate = group['predicate'] if group is not None else batch.get('predicate_seqs')
                                if predicate is not None and predicate.dim() == 3:
                                    type_set = predicate
                            if (getattr(self.model, 'set_marks', False) and type_set is not None
                                    and batch.get('set_mask') is not None):
                                # predictions then end with the predicted counts per mark; see BaseModel
                                label_extra = (set_counts(type_set[:, 1:], batch['set_mask'][:, 1:],
                                                          self.model.num_event_types).cpu().numpy(),)
                                if group is not None:
                                    # groups of structured events: true (mark, subject, object) elements first
                                    elements = torch.stack([type_set[:, 1:], group['subject'][:, 1:],
                                                            group['object'][:, 1:]], dim=-1)
                                    elements = elements.masked_fill(~batch['set_mask'][:, 1:, :, None].bool(), -1)
                                    label_extra = (elements.cpu().numpy(),) + label_extra
                        if batch['seq_non_pad_mask'] is not None:
                            non_pad = batch['seq_non_pad_mask'].bool()
                            # A target needs a real preceding event to predict it.
                            mask = (non_pad[:, :-1] & non_pad[:, 1:]).cpu().numpy()
                            if batch.get('score_mask') is not None:
                                mask &= batch['score_mask'][:, 1:].bool().cpu().numpy()
                        predictions = tuple(value.detach().cpu().numpy() for value in
                                            self.model.predict_one_step_at_every_event(**batch))
            return loss.item(), num_event, predictions, (label_dtime, label_type) + label_extra, (mask,)
        else:
            self.model.eval()
            with torch.no_grad():
                # set-valued marks append predicted and label group counts (not scored here)
                pred_dtime, pred_type, label_dtime, label_type = \
                    self.model.predict_multi_step_since_last_event(**batch)[:4]
            pred_dtime = pred_dtime.detach().cpu().numpy()
            pred_type = pred_type.detach().cpu().numpy()
            label_dtime = label_dtime.detach().cpu().numpy()
            label_type = label_type.detach().cpu().numpy()
            return (pred_dtime, pred_type), (label_dtime, label_type)


TorchModelWrapper = ModelWrapper
