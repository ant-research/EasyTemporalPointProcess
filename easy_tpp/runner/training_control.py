"""Opt-in training recovery and validation-driven learning-rate controls."""
import copy
import math

import torch
from torch.optim.lr_scheduler import ReduceLROnPlateau

from easy_tpp.config_factory.schema import plateau_options


class TrainingDiverged(FloatingPointError):
    """A detected non-finite training loss or gradient, before optimizer.step()."""

    def __init__(self, epoch, batch, reason):
        self.epoch, self.batch, self.reason = epoch, batch, reason
        super().__init__(f'Training diverged at epoch {epoch}, batch {batch}: {reason}')


def finite_training_snapshot(model, optimizer, scheduler):
    """Copy finite model/optimizer state, retaining tensor devices for restoration."""
    state = dict(model=model.state_dict(), optimizer=optimizer.state_dict())

    def finite(value):
        if isinstance(value, torch.Tensor):
            return torch.isfinite(value).all().item()
        if isinstance(value, dict):
            return all(finite(item) for item in value.values())
        if isinstance(value, (list, tuple)):
            return all(finite(item) for item in value)
        if isinstance(value, float):
            return math.isfinite(value)
        return True

    if not finite(state):
        return None
    if scheduler is not None:
        state['scheduler'] = scheduler.scheduler.state_dict()
    return copy.deepcopy(state)


class PlateauScheduler:
    """Maximise validation log-likelihood and report actual LR reductions."""

    def __init__(self, optimizer, options):
        options = plateau_options(options)
        options.pop('name')
        self.optimizer = optimizer
        self.scheduler = ReduceLROnPlateau(optimizer, mode='max', **options)

    @property
    def lrs(self):
        return [group['lr'] for group in self.optimizer.param_groups]

    def step(self, loglike):
        previous = self.lrs
        self.scheduler.step(loglike)
        current = self.lrs
        return any(new < old for old, new in zip(previous, current)), current
