"""Opt-in controls stepped on validation log-likelihood, never on training loss."""
from torch.optim.lr_scheduler import ReduceLROnPlateau

from easy_tpp.config_factory.schema import plateau_options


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
