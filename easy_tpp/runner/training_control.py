"""Opt-in training recovery and validation-driven learning-rate controls."""
import copy
import math
from dataclasses import dataclass
from types import MappingProxyType
from collections.abc import Mapping

import torch
from torch.optim.lr_scheduler import ReduceLROnPlateau

from easy_tpp.config_factory.schema import plateau_options


@dataclass(frozen=True)
class Action:
    """A validation action: continue, set_lr(value), stop(reason), or restore_best."""

    kind: str = 'continue'
    value: float = None
    reason: str = None

    def __post_init__(self):
        if self.kind not in ('continue', 'set_lr', 'stop', 'restore_best'):
            raise ValueError(f'Unknown controller action: {self.kind}')
        if self.kind == 'set_lr' and (self.value is None or not math.isfinite(self.value) or self.value <= 0):
            raise ValueError('set_lr requires a positive finite value')

    @classmethod
    def set_lr(cls, value):
        return cls('set_lr', value=value)

    @classmethod
    def stop(cls, reason):
        return cls('stop', reason=reason)

    @classmethod
    def restore_best(cls):
        return cls('restore_best')


class TrainingController:
    """Override on_validation_end; snapshots contain no test data and cannot be mutated."""

    def on_validation_end(self, state):
        return Action()


def readonly_snapshot(value):
    """Freeze a detached, nested snapshot (including the report-so-far)."""
    if isinstance(value, Mapping):
        return MappingProxyType({key: readonly_snapshot(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(readonly_snapshot(item) for item in value)
    return copy.deepcopy(value)


class TrainingDiverged(FloatingPointError):
    """A detected non-finite training loss or gradient, before optimizer.step()."""

    def __init__(self, epoch, batch, reason):
        self.epoch, self.batch, self.reason = epoch, batch, reason
        super().__init__(f'Training diverged at epoch {epoch}, batch {batch}: {reason}')


def finite_training_snapshot(model, optimizer, scheduler):
    """Copy finite model/optimizer state, retaining tensor devices for restoration.

    Guard recovery deliberately leaves RNG state untouched to use fresh randomness.
    """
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


def run_lr_probe(runner, train_loader, valid_loader, options):
    """Successive halving; return the winner's consumed epochs, ready to resume.

    Rungs are cumulative epoch targets. Budget is shared across candidates;
    partial rungs give every survivor the same number of additional epochs.
    No scheduler, early stopping, checkpoint selection, or test evaluation runs
    inside the probe. A failed epoch still consumes one candidate-epoch.
    """
    import random
    import numpy as np
    from easy_tpp.config_factory.schema import lr_probe_options
    from easy_tpp.utils import RunnerPhase, logger

    options = lr_probe_options(options)
    trainer = runner.runner_config.trainer_config
    model, wrapper = runner.model, runner.model_wrapper
    optimizer = wrapper.opt
    initial = finite_training_snapshot(model, optimizer, None)
    if initial is None:
        raise ValueError('lr_probe requires a finite initial model and optimizer state')

    # Explicit loader/sampler generators need resetting too: manual_seed alone
    # only resets the default generator. Deduplicate shared generator objects.
    generators = []
    for loader in (train_loader, valid_loader):
        sampler = getattr(loader, 'sampler', None)
        batch_sampler = getattr(loader, 'batch_sampler', None)
        for owner in (loader, sampler, batch_sampler, getattr(batch_sampler, 'sampler', None)):
            generator = getattr(owner, 'generator', None)
            # Isolate shuffle/worker seeds from model RNG consumption. Keep
            # these generators for normal training with the winner's RNG state.
            if generator is None and isinstance(owner, (
                    torch.utils.data.DataLoader, torch.utils.data.RandomSampler,
                    torch.utils.data.WeightedRandomSampler)):
                generator = owner.generator = torch.Generator()
            if isinstance(generator, torch.Generator) and all(generator is not g for g in generators):
                generators.append(generator)

    def rng_state():
        return dict(torch=torch.get_rng_state(),
                    cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None,
                    python=random.getstate(), numpy=np.random.get_state(),
                    loaders=[g.get_state() for g in generators])

    def restore_rng(state):
        torch.set_rng_state(state['torch'])
        if state['cuda'] is not None:
            torch.cuda.set_rng_state_all(state['cuda'])
        random.setstate(state['python'])
        np.random.set_state(state['numpy'])
        for generator, saved in zip(generators, state['loaders']):
            generator.set_state(saved)

    def restore(state):
        state = copy.deepcopy(state)
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        optimizer.zero_grad()

    torch.manual_seed(trainer.seed)
    random.seed(trainer.seed)
    np.random.seed(trainer.seed)
    for generator in generators:
        generator.manual_seed(trainer.seed)
    seeded_rng = rng_state()
    candidates = []
    for multiplier in options['multipliers']:
        lr = trainer.learning_rate * multiplier
        if not math.isfinite(lr) or lr <= 0:
            raise ValueError('lr_probe candidate learning rates must be positive and finite')
        candidates.append(dict(multiplier=multiplier, lr=lr, scores=[], eliminated_at=None,
                               winner=False))
    report = dict(candidates=candidates, winner=None, total_probe_epochs=0)
    runner.lr_probe_report = report
    # Internal states stay out of the public report (and out of log output).
    active = [dict(report=c, state=initial, rng=seeded_rng, epochs=0,
                   score=float('-inf')) for c in candidates]
    previous_active = getattr(wrapper, '_lr_probe_active', False)
    wrapper._lr_probe_active = True
    try:
        for rung, requested in enumerate(options['rungs']):
            previous = active[0]['epochs']
            remaining = options['max_probe_epochs'] - report['total_probe_epochs']
            target = min(requested, trainer.max_epoch, previous + remaining // len(active))
            if target <= previous:
                break
            viable = []
            for candidate in active:
                restore(candidate['state'])
                restore_rng(candidate['rng'])
                for group in optimizer.param_groups:
                    group['lr'] = candidate['report']['lr']
                failed = False
                for epoch in range(previous, target):
                    report['total_probe_epochs'] += 1
                    try:
                        runner.run_one_epoch(train_loader, RunnerPhase.TRAIN, epoch=epoch)
                        score = float(runner.run_one_epoch(valid_loader, RunnerPhase.VALIDATE)['loglike'])
                        if not math.isfinite(score):
                            failed = True
                            break
                        candidate['score'] = max(candidate['score'], score)
                    except TrainingDiverged:
                        failed = True
                        break
                state = None if failed else finite_training_snapshot(model, optimizer, None)
                if state is None:
                    candidate['score'] = float('-inf')
                    candidate['report']['eliminated_at'] = rung
                else:
                    candidate.update(state=state, rng=rng_state(), epochs=target)
                    viable.append(candidate)
                candidate['report']['scores'].append(dict(rung=rung, epochs=epoch + 1,
                                                          score=candidate['score']))
            if not viable:
                restore(initial)
                restore_rng(seeded_rng)
                raise ValueError('lr_probe: all candidates diverged or had non-finite validation scores')
            viable.sort(key=lambda c: (-c['score'], c['report']['lr']))
            keep = max(1, math.ceil(options['keep_fraction'] * len(active)))
            active = viable[:keep]
            for candidate in viable[keep:]:
                candidate['report']['eliminated_at'] = rung
            if target < requested:
                break
        winner = min(active, key=lambda c: (-c['score'], c['report']['lr']))
        restore(winner['state'])
        restore_rng(winner['rng'])
        # Also applies when a budget too small for one full round skipped all rungs.
        for group in optimizer.param_groups:
            group['lr'] = winner['report']['lr']
        wrapper.learning_rate = winner['report']['lr']
        winner['report']['winner'] = True
        report['winner'] = winner['report']['multiplier']
        report['winner_epochs'] = winner['epochs']
        return winner['epochs']
    finally:
        wrapper._lr_probe_active = previous_active
        logger.info(f'Learning-rate probe: {report}')
