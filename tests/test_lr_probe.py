"""Offline CPU tests for the opt-in learning-rate probe (no external data)."""
import copy
from types import SimpleNamespace
from unittest.mock import Mock, patch

from omegaconf import OmegaConf
import pytest
import torch
from torch.utils.data import DataLoader

from easy_tpp.config_factory.model_config import TrainerConfig
from easy_tpp.config_factory.schema import lr_probe_options
from easy_tpp.model_wrapper import ModelWrapper
from easy_tpp.runner.base_runner import Runner
from easy_tpp.runner.tpp_runner import TPPRunner
from easy_tpp.runner.training_control import (
    PlateauScheduler, TrainingDiverged, finite_training_snapshot,
)
from easy_tpp.utils import RunnerPhase


def test_config_defaults_and_roundtrip():
    assert TrainerConfig().lr_probe is None
    assert lr_probe_options({}) == dict(multipliers=[1., 3., 10.], rungs=[3, 9],
                                        keep_fraction=0.5, max_probe_epochs=21)
    for options in ({}, dict(multipliers=[1., 2.], rungs=[1, 2], max_probe_epochs=2)):
        config = TrainerConfig(lr_probe=options)
        yaml = OmegaConf.to_yaml(OmegaConf.create(config.get_yaml_config()))
        parsed = TrainerConfig.parse_from_yaml_config(OmegaConf.create(yaml))
        assert parsed.get_yaml_config() == config.get_yaml_config()
        assert parsed.copy().get_yaml_config() == config.get_yaml_config()


@pytest.mark.parametrize('key,value', [
    ('multipliers', []), ('multipliers', [2.]), ('multipliers', [1., 0.]),
    ('multipliers', [1., -2.]), ('multipliers', [1., float('nan')]),
    ('multipliers', [1., float('inf')]), ('multipliers', [True]),
    ('multipliers', [1., '3']), ('multipliers', '1,3'),
    ('rungs', []), ('rungs', [0]), ('rungs', [2, 1]), ('rungs', [1, 1]),
    ('rungs', [1.5]), ('rungs', [True]), ('rungs', None),
    ('keep_fraction', 0), ('keep_fraction', 1), ('keep_fraction', float('nan')),
    ('keep_fraction', '0.5'), ('keep_fraction', True),
    ('max_probe_epochs', 0), ('max_probe_epochs', -1),
    ('max_probe_epochs', 1.5), ('max_probe_epochs', True),
    ('max_probe_epochs', None), ('unknown', 1),
])
def test_invalid_options(key, value):
    with pytest.raises(ValueError, match=f'lr_probe.*{key}'):
        TrainerConfig(lr_probe={key: value})


@pytest.mark.parametrize('value', [False, [], 'enabled'])
def test_mapping_required(value):
    with pytest.raises(ValueError, match='lr_probe'):
        TrainerConfig(lr_probe=value)


def equal(actual, expected):
    if isinstance(expected, torch.Tensor):
        assert torch.equal(actual, expected)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            equal(actual[key], expected[key])
    elif isinstance(expected, (tuple, list)):
        assert len(actual) == len(expected)
        for first, second in zip(actual, expected):
            equal(first, second)
    else:
        assert actual == expected


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(()))
        self.event_sampler = None

    def loglike_loss(self, x, fail=False):
        return self.weight.square() * (float('nan') if fail else x.float().mean()), 1


def make_runner(scores=None, failures=(), continuation_failure=None, explicit_generator=True, **options):
    trainer = SimpleNamespace(seed=123, learning_rate=0.01, max_epoch=4, valid_freq=1,
                              early_stopping_patience=None, restore_best=False,
                              early_stopping_lr_grace=0, grad_clip_norm=None)
    vars(trainer).update(options)
    wrapper = ModelWrapper.__new__(ModelWrapper)
    wrapper.model, wrapper.trainer_config = TinyModel(), trainer
    wrapper.opt = torch.optim.Adam(wrapper.model.parameters(), lr=trainer.learning_rate)
    wrapper.model_id, wrapper.device = 'Tiny', torch.device('cpu')
    wrapper.needs_prediction = wrapper.needs_ranks = False
    wrapper.write_summary, wrapper.close_summary = Mock(), Mock()
    # Exercise restoration of existing optimizer moments, as well as weights.
    wrapper.run_batch(dict(x=torch.ones(2)), RunnerPhase.TRAIN)
    tracker = SimpleNamespace(current_best={'loglike': float('-inf')}, episode_best=None)

    def update_best(metric, score, epoch):
        if score > tracker.current_best[metric]:
            tracker.current_best[metric], tracker.episode_best = score, epoch
            return True
        return False

    tracker.update_best = update_best
    generator = torch.Generator().manual_seed(99) if explicit_generator else None
    train = DataLoader(torch.arange(1, 7), batch_size=2, shuffle=True, generator=generator)
    valid = object()
    test = Mock(side_effect=AssertionError('test split must never be touched'))
    runner = SimpleNamespace(
        use_torch=True, model=wrapper.model, model_wrapper=wrapper, metrics_tracker=tracker,
        runner_config=SimpleNamespace(trainer_config=trainer,
                                      base_config=SimpleNamespace(specs={'saved_model_dir': 'unused'})),
        _save_model=Mock(), starts=[], ends=[], orders=[], draws=[], validations=[])
    runner.initial = finite_training_snapshot(wrapper.model, wrapper.opt, None)
    scores = scores or {}

    def run_epoch(loader, phase, epoch=None):
        probing = getattr(wrapper, '_lr_probe_active', False)
        if loader is train:
            assert phase == RunnerPhase.TRAIN
            multiplier = round(wrapper.opt.param_groups[0]['lr'] / trainer.learning_rate, 6)
            runner.current = (multiplier, epoch)
            runner.starts.append((probing, multiplier, epoch,
                                  finite_training_snapshot(wrapper.model, wrapper.opt, None)))
            runner.draws.append((probing, multiplier, epoch, torch.rand(2)))
            order = []
            for index, batch in enumerate(train):
                order.extend(batch.tolist())
                fail = ((probing and (multiplier, epoch) in failures)
                        or (not probing and epoch == continuation_failure))
                wrapper.run_batch(dict(x=batch, fail=fail), phase, epoch=epoch, batch_index=index)
            runner.orders.append((probing, multiplier, epoch, order))
            runner.ends.append((probing, multiplier, epoch,
                                finite_training_snapshot(wrapper.model, wrapper.opt, None)))
            return {'loglike': -20.}
        assert loader is valid and phase == RunnerPhase.VALIDATE
        runner.validations.append((probing, *runner.current))
        return {'loglike': scores.get(runner.current, -10.)}

    runner.run_one_epoch = run_epoch
    runner.train = lambda: TPPRunner._train_model(runner, train, valid, test_loader=test)
    runner.test_loader = test
    return runner


def probe(**options):
    return dict(multipliers=[1., 2., 3., 4.], rungs=[1, 3], **options)


def test_disabled_is_identical():
    with patch('easy_tpp.runner.training_control.run_lr_probe') as run_probe:
        with patch('easy_tpp.runner.tpp_runner.logger.info') as info:
            omitted = make_runner()
            omitted.train()
            messages = info.call_args_list[:]
            info.reset_mock()
            disabled = make_runner(lr_probe=None)
            disabled.train()
            assert info.call_args_list == messages
        run_probe.assert_not_called()
    equal(omitted.model.state_dict(), disabled.model.state_dict())
    equal(omitted.model_wrapper.opt.state_dict(), disabled.model_wrapper.opt.state_dict())
    assert omitted.validations == disabled.validations
    assert omitted.model_wrapper.write_summary.call_args_list == disabled.model_wrapper.write_summary.call_args_list
    assert not hasattr(disabled, 'lr_probe_report')
    disabled.test_loader.assert_not_called()


@pytest.mark.parametrize('explicit_generator', [False, True])
def test_candidates_start_identically_and_resume_their_own_state(explicit_generator):
    runner = make_runner(lr_probe=probe(), explicit_generator=explicit_generator)
    runner.train()
    starts = [entry for entry in runner.starts if entry[0] and entry[2] == 0]
    assert len(starts) == 4
    for _, multiplier, _, state in starts:
        expected = copy.deepcopy(runner.initial)
        expected['optimizer']['param_groups'][0]['lr'] = 0.01 * multiplier
        equal(state, expected)
    first_orders = [entry[3] for entry in runner.orders if entry[0] and entry[2] == 0]
    assert all(order == first_orders[0] for order in first_orders)
    first_draws = [entry[3] for entry in runner.draws if entry[0] and entry[2] == 0]
    assert all(torch.equal(draw, first_draws[0]) for draw in first_draws)
    for probing, multiplier, epoch, state in runner.starts:
        if probing and epoch == 1:
            previous = next(end[3] for end in runner.ends if end[:3] == (True, multiplier, 0))
            equal(state, previous)
    for epoch in (1, 2):
        orders = [entry[3] for entry in runner.orders if entry[0] and entry[2] == epoch]
        assert all(order == orders[0] for order in orders)


def test_scripted_halving_and_winner_continuation():
    scores = {(1., 0): -9., (2., 0): -8., (3., 0): -7., (4., 0): -6.,
              (3., 1): -2., (3., 2): -8., (4., 1): -5., (4., 2): -4.}
    runner = make_runner(scores=scores, lr_probe=probe())
    runner.train()
    report = runner.lr_probe_report
    assert report['winner'] == 3.
    assert report['total_probe_epochs'] == 8
    assert report['winner_epochs'] == 3
    assert [c['eliminated_at'] for c in report['candidates']] == [0, 0, None, 1]
    assert report['candidates'][2]['scores'][-1]['score'] == -2.  # best, not last
    winner_end = next(end[3] for end in runner.ends if end[:3] == (True, 3., 2))
    continuation = next(start for start in runner.starts if not start[0])
    assert continuation[1:3] == (3., 3)
    equal(continuation[3], winner_end)
    assert runner.model_wrapper.opt.param_groups[0]['lr'] == pytest.approx(0.03)
    runner.test_loader.assert_not_called()
    assert all(entry[0] for entry in runner.validations[:8])


def test_model_random_draw_counts_cannot_change_candidate_shuffle_order():
    runner = make_runner(lr_probe=probe(), explicit_generator=False)
    original = runner.run_one_epoch

    def run_epoch(loader, phase, epoch=None):
        metrics = original(loader, phase, epoch=epoch)
        if phase == RunnerPhase.TRAIN:
            multiplier = runner.model_wrapper.opt.param_groups[0]['lr'] / 0.01
            torch.rand(int(multiplier) * 7)
        return metrics

    runner.run_one_epoch = run_epoch
    runner.train()
    for epoch in (0, 1, 2):
        orders = [entry[3] for entry in runner.orders if entry[0] and entry[2] == epoch]
        assert all(order == orders[0] for order in orders)


@pytest.mark.parametrize('budget,expected_cost,winner_epochs', [(1, 0, 0), (5, 4, 1), (6, 6, 2), (8, 8, 3)])
def test_budget_shrinks_or_stops_rungs(budget, expected_cost, winner_epochs):
    runner = make_runner(lr_probe=probe(max_probe_epochs=budget))
    runner.train()
    assert runner.lr_probe_report['total_probe_epochs'] == expected_cost <= budget
    assert runner.lr_probe_report['winner_epochs'] == winner_epochs
    assert sum(entry[0] for entry in runner.starts) == expected_cost


def test_ties_prefer_smaller_lr_independent_of_input_order():
    runner = make_runner(lr_probe=dict(multipliers=[10., 3., 1.], rungs=[1, 2]))
    runner.train()
    assert runner.lr_probe_report['winner'] == 1.


@pytest.mark.parametrize('failure', ['loss', 'nan', 'inf', 'exception'])
def test_diverging_candidate_eliminated(failure):
    scores = {(4., 0): float(failure)} if failure in ('nan', 'inf') else {}
    failures = {(4., 0)} if failure == 'loss' else ()
    runner = make_runner(scores=scores, failures=failures, lr_probe=probe())
    if failure == 'exception':
        original = runner.run_one_epoch

        def run_epoch(loader, phase, epoch=None):
            if phase == RunnerPhase.TRAIN and runner.model_wrapper.opt.param_groups[0]['lr'] == 0.04:
                raise TrainingDiverged(epoch, 0, 'scripted divergence')
            return original(loader, phase, epoch=epoch)

        runner.run_one_epoch = run_epoch
    runner.train()
    candidate = runner.lr_probe_report['candidates'][3]
    assert candidate['scores'][0]['score'] == float('-inf')
    assert candidate['eliminated_at'] == 0 and not candidate['winner']
    assert not runner.model_wrapper._lr_probe_active


def test_all_diverge_restores_initial_state_and_reports_failure():
    runner = make_runner(failures={(1., 0), (2., 0), (3., 0), (4., 0)}, lr_probe=probe())
    with pytest.raises(ValueError, match='all candidates'):
        runner.train()
    equal(finite_training_snapshot(runner.model, runner.model_wrapper.opt, None), runner.initial)
    assert runner.lr_probe_report['total_probe_epochs'] == 4
    assert not runner.model_wrapper._lr_probe_active


def test_scheduler_starts_fresh_and_guard_recovers_winner_state():
    runner = make_runner(lr_probe=probe(), lr_scheduler=dict(patience=0, factor=0.5),
                         divergence_guard=dict(lr_factor=0.5), max_epoch=6,
                         continuation_failure=3)
    built = []

    def factory(optimizer, options):
        assert runner.lr_probe_report['winner_epochs'] == 3
        assert optimizer is runner.model_wrapper.opt
        scheduler = PlateauScheduler(optimizer, options)
        built.append(scheduler)
        return scheduler

    with patch('easy_tpp.runner.training_control.PlateauScheduler', side_effect=factory):
        runner.train()
    assert len(built) == 1
    assert runner.divergence_events[0]['restored_from_epoch'] == 2
    assert runner.divergence_events[0]['new_lr'] == pytest.approx(0.005)
    assert runner.lr_history == [(4, 0.005), (5, 0.0025)]
    runner.test_loader.assert_not_called()


def test_winner_probe_epochs_count_toward_max_epoch():
    runner = make_runner(lr_probe=probe(), max_epoch=2)
    runner.train()
    assert runner.lr_probe_report['winner_epochs'] == 2
    assert all(entry[0] for entry in runner.starts)
    assert runner._save_model.call_count == 1


def test_probe_does_not_evaluate_test_even_when_normal_test_evaluation_enabled():
    runner = make_runner(lr_probe=probe(), max_epoch=1, evaluate_test_during_training=True)
    runner.train()
    assert all(entry[0] for entry in runner.validations)
    runner.test_loader.assert_not_called()


def test_budget_can_shrink_the_first_rung():
    runner = make_runner(lr_probe=dict(rungs=[3, 9], max_probe_epochs=5))
    runner.train()
    assert runner.lr_probe_report['total_probe_epochs'] == 3
    assert runner.lr_probe_report['winner_epochs'] == 1


def test_train_entry_never_loads_test_data_by_default():
    runner = make_runner(lr_probe=probe())
    runner.runner_config.base_config.dataset_id = 'tiny'
    runner.runner_config.base_config.model_id = 'Tiny'
    runner.timer = Mock()
    runner._data_loader = SimpleNamespace(test_loader=Mock(side_effect=AssertionError('test loaded')))
    # Reuse the helper's supplied train/validation loaders through its closure.
    runner._train_model = lambda *args, **kwargs: runner.train()
    Runner.train(runner, train_loader=object(), valid_loader=object())
    runner._data_loader.test_loader.assert_not_called()


def test_unrelated_error_propagates_and_clears_probe_marker():
    runner = make_runner(lr_probe=probe())
    error = RuntimeError('unrelated failure')
    runner.run_one_epoch = Mock(side_effect=error)
    with pytest.raises(RuntimeError) as raised:
        runner.train()
    assert raised.value is error
    assert not runner.model_wrapper._lr_probe_active


def test_probe_requires_torch():
    runner = make_runner(lr_probe={})
    runner.use_torch = False
    with pytest.raises(ValueError, match='lr_probe requires the torch backend'):
        runner.train()
