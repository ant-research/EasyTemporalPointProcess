"""Checkpoint inference must not depend on the training split."""
import json
import pickle

import numpy as np
import pytest
import torch

from easy_tpp.config_factory import RunnerConfig
from easy_tpp.model.intensity_free import IntensityFree
from easy_tpp.preprocess import TPPDataLoader
from easy_tpp.runner.tpp_runner import TPPRunner
from easy_tpp.utils import logger


@pytest.fixture
def tiny_runner_config(tmp_path):
    # One CPU thread keeps tiny RNN operations fast and predictable.
    threads = torch.get_num_threads()
    handlers = list(logger.handlers)
    torch.set_num_threads(1)
    events = [
        {'time_since_start': t, 'time_since_last_event': dt, 'type_event': mark}
        for t, dt, mark in [(0., 0., 0), (200., 200., 1), (600., 400., 0),
                            (1200., 600., 1)]
    ]
    data_path = tmp_path / 'tiny.pkl'
    with data_path.open('wb') as stream:
        pickle.dump({'dim_process': 2, 'train': [events, events],
                     'dev': [events], 'test': [events]}, stream)

    def make(model_id='NHP', stage='train', checkpoint=None, rescale=True):
        config = {
            'base_config': {'backend': 'torch', 'stage': stage, 'model_id': model_id,
                            'runner_id': 'std_tpp', 'base_dir': str(tmp_path),
                            'dataset_id': 'tiny'},
            'model_config': {
                'hidden_size': 4, 'loss_integral_num_sample_per_step': 2,
                'pretrained_model_dir': checkpoint,
                'model_specs': {'num_mix_components': 2},
                'thinning': {'num_sample': 2, 'num_exp': 2, 'over_sample_rate': 2,
                             'patience_counter': 2, 'num_samples_boundary': 2,
                             'dtime_max': 2, 'num_step_gen': 1}},
            'trainer_config': {'max_epoch': 1, 'batch_size': 2, 'gpu': -1,
                               'use_tfb': False},
        }
        data = {'train_dir': str(data_path), 'valid_dir': str(data_path),
                'test_dir': str(data_path), 'data_format': 'pkl',
                'data_specs': {'num_event_types': 2, 'pad_token_id': 2,
                               'padding_side': 'right', 'truncation_side': 'right',
                               'padding_strategy': 'longest', 'rescale_time': rescale}}
        return RunnerConfig.parse_from_yaml_config(
            {'tiny': config, 'data': {'tiny': data}}, experiment_id='tiny')

    yield make
    torch.set_num_threads(threads)
    for handler in list(logger.handlers):
        if handler not in handlers:
            logger.removeHandler(handler)
            handler.close()


@pytest.mark.parametrize('model_id', ['NHP', 'IntensityFree'])
def test_checkpoint_evaluate_and_generate_without_train(tiny_runner_config, tmp_path,
                                                       monkeypatch, model_id):
    monkeypatch.chdir(tmp_path)
    runner = TPPRunner(tiny_runner_config(model_id))
    runner.train()
    checkpoint = runner.get_model_dir()
    # The best-model save during training must persist preprocessing too.
    with open(checkpoint + '.preprocessing.json') as stream:
        assert json.load(stream)['time_scale'] == 400.

    for stage in ('eval', 'gen'):
        config = tiny_runner_config(model_id, stage, checkpoint)
        config.data_config.train_dir = str(tmp_path / 'does-not-exist.pkl')
        assert config.model_config.get('mean_log_inter_time', None) is None
        restored = TPPRunner(config)
        assert restored._data_loader.time_scale == 400.
        if stage == 'eval':
            result = restored.evaluate()
            assert np.isfinite(result['loglike'])
            assert np.isfinite(result['rmse'])
        else:
            restored.gen()
            with open('pred.pkl', 'rb') as stream:
                result = pickle.load(stream)
            # Labels are returned in the original units, not divided by 400.
            np.testing.assert_array_equal(result['label'][0], [[600.]])


def test_intensity_free_buffers_and_legacy_checkpoint(tiny_runner_config):
    runner = TPPRunner(tiny_runner_config('IntensityFree'))
    model = runner.model
    batch = next(iter(runner._data_loader.train_loader()))
    loss, _ = model.loglike_loss(**batch)
    state = model.state_dict()
    names = ('mean_log_inter_time', 'std_log_inter_time')
    assert all(name in dict(model.named_buffers()) and name in state for name in names)

    config = tiny_runner_config('IntensityFree').model_config
    config.set('mean_log_inter_time', 7)
    config.set('std_log_inter_time', 3)
    restored = IntensityFree(config)
    restored.load_state_dict(state)
    torch.testing.assert_close(restored.loglike_loss(**batch)[0], loss, rtol=0, atol=0)

    legacy = {key: value for key, value in state.items() if key not in names}
    old_model = IntensityFree(config)
    old_model.load_state_dict(legacy)  # strict=True remains supported.
    assert old_model.mean_log_inter_time.item() == 7.
    assert old_model.std_log_inter_time.item() == 3.
    with pytest.raises(RuntimeError, match='Missing key'):
        old_model.load_state_dict({})


@pytest.mark.parametrize('model_id', ['NHP', 'IntensityFree'])
def test_evaluation_with_config_statistics_never_reads_train(tiny_runner_config,
                                                           tmp_path, model_id):
    config = tiny_runner_config(model_id, 'eval')
    config.data_config.train_dir = str(tmp_path / 'missing.pkl')
    config.model_config.set('time_scale', 400.)
    if model_id == 'IntensityFree':
        config.model_config.set('mean_log_inter_time', 0.2)
        config.model_config.set('std_log_inter_time', 0.5)
    runner = TPPRunner(config)
    assert np.isfinite(runner.evaluate()['loglike'])


def test_legacy_runner_computes_only_missing_statistics(tiny_runner_config, tmp_path):
    runner = TPPRunner(tiny_runner_config('IntensityFree'))
    names = ('mean_log_inter_time', 'std_log_inter_time')
    legacy = {key: value for key, value in runner.model.state_dict().items()
              if key not in names}
    checkpoint = str(tmp_path / 'legacy.pt')
    torch.save(legacy, checkpoint)
    runner.model_wrapper.close_summary()

    # Old checkpoints can still obtain missing statistics from the training split.
    config = tiny_runner_config('IntensityFree', 'eval', checkpoint)
    restored = TPPRunner(config)
    for name in names:
        torch.testing.assert_close(getattr(restored.model, name), getattr(runner.model, name))
    restored.model_wrapper.close_summary()

    # When config supplies those statistics, the old checkpoint needs no train data.
    config = tiny_runner_config('IntensityFree', 'eval', checkpoint)
    for name in names:
        config.model_config.set(name, runner.runner_config.model_config.get(name, None))
    config.model_config.set('time_scale', 400.)
    config.data_config.train_dir = str(tmp_path / 'missing.pkl')
    restored = TPPRunner(config)
    assert np.isfinite(restored.evaluate()['loglike'])


@pytest.mark.parametrize('rescale', [False, True])
def test_training_statistics_unchanged(tiny_runner_config, caplog, rescale):
    config = tiny_runner_config('IntensityFree', rescale=rescale)
    loader = TPPDataLoader(config.data_config, backend='torch', batch_size=2)
    mean, std, _, _ = loader.train_loader().dataset.get_dt_stats()
    logger.addHandler(caplog.handler)
    try:
        runner = TPPRunner(config)
    finally:
        logger.removeHandler(caplog.handler)
    assert config.model_config.get('mean_log_inter_time', None) == float(mean)
    assert config.model_config.get('std_log_inter_time', None) == float(std)
    assert config.model_config.get('time_scale', None) == (loader.time_scale or 1.)
    assert ('Inter-event times are large' in caplog.text) == (not rescale)
    runner.model_wrapper.close_summary()


@pytest.mark.parametrize('model_id', ['NHP', 'IntensityFree'])
@pytest.mark.parametrize('rescale, configured_scale', [(True, None), (True, 7.), (False, 7.)])
def test_checkpoint_restores_inference_time_scale(tiny_runner_config, tmp_path,
                                                model_id, rescale, configured_scale):
    from easy_tpp.model import speculative_sample

    original = TPPRunner(tiny_runner_config(model_id, rescale=rescale))
    restored = None
    try:
        original.train()
        config = tiny_runner_config(model_id, 'eval', original.get_model_dir(), rescale=rescale)
        assert config.model_config.get('time_scale', None) is None
        if configured_scale is not None:
            # Metadata must override a stale, explicitly supplied scale too.
            config.model_config.set('time_scale', configured_scale)
        config.data_config.train_dir = str(tmp_path / 'missing.pkl')
        restored = TPPRunner(config)
        scale = 400. if rescale else 1.
        assert restored.model.time_scale == original.model.time_scale == scale
        assert restored._data_loader.time_scale == scale
        assert config.model_config.get('time_scale', None) == scale

        # Short horizons in model units, including for the unscaled NHP.
        unit = 400. if model_id == 'IntensityFree' else scale
        history = {'times': [0., .5 * unit, unit], 'types': [0, 1, 0]}
        args = (history, 1.2 * unit, unit)
        expected = original.model.forecast(*args, num_paths=8, seed=29)
        actual = restored.model.forecast(*args, num_paths=8, seed=29)
        assert actual.sample_paths == expected.sample_paths
        for name in ('grid', 'intensity', 'event_probability', 'expected_count',
                     'count_quantiles', 'time_to_next_event_quantiles',
                     'time_to_next_event_quantiles_overall'):
            if getattr(expected, name) is None:
                assert getattr(actual, name) is None
            else:
                torch.testing.assert_close(getattr(actual, name), getattr(expected, name),
                                           rtol=0, atol=0)
        for query, marks in (('hitting_probability', ([0],)),
                             ('a_before_b_probability', ([0], [1]))):
            # Naive queries support both intensity and direct-sampling models.
            options = dict(num_paths=8, method='naive', seed=31)
            assert (getattr(restored.model, query)(*args, *marks, **options)
                    == getattr(original.model, query)(*args, *marks, **options))

        if model_id == 'IntensityFree':
            def sample(model):
                return speculative_sample(
                    model, model, history, 2.2 * unit, draft_length=2,
                    max_events=4, generator=torch.Generator().manual_seed(37))

            expected_paths = sample(original.model).paths
            actual_paths = sample(restored.model).paths
            assert len(actual_paths) == len(expected_paths)
            for (actual_times, actual_marks), (expected_times, expected_marks) in zip(
                    actual_paths, expected_paths):
                torch.testing.assert_close(actual_times, expected_times, rtol=0, atol=0)
                torch.testing.assert_close(actual_marks, expected_marks, rtol=0, atol=0)
    finally:
        original.model_wrapper.close_summary()
        if restored is not None:
            restored.model_wrapper.close_summary()
