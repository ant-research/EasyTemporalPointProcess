import logging
import pickle

import pytest

from easy_tpp.config_factory import BaseConfig, DataConfig, DataSpecConfig, ModelConfig, RunnerConfig
from easy_tpp.config_factory.model_config import TrainerConfig
from easy_tpp.runner import Runner
from easy_tpp.utils import logger


def tiny_runner_config(tmp_path):
    # Same tiny dataset as test_runner_evaluate, without prediction metrics.
    path = tmp_path / 'events.pkl'
    sequences = [[{'time_since_start': 0., 'time_since_last_event': 0., 'type_event': 0},
                  {'time_since_start': 1., 'time_since_last_event': 1., 'type_event': 1},
                  {'time_since_start': 2.5, 'time_since_last_event': 1.5, 'type_event': 0}]] * 3
    with path.open('wb') as stream:
        pickle.dump({'dim_process': 2, 'train': sequences, 'dev': sequences, 'test': sequences}, stream)
    return RunnerConfig(
        BaseConfig(stage='train', backend='torch', dataset_id='tiny', runner_id='std_tpp',
                   model_id='NHP', exp_id='logging', base_dir=str(tmp_path / 'output')),
        ModelConfig(hidden_size=4, loss_integral_num_sample_per_step=2),
        DataConfig(str(path), str(path), str(path), 'pkl',
                   DataSpecConfig(num_event_types=2, pad_token_id=2)),
        TrainerConfig(batch_size=2, max_epoch=1, gpu=-1, seed=1, metrics=[]))


@pytest.mark.parametrize('level', [logging.WARNING, logging.INFO])
def test_routine_runner_logging(tmp_path, caplog, level):
    # The library logger disables propagation to caplog's root handler.
    logger.addHandler(caplog.handler)
    try:
        with caplog.at_level(level, logger=logger.name):
            runner = Runner.build_from_config(tiny_runner_config(tmp_path))
            runner.run()
            metrics = runner.evaluate()
    finally:
        logger.removeHandler(caplog.handler)

    assert 'loglike' in metrics
    records = [record for record in caplog.records
               if record.name == logger.name and record.filename in
               {'config.py', 'runner_config.py', 'tpp_runner.py'}]
    if level == logging.WARNING:
        # Also catch regressions that promote these messages back to CRITICAL.
        assert records == []
    else:
        for message in ('Save model to ', 'Evaluation result:',
                        'current best loglike on valid set'):
            matching = [record for record in records if message in record.getMessage()]
            assert matching, message
            assert all(record.levelno == logging.INFO for record in matching)
