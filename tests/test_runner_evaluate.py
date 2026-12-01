import pickle

from easy_tpp.config_factory import BaseConfig, DataConfig, DataSpecConfig, ModelConfig, RunnerConfig
from easy_tpp.config_factory.model_config import TrainerConfig
from easy_tpp.runner import Runner


def tiny_runner_config(tmp_path):
    path = tmp_path / 'events.pkl'
    sequences = [[{'time_since_start': 0., 'time_since_last_event': 0., 'type_event': 0},
                  {'time_since_start': 1., 'time_since_last_event': 1., 'type_event': 1},
                  {'time_since_start': 2.5, 'time_since_last_event': 1.5, 'type_event': 0}]] * 3
    with path.open('wb') as stream:
        pickle.dump({'dim_process': 2, 'train': sequences, 'dev': sequences, 'test': sequences}, stream)
    return RunnerConfig(
        BaseConfig(stage='train', backend='torch', dataset_id='tiny', runner_id='std_tpp',
                   model_id='NHP', exp_id='regression', base_dir=str(tmp_path / 'output')),
        ModelConfig(hidden_size=4, loss_integral_num_sample_per_step=2),
        DataConfig(str(path), str(path), str(path), 'pkl',
                   DataSpecConfig(num_event_types=2, pad_token_id=2)),
        TrainerConfig(batch_size=2, max_epoch=1, gpu=-1, seed=1))


def test_evaluate_without_thinning_returns_metrics(tmp_path):
    runner = Runner.build_from_config(tiny_runner_config(tmp_path))
    metrics = runner.evaluate()
    assert isinstance(metrics, dict)
    assert 'loglike' in metrics
    assert 'rmse' not in metrics
