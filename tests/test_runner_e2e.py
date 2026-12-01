"""One-epoch runner round trips with entirely local data and output paths."""
import json
import pickle

import numpy as np
import pytest
import torch
import yaml

from easy_tpp.config_factory import RunnerConfig
from easy_tpp.runner import Runner
from easy_tpp.utils import logger


@pytest.mark.slow
@pytest.mark.parametrize('name', ['NHP', 'THP'])
def test_train_save_reload_evaluate_generate(name, tmp_path, monkeypatch, tiny_records,
                                            model_config_factory, data_config_factory, contract_cpu, local_datasets):
    monkeypatch.chdir(tmp_path)  # Runner.gen writes pred.pkl relative to cwd.
    data_path = tmp_path / 'data.json'
    data_path.write_text(json.dumps(tiny_records))
    raw = dict(
        base_config=dict(stage='train', backend='torch', dataset_id='local',
                         runner_id='std_tpp', model_id=name, exp_id='contract',
                         base_dir=str(tmp_path / 'runs')),
        data_config=data_config_factory(data_path).get_yaml_config(),
        model_config=model_config_factory(name).get_yaml_config(),
        trainer_config=dict(batch_size=2, max_epoch=1, shuffle=False, gpu=-1,
                            seed=71, use_tfb=False, metrics=['rmse', 'acc']))
    config_path = tmp_path / 'runner.yaml'
    config_path.write_text(yaml.safe_dump(raw))
    original_handlers = set(logger.handlers)
    try:
        runner = Runner.build_from_config(RunnerConfig.parse_from_yaml_config(
            yaml.safe_load(config_path.read_text()), direct_parse=True))
        before = {key: value.clone() for key, value in runner.model.state_dict().items()}
        runner.train()
        assert any(not torch.equal(before[key], value) for key, value in runner.model.state_dict().items())
        checkpoint = tmp_path / 'checkpoint.pt'
        runner.save(str(checkpoint))
        assert checkpoint.is_file()
        raw['base_config']['stage'] = 'eval'
        raw['model_config']['pretrained_model_dir'] = str(checkpoint)
        restored = Runner.build_from_config(RunnerConfig.parse_from_yaml_config(raw, direct_parse=True))
        for key, value in runner.model.state_dict().items():
            torch.testing.assert_close(value, restored.model.state_dict()[key], rtol=0, atol=0)
        metrics = restored.evaluate()
        assert isinstance(metrics, dict) and {'loglike', 'rmse'} <= metrics.keys()
        assert all(np.isfinite(value) for value in metrics.values())
        restored.gen()
        with (tmp_path / 'pred.pkl').open('rb') as stream:
            result = pickle.load(stream)
        for key in ('pred', 'label'):
            assert len(result[key]) == 2
            for array in result[key]:
                assert array.shape == (2, 2) and np.isfinite(array).all()
        assert (result['pred'][0] >= 0).all()
        assert ((result['pred'][1] >= 0) & (result['pred'][1] < 3)).all()
    finally:
        # Runner adds file handlers to the global logger; don't leak tmp_path handles.
        for handler in set(logger.handlers) - original_handlers:
            logger.removeHandler(handler)
            handler.close()
