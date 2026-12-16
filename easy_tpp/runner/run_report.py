"""In-memory run reporting; no model state or implicit file output."""
import hashlib
import json
import math
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace


def json_value(value):
    """Copy YAML/metric values into strict JSON, spelling non-finite numbers as strings."""
    if isinstance(value, Mapping):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    if isinstance(value, SimpleNamespace):
        return json_value(vars(value))
    if hasattr(value, 'item'):
        return json_value(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, Path):
        return str(value)
    return value


def new_report(runner):
    from easy_tpp import __version__
    config = runner.runner_config
    # The namespace fallback also supports lightweight custom runners.
    resolved = json_value(config.get_yaml_config() if hasattr(config, 'get_yaml_config') else config)
    canonical = json.dumps(resolved, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return dict(easy_tpp_version=__version__, model_id=getattr(config.base_config, 'model_id', None),
                dataset_id=getattr(config.base_config, 'dataset_id', None), config=resolved,
                config_hash=hashlib.sha256(canonical.encode('utf-8')).hexdigest(),
                seed=getattr(config.trainer_config, 'seed', None), records=[],
                best_epoch=None, best_valid_loglike=None, stop_reason='max_epoch',
                epochs_run=0, wall_time=0.,
                checkpoint_path=json_value(runner.get_model_dir() if hasattr(runner, 'get_model_dir')
                                           else config.base_config.specs['saved_model_dir']),
                controller_actions=[])


def write_report(runner):
    path = getattr(runner.runner_config.trainer_config, 'run_report_path', None)
    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(runner.run_report, indent=2, allow_nan=False), encoding='utf-8')
