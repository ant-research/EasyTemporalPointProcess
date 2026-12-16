#!/usr/bin/env python3
"""Train and select on validation; explicitly opt in to one held-out test."""
import argparse
import contextlib
import copy
import json
import logging
import math
from pathlib import Path
import re
import shlex
import sys
import time


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--model', required=True, help='Packaged model ID, e.g. NHP')
    cli.add_argument('--dataset', help='Packaged dataset name; omit for local JSON splits')
    cli.add_argument('--train', type=Path, help='Local training JSON/JSONL file')
    cli.add_argument('--valid', type=Path, help='Local validation JSON/JSONL file')
    cli.add_argument('--test', type=Path, help='Local held-out JSON/JSONL file')
    cli.add_argument('--num-event-types', type=int)
    cli.add_argument('--overrides', nargs='+', default=[],
                     help='Nested JSON object, JSON dotlist array, or path=value tokens')
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--gpu', type=int, help='Device index; -1 selects CPU (default)')
    cli.add_argument('--max-epoch', type=int)
    cli.add_argument('--seed', type=int)
    cli.add_argument('--final-test', action='store_true',
                     help='Score test exactly once after validation selection')
    return cli


def parse_overrides(tokens):
    from easy_tpp.config_factory import apply_overrides

    if len(tokens) == 1 and tokens[0].lstrip().startswith(('{', '[')):
        value = json.loads(tokens[0])
        if isinstance(value, dict):
            return value
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
            raise ValueError('--overrides must be a JSON object or string dotlist')
        tokens = value
    elif len(tokens) == 1:
        tokens = shlex.split(tokens[0])
    return apply_overrides({}, tokens)


def json_safe(value):
    """Metrics can be numpy scalars; undefined metrics become JSON null."""
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if hasattr(value, 'item'):
        return json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


class BestEpochLog(logging.Handler):
    """Best epoch has no documented getter; retain the runner's log value."""

    def __init__(self):
        super().__init__()
        self.epoch = None

    def emit(self, record):
        match = re.search(r'current best loglike on valid set.*updated at epoch-(\d+)',
                          record.getMessage())
        if match:
            self.epoch = int(match.group(1))


def run(args):
    from easy_tpp import __version__
    from easy_tpp.config_factory import Config
    from easy_tpp.runner import Runner

    started = time.perf_counter()
    overrides = parse_overrides(args.overrides)
    local = args.train is not None or args.valid is not None or args.test is not None
    if local:
        if args.dataset or not args.train or not args.valid or not args.num_event_types:
            raise ValueError('Use --dataset OR --train/--valid with --num-event-types')
        if args.num_event_types < 1:
            raise ValueError('--num-event-types must be positive')
        for path in (args.train, args.valid, args.test):
            if path is not None and not path.is_file():
                raise ValueError(f'Local split does not exist: {path}')
        data = overrides.setdefault('data_config', {})
        data.update(train_dir=str(args.train.resolve()), valid_dir=str(args.valid.resolve()),
                    test_dir=str(args.test.resolve()) if args.test else None,
                    data_format='json', source='json')
        data.setdefault('data_specs', {}).update(
            num_event_types=args.num_event_types, pad_token_id=args.num_event_types)
    elif not args.dataset or args.num_event_types is not None:
        raise ValueError('Choose --dataset or provide local splits with --num-event-types')

    trainer = overrides.setdefault('trainer_config', {})
    trainer.setdefault('gpu', -1)
    for name in ('gpu', 'max_epoch', 'seed'):
        if getattr(args, name) is not None:
            trainer[name] = getattr(args, name)
    trainer['restore_best'] = True
    # A taxi preset supplies schema defaults for local data; all split paths and K
    # are replaced above, so the loader never accesses the Hub in local mode.
    dataset = args.dataset or 'taxi'
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    overrides.setdefault('base_config', {}).update(stage='train', base_dir=str(out / 'runs'))
    config = Config.preset(args.model, dataset, overrides=overrides)
    # Config composition does not score data. Clear the test path before building
    # a runner, which otherwise evaluates test at every validation interval.
    test_source = config.data_config.test_dir
    if args.final_test and not test_source:
        raise ValueError('--final-test requires a test source')
    config.data_config.test_dir = None
    settings = config.get_yaml_config()['trainer_config']
    patience = settings['early_stopping_patience']
    if patience is None or patience <= 0:
        raise ValueError('early_stopping_patience must be positive for validation selection')
    if settings['max_epoch'] < 1 or settings['valid_freq'] < 1:
        raise ValueError('max_epoch and valid_freq must be positive')

    epoch_log = BestEpochLog()
    log = logging.getLogger('easytpp.logger')
    log.addHandler(epoch_log)
    try:
        runner = Runner.build_from_config(config)
        runner.train()
        validation = runner.evaluate(split='valid')
    finally:
        log.removeHandler(epoch_log)
    checkpoint = str(Path(runner.get_model_dir()).resolve())
    if not Path(checkpoint).is_file():
        raise RuntimeError('No checkpoint saved; inspect validation likelihood and scored events')
    resolved = config.get_yaml_config()
    # Reuse every resolved architecture/data setting, including training statistics.
    eval_overrides = {k: copy.deepcopy(resolved[k]) for k in
                      ('data_config', 'model_config', 'trainer_config')}
    eval_overrides['data_config']['test_dir'] = test_source
    eval_overrides['model_config']['pretrained_model_dir'] = checkpoint
    recipe = dict(model=args.model, dataset=dataset, pretrained_model_dir=checkpoint,
                  overrides=eval_overrides)
    recipe_path = out / 'checkpoint_config.json'
    recipe_path.write_text(json.dumps(json_safe(recipe), indent=2, allow_nan=False) + '\n')
    report = dict(resolved_config=resolved, validation_metrics=validation,
                  checkpoint_dir=checkpoint, checkpoint_config=str(recipe_path),
                  easy_tpp_version=__version__, seed=settings['seed'],
                  best_epoch=epoch_log.epoch, best_epoch_source='runner log; zero-based',
                  loglike_units='per scored event, density in original time units')
    if args.final_test:
        eval_config = Config.preset(args.model, dataset, stage='eval',
                                    overrides=eval_overrides, base_dir=str(out / 'evaluation'))
        evaluator = Runner.build_from_config(eval_config)
        report['test_metrics'] = evaluator.evaluate(split='test')
    report['wall_time_seconds'] = time.perf_counter() - started
    report = json_safe(report)
    (out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return report


def main():
    cli = parser()
    args = cli.parse_args()
    try:
        # EasyTPP initializes a stdout logger at import time. Keep stdout JSON-only.
        with contextlib.redirect_stdout(sys.stderr):
            report = run(args)
    except (ValueError, FileNotFoundError) as exc:
        cli.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
