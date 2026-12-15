#!/usr/bin/env python3
"""Restore an eval preset and forecast or query one history in original units."""
import argparse
import contextlib
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--checkpoint-config', type=Path,
                     help='JSON recipe: model, dataset, pretrained_model_dir, optional overrides')
    cli.add_argument('--model', help='Packaged model ID')
    cli.add_argument('--dataset', help='Matching packaged dataset name')
    cli.add_argument('--checkpoint', help='Saved checkpoint file, with its sidecar files')
    cli.add_argument('--history', required=True,
                     help='JSON object or JSON file path containing times/types')
    cli.add_argument('--t0', required=True, type=float)
    cli.add_argument('--horizon', required=True, type=float)
    cli.add_argument('--num-paths', type=int, default=1000)
    cli.add_argument('--seed', type=int, default=42)
    cli.add_argument('--gpu', type=int, default=-1, help='Device index; default CPU')
    cli.add_argument('--query', choices=('hitting', 'a_before_b', 'forecast'), required=True)
    cli.add_argument('--types', type=int, nargs='+')
    cli.add_argument('--types-a', type=int, nargs='+')
    cli.add_argument('--types-b', type=int, nargs='+')
    return cli


def json_safe(value):
    """Keep censored infinities explicit while emitting strict JSON."""
    if hasattr(value, 'detach'):
        return json_safe(value.detach().cpu().tolist())
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return 'Infinity' if value == math.inf else ('-Infinity' if value == -math.inf else None)
    return value


def run(args):
    from easy_tpp.config_factory import Config
    from easy_tpp.runner import Runner

    if args.checkpoint_config:
        if args.model or args.dataset or args.checkpoint:
            raise ValueError('Use --checkpoint-config OR --model/--dataset/--checkpoint')
        recipe = json.loads(args.checkpoint_config.read_text())
        model, dataset = recipe['model'], recipe['dataset']
        overrides = recipe.get('overrides', {})
        checkpoint = recipe.get('pretrained_model_dir') or overrides.get(
            'model_config', {}).get('pretrained_model_dir')
    else:
        if not all((args.model, args.dataset, args.checkpoint)):
            raise ValueError('Provide --checkpoint-config or all of --model/--dataset/--checkpoint')
        model, dataset, checkpoint = args.model, args.dataset, args.checkpoint
        overrides = {}
    if not checkpoint or not Path(checkpoint).is_file():
        raise ValueError('pretrained_model_dir must point to an existing saved checkpoint file')
    overrides.setdefault('model_config', {})['pretrained_model_dir'] = checkpoint
    overrides.setdefault('trainer_config', {}).update(gpu=args.gpu, seed=args.seed)
    overrides.setdefault('base_config', {})['stage'] = 'eval'
    history = (json.loads(args.history) if args.history.lstrip().startswith('{')
               else json.loads(Path(args.history).read_text()))
    if not isinstance(history, dict) or 'times' not in history or 'types' not in history:
        raise ValueError('--history must contain times and types arrays')
    times, marks = history['times'], history['types']
    if not isinstance(times, list) or not isinstance(marks, list) or not times or len(times) != len(marks):
        raise ValueError('history needs nonempty, equally sized times/types arrays')
    if (not math.isfinite(args.t0) or not math.isfinite(args.horizon) or args.horizon <= 0
            or args.num_paths < 1):
        raise ValueError('t0 must be finite; horizon and num-paths must be positive')
    if (any(isinstance(t, bool) or not isinstance(t, (int, float))
            or not math.isfinite(t) or t < 0 or t >= args.t0 for t in times)
            or any(b < a for a, b in zip(times, times[1:]))):
        raise ValueError('history times must be nonnegative, non-decreasing and strictly before t0')
    if args.query == 'hitting' and (not args.types or args.types_a or args.types_b):
        raise ValueError('hitting requires --types only')
    if args.query == 'a_before_b':
        if not args.types_a or not args.types_b or args.types:
            raise ValueError('a_before_b requires --types-a and --types-b only')
        if set(args.types_a) & set(args.types_b):
            raise ValueError('types-a and types-b must be disjoint')
    if args.query == 'forecast' and any((args.types, args.types_a, args.types_b)):
        raise ValueError('forecast does not take type sets')
    config = Config.preset(model, dataset, stage='eval', overrides=overrides)
    mc = config.get_yaml_config()['model_config']
    if args.query != 'forecast' and mc['set_marks'] and mc['structured_marks']:
        raise ValueError('Queries on groups of structured events are unsupported')
    k = config.data_config.data_specs.num_event_types
    for ids in (args.types, args.types_a, args.types_b):
        if ids and any(t < 0 or t >= k for t in ids):
            raise ValueError('Query type IDs must lie in [0, num_event_types)')
    # The public model API validates mark/group IDs and declared fields against
    # the restored architecture, and checks its forecasting capabilities.
    runner = Runner.build_from_config(config)
    restored = runner.model
    kwargs = dict(t0=args.t0, horizon=args.horizon, num_paths=args.num_paths, seed=args.seed)
    if args.query == 'hitting':
        result = restored.hitting_probability(history, types=args.types, **kwargs)
    elif args.query == 'a_before_b':
        result = restored.a_before_b_probability(
            history, types_a=args.types_a, types_b=args.types_b, **kwargs)
    else:
        result = restored.forecast(history, **kwargs)
    report = dict(query=args.query, t0=args.t0, horizon=args.horizon,
                  num_paths=args.num_paths, seed=args.seed, time_units='original',
                  result=asdict(result))
    if args.query == 'forecast':
        report['uncertainty'] = (
            'Empirical path quantiles; Infinity means a wait is censored beyond the horizon. '
            'Quantiles describe predictive spread, not confidence intervals for estimated means.')
    else:
        report['uncertainty'] = (
            'std_error is Monte Carlo sampling error, excluding model and numerical integration error; '
            'null means undefined with one path.')
    return json_safe(report)


def main():
    cli = parser()
    args = cli.parse_args()
    try:
        with contextlib.redirect_stdout(sys.stderr):
            report = run(args)
    except (ValueError, KeyError, TypeError, FileNotFoundError, NotImplementedError) as exc:
        cli.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
