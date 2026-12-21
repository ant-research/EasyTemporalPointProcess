from collections import defaultdict

import numpy as np

from easy_tpp.utils.log_utils import default_logger as logger


class MetricsHelper:
    MAXIMIZE = 'maximize'
    MINIMIZE = 'minimize'
    _registry_center = defaultdict(tuple)

    @staticmethod
    def is_registered_metric(name):
        """Check registration without warning or changing the registry."""
        return name in MetricsHelper._registry_center

    @staticmethod
    def get_registered_metric_names():
        """Return registered names without changing the registry."""
        return sorted(MetricsHelper._registry_center)

    @staticmethod
    def get_metric_function(name):
        if name in MetricsHelper._registry_center:
            return MetricsHelper._registry_center[name][0]
        else:
            logger.warn(f'Metric is not found: {name}')
            return None

    @staticmethod
    def get_metric_direction(name):
        if name in MetricsHelper._registry_center:
            return MetricsHelper._registry_center[name][1]
        else:
            return None

    @staticmethod
    def get_all_registered_metric():
        return MetricsHelper._registry_center.values

    @staticmethod
    def register(name, direction, overwrite=True):
        registry_center = MetricsHelper._registry_center

        def _add_metric_to_registry(func):
            if name in registry_center:
                if overwrite:
                    registry_center[name] = (func, direction)
                else:
                    logger.warn(f'The metric {name} is already registered, and cannot be overwritten!')
            else:
                registry_center[name] = (func, direction)
            return func

        return _add_metric_to_registry

    @staticmethod
    def metrics_dict_to_str(metrics_dict):
        """ Convert metrics to a string to show in console  """
        eval_info = ''
        for k, v in metrics_dict.items():
            eval_info += '{0} is {1}, '.format(k, v)

        return eval_info[:-2]

    @staticmethod
    def get_metrics_callback_from_names(metric_names):
        """ Metrics function callbacks    """
        metric_functions = []
        metric_names_ = []
        for name in metric_names:
            metric = MetricsHelper.get_metric_function(name)
            if metric is not None:
                metric_functions.append(metric)
                metric_names_.append(name)

        def metrics(preds, labels, **kwargs):
            """ call metrics functions """
            res = dict()
            for metric_name, metric_func in zip(metric_names_, metric_functions):
                value = metric_func(preds, labels, **kwargs)
                if value is not None:  # a metric returns None when its inputs are absent
                    res[metric_name.lower()] = value
            return res

        return metrics


def compute_baseline_stats(time_delta_seqs, type_seqs):
    """Training-split constants used as data baselines.

    The first element of each sequence has no predecessor and terminal marks
    (type -1) are not events, so neither is a scored target.

    Returns:
        dict: ``mean_dtime``, ``median_dtime`` (input time units) and ``mode_type``;
        values are NaN / None when the split has no targets.
    """
    dts, types = [], []
    for seq_dts, seq_types in zip(time_delta_seqs, type_seqs):
        for dt, mark in zip(list(seq_dts)[1:], list(seq_types)[1:]):
            if mark != -1 and np.isfinite(dt):
                dts.append(float(dt))
                types.append(int(mark))
    if not dts:
        return {'mean_dtime': float('nan'), 'median_dtime': float('nan'), 'mode_type': None}
    values, counts = np.unique(types, return_counts=True)
    return {'mean_dtime': float(np.mean(dts)), 'median_dtime': float(np.median(dts)),
            'mode_type': int(values[np.argmax(counts)])}  # ties: smallest type


class MetricsTracker:
    """Track and record the metrics.
    """

    def __init__(self):
        self.current_best = {
            'loglike': np.finfo(float).min,
            'distance': np.finfo(float).max
        }
        self.episode_best = 'NeverUpdated'

    def update_best(self, key, value, epoch, maximize=True):
        """Update the recorder for the best metrics.

        Args:
            key (str): metrics key.
            value (float): metrics value.
            epoch (int): num of epoch.
            maximize (bool): whether larger values are better.

        Returns:
            bool: whether the recorder has been updated.
        """
        best = self.current_best.setdefault(key, float('-inf') if maximize else float('inf'))
        if value is None or not np.isfinite(value):
            return False
        if (value > best if maximize else value < best):
            self.current_best[key] = value
            self.episode_best = epoch
            return True
        return False
