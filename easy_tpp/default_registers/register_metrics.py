import numpy as np

from easy_tpp.utils.const import PredOutputIndex
from easy_tpp.utils.metrics import MetricsHelper


@MetricsHelper.register(name='rmse', direction=MetricsHelper.MINIMIZE, overwrite=False)
def rmse_metric_function(predictions, labels, **kwargs):
    """Compute rmse metrics of the time predictions.

    Args:
        predictions (np.array): model predictions.
        labels (np.array): ground truth.

    Returns:
        float: average rmse of the time predictions.
    """
    seq_mask = kwargs.get('seq_mask')
    if seq_mask is None or len(seq_mask) == 0:
        # If mask is empty or None, use all predictions
        pred = predictions[PredOutputIndex.TimePredIndex]
        label = labels[PredOutputIndex.TimePredIndex]
    else:
        pred = predictions[PredOutputIndex.TimePredIndex][seq_mask]
        label = labels[PredOutputIndex.TimePredIndex][seq_mask]

    pred = np.reshape(pred, [-1])
    label = np.reshape(label, [-1])
    # Terminated generated streams carry NaN times: score only finite pairs.
    valid = np.isfinite(pred) & np.isfinite(label)
    if not valid.any():
        return float('nan')
    return np.sqrt(np.mean((pred[valid] - label[valid]) ** 2))


def _masked_time_errors(predictions, labels, seq_mask):
    """Absolute next-interval errors at the scored positions, without NaN steps."""
    pred = predictions[PredOutputIndex.TimePredIndex]
    label = labels[PredOutputIndex.TimePredIndex]
    if seq_mask is not None and len(seq_mask) != 0:
        pred = pred[seq_mask]
        label = label[seq_mask]
    errors = np.abs(np.reshape(pred, [-1]) - np.reshape(label, [-1]))
    return errors[np.isfinite(errors)]


@MetricsHelper.register(name='mae', direction=MetricsHelper.MINIMIZE, overwrite=False)
def mae_metric_function(predictions, labels, **kwargs):
    """Mean absolute error of the next-interval prediction, in original time units.

    Scores the same positions as rmse; NaN steps are ignored. NaN if nothing is scored.
    """
    errors = _masked_time_errors(predictions, labels, kwargs.get('seq_mask'))
    return np.mean(errors) if errors.size else float('nan')


@MetricsHelper.register(name='medae', direction=MetricsHelper.MINIMIZE, overwrite=False)
def medae_metric_function(predictions, labels, **kwargs):
    """Median absolute error of the next-interval prediction, in original time units.

    Scores the same positions as rmse; NaN steps are ignored. NaN if nothing is scored.
    """
    errors = _masked_time_errors(predictions, labels, kwargs.get('seq_mask'))
    return np.median(errors) if errors.size else float('nan')


@MetricsHelper.register(name='acc', direction=MetricsHelper.MAXIMIZE, overwrite=False)
def acc_metric_function(predictions, labels, **kwargs):
    """Compute accuracy ratio metrics of the type predictions.

    Args:
        predictions (np.array): model predictions.
        labels (np.array): ground truth.

    Returns:
        float: accuracy ratio of the type predictions.
    """
    seq_mask = kwargs.get('seq_mask')
    if seq_mask is None or len(seq_mask) == 0:
        # If mask is empty or None, use all predictions
        pred = predictions[PredOutputIndex.TypePredIndex]
        label = labels[PredOutputIndex.TypePredIndex]
    else:
        pred = predictions[PredOutputIndex.TypePredIndex][seq_mask]
        label = labels[PredOutputIndex.TypePredIndex][seq_mask]
    pred = np.reshape(pred, [-1])
    label = np.reshape(label, [-1])
    # Skip steps of terminated generated streams (NaN predicted time).
    if seq_mask is None or len(seq_mask) == 0:
        time_pred = np.reshape(predictions[PredOutputIndex.TimePredIndex], [-1])
    else:
        time_pred = np.reshape(predictions[PredOutputIndex.TimePredIndex][seq_mask], [-1])
    valid = ~np.isnan(time_pred)
    if not valid.any():
        return float('nan')
    return np.mean(pred[valid] == label[valid])


def _structured_field_scores(predictions, labels, seq_mask):
    """Per-position hits of the predicted subject, predicate and object; None without structured outputs.

    Structured predictions end with (subject, object) and labels hold (dtime, type, subject, object).
    """
    if len(labels) < 4 or len(predictions) < 4 or np.ndim(labels[2]) != 2:
        return None
    select = (lambda a: np.reshape(a, [-1])) if seq_mask is None or len(seq_mask) == 0 \
        else (lambda a: np.reshape(a[seq_mask], [-1]))
    hits = {'subject': select(predictions[-2]) == select(labels[2]),
            'predicate': select(predictions[PredOutputIndex.TypePredIndex])
            == select(labels[PredOutputIndex.TypePredIndex]),
            'object': select(predictions[-1]) == select(labels[3])}
    return hits


@MetricsHelper.register(name='subject_acc', direction=MetricsHelper.MAXIMIZE, overwrite=False)
def subject_acc_metric_function(predictions, labels, **kwargs):
    """Accuracy of the predicted subject (given the predicted predicate); None without structured marks."""
    hits = _structured_field_scores(predictions, labels, kwargs.get('seq_mask'))
    return None if hits is None else np.mean(hits['subject'])


@MetricsHelper.register(name='object_acc', direction=MetricsHelper.MAXIMIZE, overwrite=False)
def object_acc_metric_function(predictions, labels, **kwargs):
    """Accuracy of the predicted object (given predicted predicate and subject); None without structured marks."""
    hits = _structured_field_scores(predictions, labels, kwargs.get('seq_mask'))
    return None if hits is None else np.mean(hits['object'])


@MetricsHelper.register(name='triple_acc', direction=MetricsHelper.MAXIMIZE, overwrite=False)
def triple_acc_metric_function(predictions, labels, **kwargs):
    """Exact-triple accuracy: predicate (the flat type prediction), subject and object all right."""
    hits = _structured_field_scores(predictions, labels, kwargs.get('seq_mask'))
    return None if hits is None else np.mean(hits['subject'] & hits['predicate'] & hits['object'])


def _set_count_arrays(predictions, labels, seq_mask):
    """(predicted, true) count arrays [N, K] of the scored events; None without set-valued outputs.

    Set predictions end with the predicted counts per mark and labels with the true counts
    (both [batch, len - 1, K]).
    """
    if len(labels) not in (3, 4) or len(predictions) < 3 or np.ndim(labels[-1]) != 3 \
            or np.ndim(predictions[-1]) != 3:
        return None
    pred, true = np.asarray(predictions[-1]), np.asarray(labels[-1])
    if seq_mask is not None and len(seq_mask) > 0:
        pred, true = pred[seq_mask], true[seq_mask]
    return pred.reshape(-1, pred.shape[-1]), true.reshape(-1, true.shape[-1])


@MetricsHelper.register(name='set_f1', direction=MetricsHelper.MAXIMIZE, overwrite=False)
def set_f1_metric_function(predictions, labels, **kwargs):
    """Micro F1 of the predicted groups over all scored events; multiplicities count as min/sum of counts.

    ``2 sum min(pred, true) / (sum pred + sum true)``; None without set marks.
    """
    arrays = _set_count_arrays(predictions, labels, kwargs.get('seq_mask'))
    if arrays is None:
        return None
    pred, true = arrays
    total = pred.sum() + true.sum()
    return float(2 * np.minimum(pred, true).sum() / total) if total > 0 else float('nan')


@MetricsHelper.register(name='set_jaccard', direction=MetricsHelper.MAXIMIZE, overwrite=False)
def set_jaccard_metric_function(predictions, labels, **kwargs):
    """Mean over events of ``sum min(pred, true) / sum max(pred, true)`` (multiset Jaccard); None without set marks."""
    arrays = _set_count_arrays(predictions, labels, kwargs.get('seq_mask'))
    if arrays is None or len(arrays[0]) == 0:
        return None
    pred, true = arrays
    union = np.maximum(pred, true).sum(-1)
    return float(np.mean(np.where(union > 0, np.minimum(pred, true).sum(-1) / np.maximum(union, 1e-12), 1.0)))


@MetricsHelper.register(name='set_exact', direction=MetricsHelper.MAXIMIZE, overwrite=False)
def set_exact_metric_function(predictions, labels, **kwargs):
    """Fraction of events whose predicted group equals the true group exactly; None without set marks."""
    arrays = _set_count_arrays(predictions, labels, kwargs.get('seq_mask'))
    if arrays is None or len(arrays[0]) == 0:
        return None
    return float(np.mean((arrays[0] == arrays[1]).all(-1)))


@MetricsHelper.register(name='set_triple_f1', direction=MetricsHelper.MAXIMIZE, overwrite=False)
def set_triple_f1_metric_function(predictions, labels, **kwargs):
    """Micro F1 of the predicted (mark, subject, object) elements of grouped structured events.

    Multisets of elements are matched per event: ``2 sum |pred & true| / (sum |pred| + sum |true|)``.
    Predictions end with (elements [B, L - 1, W, 3], counts) and labels with (elements, counts);
    elements are -1 padded. None without groups of structured events.
    """
    if len(labels) != 4 or len(predictions) < 4 or np.ndim(labels[2]) != 4 or np.ndim(predictions[-2]) != 4:
        return None
    pred, true = np.asarray(predictions[-2]), np.asarray(labels[2])
    seq_mask = kwargs.get('seq_mask')
    if seq_mask is not None and len(seq_mask) > 0:
        pred, true = pred[seq_mask], true[seq_mask]
    pred, true = pred.reshape(-1, *pred.shape[-2:]), true.reshape(-1, *true.shape[-2:])
    from collections import Counter
    hit = total = 0
    for p_event, t_event in zip(pred, true):
        p_count = Counter(tuple(e) for e in p_event.tolist() if e[0] >= 0)
        t_count = Counter(tuple(e) for e in t_event.tolist() if e[0] >= 0)
        hit += sum((p_count & t_count).values())
        total += sum(p_count.values()) + sum(t_count.values())
    return float(2 * hit / total) if total > 0 else float('nan')


# ---------------------------------------------------------------- ranking metrics (#211)
# Computed from the ranks of the true marks (easy_tpp.model.ranking.rank_true_marks), passed by the runner
# as ``ranks``; None when the needed ranks are absent.
RANKING_METRICS = ('mrr', 'hits_at_1', 'hits_at_3', 'hits_at_10',
                   'subject_mrr', 'subject_hits_at_1', 'subject_hits_at_3', 'subject_hits_at_10',
                   'object_mrr', 'object_hits_at_1', 'object_hits_at_3', 'object_hits_at_10',
                   'ndcg_at_5', 'ndcg_at_10')


def _rank_array(kwargs, key):
    ranks = (kwargs.get('ranks') or {}).get(key)
    if ranks is None or len(ranks) == 0:
        return None
    return np.asarray(ranks, dtype=float)


def _register_rank_metric(name, key, k=None):
    def metric(predictions, labels, **kwargs):
        r = _rank_array(kwargs, key)
        if r is None:
            return None
        return float(np.mean(1.0 / r)) if k is None else float(np.mean(r <= k))
    metric.__doc__ = (f'Mean reciprocal rank of the true {key}' if k is None
                      else f'Share of true {key}s ranked in the top {k}') + '; None without ranks.'
    MetricsHelper.register(name=name, direction=MetricsHelper.MAXIMIZE, overwrite=False)(metric)


for _prefix, _key in (('', 'type'), ('subject_', 'subject'), ('object_', 'object')):
    _register_rank_metric(f'{_prefix}mrr', _key)
    for _k in (1, 3, 10):
        _register_rank_metric(f'{_prefix}hits_at_{_k}', _key, _k)


def ndcg(scores, counts, k):
    """Mean NDCG@k of ranking the types by ``scores`` [N, K] with relevance ``counts`` [N, K] (true counts)."""
    scores, counts = np.asarray(scores, dtype=float), np.asarray(counts, dtype=float)
    k = min(k, scores.shape[-1])
    discount = 1.0 / np.log2(np.arange(2, k + 2))
    order = np.argsort(-scores, axis=-1, kind='stable')[:, :k]
    dcg = (np.take_along_axis(counts, order, -1) * discount).sum(-1)
    ideal = (-np.sort(-counts, axis=-1)[:, :k] * discount).sum(-1)
    keep = ideal > 0
    return float(np.mean(dcg[keep] / ideal[keep])) if keep.any() else float('nan')


def _register_ndcg(k):
    def metric(predictions, labels, **kwargs):
        ranks = kwargs.get('ranks') or {}
        if ranks.get('group_scores') is None or len(ranks['group_scores']) == 0:
            return None
        return ndcg(ranks['group_scores'], ranks['group_counts'], k)
    metric.__doc__ = f'NDCG@{k} of the types ranked by expected count in the next group; None without set marks.'
    MetricsHelper.register(name=f'ndcg_at_{k}', direction=MetricsHelper.MAXIMIZE, overwrite=False)(metric)


for _k in (5, 10):
    _register_ndcg(_k)
