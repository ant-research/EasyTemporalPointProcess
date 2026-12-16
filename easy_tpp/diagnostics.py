"""Deterministic training/validation log-likelihood curve diagnostics."""
import math
import statistics


def diagnose(report, *, improvement_threshold=0.01, improvement_window=20,
             drop_multiplier=8., minimum_drops=2, gap_threshold=0.05,
             early_epoch=5):
    """Return labels and evidence; larger log-likelihood is better.

    Defaults: still improving on a max_epoch/time_limit cap or gain > 0.01
    over the 20 validation observations preceding the best; unstable on at
    least max(2, n // 50) drops exceeding 8 times the median absolute step;
    overfitting on a gap increase > 0.05 after the best while train improves;
    peaks_early when the best recorded epoch is <= 5 and later checks exist.
    Epochs are zero-based; windows count validations, never epoch offsets.
    Non-finite JSON strings ("nan", "inf", "-inf") are also recognised.
    Empty/short curves simply skip rules without enough evidence.
    """
    rows = sorted(report.get('records', []), key=lambda row: row['epoch'])
    labels, evidence = [], {}

    def score(row, split):
        value = row.get(split, {}).get('loglike')
        return None if value is None else float(value)

    if any(value is not None and not math.isfinite(value)
           for row in rows for value in (score(row, 'train'), score(row, 'valid'))):
        labels.append('non_finite')
    valid = [(row, score(row, 'valid')) for row in rows
             if score(row, 'valid') is not None and math.isfinite(score(row, 'valid'))]
    if report.get('stop_reason') in ('max_epoch', 'time_limit'):
        labels.append('still_improving')
    if valid:
        best_epoch = report.get('best_epoch')
        best = next((i for i, (row, _) in enumerate(valid) if row['epoch'] == best_epoch), None)
        if best is None:
            best = max(range(len(valid)), key=lambda i: valid[i][1])
        epoch = valid[best][0]['epoch']
        evidence['best_epoch'] = epoch
        gain = valid[best][1] - valid[max(0, best - improvement_window)][1]
        evidence['gain_before_best'] = gain
        if gain > improvement_threshold and 'still_improving' not in labels:
            labels.append('still_improving')
        if len(valid) >= 4:
            steps = [b[1] - a[1] for a, b in zip(valid, valid[1:])]
            scale = statistics.median(abs(step) for step in steps) or 1e-12
            drops = sum(step < -drop_multiplier * scale for step in steps)
            evidence.update(median_absolute_step=scale, valid_large_drops=drops)
            if drops >= max(minimum_drops, len(valid) // 50):
                labels.append('unstable')
        if best < len(valid) - 1:
            train_best, train_end = score(valid[best][0], 'train'), score(valid[-1][0], 'train')
            if (train_best is not None and train_end is not None
                    and math.isfinite(train_best) and math.isfinite(train_end)):
                gap_best, gap_end = train_best - valid[best][1], train_end - valid[-1][1]
                evidence.update(train_valid_gap_at_best=gap_best, train_valid_gap_at_end=gap_end)
                if gap_end - gap_best > gap_threshold and train_end > train_best:
                    labels.append('overfitting')
            if epoch <= early_epoch:
                labels.append('peaks_early')
    return dict(labels=labels or ['converged'], evidence=evidence)
