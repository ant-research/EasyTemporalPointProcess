"""Policies for simultaneous events (several events with an identical timestamp).

Records are dicts with per-event lists ``time_since_start``, ``type_event`` and
``time_since_last_event`` and optionally ``window_end`` (scalar) and
``score_mask`` (per-event, permuted together with the events).
"""
import math
from typing import Dict, List, Optional

import numpy as np

TIE_POLICIES = ('keep', 'error', 'jitter', 'epsilon', 'group')
TIE_ORDERS = ('original', 'type')
# Per-event fields that must follow a reordering of events inside a tie group.
ALIGNED_FIELDS = ('type_event', 'score_mask')


def validate_tie_options(policy='keep', resolution=None, epsilon=None, order='original', seed=0):
    """Validate tie options; raise ValueError (or NotImplementedError for 'group')."""
    if policy not in TIE_POLICIES:
        raise ValueError(f"tie_policy must be one of {TIE_POLICIES}, got {policy!r}")
    if policy == 'group':
        raise NotImplementedError('tie_policy group requires set-valued marks, see #155')
    if order not in TIE_ORDERS:
        raise ValueError(f"tie_order must be one of {TIE_ORDERS}, got {order!r}")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f'tie_seed must be a non-negative integer, got {seed!r}')
    for name, value, needed in (('tie_resolution', resolution, 'jitter'),
                                ('tie_epsilon', epsilon, 'epsilon')):
        if policy == needed and value is None:
            raise ValueError(f"{name} is required when tie_policy is {needed!r}")
        if value is not None and not (math.isfinite(value) and value > 0):
            raise ValueError(f'{name} must be a finite positive number, got {value!r}')


def _n_events(record):
    """Number of events subject to tie handling (a trailing -1 end marker is excluded)."""
    types = record['type_event']
    n = len(record['time_since_start'])
    return n - 1 if n and types and types[-1] == -1 else n


def _groups(times, n):
    """Yield (start, size) for each run of equal timestamps with size > 1."""
    i = 0
    while i < n:
        j = i + 1
        while j < n and times[j] == times[i]:
            j += 1
        if j - i > 1:
            yield i, j - i
        i = j


def tie_statistics(records) -> Dict:
    """Count simultaneous events.

    Returns zero_gaps, events_in_tie_groups, sequences_with_ties, largest_group
    (1 when no ties), min_positive_gap (None if no positive gap), plus
    num_sequences, num_events and first_tied_sequence (index or None).
    """
    zero_gaps = tied = with_ties = 0
    largest = 1
    min_gap = None
    first = None
    num_events = 0
    for index, record in enumerate(records):
        times = record['time_since_start']
        n = _n_events(record)
        num_events += n
        seq_ties = False
        for k in range(1, n):
            gap = times[k] - times[k - 1]
            if gap == 0:
                zero_gaps += 1
                seq_ties = True
            elif gap > 0 and (min_gap is None or gap < min_gap):
                min_gap = float(gap)
        for _, size in _groups(times, n):
            tied += size
            largest = max(largest, size)
        if seq_ties:
            with_ties += 1
            if first is None:
                first = index
    return {'num_sequences': len(records), 'num_events': num_events, 'zero_gaps': zero_gaps,
            'events_in_tie_groups': tied, 'sequences_with_ties': with_ties,
            'largest_group': largest, 'min_positive_gap': min_gap, 'first_tied_sequence': first}


def format_tie_statistics(stats) -> str:
    return (f"{stats['zero_gaps']} zero gaps, {stats['events_in_tie_groups']} events in tie groups, "
            f"{stats['sequences_with_ties']}/{stats['num_sequences']} sequences with ties, "
            f"largest group {stats['largest_group']}, smallest positive gap {stats['min_positive_gap']}")


def _resolve_sequence(record, index, policy, resolution, epsilon, order, seed):
    times = list(record['time_since_start'])
    n = _n_events(record)
    perm = list(range(len(times)))
    rng = np.random.default_rng([seed, index]) if policy == 'jitter' else None
    for start, size in _groups(times, n):
        stop = start + size
        if order == 'type':
            perm[start:stop] = sorted(perm[start:stop], key=lambda k: record['type_event'][k])
        t0 = times[start]
        gap = times[stop] - t0 if stop < n else math.inf
        if policy == 'epsilon':
            if (size - 1) * epsilon >= gap:
                raise ValueError(
                    f'tie_epsilon={epsilon} would move a group of {size} events at t={t0} (sequence {index}) '
                    f'to or past the next distinct time (gap {gap})')
            offsets = [k * epsilon for k in range(size)]
        else:
            width = min(resolution, gap) * (1 - 1e-9)
            offsets = [0.0] + (np.sort(rng.random(size - 1)) * width).tolist()
        new = [t0 + o for o in offsets]
        bound = times[stop] if stop < n else math.inf
        if any(b <= a for a, b in zip(new, new[1:])) or new[-1] >= bound:
            raise ValueError(f'Cannot separate {size} simultaneous events at t={t0} (sequence {index}) '
                             'with the requested resolution; use a larger tie_resolution/tie_epsilon')
        times[start:stop] = new
    window_end = record.get('window_end')
    if window_end is not None and not (isinstance(window_end, float) and math.isnan(window_end)) \
            and times and max(times) > window_end:
        raise ValueError(f'Sequence {index}: tie policy moved an event to {max(times)}, past window_end {window_end}')
    result = dict(record)
    for key in ALIGNED_FIELDS:
        if key in record and record[key] is not None and len(record[key]) == len(times):
            result[key] = [record[key][k] for k in perm]
    deltas = list(record['time_since_last_event'])
    for k in range(1, len(times)):
        deltas[k] = times[k] - times[k - 1]
    result['time_since_start'] = times
    result['time_since_last_event'] = deltas
    return result


def apply_tie_policy(records: List[Dict], policy='keep', resolution: Optional[float] = None,
                     epsilon: Optional[float] = None, order='original', seed=0) -> List[Dict]:
    """Return records with simultaneous events handled according to ``policy``.

    keep: unchanged. error: ValueError when any tie exists. jitter: the first event
    of a tie group stays at t, the others are spread uniformly (sorted draws) inside
    [t, t + min(resolution, gap to next distinct time)). epsilon: the k-th event of a
    group moves to t + k * epsilon. Records without ties are returned unchanged
    (same objects). time_since_last_event is recomputed; the first entry is kept.
    """
    validate_tie_options(policy, resolution, epsilon, order, seed)
    if policy == 'keep':
        return records
    if policy == 'error':
        stats = tie_statistics(records)
        if stats['zero_gaps']:
            raise ValueError(f"Simultaneous events found (tie_policy='error'): {format_tie_statistics(stats)}; "
                             f"first offending sequence index {stats['first_tied_sequence']}")
        return records
    out = []
    for index, record in enumerate(records):
        n = _n_events(record)
        if next(_groups(record['time_since_start'], n), None) is None:
            out.append(record)
        else:
            out.append(_resolve_sequence(record, index, policy, resolution, epsilon, order, seed))
    return out
