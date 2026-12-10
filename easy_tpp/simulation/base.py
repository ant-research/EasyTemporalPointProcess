"""Shared validation, event sequences, and EasyTPP JSON-lines export."""
import json
from pathlib import Path

import numpy as np


def vector(value, name):
    value = np.array(value, dtype=float, copy=True)
    if value.ndim != 1 or not value.size or not np.all(np.isfinite(value)) or np.any(value < 0):
        raise ValueError(f'{name} must be a finite nonnegative nonempty vector')
    return value


def events(times, types, num_types, t_end=None, allow_ties=False):
    """Validate one sequence; with ``allow_ties`` same-time events (non-decreasing times) are accepted."""
    times = np.asarray(times, dtype=float)
    types = np.asarray(types)
    if times.ndim != 1 or types.shape != times.shape:
        raise ValueError('times and types must be equally sized vectors')
    decreasing = np.diff(times) < 0 if allow_ties else np.diff(times) <= 0
    if not np.all(np.isfinite(times)) or np.any(times < 0) or np.any(decreasing):
        raise ValueError('times must be finite, nonnegative and '
                         + ('non-decreasing' if allow_ties else 'strictly increasing'))
    if (not np.all(np.isfinite(types)) or np.any(types != np.floor(types))
            or np.any(types < 0) or np.any(types >= num_types)):
        raise ValueError('types must be integer indices in [0, K)')
    end = float(times[-1] if times.size else 0) if t_end is None else float(t_end)
    if not np.isfinite(end) or end < 0 or (times.size and end < times[-1]):
        raise ValueError('t_end must be finite and at least the last event time')
    return times, types.astype(int), end


class _ObservedSequence(tuple):
    """A (times, types) pair retaining its observation boundary on export."""

    def __new__(cls, times, types, t_end):
        sequence = super().__new__(cls, (times, types))
        sequence.t_end = t_end
        return sequence

    def __getnewargs__(self):
        return (*self, self.t_end)


class Process:
    """Sequences are ``(times, types)`` pairs of one-dimensional numpy arrays.

    ``loglik`` starts at time zero with empty history. ``t_end=None`` stops
    integration at the last event (zero for an empty sequence).
    """

    def simulate(self, t_end, num_sequences, rng, max_events=None):
        """Simulate independent empty-history sequences on [0, t_end].

        rng is a numpy Generator (an integer seed is also accepted).
        max_events caps each sequence; capped output is only a prefix, not a
        complete observation on [0, t_end]. No dummy event at zero is inserted.
        """
        _, _, end = events([], [], self.num_types, t_end)
        if int(num_sequences) != num_sequences or num_sequences < 0:
            raise ValueError('num_sequences must be a nonnegative integer')
        if max_events is not None and (int(max_events) != max_events or max_events < 0):
            raise ValueError('max_events must be a nonnegative integer or None')
        rng = np.random.default_rng(rng)
        sequences = []
        for _ in range(int(num_sequences)):
            times, types = self._simulate(end, rng, max_events)
            # A capped prefix supplies no evidence beyond its final event.
            observed_end = end
            if max_events is not None and len(times) >= max_events:
                observed_end = float(times[-1]) if len(times) else 0.
            sequences.append(_ObservedSequence(times, types, observed_end))
        return sequences

    def to_records(self, sequences, t_end=None):
        """Export records with the process's K, including types absent in a sample."""
        return to_records(sequences, self.num_types, t_end=t_end)

    def loglik_per_event(self, times, types, t_end=None):
        return loglik_per_event(self, times, types, t_end)


def loglik_per_event(process, times, types, t_end=None):
    """Total log likelihood divided by event count; undefined for empty input.

    By default there is no survival term after the last event. This is a
    per-event average, not a loss (no sign flip). EasyTPP models may condition
    on the first event and report counts of scored events; align that convention
    separately before comparing. This helper scores every supplied event.
    """
    value = process.loglik(times, types, t_end)
    if len(times) == 0:
        raise ValueError('per-event log likelihood requires at least one event')
    return value / len(times)


def to_records(sequences, dim_process=None, t_end=None):
    """Convert (times, types) pairs to EasyTPP records.

    Without dim_process, infer K from the largest observed mark. Prefer the
    process method (or explicit K) to retain unobserved types. All-empty input
    requires an explicit K. Simulated pairs retain their observation end;
    plain pairs default to the last event. An explicit t_end overrides either.
    """
    sequences = list(sequences)
    if dim_process is None:
        maxima = [np.max(types) for _, types in sequences if len(types)]
        if not maxima:
            raise ValueError('dim_process is required when no event types are observed')
        dim_process = max(maxima) + 1
    if int(dim_process) != dim_process or dim_process <= 0:
        raise ValueError('dim_process must be a positive integer')
    records = []
    for sequence in sequences:
        times, types = sequence
        end = getattr(sequence, 't_end', None) if t_end is None else t_end
        times, types, end = events(times, types, dim_process, end)
        records.append(dict(time_since_start=times.tolist(),
                            time_since_last_event=np.diff(np.r_[0., times]).tolist(),
                            type_event=types.tolist(), dim_process=int(dim_process),
                            window_end=end))
    return records


def write_splits(records, out_dir, splits=None):
    """Write consecutive, disjoint splits as <split>.json JSON lines.

    Values must all be integer counts summing to len(records), or fractions
    summing to one. Fractional rounding remainder goes to the final split.
    Defaults to train/dev/test fractions 0.8/0.1/0.1; no implicit shuffle.
    Returns a mapping of split names to Paths.
    """
    splits = {'train': .8, 'dev': .1, 'test': .1} if splits is None else dict(splits)
    values = np.asarray(list(splits.values()), dtype=float)
    if (not splits or not np.all(np.isfinite(values)) or np.any(values < 0)
            or any(not isinstance(name, str) or not name or Path(name).name != name
                   or name in ('.', '..') for name in splits)):
        raise ValueError('splits must contain safe names and nonnegative finite sizes')
    if all(isinstance(v, (int, np.integer)) for v in splits.values()):
        counts = values.astype(int)
        if counts.sum() != len(records):
            raise ValueError('split counts must sum to the number of records')
    else:
        if not np.isclose(values.sum(), 1., rtol=0, atol=1e-12):
            raise ValueError('split fractions must sum to one')
        counts = np.floor(values * len(records)).astype(int)
        counts[-1] = len(records) - counts[:-1].sum()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths, start = {}, 0
    for (name, _), count in zip(splits.items(), counts):
        path = out_dir / (name + '.json')
        with path.open('w', encoding='utf-8') as stream:
            for record in records[start:start + count]:
                stream.write(json.dumps(record, allow_nan=False) + '\n')
        paths[name] = path
        start += count
    return paths
