"""Opt-in beginning-of-stream (BOS) event.

With ``data_specs.prepend_bos`` every sequence starts with a synthetic event at the observation
start (``window_start``, default 0) whose type id is ``bos_token_id = num_event_types + 1``
(the padding id stays ``num_event_types``). Position 0 only conditions, so every real event is
scored. The BOS id is an input-only id: model heads cover ``num_event_types`` marks.
"""
import math
from typing import Dict

from easy_tpp.preprocess.event_fields import missing_value
from easy_tpp.preprocess.structured import SEQ_KEYS, STRUCT_FIELDS, is_set_value, vocab_sizes


def bos_token_id(num_event_types):
    """Type id of the BOS event."""
    return num_event_types + 1


def validate_bos_specs(prepend_bos, num_event_types, pad_token_id, truncation_side=None):
    """Validate the BOS-related keys of ``data_specs``; raise ValueError."""
    if not isinstance(prepend_bos, bool):
        raise ValueError(f'data_specs.prepend_bos must be a bool, got {prepend_bos!r}')
    if not prepend_bos:
        return
    if num_event_types is None:
        raise ValueError('data_specs.prepend_bos requires data_specs.num_event_types')
    if pad_token_id is not None and pad_token_id == bos_token_id(num_event_types):
        raise ValueError(f'data_specs.pad_token_id={pad_token_id} collides with the BOS id '
                         f'num_event_types + 1 = {bos_token_id(num_event_types)}')
    if truncation_side == 'left':
        raise ValueError("data_specs.prepend_bos is incompatible with truncation_side='left' "
                         '(left truncation would drop the BOS event)')


def prepend_bos(data: Dict, specs) -> Dict:
    """Return a copy of a loaded (tie-resolved, rescaled) split with a BOS event in front.

    ``window_start`` (optional per-sequence column, ``None``/NaN = 0) gives the BOS time and must
    not exceed the first event time. The first real event keeps its absolute time and gets
    ``time_since_last_event = t_1 - window_start``; the BOS gap is 0. Structured fields get the
    padding id of their vocabulary (an empty set when the field holds sets), ``score_mask``
    gets False.
    """
    num_seq = len(data['time_seqs'])
    starts = data.get('window_start')
    if starts is not None and len(starts) != num_seq:
        raise ValueError('window_start must contain one value per sequence')
    bos = bos_token_id(specs.num_event_types)
    times, deltas, types = [], [], []
    for i in range(num_seq):
        start = 0.0 if starts is None or starts[i] is None else float(starts[i])
        if math.isnan(start):
            start = 0.0
        if not math.isfinite(start):
            raise ValueError(f'window_start of sequence {i} must be finite, got {start}')
        seq_times = list(data['time_seqs'][i])
        if seq_times and start > seq_times[0]:
            raise ValueError(f'window_start ({start}) of sequence {i} is after its first event '
                             f'({seq_times[0]})')
        seq_deltas = list(data['time_delta_seqs'][i])
        if seq_deltas:
            seq_deltas[0] = seq_times[0] - start
        times.append([start] + seq_times)
        deltas.append([0.0] + seq_deltas)
        types.append([bos] + list(data['type_seqs'][i]))
    out = dict(data)
    out.pop('window_start', None)
    out.update(time_seqs=times, time_delta_seqs=deltas, type_seqs=types)
    if data.get('score_mask') is not None:
        out['score_mask'] = [[False] + list(mask) for mask in data['score_mask']]
    dims = vocab_sizes(specs)
    for field in STRUCT_FIELDS + ('type_event',):
        key = SEQ_KEYS[field]
        if data.get(key) is None:
            continue
        in_set_mode = any(is_set_value(e) for seq in data[key] for e in seq)
        fill = [] if in_set_mode else dims[field]
        out[key] = [[list(fill) if in_set_mode else fill] + list(seq) for seq in data[key]]
    if data.get('text_seqs') is not None:
        in_set_mode = any(is_set_value(e) for seq in data['text_seqs'] for e in seq)
        out['text_seqs'] = [[[] if in_set_mode else ''] + list(seq) for seq in data['text_seqs']]
    for spec in getattr(specs, 'event_fields', None) or ():
        key = 'field_' + spec['name']
        out[key] = [[missing_value(spec)] + list(seq) for seq in data[key]]
    return out
