"""Structured and set-valued event fields.

Per-event fields of a record (all optional):

* ``type_event`` (alias ``type``): an int, or a list of ints (a set/multiset of flat marks);
* ``subject``, ``predicate``, ``object``: an int, or equally long lists of ints (a set of
  triples; element ``j`` is ``(subject[j], predicate[j], object[j])``);
* ``text``: a string, or a list of strings for set events; carried, never tensorised.

The model-facing flat mark ``type_seqs`` is a representative id only: the projected field
(``type_event`` or ``predicate``, see ``mark_projection``) for scalar events, and the first
element after the canonical sort for set events.
"""
from typing import Dict, List, Optional

import numpy as np

from easy_tpp.utils import logger

STRUCT_FIELDS = ('subject', 'predicate', 'object')
ID_FIELDS = ('type_event',) + STRUCT_FIELDS
MARK_PROJECTIONS = ('type_event', 'predicate')
# batch key / data-dict column of each id field
SEQ_KEYS = {'type_event': 'type_set_seqs', 'subject': 'subject_seqs',
            'predicate': 'predicate_seqs', 'object': 'object_seqs'}


def is_set_value(value) -> bool:
    return isinstance(value, (list, tuple, np.ndarray))


def as_list(value) -> list:
    if isinstance(value, np.ndarray):
        return value.tolist()
    return list(value) if is_set_value(value) else [value]


def validate_structured_specs(dim_subject=None, dim_object=None, dim_entity=None, dim_predicate=None,
                              mark_projection='type_event', max_set_size=None):
    """Validate the structured-event keys of ``data_specs``; raise ValueError."""
    for name, value in (('dim_subject', dim_subject), ('dim_object', dim_object),
                        ('dim_entity', dim_entity), ('dim_predicate', dim_predicate),
                        ('max_set_size', max_set_size)):
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
            raise ValueError(f'data_specs.{name} must be None or a positive integer, got {value!r}')
    if dim_entity is not None and (dim_subject is not None or dim_object is not None):
        raise ValueError('data_specs.dim_entity (shared subject/object vocabulary) is mutually exclusive '
                         'with dim_subject and dim_object')
    if mark_projection not in MARK_PROJECTIONS:
        raise ValueError(f'data_specs.mark_projection must be one of {MARK_PROJECTIONS}, got {mark_projection!r}')


def resolve_type_alias(type_event, alias, where=''):
    """Return the ``type_event`` values given the optional ``type`` alias (error on conflict)."""
    if alias is None:
        return type_event
    if type_event is None:
        return alias
    if list(map(_plain, type_event)) != list(map(_plain, alias)):
        raise ValueError(f"{where}: both 'type_event' and its alias 'type' are present and differ")
    return type_event


def _plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def sort_event(event: Dict, mark_key: str = 'type_event') -> Dict:
    """Canonically order the elements of one (set) event.

    ``event`` maps field names to ints or lists; ``text`` is optional. All id fields become
    lists of equal length, sorted by (mark, subject, object, predicate, type) where the mark is
    ``mark_key`` (falling back to ``predicate``/``type_event`` when absent); ties keep input
    order. A ``text`` list of the same length is permuted with the elements, otherwise it is
    returned unchanged. Repeated identical elements are kept (multiset).
    """
    ids = {f: as_list(v) for f, v in event.items() if f in ID_FIELDS and v is not None}
    lengths = {len(v) for v in ids.values()}
    if len(lengths) > 1:
        raise ValueError(f'fields of one event must have equal lengths, got {sorted(lengths)} for '
                         f'{ {f: len(v) for f, v in ids.items()} }')
    n = lengths.pop() if lengths else 0
    if ids and n == 0:
        raise ValueError('set-valued events must be non-empty')
    mark = mark_key if mark_key in ids else next((f for f in ('predicate', 'type_event') if f in ids), None)
    order = [f for f in ([mark] if mark else []) + ['subject', 'object', 'predicate', 'type_event']
             if f in ids]
    order = list(dict.fromkeys(order))
    perm = sorted(range(n), key=lambda i: (tuple(ids[f][i] for f in order), i))
    out = {f: [v[i] for i in perm] for f, v in ids.items()}
    if event.get('text') is not None:
        text = event['text']
        texts = as_list(text)
        out['text'] = [texts[i] for i in perm] if len(texts) == n else texts
    return out


def group_tie_statistics(records, mark_key: str = 'type_event') -> Dict:
    """Describe groups of events with equal timestamps (before merging).

    Returns num_groups (runs of equal time with at least 2 events), group_sizes (size -> count,
    measured in elements, i.e. list-valued events count every element), largest_group,
    events_in_groups, groups_with_repeats (groups with at least one repeated identical
    element), multiplicities (m -> number of distinct elements occurring m times in a group)
    and max_multiplicity. An element is the tuple of its id fields.
    """
    from easy_tpp.preprocess.ties import _groups, _n_events
    sizes: Dict[int, int] = {}
    mult: Dict[int, int] = {}
    num_groups = events_in = with_repeats = 0
    largest = 1
    for record in records:
        n = _n_events(record)
        fields = [f for f in ID_FIELDS if record.get(f) is not None]
        for start, size in _groups(record['time_since_start'], n):
            elements = []
            for k in range(start, start + size):
                lists = {f: as_list(record[f][k]) for f in fields}
                count = max((len(v) for v in lists.values()), default=1)
                elements.extend(tuple(lists[f][j] for f in fields) for j in range(count))
            counts: Dict = {}
            for element in elements:
                counts[element] = counts.get(element, 0) + 1
            num_groups += 1
            events_in += size
            largest = max(largest, len(elements))
            sizes[len(elements)] = sizes.get(len(elements), 0) + 1
            if any(c > 1 for c in counts.values()):
                with_repeats += 1
            for c in counts.values():
                mult[c] = mult.get(c, 0) + 1
    return {'num_groups': num_groups, 'group_sizes': dict(sorted(sizes.items())),
            'largest_group': largest if num_groups else 1, 'events_in_groups': events_in,
            'groups_with_repeats': with_repeats, 'multiplicities': dict(sorted(mult.items())),
            'max_multiplicity': max(mult) if mult else 1}


def vocab_sizes(specs) -> Dict[str, Optional[int]]:
    """Vocabulary size (= padding id) of every id field from a data_specs object."""
    entity = getattr(specs, 'dim_entity', None)
    return {'type_event': getattr(specs, 'num_event_types', None),
            'subject': entity if entity is not None else getattr(specs, 'dim_subject', None),
            'object': entity if entity is not None else getattr(specs, 'dim_object', None),
            'predicate': getattr(specs, 'dim_predicate', None)}


def finalize_structured(data: Dict, specs, mark_key: str, split: str = '') -> Dict:
    """Normalise structured/set fields of a loaded split and project the flat marks.

    Data without any new field is returned unchanged (same object). Otherwise returns a copy
    whose ``type_seqs`` is the flat projection and with ``subject_seqs``/``predicate_seqs``/
    ``object_seqs`` (scalar or list per event: a field is in set mode when any of its events is
    a list, then every event is a list), ``type_set_seqs`` (set-valued ``type_event``) and
    ``text_seqs``. Elements of set events are canonically sorted, ``max_set_size`` truncates.
    """
    from_predicate = data.get('type_from_predicate', False)
    present = [f for f in STRUCT_FIELDS if data.get(SEQ_KEYS[f]) is not None]
    text = data.get('text_seqs')
    if getattr(specs, 'mark_projection', 'type_event') == 'predicate' and 'predicate' not in present:
        raise ValueError("data_specs.mark_projection='predicate' requires a 'predicate' field in the data")
    type_seqs = data['type_seqs']
    type_is_set = any(is_set_value(e) for seq in type_seqs for e in seq)
    if not present and text is None and not type_is_set and not from_predicate:
        return data

    fields = {f: data[SEQ_KEYS[f]] for f in present}
    if not from_predicate:
        fields['type_event'] = type_seqs
    elif 'predicate' not in fields:
        raise ValueError("'type' is absent and no 'predicate' field can replace it")
    set_mode = {f: any(is_set_value(e) for seq in col for e in seq) for f, col in fields.items()}
    mark = mark_key if mark_key in fields else 'predicate'
    dims = vocab_sizes(specs)
    for f in fields:
        if dims[f] is None:
            need = {'type_event': 'num_event_types', 'predicate': 'dim_predicate',
                    'subject': 'dim_subject or dim_entity', 'object': 'dim_object or dim_entity'}[f]
            raise ValueError(f"data_specs.{need} is required because the data contain {f!r}")
    max_set = getattr(specs, 'max_set_size', None)
    set_fields = [f for f in fields if set_mode[f]]
    num_seq = len(type_seqs)
    out = {f: [] for f in fields}
    text_out: Optional[List] = [] if text is not None else None
    flat: List[List[int]] = []
    truncated = 0
    for i in range(num_seq):
        length = len(type_seqs[i])
        for f, col in fields.items():
            if len(col[i]) != length:
                raise ValueError(f'{split} sequence {i}: field {f!r} has {len(col[i])} events, '
                                 f'expected {length}')
        if text is not None and len(text[i]) != length:
            raise ValueError(f'{split} sequence {i}: text has {len(text[i])} events, expected {length}')
        seqs = {f: [] for f in fields}
        tseq: List = []
        fseq: List[int] = []
        for j in range(length):
            if set_fields:
                ev = {f: fields[f][i][j] for f in set_fields}
                if text is not None:
                    ev['text'] = text[i][j]
                ev = sort_event(ev, mark)
                size = len(ev[set_fields[0]])
                if max_set and size > max_set:
                    truncated += 1
                    ev = {f: v[:max_set] if isinstance(v, list) and len(v) == size else v
                          for f, v in ev.items()}
                for f in set_fields:
                    seqs[f].append(ev[f])
                if text is not None:
                    tseq.append(ev['text'])
            elif text is not None:
                tseq.append(text[i][j])
            for f in fields:
                if not set_mode[f]:
                    seqs[f].append(fields[f][i][j])
            fseq.append(seqs[mark][-1][0] if set_mode[mark] else seqs[mark][-1])
        for f in fields:
            out[f].append(seqs[f])
        if text_out is not None:
            text_out.append(tseq)
        flat.append(fseq)
    for f, col in out.items():
        bad = next((v for seq in col for e in seq for v in as_list(e) if v >= dims[f] or v < -1), None)
        if bad is not None:
            raise ValueError(f'{split}: value {bad} of field {f!r} is outside the vocabulary [0, {dims[f]})')
    if truncated:
        logger.warning(f'Split {split!r}: {truncated} events had more than max_set_size={max_set} '
                       f'elements; kept the first {max_set} after the canonical sort.')
    data = dict(data)
    data.pop('type_from_predicate', None)
    data['type_seqs'] = flat
    for f in present:
        data[SEQ_KEYS[f]] = out[f]
    if not from_predicate and set_mode['type_event']:
        data['type_set_seqs'] = out['type_event']
    if text_out is not None:
        data['text_seqs'] = text_out
    return data
