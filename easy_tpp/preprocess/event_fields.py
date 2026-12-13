"""Validation and missing-value conventions for generic per-event attributes."""
import keyword
import math
from collections.abc import Mapping
from numbers import Integral, Real


RESERVED_NAMES = frozenset((
    'time_since_start', 'time_since_last_event', 'type_event', 'type',
    'subject', 'predicate', 'object', 'text', 'score_mask', 'score_start',
    'window_start', 'window_end', 'seq_len', 'dim_process', 'event_fields',
    'time_seqs', 'time_delta_seqs', 'type_seqs', 'subject_seqs', 'predicate_seqs',
    'object_seqs', 'text_seqs', 'type_set_seqs', 'set_mask', 'set_size',
    'seq_non_pad_mask', 'attention_mask'))


def validate_event_fields(fields):
    """Validate the ordered declaration without coercing names, kinds or class counts."""
    if fields is None:
        return
    if not isinstance(fields, list):
        raise ValueError('data_specs.event_fields must be a list or None')
    seen = set()
    for spec in fields:
        if not isinstance(spec, Mapping):
            raise ValueError('data_specs.event_fields entries must be dictionaries')
        name = spec.get('name')
        if not isinstance(name, str) or not name.isidentifier() or keyword.iskeyword(name):
            raise ValueError(f'data_specs.event_fields: invalid field name {name!r}')
        if name in seen:
            raise ValueError(f'data_specs.event_fields: duplicate name {name!r}')
        if name in RESERVED_NAMES:
            raise ValueError(f'data_specs.event_fields: reserved name {name!r}')
        seen.add(name)
        kind = spec.get('kind')
        if kind not in ('categorical', 'continuous'):
            raise ValueError(f'event field {name!r}: kind must be categorical or continuous')
        if set(spec) - {'name', 'kind', 'num_classes'}:
            raise ValueError(f'event field {name!r}: unknown declaration keys')
        if kind == 'continuous':
            if 'num_classes' in spec:
                raise ValueError(f'event field {name!r}: num_classes is only for categorical fields')
        else:
            count = spec.get('num_classes')
            if isinstance(count, bool) or not isinstance(count, Integral) or count < 2:
                raise ValueError(f'event field {name!r}: num_classes must be an integer >= 2')


def field_names(fields):
    return tuple(spec['name'] for spec in fields or ())


def missing_value(spec):
    return -1 if spec['kind'] == 'categorical' else float('nan')


def normalize_field(values, spec, length, sequence_index):
    """Validate one record column and replace missing values with batch sentinels."""
    where = f"sequence {sequence_index}: event field {spec['name']!r}"
    if not isinstance(values, (list, tuple)) or len(values) != length:
        raise ValueError(f'{where} must be a per-event list of length {length}')
    result = []
    for index, value in enumerate(values):
        if value is None:
            result.append(missing_value(spec))
        elif spec['kind'] == 'categorical':
            if (isinstance(value, bool) or not isinstance(value, Integral)
                    or not 0 <= value < spec['num_classes']):
                raise ValueError(f"{where}, event {index}: expected integer in [0, {spec['num_classes']}) or None")
            result.append(int(value))
        else:
            if isinstance(value, bool) or not isinstance(value, Real) or math.isinf(value):
                raise ValueError(f'{where}, event {index}: expected finite continuous value or None/NaN')
            result.append(float(value))
    return result
