"""Time splits retaining each entity's conditioning history."""
import copy
import math

from easy_tpp.preprocess.event_fields import field_names, normalize_field
from easy_tpp.preprocess.structured import ID_FIELDS, as_list, is_set_value
from easy_tpp.simulation.base import events

_PER_EVENT_EXTRAS = ('subject', 'predicate', 'object', 'text')


def time_split(records, train_end, valid_end, event_fields=None):
    """Return train/valid/test record lists, split on absolute timestamps.

    Pass data_specs.event_fields as event_fields to retain generic attributes.
    score_start and window_end delimit the compensator span. score_mask
    selects the scored suffix; preceding events remain conditioning history.
    The first event is the model's conditioning anchor, even if marked True.
    Existing observation ends cap each span. Empty prefixes are retained;
    model likelihood/forecast require a nonempty conditioning history.
    """
    if (not math.isfinite(train_end) or not math.isfinite(valid_end)
            or not 0 <= train_end < valid_end):
        raise ValueError('require finite 0 <= train_end < valid_end')
    splits = {'train': [], 'valid': [], 'test': []}
    for sequence_index, record in enumerate(records):
        for spec in event_fields or ():
            normalize_field(record.get(spec['name']), spec, len(record['type_event']), sequence_index)
        has_end = record.get('window_end') is not None
        raw_types = record['type_event']
        structured = (any(is_set_value(e) for e in raw_types)
                      or any(record.get(key) is not None for key in _PER_EVENT_EXTRAS))
        # set-valued marks: the flat mark (first element of the canonically sorted event) checks ranges
        flat_types = [as_list(e)[0] for e in raw_types] if structured else raw_types
        # same-time events are allowed (data kept with tie_policy: keep); a split boundary compares times,
        # so all events at one time fall on the same side
        ts, ks, observed_end = events(record['time_since_start'], flat_types,
                                      record['dim_process'], record.get('window_end'), allow_ties=True)
        if len(record['time_since_last_event']) != len(ts):
            raise ValueError('time_since_last_event must contain one interval per event')
        for name, start, stop in (('train', 0., train_end),
                                  ('valid', train_end, valid_end),
                                  ('test', valid_end, observed_end)):
            # With no supplied end the earlier splits still end at their
            # requested boundaries; test defaults to the final observed event.
            end = min(stop, observed_end) if has_end else stop
            retained = ts < stop if name != 'test' else ts >= 0
            times, types = ts[retained].tolist(), ks[retained].tolist()
            result = copy.deepcopy(record)
            result.update(time_since_start=times, type_event=types,
                          time_since_last_event=list(record['time_since_last_event'][:len(times)]),
                          seq_len=len(times), window_end=end,
                          score_start=max(times[0], min(start, end)) if times else min(start, end),
                          score_mask=[t >= start for t in times])
            if structured:
                # per-event fields follow the retained events; set-valued marks keep their lists
                kept = retained.tolist()
                result['type_event'] = [v for v, keep in zip(raw_types, kept) if keep]
                for key in _PER_EVENT_EXTRAS:
                    if record.get(key) is not None:
                        result[key] = [v for v, keep in zip(record[key], kept) if keep]
            for key in field_names(event_fields):
                result[key] = [v for v, keep in zip(record[key], retained.tolist()) if keep]
            splits[name].append(result)
    return splits
