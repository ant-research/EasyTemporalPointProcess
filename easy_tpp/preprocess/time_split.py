"""Time splits retaining each entity's conditioning history."""
import copy
import math

from easy_tpp.simulation.base import events


def time_split(records, train_end, valid_end):
    """Return train/valid/test record lists, split on absolute timestamps.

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
    for record in records:
        has_end = record.get('window_end') is not None
        ts, ks, observed_end = events(record['time_since_start'], record['type_event'],
                                      record['dim_process'], record.get('window_end'))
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
            splits[name].append(result)
    return splits
