"""Time-point forecasts using conditional, marked thinning paths."""
import contextlib
import copy
import math
from dataclasses import dataclass

import torch


@dataclass
class ForecastResult:
    """Tensors use original time units and type-index order.

    Quantile arrays have the requested quantile axis first. Next-event waits
    are right censored: infinity means the quantile lies beyond the horizon.
    The intensity curve conditions on no additional events after the history.
    With set-valued marks (model_config.set_marks) every sampled event is a group:
    counts and first-occurrence times count every element of a group, and the
    marks of sample paths are lists of types.
    """

    grid: torch.Tensor
    intensity: torch.Tensor | None
    event_probability: torch.Tensor
    expected_count: torch.Tensor
    count_quantiles: torch.Tensor
    time_to_next_event_quantiles: torch.Tensor
    time_to_next_event_quantiles_overall: torch.Tensor
    sample_paths: list
    quantiles: tuple


def _empirical_quantiles(values, quantiles):
    # Inverse empirical CDF avoids interpolation of finite values with infinity.
    indices = (quantiles * values.size(0)).ceil().long().sub(1).clamp_min(0)
    return values.sort(dim=0).values.index_select(0, indices)


@torch.no_grad()
def forecast(model, history, t0, horizon, num_paths, quantiles, grid, generator, seed):
    """Isolate all random draws, including auxiliary draws inside model helpers."""
    if generator is not None and seed is not None:
        raise ValueError('Pass either generator or seed, not both')
    device = next(model.parameters()).device
    if seed is not None:
        generator = torch.Generator(device=device).manual_seed(seed)
    elif generator is None:
        generator = torch.Generator(device=device)
        generator.seed()
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == 'cuda' else []
    with torch.random.fork_rng(devices=devices):
        # Helpers that internally draw integration nodes also use a private
        # stream; restore the caller's global CPU/CUDA RNG states on exit.
        auxiliary_seed = int(torch.randint(0, 2 ** 31, (), device=device, generator=generator))
        torch.random.default_generator.manual_seed(auxiliary_seed)
        if device.type == 'cuda':
            with torch.cuda.device(device):
                torch.cuda.manual_seed(auxiliary_seed)
        return _forecast(model, history, t0, horizon, num_paths, quantiles, grid, generator)


def _forecast(model, history, t0, horizon, num_paths, quantiles, grid, generator):
    # The tie head puts a point mass at a zero wait, which has no finite intensity: such models
    # sample their paths directly from their own next-event distribution (sample_next_waits).
    direct = (getattr(model, 'samples_directly', False) or bool(getattr(model, 'tie_head', False))) and callable(getattr(model, 'sample_next_waits', None))
    if not direct:
        model._validate_prefix_intensity('forecast')
    set_mode = bool(getattr(model, 'set_marks', False))
    structured = set_mode and bool(getattr(model, 'structured_marks', False))
    intensity_fn = getattr(model, 'compute_intensities_at_sample_times', None)
    if model.event_sampler is None or not callable(intensity_fn):
        raise NotImplementedError(
            f'{type(model).__name__}.forecast requires multi-step generation '
            'with a thinning configuration and a marked intensity/hazard helper')
    if not math.isfinite(t0) or not math.isfinite(horizon) or horizon <= 0:
        raise ValueError('t0 must be finite and horizon must be finite and positive')
    if (isinstance(num_paths, bool) or not math.isfinite(num_paths)
            or int(num_paths) != num_paths or num_paths < 1):
        raise ValueError('num_paths must be a positive integer')
    num_paths = int(num_paths)
    quantiles = tuple(quantiles)
    if not quantiles or any(not math.isfinite(q) or not 0 <= q <= 1 for q in quantiles):
        raise ValueError('quantiles must be nonempty and lie in [0, 1]')
    device, dtype, scale, times, deltas, marks, sets, set_mask = _parse_history(model, history, t0, set_mode, direct)

    def bound(ks, ss, sm):
        if not set_mode:
            return contextlib.nullcontext()
        if structured:      # groups of (predicate, subject, object) triples [P, L, M, 3]
            return model.layer_type_emb.bind_set(ks, ss[..., 0], sm, subject=ss[..., 1], obj=ss[..., 2])
        return model.layer_type_emb.bind_set(ks, ss, sm)
    output_grid = (torch.linspace(t0, t0 + horizon, 101, device=device, dtype=dtype)
                   if grid is None else torch.as_tensor(grid, device=device, dtype=dtype))
    if (output_grid.ndim != 1 or output_grid.numel() < 2
            or not torch.isfinite(output_grid).all()
            or (output_grid[1:] <= output_grid[:-1]).any()
            or not torch.isclose(output_grid[0], output_grid.new_tensor(t0))
            or not torch.isclose(output_grid[-1], output_grid.new_tensor(t0 + horizon))):
        raise ValueError('grid must increase strictly from t0 to t0 + horizon')

    history_fields = _parse_history_fields(model, history, marks)

    def query(ts, ds, ks, offsets):
        # Helpers may need a sample axis at every history position, even when
        # only the last position is returned (including IntensityFree).
        offsets = offsets.expand(-1, ts.size(1), -1).clone()
        return intensity_fn(ts, ds, ks, offsets, max_steps=ts.size(1),
                            compute_last_step_only=True, **({'fields': history_fields} if history_fields else {}))[:, -1:]

    curve = None
    if direct:
        return _forecast_direct(model, times, deltas, marks, t0, horizon, num_paths, quantiles,
                                output_grid, generator, query if model.forecast_intensity else None, fields=history_fields)
    if model.forecast_intensity:
        offsets = output_grid[None, None] / scale - times[:, -1:, None]
    sampler = copy.copy(model.event_sampler)
    sampler.num_sample = 1
    sampler.device = device
    ts, ds, ks = (v.expand(num_paths, -1).clone() for v in (times, deltas, marks))
    ss = sm = None
    if set_mode:
        ss, sm = (v.expand(num_paths, *v.shape[1:]).clone() for v in (sets, set_mask))
    active = torch.arange(num_paths, device=device)
    cursor = ts.new_full((num_paths, 1), t0 / scale)
    end = (t0 + horizon) / scale
    counts = ts.new_zeros(num_paths, model.num_event_types)
    first = ts.new_full((num_paths, model.num_event_types), float('inf'))
    overall = ts.new_full((num_paths,), float('inf'))
    paths = [([], []) for _ in range(num_paths)]
    was_training = model.training
    try:
        model.eval()
        # Evaluate the curve and all path queries in evaluation mode.
        if model.forecast_intensity:
            with bound(marks, sets, set_mask) if set_mode else contextlib.nullcontext():
                curve = query(times, deltas, marks, offsets)[0, 0] / scale
        while active.numel():
            elapsed = cursor - ts[:, -1:]
            remaining = end - cursor

            def shifted_intensity(t, d, k, samples, **kwargs):
                return query(t, d, k, samples[:, -1:] + elapsed[..., None])

            with bound(ks, ss, sm):
                draws, _ = sampler.draw_next_time_one_step(
                    ts, ds, ks, remaining, shifted_intensity,
                    compute_last_step_only=True, generator=generator)
            wait = draws[:, 0, 0]
            keep = wait < remaining[:, 0]  # boundary draws are censored
            if not keep.any():
                break
            active, ts, ds, ks, cursor, wait = (
                value[keep] for value in (active, ts, ds, ks, cursor, wait))
            if set_mode:
                ss, sm = ss[keep], sm[keep]
            next_times = cursor + wait[:, None]
            # A positive wait below the float spacing at the current time rounds away (bursty
            # processes, float32): move such events to the next representable time, a change
            # smaller than the resolution of the time inputs, so paths stay strictly increasing.
            stuck = next_times <= cursor
            if stuck.any():
                next_times = torch.where(stuck, torch.nextafter(cursor, torch.full_like(cursor, float('inf'))),
                                         next_times)
            next_deltas = next_times - ts[:, -1:]
            with bound(ks, ss, sm):
                intensities = query(ts, ds, ks, next_deltas[..., None])[:, 0, 0]
            absolute_times = next_times[:, 0] * scale
            waits = absolute_times - t0
            if set_mode:
                group = _sample_group(model, ts, ds, ks, ss, sm, next_deltas,
                                      intensities[:, :model.num_event_types], generator, bound)
                # representative: the member with the largest intensity
                member_lambda = intensities[:, :model.num_event_types].masked_fill(group <= 0, -float('inf'))
                next_marks = member_lambda.argmax(-1, keepdim=True)
                present = group > 0
                counts[active] += group.to(counts.dtype)
                first[active] = torch.where(present, torch.minimum(first[active], waits[:, None]), first[active])
                overall[active] = torch.minimum(overall[active], waits)
                if structured:
                    triples, real = _sample_triples(model, bound, ks, ds, ss, sm, next_deltas, group, generator)
                    for row, path_id in enumerate(active.tolist()):
                        paths[path_id][0].append(float(absolute_times[row]))
                        paths[path_id][1].append([tuple(e) for e in triples[row][real[row]].tolist()])
                    ss, sm = _append_triples(model, ss, sm, triples, real)
                else:
                    for row, path_id in enumerate(active.tolist()):
                        members = torch.repeat_interleave(
                            torch.arange(model.num_event_types, device=device), group[row].long()).tolist()
                        paths[path_id][0].append(float(absolute_times[row]))
                        paths[path_id][1].append(members)
                    ss, sm = model._append_set(ss, sm, group)
            else:
                next_marks = torch.multinomial(intensities, 1, generator=generator)
                mark_indices = next_marks[:, 0]
                counts[active, mark_indices] += 1
                first[active, mark_indices] = torch.minimum(first[active, mark_indices], waits)
                overall[active] = torch.minimum(overall[active], waits)
                for row, path_id in enumerate(active.tolist()):
                    mark = int(next_marks[row, 0])
                    paths[path_id][0].append(float(absolute_times[row]))
                    paths[path_id][1].append(mark)
            ts = torch.cat((ts, next_times), -1)
            ds = torch.cat((ds, next_deltas), -1)
            ks = torch.cat((ks, next_marks), -1)
            cursor = next_times
    finally:
        model.train(was_training)
    q = ts.new_tensor(quantiles)
    return ForecastResult(
        output_grid, curve, counts.gt(0).to(dtype).mean(0), counts.mean(0),
        _empirical_quantiles(counts, q), _empirical_quantiles(first, q),
        _empirical_quantiles(overall, q), paths, quantiles)


def _sample_group(model, ts, ds, ks, ss, sm, next_deltas, intensities, generator, bound=None):
    """Draw the group of the next event, counts [P, K], from the set distribution of ``model``.

    count: independent Poisson counts with means ``p_k s`` conditioned on a nonempty group, i.e. a
    zero-truncated Poisson size N with mean parameter s and a multinomial over the type shares p_k.
    The size is drawn exactly as the first arrival time T of a rate-s Poisson process on [0, 1]
    given at least one arrival, plus Poisson(s (1 - T)) further arrivals.
    bernoulli: independent inclusions q_k conditioned on a nonempty set: the first included type k
    has probability q_k prod_{j<k} (1 - q_j) (normalised), and later types are drawn independently.
    """
    heads = model.set_heads
    with (bound(ks, ss, sm) if bound is not None else model.layer_type_emb.bind_set(ks, ss, sm)):
        embeddings = model.layer_type_emb(ks)
    h = heads.history(embeddings, torch.cat((ds, next_deltas), -1))[:, -1]
    lam = intensities.clamp_min(torch.finfo(intensities.dtype).tiny)
    log_share = lam.log() - torch.logsumexp(lam.log(), dim=-1, keepdim=True)
    num_paths, num_types = lam.shape
    counts = lam.new_zeros(num_paths, num_types)
    if heads.distribution == 'count':
        size = heads.head(h).squeeze(-1).clamp(min=-30.0, max=15.0).exp().to(lam.dtype)
        u = torch.rand(size.shape, generator=generator, device=size.device, dtype=size.dtype)
        first_arrival = (-torch.log1p(u * torch.expm1(-size)) / size).clamp(0, 1)
        total = 1 + torch.poisson(size * (1 - first_arrival), generator=generator)
        share = log_share.exp()
        for row in range(num_paths):
            draws = torch.multinomial(share[row], int(total[row]), replacement=True, generator=generator)
            counts[row] = torch.bincount(draws, minlength=num_types).to(counts.dtype)
        return counts
    logits = heads.head(h).to(lam.dtype) + log_share
    q = torch.sigmoid(logits)
    log_none_before = torch.cumsum(torch.nn.functional.logsigmoid(-logits), dim=-1) \
        - torch.nn.functional.logsigmoid(-logits)
    first = torch.multinomial(q * log_none_before.exp(), 1, generator=generator)
    later = torch.arange(num_types, device=lam.device)[None, :] > first
    draws = torch.bernoulli(q, generator=generator).to(counts.dtype)
    counts = torch.where(later, draws, counts)
    return counts.scatter(-1, first, 1.0)


def _parse_history(model, history, t0, set_mode=False, direct=False):
    """Validate one history (raw mapping or single-row batch, original units) for a query from ``t0``.

    Returns device, dtype, time scale, and the history as model-unit tensors [1, L] (times, deltas,
    marks) plus, with set-valued marks, the groups [1, L, M] and their mask (else None). For groups of
    structured events (``structured_marks`` too) every event is a list of (predicate, subject, object)
    triples and the groups are [1, L, M, 3] (padding: pad id, subject and object vocabulary sizes).
    """
    for spec in getattr(model, 'event_fields', ()):
        if 'field_' + spec['name'] not in history:
            raise ValueError(f"history is missing declared event field '{spec['name']}'")
    structured = set_mode and bool(getattr(model, 'structured_marks', False))
    parameter = next(model.parameters())
    # S2P2 has complex state parameters, but times and forecast summaries are real.
    device, dtype = parameter.device, parameter.real.dtype
    scale = model.time_scale
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError('time_scale must be finite and positive')
    # Raw mappings and single-row batches are both in original units.
    raw_deltas = None
    groups = None
    if 'times' in history or 'time_since_start' in history:
        if 'times' in history:
            raw_times, raw_types = history['times'], history['types']
        else:
            raw_times, raw_types = history['time_since_start'], history['type_event']
            raw_deltas = history.get('time_since_last_event')
        if structured:
            groups = [[tuple(e) for e in (t if t and isinstance(t[0], (list, tuple)) else [t])]
                      for t in raw_types]
            if any(not g or any(len(e) != 3 for e in g) for g in groups):
                raise ValueError('every event of a structured group history is a nonempty list of '
                                 '(predicate, subject, object) triples')
            raw_types = [min(e[0] for e in g) for g in groups]
        elif set_mode:
            groups = [list(t) if isinstance(t, (list, tuple)) else [t] for t in raw_types]
            if any(not g for g in groups):
                raise ValueError('every event of a set-valued history needs at least one type')
            raw_types = [min(g) for g in groups]
    else:
        raw_times, raw_deltas, raw_types, mask, _ = model.resolve_batch_inputs(history)
        raw_times = torch.as_tensor(raw_times, device=device)
        raw_types = torch.as_tensor(raw_types, device=device)
        if raw_times.ndim != 2 or raw_times.size(0) != 1:
            raise ValueError('forecast requires exactly one history sequence')
        mask = raw_types.ne(model.pad_token_id) if mask is None else torch.as_tensor(mask, device=device).bool()
        if raw_deltas is not None:
            raw_deltas = torch.as_tensor(raw_deltas, device=device)[mask]
        raw_times, raw_types = raw_times[mask], raw_types[mask]
        if structured and model._structured_group(history) is not None:
            fields = model._structured_group(history)
            parts = [torch.as_tensor(fields[key], device=device)[0][mask[0]] for key in ('predicate', 'subject', 'object')]
            set_mask = torch.as_tensor(history['set_mask'], device=device)[0][mask[0]].bool()
            groups = [list(zip(*(part[i][set_mask[i]].tolist() for part in parts))) for i in range(len(set_mask))]
        elif set_mode and history.get('type_set_seqs') is not None:
            type_set = torch.as_tensor(history['type_set_seqs'], device=device)[0][mask[0]]
            set_mask = torch.as_tensor(history['set_mask'], device=device)[0][mask[0]].bool()
            groups = [row[keep].tolist() for row, keep in zip(type_set, set_mask)]
    times = torch.as_tensor(raw_times, dtype=dtype, device=device)
    marks = torch.as_tensor(raw_types, device=device)
    if times.ndim != 1 or marks.shape != times.shape or times.numel() == 0:
        raise ValueError('history must contain nonempty, equally sized time and type vectors')
    # with the tie head a history may contain same-time events (zero waits)
    # a history may contain same-time events (zero waits, e.g. data kept with tie_policy: keep)
    decreasing = times[1:] < times[:-1]
    if (not torch.isfinite(times).all() or (times < 0).any()
            or decreasing.any() or (times >= t0).any()):
        raise ValueError('history times must be finite, nonnegative, non-decreasing and strictly before t0')
    if (not torch.isfinite(marks).all() or (marks != marks.long()).any()
            or (marks < 0).any() or (marks >= model.num_event_types).any()):
        raise ValueError('history types must be integer event-type indices')
    times = times[None] / scale
    marks = marks.long()[None]
    if structured:
        if groups is None:
            raise ValueError('a structured group history needs (predicate, subject, object) triples per event')
        limits = (model.num_event_types, model.layer_type_emb.num_subjects, model.layer_type_emb.num_objects)
        if any(int(v) != v or not 0 <= v < n for g in groups for e in g for v, n in zip(e, limits)):
            raise ValueError('history triples must hold integer predicate, subject and object indices')
        width = max(len(g) for g in groups)
        pad = marks.new_tensor([model.pad_token_id, limits[1], limits[2]])
        sets = pad.expand(1, len(groups), width, 3).clone()
        set_mask = torch.zeros((1, len(groups), width), dtype=torch.bool, device=device)
        for i, g in enumerate(groups):
            sets[0, i, :len(g)] = torch.as_tensor([[int(v) for v in e] for e in g], device=device)
            set_mask[0, i, :len(g)] = True
    elif set_mode:
        if groups is None:
            groups = [[int(k)] for k in marks[0].tolist()]
        if any(not g or min(g) < 0 or max(g) >= model.num_event_types or any(int(v) != v for v in g)
               for g in groups):
            raise ValueError('history groups must be nonempty lists of integer event-type indices')
        width = max(len(g) for g in groups)
        sets = marks.new_full((1, len(groups), width), model.pad_token_id)
        set_mask = torch.zeros((1, len(groups), width), dtype=torch.bool, device=device)
        for i, g in enumerate(groups):
            sets[0, i, :len(g)] = torch.as_tensor([int(v) for v in g], device=device)
            set_mask[0, i, :len(g)] = True

    deltas = torch.cat((torch.zeros_like(times[:, :1]), times[:, 1:] - times[:, :-1]), -1)
    if raw_deltas is not None:
        supplied = torch.as_tensor(raw_deltas, dtype=dtype, device=device)
        if supplied.shape != marks.shape[1:] or not torch.isfinite(supplied).all() or (supplied < 0).any():
            raise ValueError('history intervals must be finite, nonnegative and match the history shape')
        if not torch.allclose(supplied[None, 1:] / scale, deltas[:, 1:]):
            raise ValueError('history intervals must agree with the absolute times')
        deltas = supplied[None] / scale
    if not set_mode:
        sets = set_mask = None
    return device, dtype, scale, times, deltas, marks, sets, set_mask


MAX_CONSECUTIVE_TIES = 10000


def _parse_history_fields(model, history, marks):
    """Field history in original units, compacted with the time/type history mask."""
    fields = {}
    for spec in getattr(model, 'event_fields', ()):
        name = spec['name']
        key = 'field_' + name
        if key not in history:
            raise ValueError(f"history is missing declared event field '{name}'")
        dtype = torch.long if spec['kind'] == 'categorical' else next(model.parameters()).real.dtype
        value = torch.as_tensor(history[key], device=marks.device)
        if spec['kind'] == 'categorical' and (not torch.isfinite(value).all() or (value != value.long()).any()):
            raise ValueError(f"history event field '{name}' must contain integer class indices or -1")
        value = value.to(dtype=dtype)
        if 'type_seqs' in history:
            types = torch.as_tensor(history['type_seqs'], device=marks.device)
            mask = history.get('seq_non_pad_mask', history.get('batch_non_pad_mask'))
            mask = types.ne(model.pad_token_id) if mask is None else torch.as_tensor(mask, device=marks.device).bool()
            if value.shape != types.shape:
                raise ValueError(f"history event field '{name}' must match type_seqs shape")
            value = value[mask][None]
        elif value.ndim == 1:
            value = value[None]
        if value.shape != marks.shape:
            raise ValueError(f"history event field '{name}' must match the history length")
        fields[name] = value
    return fields


def _forecast_direct(model, times, deltas, marks, t0, horizon, num_paths, quantiles, grid, generator, query, fields=None):
    """Sample paths from the model's own next-event distribution (point mass at zero allowed).

    The first wait is conditioned on no event in (last event, t0], so it is not a tie; later waits are
    a tie (the same time as the previous event) or a draw from the continuous part. A path stops at
    the horizon, or after MAX_CONSECUTIVE_TIES ties in a row (one RuntimeWarning).
    """
    import warnings
    scale = model.time_scale
    end = (t0 + horizon) / scale
    num_types = model.num_event_types
    ts, ds, ks = (v.expand(num_paths, -1).clone() for v in (times, deltas, marks))
    fs = {name: v.expand(num_paths, -1).clone() for name, v in (fields or {}).items()}
    counts = ts.new_zeros(num_paths, num_types)
    first = ts.new_full((num_paths, num_types), float('inf'))
    overall = ts.new_full((num_paths,), float('inf'))
    paths = [([], []) for _ in range(num_paths)]
    if fs:
        paths = [dict(times=[], types=[], fields={name: [] for name in fs}) for _ in range(num_paths)]
    curve = None
    active = torch.arange(num_paths, device=ts.device)
    min_wait = t0 / scale - ts[:, -1]
    run = torch.zeros(num_paths, dtype=torch.long, device=ts.device)
    capped = 0
    was_training = model.training
    try:
        model.eval()
        if query is not None:
            # hazard of the continuous part given no further event: the tie mass cancels for t > t_n
            offsets = grid[None, None] / scale - times[:, -1:, None]
            curve = query(times, deltas, marks, offsets)[0, 0] / scale
        while active.numel():
            waits, kinds = model.sample_next_waits(ds, ks, min_wait=min_wait, generator=generator, **({'fields': fs} if fs else {}))
            next_times = ts[:, -1] + waits
            keep = next_times < end
            run = torch.where(waits > 0, torch.zeros_like(run), run + 1)
            over = run > MAX_CONSECUTIVE_TIES
            capped += int((keep & over).sum())
            keep = keep & ~over
            if not keep.any():
                break
            active, ts, ds, ks, waits, kinds, next_times, run = (
                value[keep] for value in (active, ts, ds, ks, waits, kinds, next_times, run))
            if fs:
                fs = {name: v[keep] for name, v in fs.items()}
                sampled = model.sample_next_fields(ds, ks, fs, waits, kinds, generator=generator)
            absolute = next_times * scale
            lead = absolute - t0
            counts[active, kinds] += 1
            first[active, kinds] = torch.minimum(first[active, kinds], lead)
            overall[active] = torch.minimum(overall[active], lead)
            for row, path_id in enumerate(active.tolist()):
                if fs:
                    paths[path_id]['times'].append(float(absolute[row]))
                    paths[path_id]['types'].append(int(kinds[row]))
                    for name, v in sampled.items():
                        paths[path_id]['fields'][name].append(v[row].item())
                else:
                    paths[path_id][0].append(float(absolute[row]))
                    paths[path_id][1].append(int(kinds[row]))
            ts = torch.cat((ts, next_times[:, None]), -1)
            ds = torch.cat((ds, waits[:, None]), -1)
            ks = torch.cat((ks, kinds[:, None]), -1)
            if fs:
                fs = {name: torch.cat((v, sampled[name][:, None]), 1) for name, v in fs.items()}
            min_wait = None
    finally:
        model.train(was_training)
    if capped:
        warnings.warn(f'{capped} forecast path(s) stopped after {MAX_CONSECUTIVE_TIES} consecutive '
                      'same-time events.', RuntimeWarning, stacklevel=3)
    q = ts.new_tensor(quantiles)
    dtype = counts.dtype
    return ForecastResult(
        grid, curve, counts.gt(0).to(dtype).mean(0), counts.mean(0),
        _empirical_quantiles(counts, q), _empirical_quantiles(first, q),
        _empirical_quantiles(overall, q), paths, quantiles)


def _group_slots(counts, width=None):
    """Element slots of groups given as counts [P, K]: the mark of each slot [P, W] and which slots are real."""
    counts = counts.round().long().clamp_min(0)
    width = width or max(int(counts.sum(-1).max().item()), 1)
    cumulative = counts.cumsum(-1)
    slots = torch.arange(width, device=counts.device)
    mark = (cumulative[:, None, :] <= slots[None, :, None]).sum(-1).clamp(max=counts.shape[-1] - 1)
    return mark, slots[None, :] < cumulative[:, -1:]


def _sample_triples(model, bound, ks, ds, ss, sm, next_deltas, group, generator):
    """Draw the subject and object of every element of the next groups (predicate counts ``group``
    [P, K]) from the structured heads: triples [P, W, 3] and the real elements [P, W]."""
    heads, marks = model.structured_heads, model.layer_type_emb
    with bound(ks, ss, sm):
        embeddings = marks(ks)
    h = heads.history_from_embeddings(embeddings, torch.cat((ds, next_deltas), -1))[:, -1]
    predicate, real = _group_slots(group)
    he = h[:, None, :].expand(-1, predicate.shape[1], -1)
    subject_probs = torch.softmax(heads.subject_logits(marks, he, predicate), -1)
    subject = torch.multinomial(subject_probs.flatten(0, 1), 1, generator=generator).view_as(predicate)
    object_probs = torch.softmax(heads.object_logits(marks, he, predicate, subject), -1)
    obj = torch.multinomial(object_probs.flatten(0, 1), 1, generator=generator).view_as(predicate)
    return torch.stack([predicate, subject, obj], -1), real


def _append_triples(model, ss, sm, triples, real):
    """Append one group of triples per path ([P, W, 3], real [P, W]) to the groups [P, L, M, 3]."""
    pad = ss.new_tensor([model.pad_token_id, model.layer_type_emb.num_subjects, model.layer_type_emb.num_objects])
    width = max(ss.shape[2], triples.shape[1])

    def widen(values, mask):
        extra = width - values.shape[-2]
        if extra:
            values = torch.cat([values, pad.expand(*values.shape[:-2], extra, 3)], -2)
            mask = torch.cat([mask, mask.new_zeros(*mask.shape[:-1], extra)], -1)
        return values, mask

    new = torch.where(real[..., None], triples.to(ss.dtype), pad)
    ss, sm = widen(ss, sm)
    new, new_mask = widen(new[:, None], real[:, None].to(sm.dtype))
    return torch.cat([ss, new], 1), torch.cat([sm, new_mask], 1)
