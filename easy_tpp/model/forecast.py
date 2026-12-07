"""Time-point forecasts using conditional, marked thinning paths."""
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
    model._validate_prefix_intensity('forecast')
    if getattr(model, 'tie_head', False):
        raise NotImplementedError('forecast with tie_head')
    if getattr(model, 'set_marks', False):
        raise NotImplementedError('forecast with set_marks')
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
    parameter = next(model.parameters())
    # S2P2 has complex state parameters, but times and forecast summaries are real.
    device, dtype = parameter.device, parameter.real.dtype
    scale = model.time_scale
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError('time_scale must be finite and positive')
    # Raw mappings and single-row batches are both in original units.
    raw_deltas = None
    if 'times' in history:
        raw_times, raw_types = history['times'], history['types']
    elif 'time_since_start' in history:
        raw_times, raw_types = history['time_since_start'], history['type_event']
        raw_deltas = history.get('time_since_last_event')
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
    times = torch.as_tensor(raw_times, dtype=dtype, device=device)
    marks = torch.as_tensor(raw_types, device=device)
    if times.ndim != 1 or marks.shape != times.shape or times.numel() == 0:
        raise ValueError('history must contain nonempty, equally sized time and type vectors')
    if (not torch.isfinite(times).all() or (times < 0).any()
            or (times[1:] <= times[:-1]).any() or (times >= t0).any()):
        raise ValueError('history times must be finite, nonnegative, strictly increasing and strictly before t0')
    if (not torch.isfinite(marks).all() or (marks != marks.long()).any()
            or (marks < 0).any() or (marks >= model.num_event_types).any()):
        raise ValueError('history types must be integer event-type indices')
    times = times[None] / scale
    marks = marks.long()[None]
    deltas = torch.cat((torch.zeros_like(times[:, :1]), times[:, 1:] - times[:, :-1]), -1)
    if raw_deltas is not None:
        supplied = torch.as_tensor(raw_deltas, dtype=dtype, device=device)
        if supplied.shape != marks.shape[1:] or not torch.isfinite(supplied).all() or (supplied < 0).any():
            raise ValueError('history intervals must be finite, nonnegative and match the history shape')
        if not torch.allclose(supplied[None, 1:] / scale, deltas[:, 1:]):
            raise ValueError('history intervals must agree with the absolute times')
        deltas = supplied[None] / scale
    output_grid = (torch.linspace(t0, t0 + horizon, 101, device=device, dtype=dtype)
                   if grid is None else torch.as_tensor(grid, device=device, dtype=dtype))
    if (output_grid.ndim != 1 or output_grid.numel() < 2
            or not torch.isfinite(output_grid).all()
            or (output_grid[1:] <= output_grid[:-1]).any()
            or not torch.isclose(output_grid[0], output_grid.new_tensor(t0))
            or not torch.isclose(output_grid[-1], output_grid.new_tensor(t0 + horizon))):
        raise ValueError('grid must increase strictly from t0 to t0 + horizon')

    def query(ts, ds, ks, offsets):
        # Helpers may need a sample axis at every history position, even when
        # only the last position is returned (including IntensityFree).
        offsets = offsets.expand(-1, ts.size(1), -1).clone()
        return intensity_fn(ts, ds, ks, offsets, max_steps=ts.size(1),
                            compute_last_step_only=True)[:, -1:]

    curve = None
    if model.forecast_intensity:
        offsets = output_grid[None, None] / scale - times[:, -1:, None]
    sampler = copy.copy(model.event_sampler)
    sampler.num_sample = 1
    sampler.device = device
    ts, ds, ks = (v.expand(num_paths, -1).clone() for v in (times, deltas, marks))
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
            curve = query(times, deltas, marks, offsets)[0, 0] / scale
        while active.numel():
            elapsed = cursor - ts[:, -1:]
            remaining = end - cursor

            def shifted_intensity(t, d, k, samples, **kwargs):
                return query(t, d, k, samples[:, -1:] + elapsed[..., None])

            draws, _ = sampler.draw_next_time_one_step(
                ts, ds, ks, remaining, shifted_intensity,
                compute_last_step_only=True, generator=generator)
            wait = draws[:, 0, 0]
            keep = wait < remaining[:, 0]  # boundary draws are censored
            if not keep.any():
                break
            active, ts, ds, ks, cursor, wait = (
                value[keep] for value in (active, ts, ds, ks, cursor, wait))
            next_times = cursor + wait[:, None]
            # A positive wait below the float spacing at the current time rounds away (bursty
            # processes, float32): move such events to the next representable time, a change
            # smaller than the resolution of the time inputs, so paths stay strictly increasing.
            stuck = next_times <= cursor
            if stuck.any():
                next_times = torch.where(stuck, torch.nextafter(cursor, torch.full_like(cursor, float('inf'))),
                                         next_times)
            next_deltas = next_times - ts[:, -1:]
            intensities = query(ts, ds, ks, next_deltas[..., None])[:, 0, 0]
            next_marks = torch.multinomial(intensities, 1, generator=generator)
            absolute_times = next_times[:, 0] * scale
            waits = absolute_times - t0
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
