"""TPP-SD for IntensityFree (Gong et al., arXiv:2507.09252).

Follow Sec. 4.3 and Appendix A.2/A.3. Algorithm 1's pseudocode instead
resamples both components at rejection and leaves L ill-defined for full
acceptance / rejection at the last position. Here an accepted component is
kept, and full acceptance appends exactly the draft, without an extra event.
"""
from collections.abc import Mapping
from contextlib import contextmanager
import math
from numbers import Integral
from typing import NamedTuple

import torch

from easy_tpp.model.forecast import _parse_history
from easy_tpp.model.intensity_free import IntensityFree, LogNormalMixtureDistribution


class SamplingResult(NamedTuple):
    """Continuation paths ``[(times, marks), ...]`` and aggregate ``stats``.

    Each path contains two one-dimensional tensors on the target device;
    times are absolute, in original units. History events are excluded.
    Stats count proposals (including discarded suffixes and horizon overshoot),
    fully accepted draft events before the first rejection, and target forward
    passes. ``acceptance_rate = accepted / drafted`` (zero if no proposals).
    For plain sampling every proposal is counted as drafted and accepted.
    """

    paths: list
    stats: dict


def _validate_model(model):
    if not isinstance(model, IntensityFree):
        raise TypeError('sampling requires IntensityFree models')
    if model.tie_head:
        raise ValueError('TPP-SD sampling does not support tie_head models')


def _integer(value, name, minimum):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')


@contextmanager
def _evaluation(*models):
    # Preserve even deliberately mixed train/eval states of child modules.
    states = {module: module.training for model in models for module in model.modules()}
    try:
        for model in models:
            model.eval()
        with torch.no_grad():
            yield
    finally:
        for module, training in states.items():
            module.training = training


def _rows(model, history):
    """Split padded query batches; let the forecast parser validate each row."""
    if isinstance(history, Mapping) and ('times' in history or 'time_since_start' in history):
        return [history]
    times, deltas, marks, mask, _ = model.resolve_batch_inputs(history)
    times, marks = torch.as_tensor(times), torch.as_tensor(marks)
    if times.ndim != 2 or marks.shape != times.shape:
        raise ValueError('batched history times and types must have shape [batch, length]')
    deltas = None if deltas is None else torch.as_tensor(deltas)
    mask = None if mask is None else torch.as_tensor(mask)
    if any(v is not None and v.shape != times.shape for v in (deltas, mask)):
        raise ValueError('history intervals and mask must match the history shape')
    return [dict(time_seqs=times[i:i + 1], type_seqs=marks[i:i + 1],
                 time_delta_seqs=None if deltas is None else deltas[i:i + 1],
                 seq_non_pad_mask=None if mask is None else mask[i:i + 1])
            for i in range(times.shape[0])]


def _heads(model, context):
    locs, log_scales, log_weights = model._mixture_params(context)
    return (LogNormalMixtureDistribution(
        locs, log_scales, log_weights, model.mean_log_inter_time, model.std_log_inter_time),
        model.mark_linear(context).log_softmax(-1))


def _mixture_log_prob(wait, locs, log_scales, log_weights, mean, std):
    """Log-normal mixture density, including standardisation and Jacobian."""
    log_wait = wait.log()
    z = ((log_wait - mean) / std).unsqueeze(-1)
    scales = log_scales.exp()
    component = (-(z - locs).square() / (2 * scales.square())
                 - scales.log() - math.log(math.sqrt(2 * math.pi)))
    logits = log_weights - log_weights.logsumexp(-1, keepdim=True)
    return torch.logsumexp(component + logits, -1) - torch.as_tensor(std, device=wait.device, dtype=wait.dtype).log() - log_wait


def _draw_wait_params(locs, log_scales, log_weights, mean, std, generator):
    """Draw without constructing distributions or synchronising with the host."""
    weights = (log_weights - log_weights.logsumexp(-1, keepdim=True)).softmax(-1)
    component = torch.multinomial(weights.reshape(-1, weights.shape[-1]), 1,
                                  generator=generator).reshape(*weights.shape[:-1], 1)
    loc = locs.gather(-1, component).squeeze(-1)
    scale = log_scales.exp().gather(-1, component).squeeze(-1)
    z = loc + scale * torch.randn(loc.shape, device=loc.device, dtype=loc.dtype, generator=generator)
    return (z * std + mean).exp()


def _verify_block(waits, kinds, target_params, draft_params, ft, fd, mean, std, generator):
    """Verify all proposals; transfer only L, its two flags and draw validity."""
    log_time_ratio = (_mixture_log_prob(waits, *target_params, mean, std)
                      - _mixture_log_prob(waits, *draft_params, mean, std)).clamp(max=0)
    log_mark_ratio = (ft.gather(-1, kinds[:, None]).squeeze(-1)
                      - fd.gather(-1, kinds[:, None]).squeeze(-1)).clamp(max=0)
    uniforms = torch.rand((waits.shape[0], 2), device=waits.device,
                          dtype=waits.dtype, generator=generator).log()
    accept_time = uniforms[:, 0] < log_time_ratio
    accept_mark = uniforms[:, 1] < log_mark_ratio
    length = waits.shape[0]
    positions = torch.arange(length, device=waits.device)
    first = torch.where(accept_time & accept_mark, length, positions).min()
    index = first.clamp(max=length - 1).reshape(1)
    valid = (torch.isfinite(waits) & (waits > 0)).all()
    position, time_ok, mark_ok, valid = torch.stack(
        (first, accept_time.gather(0, index).squeeze(0),
         accept_mark.gather(0, index).squeeze(0), valid)).tolist()
    if not valid:
        raise RuntimeError('log-normal mixture draw is not finite and positive in the model dtype')
    return position, time_ok, mark_ok


def _draw_wait(dist, generator, validate=True):
    """Exact log-normal mixture draw with an explicit generator.

    Distribution.sample() cannot take a generator. Draw its categorical
    component and normal variate explicitly instead of using the global RNG.
    """
    normal = dist.base_dist.component_distribution
    weights = dist.base_dist.mixture_distribution.probs
    component = torch.multinomial(weights.reshape(-1, weights.shape[-1]), 1,
                                  generator=generator).reshape(*weights.shape[:-1], 1)
    loc = normal.loc.gather(-1, component).squeeze(-1)
    scale = normal.scale.gather(-1, component).squeeze(-1)
    z = loc + scale * torch.randn(loc.shape, device=loc.device, dtype=loc.dtype, generator=generator)
    wait = (z * dist.std_log_inter_time + dist.mean_log_inter_time).exp()
    if validate and not (torch.isfinite(wait) & (wait > 0)).all():
        raise RuntimeError('log-normal mixture draw is not finite and positive in the model dtype')
    return wait


def _uniform_log(value, generator):
    return torch.rand((), device=value.device, dtype=value.dtype, generator=generator).log()


def _sample_adjusted_wait(target_dist, draft_dist, generator, max_resample_tries):
    """Theorem 1: propose from g_T, accept with (1 - g_D/g_T)_+."""
    for _ in range(max_resample_tries):
        wait = _draw_wait(target_dist, generator, validate=False)
        log_ratio = draft_dist.log_prob(wait) - target_dist.log_prob(wait)
        # -expm1 avoids cancellation when the two densities nearly coincide.
        probability = -torch.expm1(log_ratio.clamp(max=0))
        valid, accepted = torch.stack(((torch.isfinite(wait) & (wait > 0)).all(),
                                       _uniform_log(probability, generator) < probability.log())).tolist()
        if not valid:
            raise RuntimeError('log-normal mixture draw is not finite and positive in the model dtype')
        if accepted:
            return wait
    raise RuntimeError(f'adjusted time accept-reject exceeded max_resample_tries={max_resample_tries}')


def _sample_adjusted_mark(target_log_probs, draft_log_probs, generator):
    # f_T * (1 - f_D/f_T)_+ is exactly max(0, f_T - f_D).
    weights = target_log_probs.exp() * -torch.expm1((draft_log_probs - target_log_probs).clamp(max=0))
    if not torch.isfinite(weights).all() or weights.sum() <= 0:
        raise RuntimeError('adjusted mark distribution has no positive finite mass')
    return torch.multinomial(weights, 1, generator=generator).squeeze(-1)


def _context(model, deltas, marks):
    dtype = next(model.parameters()).dtype
    return model(deltas.to(dtype), marks)


def _run(target, draft, history, t_end, draft_length, generator, max_events, max_resample_tries):
    _validate_model(target)
    if draft is not None:
        _validate_model(draft)
        if target.num_event_types != draft.num_event_types:
            raise ValueError('target and draft must have the same num_event_types')
        for name in ('mean_log_inter_time', 'std_log_inter_time', 'time_scale'):
            if float(getattr(target, name)) != float(getattr(draft, name)):
                raise ValueError(f'target and draft must have the same time statistics ({name})')
        if next(target.parameters()).device != next(draft.parameters()).device:
            raise ValueError('target and draft must be on the same device')
    _integer(draft_length, 'draft_length', 1)
    _integer(max_resample_tries, 'max_resample_tries', 1)
    if max_events is not None:
        _integer(max_events, 'max_events', 0)
    rows = _rows(target, history)
    ends = torch.as_tensor(t_end, dtype=torch.float64).reshape(-1)
    if ends.numel() == 1:
        ends = ends.expand(len(rows))
    if ends.numel() != len(rows) or not torch.isfinite(ends).all():
        raise ValueError('t_end must be finite, scalar or one value per history')
    device = next(target.parameters()).device
    if generator is None:
        generator = torch.Generator(device=device).manual_seed(0)
    generator_device = torch.device(generator.device)
    generator_index = generator_device.index
    if generator_index is None and generator_device.type != 'cpu':
        generator_index = getattr(torch, generator_device.type).current_device()
    model_index = device.index
    if model_index is None and device.type != 'cpu':
        model_index = getattr(torch, device.type).current_device()
    if generator_device.type != device.type or generator_index != model_index:
        raise ValueError('generator must be on the model device')
    stats = dict(drafted=0, accepted=0, target_forward_passes=0, acceptance_rate=0.0)
    paths = []
    with _evaluation(target, *(() if draft is None else (draft,))):
        for row, end in zip(rows, ends.tolist()):
            _, _, scale, times, deltas, marks, _, _ = _parse_history(target, row, math.inf, direct=True)
            origin = times.shape[1]
            end_model = end / scale
            while times[0, -1] <= end_model and (max_events is None or times.shape[1] - origin < max_events):
                if draft is None:
                    dist, log_probs = _heads(target, _context(target, deltas, marks)[0, -1])
                    stats['target_forward_passes'] += 1
                    wait = _draw_wait(dist, generator)
                    kind = torch.multinomial(log_probs.exp(), 1, generator=generator).squeeze(-1)
                    waits, kinds = wait[None], kind[None]
                    stats['drafted'] += 1
                    stats['accepted'] += 1
                else:
                    length = draft_length
                    if max_events is not None:
                        length = min(length, max_events - (times.shape[1] - origin))
                    ds, ks = deltas, marks
                    proposals, draft_params, draft_marks = [], [], []
                    for _ in range(length):
                        context = _context(draft, ds, ks)[0, -1]
                        params = draft._mixture_params(context)
                        fd = draft.mark_linear(context).log_softmax(-1)
                        wait = _draw_wait_params(*params, draft.mean_log_inter_time,
                                                 draft.std_log_inter_time, generator).to(deltas.dtype)
                        kind = torch.multinomial(fd.exp(), 1, generator=generator).squeeze(-1)
                        proposals.append((wait, kind))
                        draft_params.append(params)
                        draft_marks.append(fd)
                        ds = torch.cat((ds, wait.reshape(1, 1)), -1)
                        ks = torch.cat((ks, kind.reshape(1, 1)), -1)
                    stats['drafted'] += length
                    # One causal target pass over history + ALL drafted events.
                    # Output at history_length - 1 + l predicts draft event l.
                    start = deltas.shape[1] - 1
                    contexts = _context(target, ds, ks)[0, start:start + length]
                    stats['target_forward_passes'] += 1
                    target_params = target._mixture_params(contexts)
                    ft = target.mark_linear(contexts).log_softmax(-1)
                    draft_params = tuple(torch.stack(parts) for parts in zip(*draft_params))
                    fd = torch.stack(draft_marks)
                    waits, kinds = (torch.stack(parts) for parts in zip(*proposals))
                    position, time_ok, mark_ok = _verify_block(
                        waits, kinds, target_params, draft_params, ft, fd,
                        target.mean_log_inter_time, target.std_log_inter_time, generator)
                    stats['accepted'] += position
                    if position < length:
                        # Keep each accepted component at L and discard the suffix.
                        waits, kinds = waits[:position + 1].clone(), kinds[:position + 1].clone()
                        if not time_ok:
                            gt, gd = (LogNormalMixtureDistribution(
                                *(part[position] for part in params),
                                target.mean_log_inter_time, target.std_log_inter_time)
                                for params in (target_params, draft_params))
                            waits[position] = _sample_adjusted_wait(gt, gd, generator, max_resample_tries)
                        if not mark_ok:
                            kinds[position] = _sample_adjusted_mark(ft[position], fd[position], generator)
                    # Full acceptance adds no extra target event.
                times = torch.cat((times, times[:, -1:] + waits.cumsum(0)[None]), -1)
                deltas = torch.cat((deltas, waits[None]), -1)
                marks = torch.cat((marks, kinds[None]), -1)
            continuation = times[0, origin:] * scale
            keep = continuation <= end
            paths.append((continuation[keep], marks[0, origin:][keep]))
    if stats['drafted']:
        stats['acceptance_rate'] = stats['accepted'] / stats['drafted']
    return SamplingResult(paths, stats)


def speculative_sample(target, draft, history, t_end, draft_length=10, generator=None,
                       max_events=None, max_resample_tries=10000):
    """Sample TPP-SD continuations, returning :class:`SamplingResult`.

    Models must be IntensityFree without tie_head, on the same device, with
    matching event vocabularies, log-time statistics and time_scale. Either
    history encoder (``gru`` / ``thp``) is supported, including mixed pairs.
    ``history`` accepts forecast raw mappings (``times/types`` or dataset keys)
    or padded query batches (HF-style mapping or legacy tuple). Every row must
    be nonempty. ``t_end`` is an absolute horizon in original units, scalar or
    one per row. Events exactly at the horizon are retained.

    ``max_events`` optionally truncates each continuation to that many events;
    None samples until the first event beyond the horizon. All proposals in a
    block are verified before horizon trimming. Residual time sampling raises
    on exceeding ``max_resample_tries``; it never substitutes another law.
    All randomness uses ``generator`` (a local seed-0 generator if omitted).
    Evaluation/no-grad are temporary and previous training flags are restored.
    """
    return _run(target, draft, history, t_end, draft_length, generator, max_events, max_resample_tries)


def autoregressive_sample(model, history, t_end, generator=None, max_events=None):
    """Plain target sampling with the same history, horizon and output contract.

    Every event uses a fresh target forward pass and independent mixture time
    and categorical mark draws. See :func:`speculative_sample` and
    :class:`SamplingResult` for arguments and counter semantics.
    """
    return _run(model, None, history, t_end, 1, generator, max_events, 10000)
