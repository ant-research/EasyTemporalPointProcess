"""Probabilistic queries on future events: hitting times and "A before B".

Importance sampling after Boyd, Chang, Mandt and Smyth (AISTATS 2023, arXiv:2211.08499) and, for
set-valued marks, Chang, Boyd and Smyth (AISTATS 2024, arXiv:2312.15045). Paths are drawn from a
proposal process in which events of the queried types never occur; the probability that they do not
occur under the model is then the expectation, over proposal paths, of the survival factor
``exp(-int lambda_A)``, and "A before B" integrates the rate of the first A event against the survival
of A and B. Both estimators are unbiased; ``method='naive'`` counts sampled ``forecast()`` paths instead.

With set-valued marks an event "hits" a set of types S when its group contains any type of S; the rate
of such events is ``lambda(t) (1 - P(no element in S | t))`` with the group distribution of the set head.
"""
import contextlib
import copy
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from easy_tpp.model.forecast import _parse_history, _parse_history_fields


@dataclass
class QueryResult:
    """Estimated probability, its Monte Carlo standard error, the number of paths and the method."""

    probability: float
    std_error: float
    num_paths: int
    method: str


def _type_mask(model, types, name):
    types = [int(k) for k in (types if isinstance(types, (list, tuple, set)) else [types])]
    if not types or any(k < 0 or k >= model.num_event_types for k in types):
        raise ValueError(f'{name} must be a nonempty collection of event-type indices')
    mask = torch.zeros(model.num_event_types, dtype=torch.bool)
    mask[types] = True
    return mask


def _direct(model):
    """Direct importance proposals require type/wait independence.

    samples_directly models use forecast direct draws for naive queries, but
    must use the marked-intensity proposal for importance queries.
    """
    if getattr(model, 'samples_directly', False):
        return False
    return bool(getattr(model, 'tie_head', False)) and callable(getattr(model, 'sample_next_waits', None))


def _check(model, t0, horizon, num_paths, num_nodes, method):
    if getattr(model, 'set_marks', False) and getattr(model, 'structured_marks', False):
        raise NotImplementedError('queries on groups of structured events are not implemented')
    if not _direct(model):
        model._validate_prefix_intensity('queries')
    if model.event_sampler is None:
        raise NotImplementedError(f'{type(model).__name__} queries need a thinning configuration')
    if not math.isfinite(t0) or not math.isfinite(horizon) or horizon <= 0:
        raise ValueError('t0 must be finite and horizon must be finite and positive')
    if isinstance(num_paths, bool) or int(num_paths) != num_paths or num_paths < 1:
        raise ValueError('num_paths must be a positive integer')
    if isinstance(num_nodes, bool) or int(num_nodes) != num_nodes or num_nodes < 2:
        raise ValueError('num_nodes must be an integer >= 2')
    if method not in ('importance', 'naive'):
        raise ValueError("method must be 'importance' or 'naive'")


def _generator(device, generator, seed):
    if generator is not None and seed is not None:
        raise ValueError('Pass either generator or seed, not both')
    if seed is not None:
        return torch.Generator(device=device).manual_seed(seed)
    if generator is None:
        generator = torch.Generator(device=device)
        generator.seed()
    return generator


class _GroupLaw:
    """``P(no element in S | t)`` and conditional group draws from the per-type intensities ``lam``
    [..., K] and, with set marks, the set head at history state ``h`` [P, H] (flat marks: one element,
    type k with probability ``lam_k / lam``)."""

    def __init__(self, model):
        self.model = model
        self.set_mode = bool(getattr(model, 'set_marks', False))

    def none(self, lam, avoid, h=None):
        """P(the event's group has no type in ``avoid``) [...] given that an event occurs."""
        lam = lam.clamp_min(torch.finfo(lam.dtype).tiny)
        share = lam / lam.sum(-1, keepdim=True)
        mask = avoid.to(lam.device)
        if not self.set_mode:
            return (1 - (share * mask).sum(-1)).clamp(0, 1)
        heads = self.model.set_heads
        raw = heads.head(h)          # h is broadcast to lam.shape[:-1]
        if heads.distribution == 'count':
            size = raw.squeeze(-1).clamp(min=-30.0, max=15.0).exp().to(lam.dtype)
            p_s = (share * mask).sum(-1)
            # independent Poisson counts conditioned on a nonempty group
            return (torch.exp(-size * p_s) * -torch.expm1(-size * (1 - p_s)) / -torch.expm1(-size)).clamp(0, 1)
        logits = raw.to(lam.dtype) + share.log()
        log_not = F.logsigmoid(-logits)
        none_in = (log_not * mask).sum(-1).exp()
        rest_empty = (log_not * ~mask).sum(-1).exp()
        empty = log_not.sum(-1).exp()
        return (none_in * (1 - rest_empty) / (1 - empty).clamp_min(1e-30)).clamp(0, 1)

    def sample(self, lam, avoid, h, generator):
        """One group per path [P, K] (counts) with no type in ``avoid``, given that an event occurs."""
        lam = lam.clamp_min(torch.finfo(lam.dtype).tiny)
        allowed = ~avoid.to(lam.device)
        share = lam * allowed / (lam * allowed).sum(-1, keepdim=True)
        paths, num_types = lam.shape
        counts = lam.new_zeros(paths, num_types)
        if not self.set_mode:
            pick = torch.multinomial(share, 1, generator=generator)
            return counts.scatter(-1, pick, 1.0)
        heads = self.model.set_heads
        raw = heads.head(h)
        if heads.distribution == 'count':
            p_allowed = (lam * allowed).sum(-1) / lam.sum(-1)
            size = raw.squeeze(-1).clamp(min=-30.0, max=15.0).exp().to(lam.dtype) * p_allowed
            u = torch.rand(size.shape, generator=generator, device=size.device, dtype=size.dtype)
            first = (-torch.log1p(u * torch.expm1(-size)) / size).clamp(0, 1)
            total = 1 + torch.poisson(size * (1 - first), generator=generator)
            for row in range(paths):
                draws = torch.multinomial(share[row], int(total[row]), replacement=True, generator=generator)
                counts[row] = torch.bincount(draws, minlength=num_types).to(counts.dtype)
            return counts
        logits = raw.to(lam.dtype) + (lam / lam.sum(-1, keepdim=True)).log()
        q = torch.sigmoid(logits) * allowed
        log_not = torch.log1p(-q.clamp(max=1 - 1e-7))
        before = torch.cumsum(log_not, -1) - log_not
        first = torch.multinomial(q * before.exp(), 1, generator=generator)
        later = torch.arange(num_types, device=lam.device)[None, :] > first
        draws = torch.bernoulli(q, generator=generator).to(counts.dtype)
        return torch.where(later, draws, counts).scatter(-1, first, 1.0)


def _importance(model, history, t0, horizon, target, other, num_paths, num_nodes, generator):
    """Importance-sampling estimates per path: hitting (other is None) or target-before-other."""
    set_mode = bool(getattr(model, 'set_marks', False))
    device, dtype, scale, times, deltas, marks, sets, set_mask = _parse_history(model, history, t0, set_mode)
    law = _GroupLaw(model)
    avoid = target if other is None else (target | other)
    intensity_fn = model.compute_intensities_at_sample_times
    num_types = model.num_event_types

    def bound(ks, ss, sm):
        return model.layer_type_emb.bind_set(ks, ss, sm) if set_mode else contextlib.nullcontext()

    fs = {name: v.expand(num_paths, -1).clone()
          for name, v in _parse_history_fields(model, history, marks).items()}

    def query(ts, ds, ks, offsets):
        offsets = offsets.expand(-1, ts.size(1), -1).clone()
        return intensity_fn(ts, ds, ks, offsets, max_steps=ts.size(1),
                            compute_last_step_only=True, **({'fields': fs} if fs else {}))[:, -1:, :, :num_types]

    def state(ks, ds, ss, sm):
        if not set_mode:
            return None
        with bound(ks, ss, sm):
            embeddings = model.layer_type_emb(ks)
        return model.set_heads.history(embeddings, torch.cat((ds, ds[:, -1:]), -1))[:, -1]

    sampler = copy.copy(model.event_sampler)
    sampler.num_sample = 1
    sampler.device = device
    ts, ds, ks = (v.expand(num_paths, -1).clone() for v in (times, deltas, marks))
    ss = sm = None
    if set_mode:
        ss, sm = (v.expand(num_paths, -1, -1).clone() for v in (sets, set_mask))
    active = torch.arange(num_paths, device=device)
    cursor = ts.new_full((num_paths,), t0 / scale)
    end = (t0 + horizon) / scale
    log_survival = ts.new_zeros(num_paths)       # -int lambda_avoid over the path so far
    mass = ts.new_zeros(num_paths)               # target-before-other: accumulated first-hit probability
    final_log, final_mass = ts.new_zeros(num_paths), ts.new_zeros(num_paths)
    nodes = torch.linspace(0, 1, num_nodes, device=device, dtype=dtype)
    was_training = model.training
    try:
        model.eval()
        while active.numel():
            h = state(ks, ds, ss, sm)
            last = ts[:, -1]

            def proposal(t, d, k, samples, **kwargs):
                lam = query(t, d, k, samples[:, -1:] + (cursor - last)[:, None, None])
                hs = None if h is None else h[:, None, None, :].expand(*lam.shape[:3], -1)
                weight = law.none(lam, avoid, hs) if set_mode else None
                if set_mode:
                    return lam * weight[..., None]
                return lam * ~avoid.to(lam.device)

            remaining = (end - cursor)[:, None]
            if bool(avoid.all()):
                wait = remaining[:, 0].clone()      # no type is allowed: the proposal has no events
            else:
                with bound(ks, ss, sm):
                    draws, _ = sampler.draw_next_time_one_step(
                        ts, ds, ks, remaining, proposal, compute_last_step_only=True, generator=generator)
                wait = draws[:, 0, 0]
            stop = torch.minimum(cursor + wait, cursor.new_full(cursor.shape, end))
            # the segment [cursor, stop]: piecewise-constant, cell-averaged hazards
            offsets = (cursor - last)[:, None] + nodes[None, :] * (stop - cursor)[:, None]
            with torch.no_grad(), bound(ks, ss, sm):
                lam = query(ts, ds, ks, offsets[:, None, :])[:, 0]          # [P, G, K]
            hs = None if h is None else h[:, None, :].expand(-1, num_nodes, -1)
            total = lam.sum(-1)
            rate_avoid = total * (1 - law.none(lam, avoid, hs))
            width = (stop - cursor)[:, None] / (num_nodes - 1)
            cell_rate = (rate_avoid[:, 1:] + rate_avoid[:, :-1]) / 2
            cell_hazard = cell_rate * width
            cumulative = torch.cat([rate_avoid.new_zeros(rate_avoid.shape[0], 1),
                                    torch.cumsum(cell_hazard, -1)], -1)
            if other is not None:
                rate_first = total * (law.none(lam, other, hs) - law.none(lam, avoid, hs))
                cell_first = (rate_first[:, 1:] + rate_first[:, :-1]) / 2
                # Integrate the survival loss exactly within each cell, then allocate its
                # target share. A zero-hazard cell contributes no mass (and avoids 0/0).
                share = cell_first / torch.where(cell_rate > 0, cell_rate, torch.ones_like(cell_rate))
                mass = mass + (torch.exp(log_survival[:, None] - cumulative[:, :-1])
                               * -torch.expm1(-cell_hazard) * share).sum(-1)
            log_survival = log_survival - cumulative[:, -1]
            keep = (cursor + wait) < end
            done = ~keep
            if done.all():
                break
            # paths that finish keep their accumulated values; continue the others
            index = keep.nonzero(as_tuple=True)[0]
            next_times = (cursor + wait)[index]
            ts, ds, ks = ts[index], ds[index], ks[index]
            fs = {name: v[index] for name, v in fs.items()}
            if set_mode:
                ss, sm = ss[index], sm[index]
            hk = None if h is None else h[index]
            with torch.no_grad(), bound(ks, ss, sm):
                lam_next = query(ts, ds, ks, (next_times - ts[:, -1])[:, None, None])[:, 0, 0]
            group = law.sample(lam_next, avoid, hk, generator)
            member = lam_next.masked_fill(group <= 0, -float('inf'))
            mark = member.argmax(-1, keepdim=True)
            if set_mode:
                ss, sm = model._append_set(ss, sm, group)
            if fs:
                sampled = model.sample_next_fields(ds, ks, fs, next_times - ts[:, -1], mark[:, 0], generator=generator)
                fs = {name: torch.cat((v, sampled[name][:, None]), 1) for name, v in fs.items()}
            ts = torch.cat((ts, next_times[:, None]), -1)
            ds = torch.cat((ds, (next_times - ts[:, -2])[:, None]), -1)
            ks = torch.cat((ks, mark), -1)
            cursor = next_times
            # finished paths keep their accumulated values; the others continue
            final_log[active[done]], final_mass[active[done]] = log_survival[done], mass[done]
            active, log_survival, mass = active[index], log_survival[index], mass[index]
        final_log[active], final_mass[active] = log_survival, mass
    finally:
        model.train(was_training)
    values = -torch.expm1(final_log) if other is None else final_mass
    return values.to(torch.float64)


def _importance_direct(model, history, t0, horizon, target, other, num_paths, generator):
    """Importance sampling for models sampled directly (IntensityFree with the tie head).

    The type of an event is independent of its wait given the history, so a proposal that draws the
    waits from the model (ties included; the first wait conditioned on no event before t0) and the
    types from the allowed ones only is exact after weighting each path by the product, over its events
    in the horizon, of ``1 - P(type in A or B | history)``; "A before B" sums the probability that each
    event is the first one of A (``P(A) * prod_{j<i} (1 - P(A or B))``).
    """
    import warnings
    from easy_tpp.model.forecast import MAX_CONSECUTIVE_TIES
    _, _, scale, times, deltas, marks, _, _ = _parse_history(model, history, t0, direct=True)
    avoid = target if other is None else (target | other)
    allowed = None if bool(avoid.all()) else ~avoid
    end = (t0 + horizon) / scale
    ts, ds, ks = (v.expand(num_paths, -1).clone() for v in (times, deltas, marks))
    log_weight, mass = ts.new_zeros(num_paths), ts.new_zeros(num_paths)
    final_log, final_mass = ts.new_zeros(num_paths), ts.new_zeros(num_paths)
    active = torch.arange(num_paths, device=ts.device)
    min_wait = t0 / scale - ts[:, -1]
    run = torch.zeros(num_paths, dtype=torch.long, device=ts.device)
    capped = 0
    was_training = model.training
    try:
        model.eval()
        while active.numel():
            waits, kinds, probs = model.sample_next_waits(ds, ks, min_wait=min_wait, generator=generator,
                                                          allowed=allowed, with_probs=True)
            next_times = ts[:, -1] + waits
            inside = next_times < end
            p_avoid = (probs * avoid.to(probs.device)).sum(-1).to(log_weight.dtype)
            if other is not None:
                p_target = (probs * target.to(probs.device)).sum(-1).to(mass.dtype)
                mass = mass + torch.where(inside, log_weight.exp() * p_target, torch.zeros_like(mass))
            log_weight = log_weight + torch.where(inside, torch.log1p(-p_avoid.clamp(max=1.0)),
                                                  torch.zeros_like(log_weight))
            run = torch.where(waits > 0, torch.zeros_like(run), run + 1)
            over = run > MAX_CONSECUTIVE_TIES
            capped += int((inside & over).sum())
            keep = inside & ~over & torch.isfinite(log_weight)
            done = ~keep
            final_log[active[done]], final_mass[active[done]] = log_weight[done], mass[done]
            if not keep.any():
                active = active[:0]
                break
            index = keep.nonzero(as_tuple=True)[0]
            active, log_weight, mass, run = active[index], log_weight[index], mass[index], run[index]
            ts = torch.cat((ts[index], next_times[index, None]), -1)
            ds = torch.cat((ds[index], waits[index, None]), -1)
            ks = torch.cat((ks[index], kinds[index, None]), -1)
            min_wait = None
    finally:
        model.train(was_training)
    if capped:
        warnings.warn(f'{capped} query path(s) stopped after {MAX_CONSECUTIVE_TIES} consecutive '
                      'same-time events.', RuntimeWarning, stacklevel=3)
    values = -torch.expm1(final_log) if other is None else final_mass
    return values.to(torch.float64)


def _naive(model, history, t0, horizon, target, other, num_paths, generator):
    """Fraction of sampled forecast paths (unrestricted model) where the query holds."""
    paths = model.forecast(history, t0, horizon, num_paths=num_paths, generator=generator).sample_paths
    target_ids = set(target.nonzero().flatten().tolist())
    other_ids = set() if other is None else set(other.nonzero().flatten().tolist())
    values = []
    for path in paths:
        marks = path['types'] if isinstance(path, dict) else path[1]
        outcome = 0.0
        for event in marks:
            members = set(event) if isinstance(event, list) else {event}
            if other is None:
                if members & target_ids:
                    outcome = 1.0
                    break
            elif members & (target_ids | other_ids):
                outcome = float(bool(members & target_ids) and not members & other_ids)
                break
        values.append(outcome)
    return torch.tensor(values, dtype=torch.float64)


def _run(model, history, t0, horizon, target, other, num_paths, num_nodes, method, generator, seed):
    _check(model, t0, horizon, num_paths, num_nodes, method)
    device = next(model.parameters()).device
    generator = _generator(device, generator, seed)
    devices = [device.index if device.index is not None else torch.cuda.current_device()] \
        if device.type == 'cuda' else []
    with torch.no_grad(), torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(
            int(torch.randint(0, 2 ** 31, (), device=device, generator=generator)))
        if method == 'naive':
            values = _naive(model, history, t0, horizon, target, other, int(num_paths), generator)
        elif _direct(model):
            values = _importance_direct(model, history, t0, horizon, target, other, int(num_paths), generator)
        else:
            values = _importance(model, history, t0, horizon, target, other, int(num_paths), int(num_nodes),
                                 generator)
    n = values.numel()
    error = float(values.std(unbiased=True) / math.sqrt(n)) if n > 1 else float('nan')
    return QueryResult(float(values.mean()), error, n, method)


def hitting_probability(model, history, t0, horizon, types, num_paths=1000, method='importance',
                        num_nodes=64, generator=None, seed=None):
    """P(an event of a type in ``types`` occurs in (t0, t0 + horizon] | history, no event in (t_n, t0])."""
    return _run(model, history, t0, horizon, _type_mask(model, types, 'types'), None,
                num_paths, num_nodes, method, generator, seed)


def a_before_b_probability(model, history, t0, horizon, types_a, types_b, num_paths=1000,
                           method='importance', num_nodes=64, generator=None, seed=None):
    """P(the first event touching A or B in (t0, t0 + horizon] has a type in A and none in B)."""
    a, b = _type_mask(model, types_a, 'types_a'), _type_mask(model, types_b, 'types_b')
    if (a & b).any():
        raise ValueError('types_a and types_b must be disjoint')
    return _run(model, history, t0, horizon, a, b, num_paths, num_nodes, method, generator, seed)
