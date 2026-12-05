import torch
import torch.nn as nn


MIN_BOUND_GRID_POINTS = 21


class EventSampler(nn.Module):
    """Event Sequence Sampler based on thinning algorithm, which corresponds to Algorithm 2 of
    The Neural Hawkes Process: A Neurally Self-Modulating Multivariate Point Process,
    https://arxiv.org/abs/1612.09328.

    The implementation uses code from https://github.com/yangalan123/anhp-andtt/blob/master/anhp/esm/thinning.py.
    """

    def __init__(self, num_sample, num_exp, over_sample_rate, num_samples_boundary, dtime_max, patience_counter,
                 device, max_iterations=10_000, bound_grid='log'):
        """Initialize the event sampler.

        Args:
            num_sample (int): number of sampled next event times via thinning algo for computing predictions.
            num_exp (int): number of i.i.d. Exp(1) draws per proposal chunk in cumulative-bound space
            over_sample_rate (float): multiplier for the intensity up bound.
            num_samples_boundary (int): lower bound on the number of intensity-bound grid points
                since 0.5.0; the effective count is max(num_samples_boundary, MIN_BOUND_GRID_POINTS).
            dtime_max (float): max value of delta times in sampling
            patience_counter (int): maximum bound-violation retries per interval.
            device (torch.device): torch device index to select.
            max_iterations (int): maximum proposal-loop passes per sampling call.
            bound_grid (str): 'log' (default since 0.6.0) concentrates grid points
                near zero; 'linear' retains equal-width segments.
        """
        super(EventSampler, self).__init__()
        self.num_sample = num_sample
        self.num_exp = num_exp
        self.over_sample_rate = over_sample_rate
        self.num_samples_boundary = num_samples_boundary
        self.dtime_max = dtime_max
        self.patience_counter = patience_counter
        self.device = device
        self.max_iterations = max_iterations
        if bound_grid not in ('linear', 'log'):
            raise ValueError("bound_grid must be 'linear' or 'log'.")
        self.bound_grid = bound_grid
        if num_samples_boundary < 2:
            raise ValueError('num_samples_boundary must be at least 2 for segment bounds.')

    def compute_bound_grid(self, boundary, num_grid_points=None, *, dtype=None):
        """Return explicit [batch, seq, G] segment edges over each window."""
        if num_grid_points is None:
            num_grid_points = max(self.num_samples_boundary, MIN_BOUND_GRID_POINTS)
        fractions = torch.linspace(0, 1, num_grid_points,
                                   device=boundary.device, dtype=dtype or boundary.dtype)
        if self.bound_grid == 'log':
            shape = fractions.new_tensor(6.)
            fractions = torch.expm1(shape * fractions) / torch.expm1(shape)
        return boundary[..., None] * fractions

    def compute_intensity_upper_bound(self, time_seq, time_delta_seq, event_seq, intensity_fn,
                                      compute_last_step_only, dtime_boundary=None):
        """Compute the maximum segment bound at each event timestamp.

        Args:
            time_seq (tensor): [batch_size, seq_len], timestamp seqs.
            time_delta_seq (tensor): [batch_size, seq_len], time delta seqs.
            event_seq (tensor): [batch_size, seq_len], event type seqs.
            intensity_fn (fn): a function that computes the intensity.
            compute_last_step_only (bool): whether to compute the last time step only.
            dtime_boundary (tensor): future window end; defaults to dtime_max.

        Returns:
            tensor: [batch_size, seq_len]
        """
        return self.compute_intensity_segment_bounds(
            time_seq, time_delta_seq, event_seq, intensity_fn,
            compute_last_step_only, dtime_boundary,
        ).amax(dim=-1)

    def compute_intensity_segment_bounds(self, time_seq, time_delta_seq, event_seq, intensity_fn,
                                         compute_last_step_only, dtime_boundary=None):
        """Return [batch, seq, G-1] local bounds from G bound-grid points.

        G is max(num_samples_boundary, MIN_BOUND_GRID_POINTS).
        Each segment uses the larger total intensity at its two endpoints,
        multiplied by over_sample_rate. Sampling is exact when these bounds
        dominate the intensity throughout each segment. For general neural
        intensities the grid-derived bounds are an approximation: a narrow peak
        between grid points can be missed. Raise num_samples_boundary and/or
        over_sample_rate to improve coverage. Observed violations trigger
        retries of the affected interval, but cannot detect unobserved peaks.
        """
        seq_len = time_seq.size(1)

        # [batch_size, seq_len, G]
        if dtime_boundary is None:
            dtime_boundary = torch.full_like(time_delta_seq, self.dtime_max)
        dtime_for_bound_sampled = self.compute_bound_grid(dtime_boundary, dtype=time_seq.dtype)

        # [batch_size, seq_len, G, event_num]
        intensities_for_bound = intensity_fn(time_seq,
                                             time_delta_seq,
                                             event_seq,
                                             dtime_for_bound_sampled,
                                             max_steps=seq_len,
                                             compute_last_step_only=compute_last_step_only)

        # [batch_size, seq_len (or 1 for last step), G-1]
        total = intensities_for_bound.sum(dim=-1)
        bounds = torch.maximum(total[..., :-1], total[..., 1:]) * self.over_sample_rate

        return bounds.clamp_min(torch.finfo(bounds.dtype).eps)

    def sample_exp_distribution(self, sample_rate, generator=None):
        """Sample an exponential distribution.

        Args:
            sample_rate (tensor): [batch_size, seq_len], or per-stream
                [batch_size, seq_len, num_sample], intensity rate.

        Returns:
            tensor: [batch_size, seq_len, num_sample, num_exp], independent
                exponential proposal streams for each requested draw.
        """

        if sample_rate.dim() == 2:
            sample_rate = sample_rate[..., None].expand(-1, -1, self.num_sample)
        exp_numbers = sample_rate.new_empty(*sample_rate.shape, self.num_exp)
        exp_numbers.exponential_(1.0, generator=generator)
        exp_numbers = exp_numbers / sample_rate[..., None]

        return exp_numbers

    def sample_uniform_distribution(self, intensity_upper_bound, generator=None):
        """Sample an uniform distribution

        Args:
            intensity_upper_bound (tensor): upper bound intensity computed in the previous step.

        Returns:
            tensor: [batch_size, seq_len, num_sample, num_exp]
        """
        if intensity_upper_bound.dim() == 2:
            intensity_upper_bound = intensity_upper_bound[..., None].expand(-1, -1, self.num_sample)
        unif_numbers = torch.empty(size=[*intensity_upper_bound.shape, self.num_exp],
                                   dtype=torch.float32,
                                   device=self.device)
        unif_numbers.uniform_(0.0, 1.0, generator=generator)

        return unif_numbers

    def sample_accept(self, unif_numbers, sample_rate, total_intensities, exp_numbers,
                      dtime_boundary=None):
        """Do the sample-accept process.

        For the accumulated exp (delta) samples drawn for each event timestamp, find (from left to right) the first
        that makes the criterion < 1 and accept it as the sampled next-event time. If all exp samples are rejected 
        (criterion >= 1), then we use the window boundary (default dtime_max).

        Args:
            unif_numbers (tensor): [batch_size, max_len, num_sample, num_exp], sampled uniform random number.
            sample_rate (tensor): [batch_size, max_len], or per-stream
                [batch_size, max_len, num_sample], or per-proposal
                [batch_size, max_len, num_sample, num_exp], sample rate (intensity).
            total_intensities (tensor): [batch_size, seq_len, num_sample, num_exp]
            exp_numbers (tensor): [batch_size, seq_len, num_sample, num_exp]: sampled exp numbers (delta in Algorithm 2).
            dtime_boundary (tensor): [batch_size, seq_len], optional window end.

        Returns:
            result (tensor): [batch_size, seq_len, num_sample], sampled next-event times.
        """

        # [batch_size, max_len, num_sample, num_exp]
        proposal_rate = sample_rate
        while proposal_rate.dim() < total_intensities.dim():
            proposal_rate = proposal_rate.unsqueeze(-1)
        # [batch_size, max_len, num_sample, num_exp]
        masked_crit_less_than_1 = (unif_numbers * proposal_rate < total_intensities).long()
        
        # [batch_size, max_len, num_sample]
        non_accepted_filter = (1-masked_crit_less_than_1).all(dim=3)
        
        # [batch_size, max_len, num_sample]
        first_accepted_indexer = masked_crit_less_than_1.argmax(dim=3)
        
        # [batch_size, max_len, num_sample,1]
        # indexer must be unsqueezed to 4D to match the number of dimensions of exp_numbers
        result_non_accepted_unfiltered = torch.gather(exp_numbers, 3, first_accepted_indexer.unsqueeze(3))
        
        # [batch_size, max_len, num_sample,1]
        if dtime_boundary is None:
            dtime_boundary = torch.full_like(sample_rate.reshape(*sample_rate.shape[:2], -1)[..., 0],
                                            self.dtime_max)
        result = torch.where(non_accepted_filter.unsqueeze(3), dtime_boundary[:, :, None, None], result_non_accepted_unfiltered)
        
        # [batch_size, max_len, num_sample]
        result = result.squeeze(dim=-1)
        
        return result

    def draw_next_time_one_step(self, time_seq, time_delta_seq, event_seq, dtime_boundary,
                                intensity_fn, compute_last_step_only=False, generator=None):
        """Sample independent next-event times with piecewise-constant thinning.

        Thinning with a piecewise-constant dominating rate follows Lewis &
        Shedler (1979) / Ogata (1981). Proposals and the bound grid use
        [0, dtime_boundary]. Samples without an event in this finite window
        are censored at its boundary. Each chunk draws Exp(1) increments in
        cumulative-bound space and inverts the piecewise-linear integral,
        allowing proposals to cross any number of segments in one pass. num_exp
        controls the proposal chunk size, not the number of attempts. If an
        in-window proposal exceeds the bound, restart that interval with an
        increased bound, at most patience_counter times; then raise rather
        than silently return samples from an invalid envelope.

        The grid has max(num_samples_boundary, MIN_BOUND_GRID_POINTS) points
        (at least 21); each segment's larger endpoint total intensity is
        multiplied by over_sample_rate. Sampling is exact when these bounds
        dominate the intensity. For general neural intensities they are an
        approximation: a narrow peak between grid points can be missed, even
        with violation retries. Raise num_samples_boundary and/or
        over_sample_rate to improve coverage. After max_iterations proposal
        passes per call, unfinished sampling raises RuntimeError.

        Args:
            time_seq (tensor): [batch_size, seq_len], timestamp seqs.
            time_delta_seq (tensor): [batch_size, seq_len], time delta seqs.
            event_seq (tensor): [batch_size, seq_len], event type seqs.
            dtime_boundary (tensor): [batch_size, seq_len], dtime upper bound.
            intensity_fn (fn): a function to compute the intensity.
            compute_last_step_only (bool, optional): whether to compute last event timestep only. Defaults to False.
            generator (torch.Generator, optional): device-matched random stream;
                None preserves the existing global RNG behavior.

        Returns:
            tuple: next event time prediction and weight.
        """
        boundary = dtime_boundary.clamp_min(0)
        bounds = self.compute_intensity_segment_bounds(
            time_seq, time_delta_seq, event_seq, intensity_fn,
            compute_last_step_only, dtime_boundary=boundary,
        ).detach().clamp_min(torch.finfo(time_seq.dtype).eps)
        if compute_last_step_only:
            boundary = boundary[:, -1:]

        res = boundary[..., None].expand(*boundary.shape, self.num_sample).clone()
        finished = (res == 0)
        # Store B(cursor) directly, avoiding a time-to-integral conversion on
        # every pass. A bound violation resets it along with the interval.
        cursor_mass = torch.zeros_like(res)
        unit_rate = torch.ones_like(res)
        num_segments = bounds.size(-1)
        edges = self.compute_bound_grid(boundary, num_segments + 1, dtype=time_seq.dtype)
        segment_widths = edges[..., 1:] - edges[..., :-1]
        if self.bound_grid == 'linear':
            # Preserve the pre-0.6.0 floating-point operations exactly. Taking
            # differences of rounded linspace edges would change seeded draws.
            segment_widths = (boundary[..., None] / num_segments).expand_as(bounds)
            edges = segment_widths[..., :1] * torch.arange(
                num_segments + 1, device=boundary.device, dtype=boundary.dtype)
        cumulative_bound = torch.cat((torch.zeros_like(boundary[..., None]),
                                      (bounds * segment_widths).cumsum(-1)), dim=-1)
        retries = torch.zeros_like(boundary, dtype=torch.long)
        iterations = 0
        while not finished.all():
            iterations += 1
            if iterations > self.max_iterations:
                raise RuntimeError(
                    f'Thinning exceeded max_iterations={self.max_iterations}; '
                    f'max bound={bounds.max().item():.6g}, '
                    f'dtime boundary={boundary.max().item():.6g}. '
                    'Try more num_samples_boundary or a smaller dtime_max.'
                )

            random_kwargs = {} if generator is None else {'generator': generator}
            proposal_mass = (self.sample_exp_distribution(unit_rate, **random_kwargs).cumsum(dim=-1)
                             + cursor_mass[..., None])
            flat_mass = proposal_mass.flatten(2).contiguous()
            # At a knot use the segment to its right. Extend the final segment
            # for out-of-window proposals; they are masked before evaluation.
            proposal_segment = (torch.searchsorted(cumulative_bound, flat_mass, right=True) - 1
                                ).clamp(0, num_segments - 1)
            flat_rate = bounds.gather(-1, proposal_segment)
            proposals = (edges.gather(-1, proposal_segment)
                         + (flat_mass - cumulative_bound.gather(-1, proposal_segment)) / flat_rate
                         ).reshape_as(proposal_mass)
            rate = flat_rate.reshape_as(proposals)
            active = ~finished
            within_window = ((proposal_mass <= cumulative_bound[..., -1, None, None])
                             & active[..., None])
            total = bounds.new_zeros(proposals.shape)
            if within_window.any():
                # Model APIs require rectangular [batch, seq, samples] inputs.
                # Replace out-of-window proposals with dummy zeros, never
                # evaluate those future times, and mask the dummy results.
                eval_times = proposals.masked_fill(~within_window, 0)
                total = intensity_fn(
                    time_seq, time_delta_seq, event_seq, eval_times.flatten(2),
                    max_steps=time_seq.size(1), compute_last_step_only=compute_last_step_only,
                ).sum(dim=-1).reshape_as(proposals).detach().to(bounds.dtype).masked_fill(~within_window, 0)

            # Reduce proposals and streams within each segment, so a violation cannot
            # inflate unrelated segment bounds. Retries still count per interval.
            observed_max = torch.zeros_like(bounds).scatter_reduce_(
                -1, proposal_segment, total.flatten(2), reduce='amax', include_self=True)
            violated_segments = observed_max > bounds
            violated = violated_segments.any(dim=-1)
            uniforms = self.sample_uniform_distribution(unit_rate, **random_kwargs)
            accepted = (uniforms * rate < total).any(dim=-1)
            candidate = self.sample_accept(uniforms, rate, total, proposals, boundary)
            usable = active & ~violated[..., None]
            res = torch.where(usable & accepted, candidate, res)
            crossed = proposal_mass[..., -1] > cumulative_bound[..., -1, None]
            finished = finished | (usable & (accepted | crossed))
            cursor_mass = torch.where(usable, proposal_mass[..., -1], cursor_mass)

            if violated.any():
                retries = retries + violated
                if (retries > self.patience_counter).any():
                    raise RuntimeError('Thinning intensity bound exceeded after patience_counter retries.')
                larger_bound = observed_max * max(self.over_sample_rate, 1.1)
                bounds = torch.where(violated_segments, larger_bound, bounds)
                cumulative_bound = torch.cat((torch.zeros_like(boundary[..., None]),
                                              (bounds * segment_widths).cumsum(-1)), dim=-1)
                # Discard every draw from the invalid envelope for this interval.
                res = torch.where(violated[..., None], boundary[..., None], res)
                cursor_mass = torch.where(violated[..., None], 0, cursor_mass)
                finished = finished & ~violated[..., None]

        return res, torch.ones_like(res) / self.num_sample
