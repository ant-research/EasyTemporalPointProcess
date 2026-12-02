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
                 device, max_iterations=10_000):
        """Initialize the event sampler.

        Args:
            num_sample (int): number of sampled next event times via thinning algo for computing predictions.
            num_exp (int): number of i.i.d. Exp(intensity_bound) draws at one time in thinning algorithm
            over_sample_rate (float): multiplier for the intensity up bound.
            num_samples_boundary (int): lower bound on the number of intensity-bound grid points
                since 0.5.0; the effective count is max(num_samples_boundary, MIN_BOUND_GRID_POINTS).
            dtime_max (float): max value of delta times in sampling
            patience_counter (int): maximum bound-violation retries per interval.
            device (torch.device): torch device index to select.
            max_iterations (int): maximum proposal-loop passes per sampling call.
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
        if num_samples_boundary < 2:
            raise ValueError('num_samples_boundary must be at least 2 for segment bounds.')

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
        """Return [batch, seq, G-1] local bounds from G equally spaced grid points.

        G is max(num_samples_boundary, MIN_BOUND_GRID_POINTS).
        Each segment uses the larger total intensity at its two endpoints,
        multiplied by over_sample_rate. For nonmonotone intensities this grid
        envelope can miss a peak; draw_next_time_one_step detects observed
        violations and retries the affected interval with corrected bounds.
        """
        seq_len = time_seq.size(1)

        num_grid_points = max(self.num_samples_boundary, MIN_BOUND_GRID_POINTS)
        # [1, 1, G]
        time_for_bound_sampled = torch.linspace(start=0.0,
                                                end=1.0,
                                                steps=num_grid_points,
                                                device=time_seq.device,
                                                dtype=time_seq.dtype)[None, None, :]

        # [batch_size, seq_len, G]
        if dtime_boundary is None:
            dtime_boundary = torch.full_like(time_delta_seq, self.dtime_max)
        dtime_for_bound_sampled = dtime_boundary[:, :, None] * time_for_bound_sampled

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

    def sample_exp_distribution(self, sample_rate):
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
        exp_numbers.exponential_(1.0)
        exp_numbers = exp_numbers / sample_rate[..., None]

        return exp_numbers

    def sample_uniform_distribution(self, intensity_upper_bound):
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
        unif_numbers.uniform_(0.0, 1.0)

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
                [batch_size, max_len, num_sample], sample rate (intensity).
            total_intensities (tensor): [batch_size, seq_len, num_sample, num_exp]
            exp_numbers (tensor): [batch_size, seq_len, num_sample, num_exp]: sampled exp numbers (delta in Algorithm 2).
            dtime_boundary (tensor): [batch_size, seq_len], optional window end.

        Returns:
            result (tensor): [batch_size, seq_len, num_sample], sampled next-event times.
        """

        # [batch_size, max_len, num_sample, num_exp]
        stream_rate = sample_rate[..., None] if sample_rate.dim() == 2 else sample_rate
        criterion = unif_numbers * stream_rate[..., None] / total_intensities
        
        # [batch_size, max_len, num_sample, num_exp]
        masked_crit_less_than_1 = torch.where(criterion<1,1,0)
        
        # [batch_size, max_len, num_sample]
        non_accepted_filter = (1-masked_crit_less_than_1).all(dim=3)
        
        # [batch_size, max_len, num_sample]
        first_accepted_indexer = masked_crit_less_than_1.argmax(dim=3)
        
        # [batch_size, max_len, num_sample,1]
        # indexer must be unsqueezed to 4D to match the number of dimensions of exp_numbers
        result_non_accepted_unfiltered = torch.gather(exp_numbers, 3, first_accepted_indexer.unsqueeze(3))
        
        # [batch_size, max_len, num_sample,1]
        if dtime_boundary is None:
            dtime_boundary = torch.full_like(sample_rate[..., 0] if sample_rate.dim() == 3 else sample_rate,
                                             self.dtime_max)
        result = torch.where(non_accepted_filter.unsqueeze(3), dtime_boundary[:, :, None, None], result_non_accepted_unfiltered)
        
        # [batch_size, max_len, num_sample]
        result = result.squeeze(dim=-1)
        
        return result

    def draw_next_time_one_step(self, time_seq, time_delta_seq, event_seq, dtime_boundary,
                                intensity_fn, compute_last_step_only=False):
        """Sample independent next-event times with piecewise-constant thinning.

        Thinning with a piecewise-constant dominating rate follows Lewis &
        Shedler (1979) / Ogata (1981). Proposals and the bound grid use
        [0, dtime_boundary]. Samples without an event in this finite window
        are censored at its boundary. num_exp
        controls the proposal chunk size, not the number of attempts. If an
        in-window proposal exceeds the bound, restart that interval with an
        increased bound, at most patience_counter times; then raise rather
        than silently return samples from an invalid envelope.

        Args:
            time_seq (tensor): [batch_size, seq_len], timestamp seqs.
            time_delta_seq (tensor): [batch_size, seq_len], time delta seqs.
            event_seq (tensor): [batch_size, seq_len], event type seqs.
            dtime_boundary (tensor): [batch_size, seq_len], dtime upper bound.
            intensity_fn (fn): a function to compute the intensity.
            compute_last_step_only (bool, optional): whether to compute last event timestep only. Defaults to False.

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
        cursor = torch.zeros_like(res)
        segment = torch.zeros_like(res, dtype=torch.long)
        num_segments = bounds.size(-1)
        segment_fractions = torch.linspace(0, 1, num_segments + 1,
                                           device=time_seq.device, dtype=time_seq.dtype)[1:]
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

            # Streams in the same interval may be in different segments.
            rate = bounds.gather(-1, segment)
            segment_end = boundary[..., None] * segment_fractions[segment]
            proposals = self.sample_exp_distribution(rate).cumsum(dim=-1) + cursor[..., None]
            active = ~finished
            within_segment = (proposals <= segment_end[..., None]) & active[..., None]
            total = torch.zeros_like(proposals)
            if within_segment.any():
                # Model APIs require rectangular [batch, seq, samples] inputs.
                # Replace out-of-segment proposals with dummy zeros, never
                # evaluate those future times, and mask the dummy results.
                eval_times = proposals.masked_fill(~within_segment, 0)
                total = intensity_fn(
                    time_seq, time_delta_seq, event_seq, eval_times.flatten(2),
                    max_steps=time_seq.size(1), compute_last_step_only=compute_last_step_only,
                ).sum(dim=-1).reshape_as(proposals).detach().masked_fill(~within_segment, 0)

            # Reduce over streams *within each segment*, so a violation cannot
            # inflate unrelated segment bounds. Retries still count per interval.
            observed_max = torch.zeros_like(bounds).scatter_reduce_(
                -1, segment, total.amax(dim=-1), reduce='amax', include_self=True)
            violated_segments = observed_max > bounds
            violated = violated_segments.any(dim=-1)
            uniforms = self.sample_uniform_distribution(rate)
            accepted = (uniforms * rate[..., None] < total).any(dim=-1)
            candidate = self.sample_accept(uniforms, rate, total, proposals, boundary)
            usable = active & ~violated[..., None]
            res = torch.where(usable & accepted, candidate, res)
            crossed = proposals[..., -1] > segment_end
            finished = finished | (usable & (accepted | (crossed & (segment == num_segments - 1))))
            # By exponential memorylessness, discard proposals past this
            # segment and draw afresh at its endpoint using the next rate.
            cursor = torch.where(usable, torch.minimum(proposals[..., -1], segment_end), cursor)
            segment = torch.where(usable & ~accepted & crossed,
                                  (segment + 1).clamp_max(num_segments - 1), segment)

            if violated.any():
                retries = retries + violated
                if (retries > self.patience_counter).any():
                    raise RuntimeError('Thinning intensity bound exceeded after patience_counter retries.')
                larger_bound = observed_max * max(self.over_sample_rate, 1.1)
                bounds = torch.where(violated_segments, larger_bound, bounds)
                # Discard every draw from the invalid envelope for this interval.
                res = torch.where(violated[..., None], boundary[..., None], res)
                cursor = torch.where(violated[..., None], 0, cursor)
                segment = torch.where(violated[..., None], 0, segment)
                finished = finished & ~violated[..., None]

        return res, torch.ones_like(res) / self.num_sample
