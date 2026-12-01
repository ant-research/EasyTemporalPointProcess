import torch
import torch.nn as nn


class EventSampler(nn.Module):
    """Event Sequence Sampler based on thinning algorithm, which corresponds to Algorithm 2 of
    The Neural Hawkes Process: A Neurally Self-Modulating Multivariate Point Process,
    https://arxiv.org/abs/1612.09328.

    The implementation uses code from https://github.com/yangalan123/anhp-andtt/blob/master/anhp/esm/thinning.py.
    """

    def __init__(self, num_sample, num_exp, over_sample_rate, num_samples_boundary, dtime_max, patience_counter,
                 device):
        """Initialize the event sampler.

        Args:
            num_sample (int): number of sampled next event times via thinning algo for computing predictions.
            num_exp (int): number of i.i.d. Exp(intensity_bound) draws at one time in thinning algorithm
            over_sample_rate (float): multiplier for the intensity up bound.
            num_samples_boundary (int): number of sampled event times to compute the boundary of the intensity.
            dtime_max (float): max value of delta times in sampling
            patience_counter (int): the maximum iteration used in adaptive thinning.
            device (torch.device): torch device index to select.
        """
        super(EventSampler, self).__init__()
        self.num_sample = num_sample
        self.num_exp = num_exp
        self.over_sample_rate = over_sample_rate
        self.num_samples_boundary = num_samples_boundary
        self.dtime_max = dtime_max
        self.patience_counter = patience_counter
        self.device = device

    def compute_intensity_upper_bound(self, time_seq, time_delta_seq, event_seq, intensity_fn,
                                      compute_last_step_only, dtime_boundary=None):
        """Compute the upper bound of intensity at each event timestamp.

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
        batch_size, seq_len = time_seq.size()

        # [1, 1, num_samples_boundary]
        time_for_bound_sampled = torch.linspace(start=0.0,
                                                end=1.0,
                                                steps=self.num_samples_boundary,
                                                device=self.device)[None, None, :]

        # [batch_size, seq_len, num_samples_boundary]
        if dtime_boundary is None:
            dtime_boundary = torch.full_like(time_delta_seq, self.dtime_max)
        dtime_for_bound_sampled = dtime_boundary[:, :, None] * time_for_bound_sampled

        # [batch_size, seq_len, num_samples_boundary, event_num]
        intensities_for_bound = intensity_fn(time_seq,
                                             time_delta_seq,
                                             event_seq,
                                             dtime_for_bound_sampled,
                                             max_steps=seq_len,
                                             compute_last_step_only=compute_last_step_only)

        # [batch_size, seq_len]
        bounds = intensities_for_bound.sum(dim=-1).max(dim=-1)[0] * self.over_sample_rate

        return bounds

    def sample_exp_distribution(self, sample_rate):
        """Sample an exponential distribution.

        Args:
            sample_rate (tensor): [batch_size, seq_len], intensity rate.

        Returns:
            tensor: [batch_size, seq_len, num_sample, num_exp], independent
                exponential proposal streams for each requested draw.
        """

        batch_size, seq_len = sample_rate.size()

        exp_numbers = sample_rate.new_empty(batch_size, seq_len, self.num_sample, self.num_exp)
        exp_numbers.exponential_(1.0)
        exp_numbers = exp_numbers / sample_rate[:, :, None, None]

        return exp_numbers

    def sample_uniform_distribution(self, intensity_upper_bound):
        """Sample an uniform distribution

        Args:
            intensity_upper_bound (tensor): upper bound intensity computed in the previous step.

        Returns:
            tensor: [batch_size, seq_len, num_sample, num_exp]
        """
        batch_size, seq_len = intensity_upper_bound.size()

        unif_numbers = torch.empty(size=[batch_size, seq_len, self.num_sample, self.num_exp],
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
            sample_rate (tensor): [batch_size, max_len], sample rate (intensity).
            total_intensities (tensor): [batch_size, seq_len, num_sample, num_exp]
            exp_numbers (tensor): [batch_size, seq_len, num_sample, num_exp]: sampled exp numbers (delta in Algorithm 2).
            dtime_boundary (tensor): [batch_size, seq_len], optional window end.

        Returns:
            result (tensor): [batch_size, seq_len, num_sample], sampled next-event times.
        """

        # [batch_size, max_len, num_sample, num_exp]
        criterion = unif_numbers * sample_rate[:, :, None, None] / total_intensities
        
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
            dtime_boundary = torch.full_like(sample_rate, self.dtime_max)
        result = torch.where(non_accepted_filter.unsqueeze(3), dtime_boundary[:, :, None, None], result_non_accepted_unfiltered)
        
        # [batch_size, max_len, num_sample]
        result = result.squeeze(dim=-1)
        
        return result

    def draw_next_time_one_step(self, time_seq, time_delta_seq, event_seq, dtime_boundary,
                                intensity_fn, compute_last_step_only=False):
        """Sample independent next-event times by adaptive thinning.

        Proposals and the bound grid use [0, dtime_boundary]. Samples without
        an event in this finite window are censored at its boundary. num_exp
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
        bound = self.compute_intensity_upper_bound(
            time_seq, time_delta_seq, event_seq, intensity_fn,
            compute_last_step_only, dtime_boundary=boundary,
        ).detach().clamp_min(torch.finfo(time_seq.dtype).eps)
        if compute_last_step_only:
            boundary = boundary[:, -1:]

        res = boundary[..., None].expand(*boundary.shape, self.num_sample).clone()
        finished = (res == 0)
        cursor = torch.zeros_like(res)
        retries = torch.zeros_like(bound, dtype=torch.long)
        while not finished.all():
            proposals = self.sample_exp_distribution(bound).cumsum(dim=-1) + cursor[..., None]
            # Model APIs accept a single sample dimension. Flatten the independent
            # streams for evaluation, and avoid evaluating outside the window.
            eval_times = torch.minimum(proposals, boundary[..., None, None])
            total = intensity_fn(
                time_seq, time_delta_seq, event_seq, eval_times.flatten(2),
                max_steps=time_seq.size(1), compute_last_step_only=compute_last_step_only,
            ).sum(dim=-1).reshape_as(proposals).detach()
            within_window = proposals <= boundary[..., None, None]
            active = ~finished
            violated = ((total > bound[..., None, None]) & within_window
                        & active[..., None]).any(dim=-1).any(dim=-1)

            uniforms = self.sample_uniform_distribution(bound)
            valid_total = total.masked_fill(~within_window, 0)
            accepted = (uniforms * bound[..., None, None] < valid_total).any(dim=-1)
            candidate = self.sample_accept(uniforms, bound, valid_total, proposals, boundary)
            usable = active & ~violated[..., None]
            res = torch.where(usable & accepted, candidate, res)
            finished = finished | (usable & (accepted | ~within_window[..., -1]))
            cursor = torch.where(usable, proposals[..., -1], cursor)

            if violated.any():
                retries = retries + violated
                if (retries > self.patience_counter).any():
                    raise RuntimeError('Thinning intensity bound exceeded after patience_counter retries.')
                observed_max = total.masked_fill(~within_window, 0).amax(dim=(-1, -2))
                larger_bound = observed_max * max(self.over_sample_rate, 1.1)
                bound = torch.where(violated, larger_bound, bound)
                # Discard every draw from the invalid envelope for this interval.
                res = torch.where(violated[..., None], boundary[..., None], res)
                cursor = torch.where(violated[..., None], 0, cursor)
                finished = finished & ~violated[..., None]

        return res, torch.ones_like(res) / self.num_sample
