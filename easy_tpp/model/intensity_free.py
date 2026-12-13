from collections.abc import Mapping

import torch
import torch.distributions as D
import torch.nn.functional as F
from torch import nn
from torch.distributions import Categorical, TransformedDistribution
from torch.distributions import MixtureSameFamily as TorchMixtureSameFamily
from torch.distributions import Normal as TorchNormal

from easy_tpp.model.basemodel import BaseModel
from easy_tpp.model.baselayer import EncoderLayer, MultiHeadAttention, TimePositionalEncoding


def clamp_preserve_gradients(x, min_val, max_val):
    """Clamp the tensor while preserving gradients in the clamped region.

    Args:
        x (tensor): tensor to be clamped.
        min_val (float): minimum value.
        max_val (float): maximum value.
    """
    return x + (x.clamp(min_val, max_val) - x).detach()


class Normal(TorchNormal):
    """Normal distribution, redefined `log_cdf` and `log_survival_function` due to
    no numerically stable implementation of them is available for normal distribution.
    """

    def log_cdf(self, x):
        cdf = clamp_preserve_gradients(self.cdf(x), 1e-7, 1 - 1e-7)
        return cdf.log()

    def log_survival_function(self, x):
        # Evaluate in log space so extreme tails retain their penalty and
        # gradients rather than saturating after CDF rounding or clamping.
        z = (x - self.loc) / self.scale
        return torch.special.log_ndtr(-z)


class MixtureSameFamily(TorchMixtureSameFamily):
    """Mixture (same-family) distribution, redefined `log_cdf` and `log_survival_function`.
    """

    def log_cdf(self, x):
        x = self._pad(x)
        log_cdf_x = self.component_distribution.log_cdf(x)
        mix_logits = self.mixture_distribution.logits
        return torch.logsumexp(log_cdf_x + mix_logits, dim=-1)

    def log_survival_function(self, x):
        x = self._pad(x)
        log_sf_x = self.component_distribution.log_survival_function(x)
        mix_logits = self.mixture_distribution.logits
        return torch.logsumexp(log_sf_x + mix_logits, dim=-1)


class LogNormalMixtureDistribution(TransformedDistribution):
    """
    Mixture of log-normal distributions.

    Args:
        locs (tensor): [batch_size, seq_len, num_mix_components].
        log_scales (tensor): [batch_size, seq_len, num_mix_components].
        log_weights (tensor): [batch_size, seq_len, num_mix_components].
        mean_log_inter_time (float): Average log-inter-event-time.
        std_log_inter_time (float): Std of log-inter-event-times.
    """

    def __init__(self, locs, log_scales, log_weights, mean_log_inter_time, std_log_inter_time, validate_args=None):
        mixture_dist = D.Categorical(logits=log_weights)
        component_dist = Normal(loc=locs, scale=log_scales.exp())
        GMM = MixtureSameFamily(mixture_dist, component_dist)
        if mean_log_inter_time == 0.0 and std_log_inter_time == 1.0:
            transforms = []
        else:
            transforms = [D.AffineTransform(loc=mean_log_inter_time, scale=std_log_inter_time)]
        self.mean_log_inter_time = mean_log_inter_time
        self.std_log_inter_time = std_log_inter_time
        transforms.append(D.ExpTransform())

        self.transforms = transforms
        sign = 1
        for transform in self.transforms:
            sign = sign * transform.sign
        self.sign = int(sign)
        super().__init__(GMM, transforms, validate_args=validate_args)

    def log_cdf(self, x):
        for transform in self.transforms[::-1]:
            x = transform.inv(x)
        if self._validate_args:
            self.base_dist._validate_sample(x)

        if self.sign == 1:
            return self.base_dist.log_cdf(x)
        else:
            return self.base_dist.log_survival_function(x)

    def log_survival_function(self, x):
        for transform in self.transforms[::-1]:
            x = transform.inv(x)
        if self._validate_args:
            self.base_dist._validate_sample(x)

        if self.sign == 1:
            return self.base_dist.log_survival_function(x)
        else:
            return self.base_dist.log_cdf(x)


class IntensityFree(BaseModel):
    """Torch implementation of Intensity-Free Learning of Temporal Point Processes, ICLR 2020.
    https://openreview.net/pdf?id=HygOjhEYDH

    reference: https://github.com/shchur/ifl-tpp
    """

    forecast_intensity = False
    supports_tie_head = True
    supports_set_marks = False  # no per-type intensities

    def __init__(self, model_config):
        """Initialize the model

        Args:
            model_config (EasyTPP.ModelConfig): config of model specs.

        """
        super(IntensityFree, self).__init__(model_config)

        self.encoder = model_config.model_specs.get('encoder', 'gru')
        if self.encoder not in ('gru', 'thp'):
            raise ValueError(f"IntensityFree model_specs.encoder must be 'gru' or 'thp', got {self.encoder!r}")
        self.num_mix_components = model_config.model_specs['num_mix_components']
        for name, default in (('mean_log_inter_time', 0.0), ('std_log_inter_time', 1.0)):
            value = model_config.get(name, None)
            self.register_buffer(name, torch.tensor(float(default if value is None else value),
                                                   device=self.device))

        self.num_features = 1 + self.hidden_size

        if self.encoder == 'gru':
            self.layer_rnn = nn.GRU(input_size=self.num_features,
                                    hidden_size=self.hidden_size,
                                    num_layers=1,  # used in original paper
                                    batch_first=True)
        else:
            self.layer_temporal_encoding = TimePositionalEncoding(self.hidden_size, device=self.device)
            # Match THP's shared feed-forward network and attention stack.
            self.feed_forward = nn.Sequential(
                nn.Linear(self.hidden_size, 2 * self.hidden_size),
                nn.ReLU(),
                nn.Linear(2 * self.hidden_size, self.hidden_size))
            self.stack_layers = nn.ModuleList([
                EncoderLayer(
                    self.hidden_size,
                    MultiHeadAttention(model_config.num_heads, self.hidden_size, self.hidden_size,
                                       model_config.dropout_rate, output_linear=False),
                    use_residual=False, feed_forward=self.feed_forward,
                    dropout=model_config.dropout_rate)
                for _ in range(model_config.num_layers)])
            if model_config.use_ln:
                self.norm = nn.LayerNorm(self.hidden_size)

        self.mark_linear = nn.Linear(self.hidden_size, self.num_event_types)
        self.linear = nn.Linear(self.hidden_size, 3 * self.num_mix_components)

        # Optional zero-inflation: logit of pi(H) = P(tau = 0 | H) on the same context.
        self.tie_head = bool(getattr(model_config, 'tie_head', False))
        tolerance = getattr(model_config, 'tie_tolerance', 0.0)
        self.tie_tolerance = 0.0 if tolerance is None else float(tolerance)
        if self.tie_head:
            self.tie_linear = nn.Linear(self.hidden_size, 1)
            self.to(self.device)

    def tie_logit(self, context):
        """Logit of P(tau = 0 | history), [batch_size, seq_len]. Requires tie_head."""
        return self.tie_linear(context).squeeze(-1)

    def _validate_prefix_intensity(self, operation):
        if self.tie_head:
            raise NotImplementedError(f'{operation} with tie_head')

    def tie_probability(self, batch=None, **kwargs):
        """P(the next event is at the same time, tau = 0 | history) after every event but the last.

        Returns:
            tensor: [batch_size, seq_len - 1], aligned with ``predict_one_step_at_every_event``.
        """
        if not self.tie_head:
            raise ValueError('tie_probability needs model_config.tie_head: true')
        _, time_delta_seq, event_seq, _, _ = self.resolve_batch_inputs(batch, kwargs)
        context = self.forward(time_delta_seq[:, :-1], event_seq[:, :-1])
        return torch.sigmoid(self.tie_logit(context))

    def predict_multi_step_since_last_event(self, batch=None, forward=False, **kwargs):
        """Multi-step generation; with the tie head, IntensityFree's own predictor at every step.

        Without ``tie_head`` this is the base thinning generation. With it, each step predicts the
        wait with the one-step predictor (window-truncated mean, or the exact median with
        ``thinning.predict_median``, which is 0, a same-time event, when P(tie) >= 1/2) and the most
        likely type, and appends the step, zero waits included, to the history. Outputs as in
        ``BaseModel.predict_multi_step_since_last_event``; no stream is terminated.
        """
        if not self.tie_head:
            return super().predict_multi_step_since_last_event(batch, forward=forward, **kwargs)
        time_label, delta_label, type_label, non_pad, _ = self.resolve_batch_inputs(batch, kwargs)
        if non_pad is None:
            raise ValueError('seq_non_pad_mask is required for multi-step prediction.')
        num_step = self.gen_config.num_step_gen
        lengths = non_pad.sum(dim=-1)
        if not forward and torch.any(lengths <= num_step):
            raise ValueError('All sequences must contain more events than num_step_gen for multi-step prediction.')
        use_median = bool(getattr(self.gen_config, 'predict_median', False))
        shape = (time_label.size(0), num_step)
        pred_dtimes, pred_types = delta_label.new_empty(shape), type_label.new_empty(shape)
        label_dtimes = delta_label.new_full(shape, float('nan'))
        label_types = type_label.new_full(shape, self.pad_token_id)
        inputs = batch if isinstance(batch, Mapping) else kwargs
        for length_tensor in torch.unique(lengths):
            length = int(length_tensor.item())
            rows = torch.nonzero(lengths == length_tensor, as_tuple=False).squeeze(-1)
            positions = torch.nonzero(non_pad.index_select(0, rows).bool(), as_tuple=True)[1].reshape(rows.numel(), length)
            times, deltas, types = (v.index_select(0, rows).gather(1, positions)
                                    for v in (time_label, delta_label, type_label))
            keep = length if forward else length - num_step
            time_seq, delta_seq, type_seq = times[:, :keep], deltas[:, :keep], types[:, :keep]
            with self._structured_binding(inputs, rows, positions, type_seq):
                for _ in range(num_step):
                    # a placeholder last event: one-step prediction scores every event but the last
                    pad = lambda v: torch.cat([v, v[:, -1:]], dim=-1)  # noqa: E731
                    out = self.predict_one_step_at_every_event(
                        time_seqs=pad(time_seq), time_delta_seqs=pad(delta_seq), type_seqs=pad(type_seq),
                        seq_non_pad_mask=torch.ones_like(pad(type_seq), dtype=torch.bool))
                    wait = (out[2] if use_median else out[0])[:, -1:].to(delta_seq.dtype)
                    kind = out[1][:, -1:].to(type_seq.dtype)
                    time_seq = torch.cat([time_seq, time_seq[:, -1:] + wait], dim=-1)
                    delta_seq = torch.cat([delta_seq, wait], dim=-1)
                    type_seq = torch.cat([type_seq, kind], dim=-1)
            pred_dtimes.index_copy_(0, rows, delta_seq[:, -num_step:])
            pred_types.index_copy_(0, rows, type_seq[:, -num_step:])
            count = min(length, num_step)
            label_dtimes[rows, num_step - count:] = deltas[:, length - count:]
            label_types[rows, num_step - count:] = types[:, length - count:]
        return pred_dtimes, pred_types, label_dtimes, label_types

    def sample_next_waits(self, time_delta_seq, event_seq, min_wait=None, generator=None, allowed=None,
                          with_probs=False):
        """Draw the next wait and type after the last event of each row, exactly.

        ``min_wait`` [B] conditions on no event before it (strictly positive values exclude a tie);
        draws invert the conditional log-survival (bisection in log time) with ``generator``.

        ``allowed`` [K] (bool) restricts the type draw to those types (renormalised); marks are
        conditionally independent of the wait, so this is exact. With ``with_probs`` the unrestricted
        type probabilities [B, K] are returned too.

        Returns:
            tuple: waits [B] and types [B] (and type probabilities [B, K] with ``with_probs``).
        """
        context = self.forward(time_delta_seq, event_seq)[:, -1]
        locs, log_scales, log_weights = self._mixture_params(context)
        dist = LogNormalMixtureDistribution(
            locs=locs, log_scales=log_scales, log_weights=log_weights,
            mean_log_inter_time=self.mean_log_inter_time, std_log_inter_time=self.std_log_inter_time)
        batch = context.shape[0]
        u = torch.rand(batch, generator=generator, device=context.device, dtype=locs.dtype)
        tie = torch.zeros(batch, dtype=torch.bool, device=context.device)
        if self.tie_head:
            pi = torch.sigmoid(self.tie_logit(context))
            tie = torch.rand(batch, generator=generator, device=context.device, dtype=locs.dtype) < pi
        log_survival = torch.zeros_like(u)
        lower = torch.full_like(u, -40.0)
        if min_wait is not None:
            positive = min_wait > 0
            tie = tie & ~positive
            log_wait = torch.where(positive, min_wait, torch.ones_like(min_wait)).to(locs.dtype).log()
            log_survival = torch.where(
                positive, dist.base_dist.log_survival_function(
                    (log_wait - dist.mean_log_inter_time) / dist.std_log_inter_time), log_survival)
            lower = torch.where(positive, log_wait, lower)
        # A uniform survival fraction avoids subtracting a rounded CDF from one.
        level = log_survival + u.clamp_min(torch.finfo(u.dtype).tiny).log()
        waits = self._mixture_survival_quantile(dist, level, lower)
        if min_wait is not None:
            # The continuous conditional law has no atom at the positive boundary.
            boundary = min_wait.to(waits.dtype)
            boundary = torch.where(positive, torch.nextafter(boundary, torch.full_like(boundary, float('inf'))),
                                   boundary)
            waits = torch.maximum(waits, boundary)
        waits = waits.masked_fill(tie, 0.0)
        probs = torch.softmax(self.mark_linear(context), dim=-1)
        draw = probs if allowed is None else probs * allowed.to(probs.device)
        types = torch.multinomial(draw, 1, generator=generator)[:, 0]
        return (waits, types, probs) if with_probs else (waits, types)

    def sample_inter_times(self, context, sample_shape=()):
        """Sample next inter-event times: a tie ~ Bernoulli(pi) first, then the mixture.

        Returns:
            tensor: sample_shape + context.shape[:-1]; exact zeros on ties when tie_head is on.
        """
        locs, log_scales, log_weights = self._mixture_params(context)
        draws = LogNormalMixtureDistribution(
            locs=locs, log_scales=log_scales, log_weights=log_weights,
            mean_log_inter_time=self.mean_log_inter_time,
            std_log_inter_time=self.std_log_inter_time).sample(torch.Size(sample_shape))
        if not self.tie_head:
            return draws
        ties = torch.bernoulli(torch.sigmoid(self.tie_logit(context)).expand(draws.shape))
        return draws.masked_fill(ties.bool(), 0.0)

    def _mixture_params(self, context):
        raw_params = self.linear(context)
        locs = raw_params[..., :self.num_mix_components]
        log_scales = raw_params[..., self.num_mix_components: (2 * self.num_mix_components)]
        log_weights = raw_params[..., (2 * self.num_mix_components):]
        return (locs, clamp_preserve_gradients(log_scales, -5.0, 3.0),
                torch.log_softmax(log_weights, dim=-1))

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        # Legacy checkpoints keep the values initialized from model_config.
        self._missing_inter_time_stats = []
        for name in ('mean_log_inter_time', 'std_log_inter_time'):
            if prefix + name not in state_dict:
                self._missing_inter_time_stats.append(name)
                state_dict[prefix + name] = getattr(self, name).detach().clone()
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)

    def forward(self, time_delta_seqs, type_seqs):
        """Call the model.

        Args:
            time_delta_seqs (tensor): [batch_size, seq_len], inter-event time seqs.
            type_seqs (tensor): [batch_size, seq_len], event type seqs.

        Returns:
            tensor: [batch_size, seq_len, hidden_dim], context including the event at each position.
        """
        if self.encoder == 'thp':
            # Reconstruct times relative to the history origin so every caller uses
            # the same encoding, including sampling and generated histories.
            temporal_encoding = self.layer_temporal_encoding(time_delta_seqs.cumsum(dim=-1))
            context = self.layer_type_emb(type_seqs)
            length = type_seqs.size(1)
            causal_mask = torch.ones(length, length, dtype=torch.bool, device=type_seqs.device).triu(1)
            attention_mask = causal_mask.unsqueeze(0) | (type_seqs == self.pad_token_id).unsqueeze(1)
            for layer in self.stack_layers:
                context = layer(context + temporal_encoding, mask=attention_mask)
                if hasattr(self, 'norm'):
                    context = self.norm(context)
            return context

        # [batch_size, seq_len, hidden_size]
        # We dont normalize inter-event time here
        temporal_seqs = torch.log(time_delta_seqs + self.eps).unsqueeze(-1)

        # [batch_size, seq_len, hidden_size]
        type_emb = self.layer_type_emb(type_seqs)

        # [batch_size, seq_len, hidden_size + 1]
        rnn_input = torch.cat([temporal_seqs, type_emb], dim=-1)

        # [batch_size, seq_len, hidden_size]
        context = self.layer_rnn(rnn_input)[0]

        return context

    def loglike_loss(self, batch=None, **kwargs):
        """Compute the loglike loss.

        Args:
            batch (Mapping or tuple, optional): Legacy batch input. Prefer HF-style
                keyword model inputs.
            **kwargs: HF-style keyword model inputs.

        Returns:
            tuple: loglikelihood loss and num of events.
        """
        if self.has_score_mask(batch, kwargs):
            return self.compute_scored_loglike_loss(batch, **kwargs)
        time_seqs, time_delta_seqs, type_seqs, seq_non_pad_mask, attention_mask = \
            self.resolve_batch_inputs(batch, kwargs)
        batch_non_pad_mask = seq_non_pad_mask

        # [batch_size, seq_len, hidden_size]
        context = self.forward(time_delta_seqs[:, :-1], type_seqs[:, :-1])

        # [batch_size, seq_len, 3 * num_mix_components]
        raw_params = self.linear(context)
        locs = raw_params[..., :self.num_mix_components]
        log_scales = raw_params[..., self.num_mix_components: (2 * self.num_mix_components)]
        log_weights = raw_params[..., (2 * self.num_mix_components):]

        log_scales = clamp_preserve_gradients(log_scales, -5.0, 3.0)
        log_weights = torch.log_softmax(log_weights, dim=-1)
        inter_time_dist = LogNormalMixtureDistribution(
            locs=locs,
            log_scales=log_scales,
            log_weights=log_weights,
            mean_log_inter_time=self.mean_log_inter_time,
            std_log_inter_time=self.std_log_inter_time
        )

        event_mask = torch.logical_and(batch_non_pad_mask[:, 1:], type_seqs[:, 1:] != self.pad_token_id)
        if self.tie_head:
            raw_times = time_delta_seqs[:, 1:]
            is_tie = raw_times <= self.tie_tolerance
            # Ties never reach the density; a harmless value keeps its gradients finite.
            # non-ties are > tie_tolerance >= 0, so they are scored at their exact value
            inter_times = torch.where(is_tie, torch.ones_like(raw_times), raw_times)
            logit = self.tie_logit(context)
            time_ll = torch.where(is_tie, F.logsigmoid(logit),
                                  F.logsigmoid(-logit) + inter_time_dist.log_prob(inter_times))
            time_ll = time_ll * event_mask
        else:
            inter_times = time_delta_seqs[:, 1:].clamp(min=1e-5)
            # [batch_size, seq_len]
            time_ll = inter_time_dist.log_prob(inter_times) * event_mask

        # [batch_size, seq_len, num_marks]
        mark_logits = torch.log_softmax(self.mark_linear(context), dim=-1)
        mark_dist = Categorical(logits=mark_logits)
        # PAD is outside the categorical support; mask before indexing it.
        mark_targets = type_seqs[:, 1:].masked_fill(~event_mask, 0)
        mark_ll = mark_dist.log_prob(mark_targets) * event_mask

        log_p = time_ll + mark_ll

        # [batch_size,]
        loss = -log_p.sum()

        num_events = event_mask.sum().item()

        loss = loss + self.compute_window_loss(batch, **kwargs)
        return loss, num_events

    def _window_compensator(self, times, deltas, types, gaps):
        context = self.forward(deltas, types)[:, -1:]
        raw = self.linear(context)
        locs, log_scales, log_weights = raw.split(self.num_mix_components, dim=-1)
        distribution = LogNormalMixtureDistribution(
            locs=locs,
            log_scales=clamp_preserve_gradients(log_scales, -5.0, 3.0),
            log_weights=torch.log_softmax(log_weights, dim=-1),
            mean_log_inter_time=self.mean_log_inter_time,
            std_log_inter_time=self.std_log_inter_time)
        compensator = -distribution.log_survival_function(gaps)
        if self.tie_head:
            # Survival past a positive gap also requires "no tie": (1 - pi) * S(gap).
            compensator = compensator - F.logsigmoid(-self.tie_logit(context))
        return compensator

    def compute_intensities_at_sample_times(self,
                                            time_seqs,
                                            time_delta_seqs,
                                            type_seqs,
                                            sample_dtimes,
                                            **kwargs):
        """Compute marked intensities at sampled inter-event times.

        Args:
            time_seqs (tensor): [batch_size, seq_len], event timestamps.
            time_delta_seqs (tensor): [batch_size, seq_len], inter-event times.
            type_seqs (tensor): [batch_size, seq_len], event types.
            sample_dtimes (tensor): [batch_size, seq_len, num_samples], sampled inter-event times.

        Returns:
            tensor: [batch_size, seq_len, num_samples, num_event_types], marked intensities.
        """
        compute_last_step_only = kwargs.get('compute_last_step_only', False)

        context = self.forward(time_delta_seqs, type_seqs)
        raw_params = self.linear(context)
        locs = raw_params[..., :self.num_mix_components]
        log_scales = raw_params[..., self.num_mix_components: (2 * self.num_mix_components)]
        log_weights = raw_params[..., (2 * self.num_mix_components):]

        log_scales = clamp_preserve_gradients(log_scales, -5.0, 3.0)
        log_weights = torch.log_softmax(log_weights, dim=-1)
        inter_time_dist = LogNormalMixtureDistribution(
            locs=locs.unsqueeze(2),
            log_scales=log_scales.unsqueeze(2),
            log_weights=log_weights.unsqueeze(2),
            mean_log_inter_time=self.mean_log_inter_time,
            std_log_inter_time=self.std_log_inter_time
        )

        sample_dtimes = sample_dtimes.clamp(min=1e-5)
        log_intensity = (inter_time_dist.log_prob(sample_dtimes)
                         - inter_time_dist.log_survival_function(sample_dtimes))
        intensity = log_intensity.exp()

        mark_probs = torch.softmax(self.mark_linear(context), dim=-1)
        marked_intensity = intensity[..., None] * mark_probs[:, :, None, :] + self.eps

        if compute_last_step_only:
            return marked_intensity[:, -1:, :, :]
        return marked_intensity

    def predict_one_step_at_every_event(self, batch=None, **kwargs):
        """One-step prediction for every event in the sequence.

        Args:
            batch (Mapping or tuple, optional): Legacy batch input. Prefer passing
                model inputs as keywords.
            **kwargs: HF-style keyword model inputs.

        Returns:
            tuple: tensors of dtime and type prediction, [batch_size, seq_len].
        """
        time_seq, time_delta_seq, event_seq, batch_non_pad_mask, _ = \
            self.resolve_batch_inputs(batch, kwargs)

        # remove the last event, as the prediction based on the last event has no label
        # time_delta_seq should start from 1, because the first one is zero
        time_seq, time_delta_seq, event_seq = time_seq[:, :-1], time_delta_seq[:, :-1], event_seq[:, :-1]

        # [batch_size, seq_len, hidden_size]
        context = self.forward(time_delta_seq, event_seq)

        # [batch_size, seq_len, 3 * num_mix_components]
        raw_params = self.linear(context)
        locs = raw_params[..., :self.num_mix_components]
        log_scales = raw_params[..., self.num_mix_components: (2 * self.num_mix_components)]
        log_weights = raw_params[..., (2 * self.num_mix_components):]

        log_scales = clamp_preserve_gradients(log_scales, -5.0, 3.0)
        log_weights = torch.log_softmax(log_weights, dim=-1)
        inter_time_dist = LogNormalMixtureDistribution(
            locs=locs,
            log_scales=log_scales,
            log_weights=log_weights,
            mean_log_inter_time=self.mean_log_inter_time,
            std_log_inter_time=self.std_log_inter_time
        )

        # Window-truncated mean, as the thinning and quadrature predictors of the intensity models:
        # waits beyond the prediction window count at the window. The log-normal mixture has heavy
        # tails, so the untruncated sample mean can be dominated by a few extreme draws.
        window = self._next_event_window(time_delta_seq)
        # [num_samples, batch_size, seq_len]
        accepted_dtimes = inter_time_dist.sample((self.event_sampler.num_sample,))
        accepted_dtimes = torch.minimum(accepted_dtimes, window[None])
        dtimes_pred = accepted_dtimes.mean(dim=0)
        tie_probability = torch.sigmoid(self.tie_logit(context)) if self.tie_head else None
        if tie_probability is not None:
            # E[tau] = (1 - pi) * E[tau | no tie]
            dtimes_pred = dtimes_pred * (1 - tie_probability)

        # [batch_size, seq_len, num_marks]
        mark_logits = torch.log_softmax(self.mark_linear(context), dim=-1)  # Marks are modeled conditionally independently from times
        types_pred = torch.argmax(mark_logits, dim=-1)
        if getattr(self.gen_config, 'predict_median', False):
            median = self._mixture_median(inter_time_dist, tie_probability, window)
            return dtimes_pred, types_pred, median
        return dtimes_pred, types_pred

    @staticmethod
    def _mixture_median(inter_time_dist, tie_probability, window, iterations=60):
        """Median of the next inter-event time (exact, by bisection on the mixture CDF in log time).

        With the tie head, the median is 0 when P(tie) >= 1/2 and otherwise the
        (1/2 - pi) / (1 - pi) quantile of the continuous part. Medians beyond the
        prediction window are reported at the window, as for the quadrature predictor.
        """
        level = torch.full_like(window, 0.5)
        if tie_probability is not None:
            level = ((0.5 - tie_probability) / (1 - tie_probability).clamp_min(1e-12)).clamp(min=0.0)
        median = torch.minimum(IntensityFree._mixture_quantile(inter_time_dist, level, iterations), window)
        return torch.where(level > 0, median, torch.zeros_like(median))

    @staticmethod
    def _mixture_survival_quantile(inter_time_dist, log_level, low, iterations=60):
        """Invert mixture log-survival with adaptive brackets in log time."""
        def log_sf(log_time):
            # Stay in log time even when a bracket lies outside exp's range.
            return inter_time_dist.base_dist.log_survival_function(
                (log_time - inter_time_dist.mean_log_inter_time) / inter_time_dist.std_log_inter_time)

        high = torch.maximum(torch.full_like(low, 40.0), low + 1)
        step = high - low
        while (log_sf(low) < log_level).any():
            low = torch.where(log_sf(low) < log_level, low - step, low)
            step = step * 2
        step = high - low
        while (log_sf(high) > log_level).any():
            high = torch.where(log_sf(high) > log_level, high + step, high)
            step = step * 2
        for _ in range(iterations):
            middle = (low + high) / 2
            below = log_sf(middle) > log_level
            low = torch.where(below, middle, low)
            high = torch.where(below, high, middle)
        return ((low + high) / 2).exp()

    @staticmethod
    def _mixture_quantile(inter_time_dist, level, iterations=60):
        """Quantile of the continuous mixture at ``level`` (bisection on its CDF in log time)."""
        low = torch.full_like(level, -40.0)
        high = torch.full_like(level, 40.0)
        for _ in range(iterations):
            middle = (low + high) / 2
            below = inter_time_dist.log_cdf(middle.exp()).exp() < level
            low = torch.where(below, middle, low)
            high = torch.where(below, high, middle)
        return ((low + high) / 2).exp()
