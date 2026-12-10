"""PromptNHP: retrieval prompts on top of the Neural Hawkes Process (PromptTPP).

Reimplementation of the prompt mechanism of PromptTPP (Xue et al., NeurIPS 2023,
https://arxiv.org/abs/2310.04993) on EasyTPP's continuous-time LSTM. See
docs/source/technical/models/prompt_nhp.rst for the mapping from the paper.
"""
import math

import torch
import torch.nn.functional as F
from torch import nn

from easy_tpp.config_factory.schema import PromptConfig
from easy_tpp.model.nhp import NHP


def sinusoidal_time_encoding(times, dim):
    """Sinusoidal encoding of a tensor of times, shape (*times.shape, dim)."""
    half = (dim + 1) // 2
    freq = torch.exp(torch.arange(half, device=times.device, dtype=times.dtype)
                     * (-2.0 * math.log(10000.0) / dim))
    angle = times[..., None] * freq
    return torch.cat((angle.sin(), angle.cos()[..., :dim - half]), dim=-1)


class CtRetroPromptPool(nn.Module):
    """Pool of M (key, prompt) pairs retrieved per event by cosine similarity.

    A prompt is ``[P_s ; P_t]`` of shape (Lp, D): the learnable part ``P_s`` (Lp, D1) and the
    temporal part ``P_t = TE(t_p)`` (the sinusoidal encoding of one time, repeated Lp times), D = D1 + D2.
    """

    def __init__(self, hidden_size, time_emb_size, pool_size, top_n, prompt_length):
        super().__init__()
        if time_emb_size >= hidden_size:
            raise ValueError(f'model_config.prompt time_emb_size ({time_emb_size}) must be smaller than '
                             f'hidden_size ({hidden_size}): the learnable part of a prompt has hidden_size - '
                             'time_emb_size columns')
        self.hidden_size = hidden_size
        self.time_emb_size = time_emb_size
        self.pool_size = pool_size
        self.top_n = min(top_n, pool_size)
        self.prompt_length = prompt_length
        self.keys = nn.Parameter(torch.randn(pool_size, hidden_size))
        self.prompts = nn.Parameter(torch.randn(pool_size, prompt_length, hidden_size - time_emb_size) * 0.1)

    def select(self, query):
        """Top-N keys per query vector.

        Args:
            query (tensor): (..., D), compared with the keys by cosine similarity; no gradient flows to it.

        Returns:
            tuple: indices (..., N) and key distances 1 - cos (..., N); the distances carry gradient to the keys.
        """
        sim = F.normalize(query.detach(), dim=-1) @ F.normalize(self.keys, dim=-1).t()
        index = sim.detach().topk(self.top_n, dim=-1).indices
        return index, 1.0 - sim.gather(-1, index)

    def key_value_prompts(self, index, prompt_times):
        """Prompt keys and values of the selected prompts.

        Args:
            index (tensor): (B, n, N) selected prompts.
            prompt_times (tensor): (B, n) the time t_p of the temporal part.

        Returns:
            tuple: P^K and P^V, each (B, n, N * Lp / 2, D): first and second half of every selected prompt.
        """
        spatial = self.prompts[index]  # (B, n, N, Lp, D1)
        temporal = sinusoidal_time_encoding(prompt_times, self.time_emb_size)[:, :, None, None, :]
        prompt = torch.cat((spatial, temporal.expand(*spatial.shape[:-1], -1)), dim=-1)  # (B, n, N, Lp, D)
        half = self.prompt_length // 2
        flat = prompt.shape[:2] + (-1, self.hidden_size)
        return prompt[:, :, :, :half].reshape(flat), prompt[:, :, :, half:].reshape(flat)


class PromptAttention(nn.Module):
    """Single-head attention of a hidden state over [prompt keys ; its own key] (Eq 9 of the paper)."""

    def __init__(self, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)
        self.out = nn.Linear(hidden_size, hidden_size)

    def forward(self, hidden, prompt_keys, prompt_values):
        """hidden: (B, n, G, D); prompt_keys / prompt_values: (B, n, R, D), shared by the G queries of a step."""
        q, own_k, own_v = self.query(hidden), self.key(hidden), self.value(hidden)
        scale = self.hidden_size ** -0.5
        prompt_scores = torch.einsum('bngd,bnrd->bngr', q, self.key(prompt_keys)) * scale
        own_score = (q * own_k).sum(-1, keepdim=True) * scale
        attn = torch.softmax(torch.cat((prompt_scores, own_score), dim=-1), dim=-1)
        mixed = torch.einsum('bngr,bnrd->bngd', attn[..., :-1], self.value(prompt_values)) + attn[..., -1:] * own_v
        return self.out(mixed)


class PromptNHP(NHP):
    """NHP whose intensity layer reads a prompt-augmented hidden state (PromptTPP, NeurIPS 2023).

    The recurrence of NHP is unchanged. After event i, the hidden state h_i retrieves the top-N prompts of a pool
    by cosine similarity with the keys; for every query time in (t_i, t_{i+1}] (event times and the sample times of
    the likelihood integral, thinning and quadrature) the hidden state attends over those prompts and the
    intensities are ``layer_intensity(h^P)``. With ``model_config.prompt.pool_size = 0`` (or
    ``prompt.enabled = False``) the model is exactly NHP.
    """
    supports_structured_marks = False
    supports_set_marks = False

    def __init__(self, model_config):
        super().__init__(model_config)
        config = getattr(model_config, 'prompt', None) or {}
        config = config if isinstance(config, PromptConfig) else PromptConfig(**dict(config))
        self.prompt_config = config
        self.key_loss_weight = config.key_loss_weight
        self.refresh_every = config.refresh_every
        self.prompt_pool = None
        self.prompt_attention = None
        if config.enabled and config.pool_size > 0:
            time_emb_size = config.time_emb_size or getattr(model_config, 'time_emb_size', 16)
            self.prompt_pool = CtRetroPromptPool(self.hidden_size, time_emb_size, config.pool_size,
                                                 config.top_n, config.prompt_length)
            self.prompt_attention = PromptAttention(self.hidden_size)

    @property
    def prompts_enabled(self):
        return self.prompt_pool is not None

    def prompt_parameters(self):
        """Keys and learnable prompts of the pool (the parameters frozen between refreshes)."""
        return [] if self.prompt_pool is None else [self.prompt_pool.keys, self.prompt_pool.prompts]

    def freeze_prompts(self):
        for parameter in self.prompt_parameters():
            parameter.requires_grad_(False)

    def unfreeze_prompts(self):
        for parameter in self.prompt_parameters():
            parameter.requires_grad_(True)

    @staticmethod
    def prompt_times(time_seqs, time_delta_seqs):
        """t_p after each event: t_i plus the causal running mean of the inter-event times up to i."""
        gaps = time_delta_seqs.clone()
        gaps[:, :1] = 0
        count = torch.arange(gaps.size(1), device=gaps.device, dtype=gaps.dtype).clamp_min(1)
        return time_seqs + gaps.cumsum(dim=1) / count

    def retrieve_prompts(self, right_hiddens, time_seqs, time_delta_seqs):
        """Prompts selected after every event of right_hiddens (B, n, 4D).

        Returns:
            tuple: P^K, P^V (B, n, N * Lp / 2, D) and the key distances 1 - cos (B, n, N).
        """
        c_t, _, _, o_t = torch.chunk(right_hiddens, 4, dim=-1)
        index, distance = self.prompt_pool.select(o_t * torch.tanh(c_t))
        prompt_keys, prompt_values = self.prompt_pool.key_value_prompts(
            index, self.prompt_times(time_seqs, time_delta_seqs))
        return prompt_keys, prompt_values, distance

    def prompted_intensity(self, hidden, prompt_keys, prompt_values):
        """Intensities from hidden (B, n, G, D), attending over the prompts of its step (B, n, R, D)."""
        return self.layer_intensity(self.prompt_attention(hidden, prompt_keys, prompt_values))

    def loglike_loss(self, batch=None, **kwargs):
        if not self.prompts_enabled or self.has_score_mask(batch, kwargs):
            # no prompts: exactly NHP; scored (suffix) likelihoods go through compute_intensities_at_sample_times
            return super().loglike_loss(batch, **kwargs)
        time_seqs, time_delta_seqs, type_seqs, seq_non_pad_mask, attention_mask = \
            self.resolve_batch_inputs(batch, kwargs)
        ts_BN, dts_BN, marks_BN, batch_non_pad_mask = time_seqs, time_delta_seqs, type_seqs, seq_non_pad_mask

        left_hiddens, right_hiddens = self.forward((ts_BN, dts_BN, marks_BN, None, None))
        right_hiddens = right_hiddens[..., :-1, :]
        # prompts chosen after event i serve the interval (t_i, t_{i+1}]
        prompt_keys, prompt_values, distance = self.retrieve_prompts(right_hiddens, ts_BN[:, :-1], dts_BN[:, :-1])

        intensity_B_Nm1_M = self.prompted_intensity(left_hiddens[:, :, None, :], prompt_keys, prompt_values)[:, :, 0]
        dts_sample_B_Nm1_G = self.make_dtime_loss_samples(dts_BN[:, 1:])
        intensity_dts_B_Nm1_G_M = self.prompted_intensity(
            self.get_states(right_hiddens, dts_sample_B_Nm1_G), prompt_keys, prompt_values)

        event_ll, non_event_ll, num_events = self.compute_loglikelihood(
            lambda_at_event=intensity_B_Nm1_M,
            lambdas_loss_samples=intensity_dts_B_Nm1_G_M,
            time_delta_seq=dts_BN[:, 1:],
            seq_mask=batch_non_pad_mask[:, 1:],
            type_seq=marks_BN[:, 1:])

        loss = - (event_ll - non_event_ll).sum()
        if self.training and self.key_loss_weight:
            # Eq 11: pull the selected keys toward the (detached) hidden state of the event preceding a scored event
            scored = batch_non_pad_mask[:, 1:].to(distance.dtype)
            loss = loss + self.key_loss_weight * (distance.sum(-1) * scored).sum()
        loss = loss + self.compute_window_loss(batch, **kwargs)
        return loss, num_events

    def compute_intensities_at_sample_times(self, time_seqs, time_delta_seqs, type_seqs, sample_dtimes, **kwargs):
        if not self.prompts_enabled:
            return super().compute_intensities_at_sample_times(
                time_seqs, time_delta_seqs, type_seqs, sample_dtimes, **kwargs)
        compute_last_step_only = kwargs.get('compute_last_step_only', False)
        _, right_hiddens = self.forward((time_seqs, time_delta_seqs, type_seqs, None, None))
        prompt_keys, prompt_values, _ = self.retrieve_prompts(right_hiddens, time_seqs, time_delta_seqs)
        if compute_last_step_only:
            right_hiddens, prompt_keys, prompt_values = (v[:, -1:] for v in (right_hiddens, prompt_keys, prompt_values))
            sample_dtimes = sample_dtimes[:, -1:, :]
        return self.prompted_intensity(self.get_states(right_hiddens, sample_dtimes), prompt_keys, prompt_values)
