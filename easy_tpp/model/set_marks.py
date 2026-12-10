"""Set-valued and multiset marks (#155, phase 3): pooled embedding and the group likelihood.

An event at time ``t`` is a non-empty group ``X`` of flat marks (``tie_policy: group``). With the
base model's per-type intensities ``lambda_k(t | H)``, ``lambda = sum_k lambda_k`` and the share
``p_k = lambda_k / lambda``, the likelihood of the group event is::

    log lambda(t) - integral of lambda + log p(X | t, H)

(the base term ``log lambda_{k_i}(t)`` of a single mark is replaced by the total intensity
plus the group term). ``p(X | t, H)`` is exact and conditioned on a non-empty group.

``count`` (multiset, ``n_k`` = multiplicity of mark ``k``): independent Poisson counts
``n_k ~ Poisson(mu_k)`` conditioned on ``sum_k n_k >= 1``::

    log mu_k   = log p_k + log s(h)           s(h) = expected group size before conditioning
    log p(n)   = sum_k [n_k log mu_k - mu_k - log n_k!] - log(1 - exp(-sum_k mu_k)),   sum_k mu_k = s(h)

A singleton group ``{k}`` gives ``log p_k + [log s - s - log(1 - exp(-s))]``: the flat categorical
mark term plus a term that only depends on the size head.

``bernoulli`` (set, no repeats): ``q_k = sigmoid(b_k(h) + log p_k)``::

    log p(X) = sum_k [x_k log q_k + (1 - x_k) log(1 - q_k)] - log(1 - prod_k (1 - q_k))

``h`` is the state of a causal GRU over the (pooled) event embeddings and ``log1p`` gaps strictly
before the event. All terms are computed in log space (``logsigmoid``, ``lgamma``, ``log1mexp``).
"""
from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F


def tile_bound(types, bound):
    """The bound per-sequence tensors matching the rows of ``types``, or None.

    ``types`` may be the bound batch itself or ``r`` stacked copies of it (``[r * batch_size, seq_len]``, e.g.
    AttNHP repeats the history once per sample time); the bound tensors are then tiled the same way.
    """
    if bound is None or types.dim() != 2:
        return None
    batch = bound[0].shape[0]
    if batch == 0 or types.shape[0] % batch:
        return None
    reps = types.shape[0] // batch
    if reps == 1:
        return bound
    return tuple(t.repeat(reps, *([1] * (t.dim() - 1))) for t in bound)

DISTRIBUTIONS = ('count', 'bernoulli')
POOLINGS = ('mean', 'sum')


def log1mexp(a):
    """Stable ``log(1 - exp(a))`` for ``a < 0``.

    Each branch only sees inputs from its own range: ``torch.where`` evaluates both branches and
    back-propagates ``0 * gradient`` through the unused one, which is NaN when that gradient is
    infinite (e.g. ``log1p(-exp(a))`` at ``a`` so close to 0 that ``exp(a)`` rounds to 1).
    """
    near_zero = a > -0.6931471805599453
    small = torch.where(near_zero, a, torch.full_like(a, -1.0))
    large = torch.where(near_zero, torch.full_like(a, -1.0), a)
    return torch.where(near_zero, torch.log(-torch.expm1(small)), torch.log1p(-torch.exp(large)))


def set_counts(type_set, set_mask, num_types):
    """Counts [..., K] of every flat mark in the groups ``type_set`` [..., M] (mask ``set_mask``)."""
    ids = torch.where(set_mask.bool(), type_set, torch.full_like(type_set, num_types)).clamp(0, num_types)
    counts = torch.zeros(*type_set.shape[:-1], num_types + 1, dtype=torch.float32, device=type_set.device)
    counts.scatter_add_(-1, ids, set_mask.to(counts.dtype))
    return counts[..., :num_types]


def log_arrangements(marks, tuples, set_mask):
    """``log(prod_k n_k! / prod_t m_t!)`` per group [...]: the number of distinct orderings of a group's
    elements that keep its multiset of marks, divided out by repeated identical elements.

    ``marks`` [..., M] are the elements' marks, ``tuples`` [..., M, F] their other fields; ``n_k`` counts
    elements with mark k and ``m_t`` identical elements (same mark and fields). Given the multiset of
    marks, the elements' fields drawn independently per element have this many orderings per
    unordered group.
    """
    mask = set_mask.bool()
    pair = mask[..., :, None] & mask[..., None, :]
    same_mark = (marks[..., :, None] == marks[..., None, :]) & pair
    same = same_mark & (tuples[..., :, None, :] == tuples[..., None, :, :]).all(-1)
    n = same_mark.sum(-1).clamp_min(1).to(torch.float32)
    m = same.sum(-1).clamp_min(1).to(torch.float32)
    return ((torch.lgamma(n + 1) / n - torch.lgamma(m + 1) / m) * mask.to(torch.float32)).sum(-1)


def count_log_prob(counts, log_share, log_size):
    """Conditioned independent Poisson counts: ``log p(n)`` [...] for counts [..., K].

    ``log_share`` [..., K] is ``log p_k`` (log-softmax of the intensities), ``log_size`` [...] is
    ``log s``; ``mu_k = p_k s``.
    """
    log_size = log_size.clamp(min=-30.0, max=15.0)
    log_mu = log_share + log_size[..., None]
    size = log_size.exp()
    poisson = (counts * log_mu - log_mu.exp() - torch.lgamma(counts + 1)).sum(-1)
    return poisson - log1mexp(-size.clamp(min=1e-30))


def bernoulli_log_prob(members, logits):
    """Bernoulli set conditioned on non-empty: ``log p(X)`` [...] for 0/1 ``members`` and ``logits`` [..., K]."""
    log_q, log_not_q = F.logsigmoid(logits), F.logsigmoid(-logits)
    inclusion = (members * log_q + (1 - members) * log_not_q).sum(-1)
    return inclusion - log1mexp(log_not_q.sum(-1).clamp(max=-1e-30))


class SetMarkEmbedding(nn.Embedding):
    """``layer_type_emb`` of a model with set marks: the embedding of a group is the pooled element embeddings.

    Same ``weight`` as the plain embedding. Inside ``bind_set`` a lookup of the bound representative
    marks ``type_seqs`` [B, L] (or of a prefix or an extension of them, as in generation; appended
    events are plain lookups) returns the ``sum`` or ``mean`` of ``E_k`` over the elements of each
    group (``type_set`` [B, L, M] under ``set_mask``). Singleton groups embed exactly as the flat
    mark and padded events as zero. Any other lookup is the plain flat lookup.
    """

    def __init__(self, num_embeddings, embedding_dim, padding_idx, pooling='mean'):
        super().__init__(num_embeddings, embedding_dim, padding_idx=padding_idx)
        if pooling not in POOLINGS:
            raise ValueError(f"model_config.set_pooling must be 'mean' or 'sum', not {pooling!r}")
        self.pooling = pooling
        self._bound = None

    def flat(self, types):
        return super().forward(types)

    def pooled(self, type_set, set_mask):
        mask = set_mask.bool()
        ids = torch.where(mask, type_set, torch.full_like(type_set, self.padding_idx))
        total = (self.flat(ids) * mask[..., None].to(self.weight.dtype)).sum(-2)
        if self.pooling == 'mean':
            total = total / mask.sum(-1, keepdim=True).clamp_min(1).to(self.weight.dtype)
        return total

    @contextmanager
    def bind_set(self, type_seqs, type_set, set_mask):
        previous = self._bound
        self._bound = (type_seqs, type_set, set_mask)
        try:
            yield self
        finally:
            self._bound = previous

    def forward(self, types):
        bound = tile_bound(types, self._bound)
        if bound is not None:
            bound_types, type_set, set_mask = bound
            n, length = types.shape[1], bound_types.shape[1]
            m = min(n, length)
            if bool((types[:, :m] == bound_types[:, :m]).all()):
                pooled = self.pooled(type_set[:, :m], set_mask[:, :m])
                if n <= length:
                    return pooled
                return torch.cat([pooled, self.flat(types[:, m:])], dim=1)
        return self.flat(types)


class SetHeads(nn.Module):
    """Causal history encoder and the group head (size for ``count``, per-mark biases for ``bernoulli``)."""

    def __init__(self, hidden_size, history_hidden, num_types, distribution='count'):
        super().__init__()
        if distribution not in DISTRIBUTIONS:
            raise ValueError(f"model_config.set_distribution must be 'count' or 'bernoulli', not {distribution!r}")
        self.num_types, self.distribution = num_types, distribution
        self.gru = nn.GRU(hidden_size + 1, history_hidden, batch_first=True)
        self.h0 = nn.Parameter(torch.zeros(history_hidden))
        # zero-initialised: s = 1 (count) and b_k = 0 (bernoulli) at the start
        self.head = nn.Linear(history_hidden, 1 if distribution == 'count' else num_types)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def history(self, embeddings, dtimes, mask=None):
        """States [B, L - 1, H] before events 1..L-1 from the embedded events 0..L-2 ([B, L - 1, E])."""
        dtimes = dtimes[:, :-1]
        if mask is not None:
            dtimes = dtimes.masked_fill(~mask[:, :-1].bool(), 0)
        gaps = torch.log1p(dtimes.clamp_min(0)).to(self.h0.dtype)[..., None]
        inputs = torch.cat([embeddings, gaps], dim=-1)
        init = self.h0[None, None, :].expand(1, inputs.shape[0], -1).contiguous()
        if mask is None:
            return self.gru(inputs, init)[0]
        # Left padding: rotate each row so its events start at position 0 (as StructuredHeads).
        valid = mask[:, :-1].bool()
        length = valid.shape[1]
        lead = (valid.long().cumsum(-1) == 0).sum(-1)
        positions = torch.arange(length, device=inputs.device)[None, :]
        rotated = torch.gather(inputs, 1, ((positions + lead[:, None]) % length)[..., None].expand_as(inputs))
        states = self.gru(rotated, init)[0]
        return torch.gather(states, 1, ((positions - lead[:, None]) % length)[..., None].expand_as(states))

    def log_prob(self, h, log_lambda, counts):
        """``log p(X | t, H)`` [B, L - 1] from the states, ``log lambda_k`` [B, L - 1, K] and counts [B, L - 1, K]."""
        log_share = log_lambda - torch.logsumexp(log_lambda, dim=-1, keepdim=True)
        if self.distribution == 'count':
            return count_log_prob(counts, log_share, self.head(h).squeeze(-1))
        return bernoulli_log_prob(counts.clamp(max=1.0), self.head(h) + log_share)

    def nll(self, h, log_lambda, counts, valid):
        """Summed ``-log p(X | t, H)`` over the ``valid`` events [B, L - 1]. Repeats are an error for bernoulli."""
        if self.distribution == 'bernoulli' and bool((counts.masked_fill(~valid[..., None], 0) > 1).any()):
            raise ValueError("set_distribution='bernoulli' needs sets without repeated marks, but the data have "
                             "groups with a repeated mark; use set_distribution='count' (multisets)")
        value = self.log_prob(h, log_lambda, counts)
        return -torch.where(valid, value, torch.zeros_like(value)).sum()

    @torch.no_grad()
    def predict(self, h, log_lambda, top):
        """Predicted counts [B, L - 1, K] given the argmax mark ``top`` [B, L - 1] (always in the group).

        count: ``round(mu_k)`` with ``mu_k = p_k s``; bernoulli: ``{k : q_k >= 1/2}``; bernoulli always includes ``top``, count only when all rounded counts are zero.
        """
        log_share = log_lambda - torch.logsumexp(log_lambda, dim=-1, keepdim=True)
        if self.distribution == 'count':
            size = self.head(h).squeeze(-1).clamp(min=-30.0, max=15.0).exp()
            counts = torch.round(log_share.exp() * size[..., None])
        else:
            counts = (self.head(h) + log_share >= 0).to(log_share.dtype)
        top = F.one_hot(top.long().clamp(0, self.num_types - 1), self.num_types).to(counts.dtype)
        if self.distribution == 'bernoulli':
            return torch.maximum(counts, top)
        return torch.where(counts.sum(-1, keepdim=True) == 0, top, counts)
