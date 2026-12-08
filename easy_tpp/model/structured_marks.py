"""Structured marks (#155): mark embedding and subject/object heads shared by all models.

The base model keeps scoring the flat mark, which is the predicate (``data_specs.mark_projection:
predicate``). The remaining fields are added conditionally::

    log P(s, p, o, t | H) = log lambda_p(t | H) - int lambda + log P(s | p, h) + log P(o | s, p, h)

``h`` is the state of a causal GRU over the embedded events and log-gaps before the event.
"""
from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F


class MarkEmbedding(nn.Embedding):
    """``layer_type_emb`` of a model with structured marks.

    As an ``nn.Embedding`` it holds the flat table (same ``weight``). Inside ``bind`` a lookup of
    the bound flat marks (or of a prefix of them, as models feed ``type_seqs[:, :-1]``; or of an
    extension of them, as multi-step generation appends marks) returns
    ``E_k[k] + E_s[s] + E_o[o]`` ("sum") or ``Linear([E_k; E_s; E_o])`` ("concat"). Appended events
    have no subject and object. Any other lookup (other shapes, other ids, e.g. ITHP candidate
    types) is the plain flat lookup. Subject and object tables have a zero padding row at their
    vocabulary size.
    """

    def __init__(self, num_embeddings, embedding_dim, padding_idx, num_subjects, num_objects,
                 shared_entity=False, combine='sum'):
        super().__init__(num_embeddings, embedding_dim, padding_idx=padding_idx)
        if shared_entity and num_subjects != num_objects:
            raise ValueError('shared_entity requires equal subject and object vocabularies')
        self.num_subjects, self.num_objects = num_subjects, num_objects
        self.combine = combine
        self.subject_emb = nn.Embedding(num_subjects + 1, embedding_dim, padding_idx=num_subjects)
        self.object_emb = self.subject_emb if shared_entity else \
            nn.Embedding(num_objects + 1, embedding_dim, padding_idx=num_objects)
        self.merge = nn.Linear(3 * embedding_dim, embedding_dim, bias=False) if combine == 'concat' else None
        self._bound = None

    def flat(self, types):
        """Plain lookup of the flat table."""
        return super().forward(types)

    def embed(self, types, subject, obj):
        flat, s, o = self.flat(types), self.subject_emb(subject), self.object_emb(obj)
        if self.merge is not None:
            return self.merge(torch.cat([flat, s, o], dim=-1))
        return flat + s + o

    @contextmanager
    def bind(self, type_seqs, subject, obj):
        """Make lookups of ``type_seqs`` (a [B, L] tensor) also use the [B, L] subject and object ids."""
        previous = self._bound
        self._bound = (type_seqs, subject, obj)
        try:
            yield self
        finally:
            self._bound = previous

    def forward(self, types):
        bound = self._bound
        if bound is not None and types.dim() == 2 and types.shape[0] == bound[0].shape[0]:
            bound_types, subject, obj = bound
            n, length = types.shape[1], bound_types.shape[1]
            m = min(n, length)
            if bool((types[:, :m] == bound_types[:, :m]).all()):
                if n <= length:
                    return self.embed(types, subject[:, :n], obj[:, :n])
                extra = types.new_full((types.shape[0], n - length), 0)
                subject = torch.cat([subject, extra + self.num_subjects], dim=1)
                obj = torch.cat([obj, extra + self.num_objects], dim=1)
                return self.embed(types, subject, obj)
        return self.flat(types)


class StructuredHeads(nn.Module):
    """Causal history encoder and the subject and object heads.

    ``history`` returns ``h`` of shape [B, L - 1, H]; entry ``j`` is the state before event
    ``j + 1`` (it has seen events ``0..j``, starting from a learned initial state), so event 0 is
    only a conditioning event, as in the base likelihood.
    """

    def __init__(self, hidden_size, history_hidden, num_subjects, num_objects, num_predicates):
        super().__init__()
        self.num_subjects, self.num_objects, self.num_predicates = num_subjects, num_objects, num_predicates
        self.history_hidden = history_hidden
        self.gru = nn.GRU(hidden_size + 1, history_hidden, batch_first=True)
        self.h0 = nn.Parameter(torch.zeros(history_hidden))
        # Two-layer heads: a linear map of the concatenated inputs is additive in the predicate and
        # subject embeddings and cannot represent their interaction in P(o | s, p, h).
        self.subject_head = self._mlp(history_hidden + hidden_size, history_hidden, num_subjects)
        self.object_head = self._mlp(history_hidden + 2 * hidden_size, history_hidden, num_objects)

    @staticmethod
    def _mlp(n_in, n_hidden, n_out):
        return nn.Sequential(nn.Linear(n_in, n_hidden), nn.GELU(), nn.Linear(n_hidden, n_out))

    def history(self, marks, types, subject, obj, dtimes, mask=None):
        """States before events 1..L-1 from the events 0..L-2."""
        embeddings = marks.embed(types[:, :-1], subject[:, :-1], obj[:, :-1])
        return self.history_from_embeddings(embeddings, dtimes, mask)

    def history_from_embeddings(self, embeddings, dtimes, mask=None):
        """States before events 1..L-1 from embedded events 0..L-2 ([B, L - 1, E]) and dtimes [B, L]."""
        dtimes = dtimes[:, :-1]
        if mask is not None:
            dtimes = dtimes.masked_fill(~mask[:, :-1].bool(), 0)
        gaps = torch.log1p(dtimes.clamp_min(0)).to(self.h0.dtype)[..., None]
        inputs = torch.cat([embeddings, gaps], dim=-1)
        init = self.h0[None, None, :].expand(1, inputs.shape[0], -1).contiguous()
        if mask is None:
            return self.gru(inputs, init)[0]
        # Left padding: pads before the first event must not update the state. Rotate each row so
        # its events start at position 0, run the GRU, and rotate the states back.
        valid = mask[:, :-1].bool()
        length = valid.shape[1]
        lead = (valid.long().cumsum(-1) == 0).sum(-1)  # number of leading pads per row
        positions = torch.arange(length, device=inputs.device)[None, :]
        forward_index = (positions + lead[:, None]) % length
        rotated = torch.gather(inputs, 1, forward_index[..., None].expand_as(inputs))
        states = self.gru(rotated, init)[0]
        backward_index = (positions - lead[:, None]) % length
        return torch.gather(states, 1, backward_index[..., None].expand_as(states))

    def subject_logits(self, marks, h, predicate):
        return self.subject_head(torch.cat([h, marks.flat(predicate)], dim=-1))

    def object_logits(self, marks, h, predicate, subject):
        return self.object_head(torch.cat([h, marks.flat(predicate), marks.subject_emb(subject)], dim=-1))

    def forward(self, marks, types, subject, obj, dtimes, predicate=None, mask=None):
        """Teacher-forced logits for events 1..L-1: (subject_logits, object_logits, h)."""
        h = self.history(marks, types, subject, obj, dtimes, mask)
        predicate = (types if predicate is None else predicate)[:, 1:]
        return (self.subject_logits(marks, h, predicate),
                self.object_logits(marks, h, predicate, subject[:, 1:]), h)

    def nll(self, marks, types, subject, obj, dtimes, predicate=None, mask=None, score_mask=None):
        """Summed negative log P(s | p, h) + log P(o | s, p, h) over scored events 1..L-1.

        Scored events are the unpadded ones (``mask``, or ``types`` below the flat pad id),
        restricted to ``score_mask`` when given, whose ids are in every vocabulary.
        Returns (total, {'subject': ..., 'object': ...}).
        """
        subject_logits, object_logits, _ = self.forward(marks, types, subject, obj, dtimes, predicate, mask)
        predicate = (types if predicate is None else predicate)[:, 1:]
        s, o = subject[:, 1:], obj[:, 1:]
        valid = s.lt(self.num_subjects) & o.lt(self.num_objects) & predicate.lt(self.num_predicates)
        if mask is not None:
            full = mask.bool()
            valid = valid & full[:, 1:]
            # Each row's first real event only conditions (as in the base likelihood); with left
            # padding it is not at index 0.
            first = (full.long().cumsum(-1) == 0).sum(-1)
            positions = torch.arange(1, full.shape[1], device=full.device)[None, :]
            valid = valid & (positions > first[:, None])
        if score_mask is not None:
            valid = valid & score_mask[:, 1:].bool()
        s_nll = F.cross_entropy(subject_logits.flatten(0, 1), s.masked_fill(~valid, 0).flatten(),
                                reduction='none').view_as(s)
        o_nll = F.cross_entropy(object_logits.flatten(0, 1), o.masked_fill(~valid, 0).flatten(),
                                reduction='none').view_as(o)
        zero = torch.zeros_like(s_nll)
        s_total = torch.where(valid, s_nll, zero).sum()
        o_total = torch.where(valid, o_nll, zero).sum()
        return s_total + o_total, {'subject': s_total, 'object': o_total}

    @torch.no_grad()
    def predict(self, marks, types, subject, obj, dtimes, predicted_predicate, mask=None):
        """Argmax subject and object given the predicted predicate [B, L - 1]."""
        h = self.history(marks, types, subject, obj, dtimes, mask)
        p = predicted_predicate.long().clamp(0, self.num_predicates - 1)
        s = self.subject_logits(marks, h, p).argmax(-1)
        return s, self.object_logits(marks, h, p, s).argmax(-1)

    def group_nll(self, marks, h, predicate, subject, obj, valid):
        """Summed -log P(s | p, h) and -log P(o | s, p, h) over the elements of groups.

        ``h`` [B, L - 1, H] are the states before events 1..L-1; ``predicate``, ``subject`` and ``obj``
        [B, L - 1, M] the elements of those events, ``valid`` [B, L - 1, M] the scored elements.
        Returns (subject_total, object_total).
        """
        width = predicate.shape[-1]
        he = h[:, :, None, :].expand(-1, -1, width, -1)
        p = predicate.masked_fill(~valid, 0).clamp(0, self.num_predicates - 1)
        s = subject.masked_fill(~valid, 0).clamp(0, self.num_subjects - 1)
        o = obj.masked_fill(~valid, 0).clamp(0, self.num_objects - 1)
        s_nll = F.cross_entropy(self.subject_logits(marks, he, p).flatten(0, 2), s.flatten(),
                                reduction='none').view_as(s)
        o_nll = F.cross_entropy(self.object_logits(marks, he, p, s).flatten(0, 2), o.flatten(),
                                reduction='none').view_as(o)
        zero = torch.zeros_like(s_nll)
        return torch.where(valid, s_nll, zero).sum(), torch.where(valid, o_nll, zero).sum()

    @torch.no_grad()
    def predict_by_predicate(self, marks, h):
        """Argmax subject and object for every predicate: two tensors [B, L - 1, num_predicates]."""
        k = self.num_predicates
        he = h[:, :, None, :].expand(-1, -1, k, -1)
        p = torch.arange(k, device=h.device).expand(h.shape[0], h.shape[1], k)
        s = self.subject_logits(marks, he, p).argmax(-1)
        return s, self.object_logits(marks, he, p, s).argmax(-1)


POOLINGS = ('mean', 'sum')


class StructuredSetEmbedding(MarkEmbedding):
    """``layer_type_emb`` for groups of structured events (``set_marks`` with ``structured_marks``).

    Inside ``bind_set`` a lookup of the bound representative marks (or of a prefix or an extension
    of them; appended events are plain lookups) returns the ``mean`` or ``sum`` over the elements of
    each group of ``embed(k, s, o)``, the structured embedding of one element. A singleton group
    embeds exactly as the structured event. Outside it, lookups behave as ``MarkEmbedding``.
    """

    def __init__(self, *args, pooling='mean', **kwargs):
        super().__init__(*args, **kwargs)
        if pooling not in POOLINGS:
            raise ValueError(f"model_config.set_pooling must be 'mean' or 'sum', not {pooling!r}")
        self.pooling = pooling
        self._group = None

    @contextmanager
    def bind_set(self, type_seqs, type_set, set_mask, subject=None, obj=None):
        if subject is None or obj is None:
            raise ValueError('groups of structured events need subject and object sets')
        previous = self._group
        self._group = (type_seqs, type_set, set_mask, subject, obj)
        try:
            yield self
        finally:
            self._group = previous

    def pooled(self, type_set, set_mask, subject, obj):
        mask = set_mask.bool()
        k = torch.where(mask, type_set, torch.full_like(type_set, self.padding_idx))
        s = torch.where(mask, subject, torch.full_like(subject, self.num_subjects))
        o = torch.where(mask, obj, torch.full_like(obj, self.num_objects))
        total = (self.embed(k, s, o) * mask[..., None].to(self.weight.dtype)).sum(-2)
        if self.pooling == 'mean':
            total = total / mask.sum(-1, keepdim=True).clamp_min(1).to(self.weight.dtype)
        return total

    def forward(self, types):
        group = self._group
        if group is not None and types.dim() == 2 and types.shape[0] == group[0].shape[0]:
            bound_types, type_set, set_mask, subject, obj = group
            n, length = types.shape[1], bound_types.shape[1]
            m = min(n, length)
            if bool((types[:, :m] == bound_types[:, :m]).all()):
                pooled = self.pooled(type_set[:, :m], set_mask[:, :m], subject[:, :m], obj[:, :m])
                if n <= length:
                    return pooled
                return torch.cat([pooled, self.flat(types[:, m:])], dim=1)
        return super().forward(types)
