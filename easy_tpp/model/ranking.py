"""Ranks of the true marks for ranking metrics (MRR, Hits@k, NDCG@k).

``rank_true_marks(model, batch)`` scores every predicted event of a batch (each event after the first
real one, restricted to ``score_mask`` when given) and returns flat arrays, one entry per scored item:

- ``type``: rank of the true event type among all types, by ``P(type | true time, history)``,
  i.e. the per-type intensities at the true next event time (flat marks);
- ``subject`` / ``object``: rank of the true subject given the true predicate, and of the true object
  given the true predicate and subject (teacher-forced link prediction; structured marks). For groups of
  structured events the other true answers of the same group are filtered out (time-aware filtered
  setting): other true subjects with the same predicate, other true objects with the same predicate and
  subject;
- ``group_scores`` / ``group_counts``: per event, the expected count of every type in the next group
  (set head at the true time) and the true counts, for NDCG (set-valued marks).

Ranks start at 1; tied scores share the average rank.
"""
import contextlib

import torch

from easy_tpp.model.set_marks import set_counts


def _rank(scores, target, exclude=None):
    """Average rank (1 = best) of ``target`` [N] in ``scores`` [N, C]; ``exclude`` [N, C] removes entries."""
    true = scores.gather(-1, target[:, None])
    if exclude is not None:
        scores = scores.masked_fill(exclude, -float('inf'))
    greater = (scores > true).sum(-1)
    ties = (scores == true).sum(-1) - 1
    return greater.float() + 1 + ties.float() / 2


@torch.no_grad()
def rank_true_marks(model, batch):
    from easy_tpp.model.basemodel import _leading_pads, _left_align
    inputs = dict(batch)
    lead = _leading_pads(inputs)
    if lead is not None:
        inputs = _left_align(inputs, lead)
    times, deltas, types = inputs['time_seqs'], inputs['time_delta_seqs'], inputs['type_seqs']
    mask = inputs.get('seq_non_pad_mask')
    mask = types.ne(model.pad_token_id) if mask is None else mask.bool()
    valid = mask[:, :-1] & mask[:, 1:]
    if inputs.get('score_mask') is not None:
        valid = valid & inputs['score_mask'][:, 1:].bool()
    num_types = model.num_event_types
    out = {}

    set_fields = model._set_fields(inputs) if getattr(model, 'set_marks', False) else None
    group = model._structured_group(inputs) if set_fields is not None else None
    flat_struct = (model._structured_fields(inputs) if getattr(model, 'structured_marks', False)
                   and set_fields is None else None)
    if set_fields is not None:
        binding = model._group_binding(types, *set_fields, group)
    elif flat_struct is not None:
        binding = model.layer_type_emb.bind(types, flat_struct['subject'], flat_struct['object'])
    else:
        binding = contextlib.nullcontext()

    with binding:
        lam = model.compute_intensities_at_sample_times(
            times[:, :-1], deltas[:, :-1], types[:, :-1], deltas[:, 1:, None],
            max_steps=types.size(1) - 1)[:, :, 0, :num_types]                    # [B, L - 1, K]
        if set_fields is not None:
            type_set, set_mask = set_fields
            h = model.set_heads.history(model.layer_type_emb(types[:, :-1]), deltas, mask)
            log_share = (lam + model.eps).log()
            log_share = log_share - torch.logsumexp(log_share, -1, keepdim=True)
            raw = model.set_heads.head(h)
            if model.set_heads.distribution == 'count':
                expected = log_share.exp() * raw.clamp(min=-30.0, max=15.0).exp()      # p_k * s
            else:
                expected = torch.sigmoid(raw + log_share)                             # inclusion probability
            counts = set_counts(type_set[:, 1:], set_mask[:, 1:], num_types)
            keep = valid & counts.sum(-1).gt(0)
            out['group_scores'], out['group_counts'] = expected[keep], counts[keep]
            if group is not None:
                heads, marks = model.structured_heads, model.layer_type_emb
                hs = heads.history_from_embeddings(marks(types[:, :-1]), deltas, mask)
                p, s, o = (group[key][:, 1:] for key in ('predicate', 'subject', 'object'))
                elements = (set_mask[:, 1:].bool() & keep[..., None] & p.lt(heads.num_predicates)
                            & s.lt(heads.num_subjects) & o.lt(heads.num_objects))
                rows, steps, slots = elements.nonzero(as_tuple=True)
                pe, se, oe = p[elements], s[elements], o[elements]
                he = hs[rows, steps]
                # same group: identical (row, step); filter the other true answers of the group
                same = (rows[:, None] == rows[None, :]) & (steps[:, None] == steps[None, :])
                same_p = same & (pe[:, None] == pe[None, :])
                other_s = same_p & (se[:, None] != se[None, :])
                exclude_s = torch.zeros(len(se), heads.num_subjects, dtype=torch.bool, device=se.device)
                i, j = other_s.nonzero(as_tuple=True)
                exclude_s[i, se[j]] = True
                other_o = same_p & (se[:, None] == se[None, :]) & (oe[:, None] != oe[None, :])
                exclude_o = torch.zeros(len(oe), heads.num_objects, dtype=torch.bool, device=oe.device)
                i, j = other_o.nonzero(as_tuple=True)
                exclude_o[i, oe[j]] = True
                out['subject'] = _rank(heads.subject_logits(marks, he, pe), se, exclude_s)
                out['object'] = _rank(heads.object_logits(marks, he, pe, se), oe, exclude_o)
        else:
            target = types[:, 1:]
            keep = valid & target.lt(num_types)
            out['type'] = _rank(lam[keep], target[keep])
            if flat_struct is not None:
                heads, marks = model.structured_heads, model.layer_type_emb
                h = heads.history(marks, types, flat_struct['subject'], flat_struct['object'], deltas, mask)
                p, s, o = flat_struct['predicate'][:, 1:], flat_struct['subject'][:, 1:], flat_struct['object'][:, 1:]
                keep_s = keep & p.lt(heads.num_predicates) & s.lt(heads.num_subjects) & o.lt(heads.num_objects)
                out['subject'] = _rank(heads.subject_logits(marks, h, p)[keep_s], s[keep_s])
                out['object'] = _rank(heads.object_logits(marks, h, p, s)[keep_s], o[keep_s])
    return {key: value.detach().cpu() for key, value in out.items()}
