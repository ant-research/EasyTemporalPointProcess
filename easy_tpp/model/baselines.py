"""Training-count predictors sharing the model's ranking positions and filtering."""
import torch

from easy_tpp.model.ranking import _rank
from easy_tpp.model.set_marks import set_counts
from easy_tpp.preprocess.bos import bos_token_id


def _inputs(batch, num_types):
    from easy_tpp.model.basemodel import _leading_pads, _left_align
    keys = ('type_seqs', 'time_seqs', 'time_delta_seqs', 'attention_mask',
            'seq_non_pad_mask', 'score_mask', 'type_set_seqs', 'set_mask',
            'subject_seqs', 'predicate_seqs', 'object_seqs')
    inputs = {}
    for key in keys:
        if batch.get(key) is None:
            continue
        try:
            value = torch.as_tensor(batch[key])
        except (ValueError, TypeError):
            # Dataset items can contain variable-width groups before collation.
            value = torch.nn.utils.rnn.pad_sequence(
                [torch.as_tensor(group, dtype=torch.long) for group in batch[key]],
                batch_first=True, padding_value=-1)
        inputs[key] = value.detach().cpu()
    if inputs['type_seqs'].ndim == 1:
        inputs = {k: v.unsqueeze(0) for k, v in inputs.items()}
    types = inputs['type_seqs']
    inputs.setdefault('seq_non_pad_mask', (types >= 0) & (types < num_types))
    lead = _leading_pads(inputs)
    if lead is not None:
        inputs = _left_align(inputs, lead)
    return inputs


def _positions(batch, num_types):
    b = _inputs(batch, num_types)
    mask = b['seq_non_pad_mask'].bool()
    valid = mask[:, :-1] & mask[:, 1:]
    if 'score_mask' in b:
        valid &= b['score_mask'][:, 1:].bool()
    return b, valid


def _groups(b, num_types):
    types = b.get('type_set_seqs')
    if types is None and b.get('predicate_seqs') is not None and b['predicate_seqs'].ndim == 3:
        types = b['predicate_seqs']
    if types is None:
        return None
    mask = b.get('set_mask', (types >= 0) & (types < num_types)).bool()
    return set_counts(types, mask, num_types), mask


def build_count_tables(train_loader_or_dataset, num_types, num_subjects=None, num_objects=None,
                       num_predicates=None):
    """Count only the supplied training batches (or unbatched dataset items). No held-out data is used."""
    tables = {'type': torch.zeros(num_types), 'bigram': torch.zeros(num_types, num_types),
              'num_predicates': num_predicates or num_types,
              'subject': torch.zeros(num_subjects or 0), 'object': torch.zeros(num_objects or 0),
              'subject_predicate': {}, 'object_predicate_subject': {}, 'object_predicate': {}}
    sizes = []
    for batch in train_loader_or_dataset:
        b = _inputs(batch, num_types)
        types, mask = b['type_seqs'], b['seq_non_pad_mask'].bool()
        groups = _groups(b, num_types)
        if groups is not None:
            counts, elements = groups
            tables['type'] += counts[mask].sum(0)
            # BOS is a conditioning position with an empty set, not a training group.
            real_groups = mask & types.ne(bos_token_id(num_types))
            sizes.extend(counts.sum(-1)[real_groups].tolist())
        else:
            real = mask & (types >= 0) & (types < num_types)
            tables['type'] += torch.bincount(types[real], minlength=num_types)
        pairs = mask[:, :-1] & mask[:, 1:]
        pairs &= (types[:, :-1] >= 0) & (types[:, :-1] < num_types)
        pairs &= (types[:, 1:] >= 0) & (types[:, 1:] < num_types)
        indices = types[:, :-1][pairs] * num_types + types[:, 1:][pairs]
        tables['bigram'] += torch.bincount(indices, minlength=num_types ** 2).reshape(num_types, num_types)
        if not all(k in b for k in ('subject_seqs', 'predicate_seqs', 'object_seqs')):
            continue
        s, p, o = (b[k] for k in ('subject_seqs', 'predicate_seqs', 'object_seqs'))
        keep = mask[..., None] & elements if groups is not None else mask.clone()
        keep &= (p >= 0) & (p < tables['num_predicates'])
        keep &= (s >= 0) & (s < len(tables['subject'])) & (o >= 0) & (o < len(tables['object']))
        for si, pi, oi in zip(s[keep].tolist(), p[keep].tolist(), o[keep].tolist()):
            tables['subject'][si] += 1
            tables['object'][oi] += 1
            for key, context, target, marginal in (
                    ('subject_predicate', pi, si, 'subject'),
                    ('object_predicate_subject', (pi, si), oi, 'object'),
                    ('object_predicate', pi, oi, 'object')):
                tables[key].setdefault(context, torch.zeros_like(tables[marginal]))[target] += 1
    # Round a half-integer median upward to obtain a deterministic integer group size.
    tables['median_group_size'] = int(torch.tensor(sizes).float().quantile(.5).item() + .5) if sizes else 0
    return tables


def _scores(tables, field, p, s=None, conditional=False):
    marginal = tables[field]
    if not conditional:
        return (marginal + .5).expand(len(p), -1)
    rows = []
    for i, pi in enumerate(p.tolist()):
        if field == 'subject':
            row = tables['subject_predicate'].get(pi, marginal)
        else:
            row = tables['object_predicate_subject'].get(
                (pi, int(s[i])), tables['object_predicate'].get(pi, marginal))
        rows.append(row + .5)
    return torch.stack(rows) if rows else marginal.new_empty((0, len(marginal)))


def baseline_ranks(batch, tables, num_types):
    """Return ranks for marginal and conditional predictors, including filtered structured groups."""
    b, valid = _positions(batch, num_types)
    types = b['type_seqs']
    groups = _groups(b, num_types)
    result = {}
    for name, conditional in (('train_frequency', False), ('train_conditional', True)):
        out = {}
        if groups is not None:
            counts, set_mask = groups
            keep = valid & counts[:, 1:].sum(-1).gt(0)
            scores = counts[:, :-1] if conditional else tables['type'].expand_as(counts[:, 1:])
            out.update(group_scores=scores[keep], group_counts=counts[:, 1:][keep])
        else:
            target = types[:, 1:]
            keep = valid & target.lt(num_types)
            previous = types[:, :-1][keep]
            if conditional:
                # BOS is input-only. Use a safe row for the lookup, then replace it with marginal counts.
                bos = previous.eq(bos_token_id(num_types))
                scores = tables['bigram'][previous.masked_fill(bos, 0)]
                scores[bos] = tables['type']
                scores += .5
            else:
                scores = (tables['type'] + .5).expand(len(previous), -1)
            out['type'] = _rank(scores, target[keep])
        if all(k in b for k in ('predicate_seqs', 'subject_seqs', 'object_seqs')):
            p, s, o = (b[k][:, 1:] for k in ('predicate_seqs', 'subject_seqs', 'object_seqs'))
            elements = set_mask[:, 1:].bool() & keep[..., None] if groups is not None else keep.clone()
            elements &= p.lt(tables['num_predicates']) & s.lt(len(tables['subject'])) & o.lt(len(tables['object']))
            pe, se, oe = p[elements], s[elements], o[elements]
            exclude_s = exclude_o = None
            if groups is not None:
                rows, steps, slots = elements.nonzero(as_tuple=True)
                same = (rows[:, None] == rows[None, :]) & (steps[:, None] == steps[None, :])
                same_p = same & (pe[:, None] == pe[None, :])
                exclude_s = torch.zeros(len(se), len(tables['subject']), dtype=torch.bool)
                i, j = (same_p & (se[:, None] != se[None, :])).nonzero(as_tuple=True)
                exclude_s[i, se[j]] = True
                exclude_o = torch.zeros(len(oe), len(tables['object']), dtype=torch.bool)
                i, j = (same_p & (se[:, None] == se[None, :]) & (oe[:, None] != oe[None, :])).nonzero(as_tuple=True)
                exclude_o[i, oe[j]] = True
            out['subject'] = _rank(_scores(tables, 'subject', pe, conditional=conditional), se, exclude_s)
            out['object'] = _rank(_scores(tables, 'object', pe, se, conditional), oe, exclude_o)
        result[name] = out
    return result


def baseline_set_predictions(batch, tables, num_types):
    """Count predictions [1, scored positions, K], ready as the last set-metric prediction field."""
    b, valid = _positions(batch, num_types)
    groups = _groups(b, num_types)
    if groups is None:
        return {}
    counts, _ = groups
    keep = valid & counts[:, 1:].sum(-1).gt(0)
    frequent = torch.zeros(num_types)
    order = torch.argsort(tables['type'], descending=True, stable=True)
    frequent[order[:tables['median_group_size']]] = 1
    return {'repeat_previous': counts[:, :-1][keep].unsqueeze(0),
            'train_frequent_types': frequent.expand(int(keep.sum()), -1).unsqueeze(0)}
