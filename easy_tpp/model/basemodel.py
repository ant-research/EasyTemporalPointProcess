""" Base model with common functionality  """

import contextlib
import functools
import warnings
from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from easy_tpp.config_factory.config import validate_model_id
from easy_tpp.model.set_marks import DISTRIBUTIONS, SetHeads, SetMarkEmbedding, log_arrangements, set_counts
from easy_tpp.model.structured_marks import MarkEmbedding, StructuredHeads, StructuredSetEmbedding
from easy_tpp.model.thinning import EventSampler
from easy_tpp.utils import set_device


def _nonfinite_tensors(value, path='output'):
    """Yield (path, tensor) for every floating or complex tensor holding NaN/inf."""
    if isinstance(value, torch.Tensor):
        if (value.is_floating_point() or value.is_complex()) and not torch.isfinite(value).all():
            yield path, value
    elif isinstance(value, Mapping):
        for key, item in value.items():
            yield from _nonfinite_tensors(item, f'{path}[{key!r}]')
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            yield from _nonfinite_tensors(item, f'{path}[{index}]')


def _shapes(value):
    if isinstance(value, torch.Tensor):
        return tuple(value.shape)
    if isinstance(value, Mapping):
        return {key: _shapes(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_shapes(item) for item in value]
    return type(value).__name__


_SET_VALUED_KEYS = ('type_set_seqs', 'set_mask', 'subject_seqs', 'predicate_seqs', 'object_seqs')


def _call_inputs(args, kwargs):
    """The mapping of model inputs of a public call (`batch` positional or keyword, else the kwargs)."""
    batch = args[0] if args else kwargs.get('batch')
    return batch if isinstance(batch, Mapping) else kwargs


def _leading_pads(inputs):
    """Per-row count of leading pads of a left-padded batch, or None when nothing needs rotating."""
    mask = inputs.get('seq_non_pad_mask')
    if mask is None:
        mask = inputs.get('batch_non_pad_mask')
    if not isinstance(mask, torch.Tensor) or mask.dim() != 2 or mask.size(1) < 2:
        return None
    mask = mask.bool()
    if bool(mask[:, 0].all()):
        return None
    lead = (~mask).long().cumprod(dim=1).sum(dim=1)
    lead = lead.masked_fill(~mask.any(dim=1), 0)
    return lead if bool(lead.any()) else None


def _shift_index(lead, length, backward=False):
    """Gather index and validity of a per-row shift along the sequence dimension."""
    positions = torch.arange(length, device=lead.device)[None, :]
    if backward:
        index = positions - lead[:, None]
        return index.clamp(0, length - 1), (index >= 0) & (index < length)
    index = positions + lead[:, None]
    return index.clamp(0, length - 1), index < length


def _gather_dim1(value, index):
    shape = list(index.shape) + [1] * (value.dim() - 2)
    return value.gather(1, index.reshape(shape).expand(-1, -1, *value.shape[2:]))


def _left_align(inputs, lead):
    """Copy of the batch with every [B, L, ...] tensor shifted so that real events start at 0."""
    batch_size, length = inputs['type_seqs'].shape[:2]
    index, valid = _shift_index(lead, length)
    out = {}
    for key, value in inputs.items():
        if key == 'attention_mask' and isinstance(value, torch.Tensor) and value.dim() == 3:
            continue
        if isinstance(value, torch.Tensor) and value.dim() >= 2 and value.shape[:2] == (batch_size, length):
            moved = _gather_dim1(value, index.to(value.device))
            fill = valid.to(value.device).reshape(batch_size, length, *[1] * (value.dim() - 2))
            # positions behind the last event are padding: take the pad values of the leading pads
            pad_tail = _gather_dim1(value, torch.zeros_like(index).to(value.device))
            out[key] = torch.where(fill, moved, pad_tail)
        else:
            out[key] = value
    mask = out.get('seq_non_pad_mask', out.get('batch_non_pad_mask')).bool()
    attention = inputs.get('attention_mask')
    if isinstance(attention, torch.Tensor) and attention.dim() == 3 and attention.shape[1:] == (length, length):
        causal = torch.triu(torch.ones(length, length, dtype=torch.bool, device=mask.device), diagonal=1)
        out['attention_mask'] = (causal[None] | ~mask[:, None, :]).to(attention.dtype)
    elif 'attention_mask' in inputs:
        out['attention_mask'] = inputs['attention_mask']
    return out


def _align_back(result, lead, length):
    """Shift per-position outputs [B, length - 1, ...] back to the caller's left-padded layout."""
    index, valid = _shift_index(lead, length - 1, backward=True)

    def move(value):
        if isinstance(value, Mapping):
            return {key: move(item) for key, item in value.items()}
        if isinstance(value, torch.Tensor) and value.dim() >= 2 and value.shape[:2] == (lead.numel(), length - 1):
            keep = valid.to(value.device).reshape(*valid.shape, *[1] * (value.dim() - 2))
            return _gather_dim1(value, index.to(value.device)).masked_fill(~keep, 0)
        return value
    return tuple(move(item) for item in result) if isinstance(result, tuple) else move(result)


def _padding_invariant(fn, restore=False):
    """Make a model entry point independent of the padding side.

    A left-padded batch is rotated so that real events start at position 0 (the layout of a
    right-padded batch of the same data) before the call, so no model scores a first event as a
    transition or reads pads as history. With ``restore`` the per-position outputs of the call
    are rotated back to the caller's layout. Right-padded and unpadded batches take the
    unchanged code path (the same tensor objects are passed on).
    """
    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        batch = args[0] if args else kwargs.get('batch')
        if batch is None or isinstance(batch, Mapping):
            inputs = kwargs if batch is None else batch
            if 'type_seqs' not in inputs:
                return fn(self, *args, **kwargs)
            lead = _leading_pads(inputs)
            if lead is not None:
                aligned = _left_align(dict(inputs), lead)
                if batch is None:
                    kwargs = {**kwargs, **aligned}
                elif args:
                    args = (aligned,) + tuple(args[1:])
                else:
                    kwargs = {**kwargs, 'batch': aligned}
                result = fn(self, *args, **kwargs)
                return _align_back(result, lead, inputs['type_seqs'].size(1)) if restore else result
        return fn(self, *args, **kwargs)
    wrapper._structured_wrapped = True
    return wrapper


def _structured_loglike(fn):
    """Add the subject/object negative log-likelihood to a model's ``loglike_loss``.

    A no-op unless ``model_config.structured_marks`` is on and the batch has subject and object
    fields. Otherwise the batch is bound to the mark embedding for the duration of the call, so
    the model embeds ``E_k + E_s + E_o`` through its own ``layer_type_emb`` lookups, and the heads'
    negative log-likelihood is added to the loss (not to the event count). The two parts of the
    last call are kept in ``self.last_loss_parts``.
    """
    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        if not self.structured_marks or self._struct_depth:
            return fn(self, *args, **kwargs)
        inputs = _call_inputs(args, kwargs)
        fields = self._structured_fields(inputs)
        if fields is None:
            return fn(self, *args, **kwargs)
        if inputs.get('score_mask') is not None or self.loglike_window == 'observation':
            self._warn_flat_embedding_once()
        self._struct_depth += 1
        try:
            with self.layer_type_emb.bind(inputs['type_seqs'], fields['subject'], fields['object']):
                loss, num_events = fn(self, *args, **kwargs)
            mask = inputs.get('seq_non_pad_mask')
            if mask is None:
                mask = inputs.get('batch_non_pad_mask')
            if mask is None:
                mask = inputs['type_seqs'].ne(self.pad_token_id)
            nll, parts = self.structured_heads.nll(
                self.layer_type_emb, inputs['type_seqs'], fields['subject'], fields['object'],
                inputs['time_delta_seqs'], fields['predicate'], mask, inputs.get('score_mask'))
        finally:
            self._struct_depth -= 1
        self.last_loss_parts = {'base': float(loss.detach()),
                                **{key: float(value.detach()) for key, value in parts.items()}}
        return loss + nll, num_events
    wrapper._structured_wrapped = True
    return wrapper


def _structured_one_step(fn):
    """Bind structured fields during one-step prediction and append predicted subject and object.

    With structured fields in the batch the result is the base tuple plus two tensors
    ``(subject_pred, object_pred)``, each [batch_size, seq_len - 1], always the last two elements
    (after the optional median). Nested calls (the base class regroups padded batches) only bind.
    """
    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        if not self.structured_marks:
            return fn(self, *args, **kwargs)
        inputs = _call_inputs(args, kwargs)
        fields = self._structured_fields(inputs)
        if fields is None:
            return fn(self, *args, **kwargs)
        outer = not self._struct_depth
        self._struct_depth += 1
        try:
            with self.layer_type_emb.bind(inputs['type_seqs'], fields['subject'], fields['object']):
                result = fn(self, *args, **kwargs)
            if not outer:
                return result
            mask = inputs.get('seq_non_pad_mask')
            if mask is None:
                mask = inputs.get('batch_non_pad_mask')
            s, o = self.structured_heads.predict(
                self.layer_type_emb, inputs['type_seqs'], fields['subject'], fields['object'],
                inputs['time_delta_seqs'], result[1], mask)
        finally:
            self._struct_depth -= 1
        return tuple(result) + (s, o)
    wrapper._structured_wrapped = True
    return wrapper


def _set_loglike(fn):
    """Score set-valued (grouped) events in a model's ``loglike_loss`` (``model_config.set_marks``).

    A no-op unless ``set_marks`` is on and the batch has ``type_set_seqs`` and ``set_mask``. Otherwise
    the batch is bound to the pooled mark embedding, ``compute_loglikelihood`` is put in set mode
    (event term ``log lambda(t)`` of the total intensity; it also records the per-type intensities
    at the scored events), and ``-log p(X | t, H)`` of the group (see ``set_marks``) is added to the
    loss, not to the event count. The two parts of the last call are in ``self.last_loss_parts``.
    """
    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        if not self.set_marks or self._set_depth:
            return fn(self, *args, **kwargs)
        inputs = _call_inputs(args, kwargs)
        fields = self._set_fields(inputs)
        if fields is None:
            return fn(self, *args, **kwargs)
        if inputs.get('score_mask') is not None:
            raise NotImplementedError('set_marks: score_mask likelihood is not supported')
        if self.loglike_window == 'observation':
            self._warn_set_window_once()
        type_set, set_mask = fields
        group = self._structured_group(inputs)
        self._set_depth += 1
        self._set_mode, self._set_lambda = True, None
        try:
            with self._group_binding(inputs['type_seqs'], type_set, set_mask, group):
                loss, num_events = fn(self, *args, **kwargs)
                lam = self._set_lambda
                if lam is None:
                    raise NotImplementedError(
                        f'set_marks: {type(self).__name__} does not expose per-type intensities at the '
                        'events through compute_loglikelihood (e.g. IntensityFree, FullyNN, ITHP fixed_grid)')
                types, dtimes = inputs['type_seqs'], inputs['time_delta_seqs']
                mask = self._set_non_pad_mask(inputs)
                h = self.set_heads.history(self.layer_type_emb(types[:, :-1]), dtimes, mask)
                counts = set_counts(type_set[:, 1:], set_mask[:, 1:], self.num_event_types)
                valid = types[:, 1:].ne(self.pad_token_id) & counts.sum(-1).gt(0)
                nll = self.set_heads.nll(h, lam.log(), counts, valid)
                parts = {'base': float(loss.detach()), 'set': float(nll.detach())}
                if group is not None:
                    group_nll, group_parts = self._structured_group_nll(inputs, type_set, set_mask, valid, group)
                    nll = nll + group_nll
                    parts.update({key: float(value.detach()) for key, value in group_parts.items()})
        finally:
            self._set_depth -= 1
            self._set_mode, self._set_lambda = False, None
        self.last_loss_parts = parts
        return loss + nll, num_events
    wrapper._structured_wrapped = True
    return wrapper


def _set_one_step(fn):
    """Bind set fields during one-step prediction and append the predicted group counts.

    With ``set_marks`` and set fields in the batch the result is the base tuple plus one tensor
    [batch_size, seq_len - 1, num_event_types] of predicted counts per mark (last element, after
    the optional median); see ``SetHeads.predict``. Nested calls only bind.
    """
    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        if not self.set_marks:
            return fn(self, *args, **kwargs)
        inputs = _call_inputs(args, kwargs)
        fields = self._set_fields(inputs)
        if fields is None:
            return fn(self, *args, **kwargs)
        outer = not self._set_depth
        group = self._structured_group(inputs)
        self._set_depth += 1
        try:
            with self._group_binding(inputs['type_seqs'], *fields, group):
                result = fn(self, *args, **kwargs)
                if not outer:
                    return result
                counts = self._predict_set_counts(inputs, fields, result)
                if group is not None:
                    triples = self._predict_group_triples(inputs, fields, group, counts)
        finally:
            self._set_depth -= 1
        if group is not None:
            return tuple(result) + (triples, counts)
        return tuple(result) + (counts,)
    wrapper._structured_wrapped = True
    return wrapper


class BaseModel(nn.Module):
    supports_event_fields = False
    forecast_intensity = True
    supports_tie_head = False
    supports_structured_marks = True
    structured_marks = False
    _struct_depth = 0
    supports_set_marks = True
    set_marks = False
    _set_depth = 0
    _set_mode = False
    _set_lambda = None
    _debug_hook_handles = ()

    def __init_subclass__(cls, **kwargs):
        """Install the optional non-finite hooks once a subclass is fully built.

        Also wraps ``loglike_loss`` and ``predict_one_step_at_every_event`` where a subclass
        defines them, for structured marks (see ``_structured_loglike``); both wrappers return
        the plain result when ``structured_marks`` is off.
        """
        super().__init_subclass__(**kwargs)
        for name, wrap in (('loglike_loss', lambda f: _padding_invariant(_structured_loglike(f))),
                           ('predict_one_step_at_every_event',
                            lambda f: _padding_invariant(_structured_one_step(f), restore=True))):
            method = cls.__dict__.get(name)
            if callable(method) and not getattr(method, '_structured_wrapped', False):
                # structured outermost, so its __wrapped__ is the set wrapper (a pass-through unless set_marks)
                setwrap = _set_loglike if name == 'loglike_loss' else _set_one_step
                setattr(cls, name, wrap(setwrap(method)))
        if '__init__' not in cls.__dict__:
            return
        init = cls.__dict__['__init__']

        @functools.wraps(init)
        def wrapped(self, *args, **kw):
            init(self, *args, **kw)
            # Only the outermost __init__ installs hooks: the one the instance's class
            # resolves to (also covers subclasses that do not define __init__).
            if type(self).__init__ is wrapped and getattr(self, '_debug_nonfinite', False):
                self.enable_nonfinite_debug()
        cls.__init__ = wrapped

    def _init_structured_marks(self, model_config):
        """Mark embedding with subject/object tables and the history encoder with its heads."""
        specs = dict(getattr(model_config, 'structured', None) or {})
        num_subjects, num_objects = specs.get('num_subjects'), specs.get('num_objects')
        num_predicates = specs.get('num_predicates') or self.num_event_types
        if num_subjects is None or num_objects is None:
            raise ValueError('model_config.structured_marks needs the subject and object vocabulary sizes '
                             '(data_specs.dim_subject/dim_object or dim_entity; direct users set '
                             'model_config.structured.num_subjects/num_objects)')
        if num_predicates != self.num_event_types:
            raise ValueError('model_config.structured_marks scores the predicate as the flat mark: '
                             f'num_predicates={num_predicates} must equal num_event_types={self.num_event_types} '
                             "(use data_specs.mark_projection='predicate')")
        # with set_marks too, events are groups of structured elements (pooled element embeddings)
        extra = {'pooling': getattr(model_config, 'set_pooling', 'mean')} if self.set_marks else {}
        self.layer_type_emb = (StructuredSetEmbedding if self.set_marks else MarkEmbedding)(
            self.num_event_types_pad, self.hidden_size, self.pad_token_id, num_subjects, num_objects,
            bool(specs.get('shared_entity', False)), specs.get('embed_combine') or 'concat', **extra)
        self.structured_heads = StructuredHeads(
            self.hidden_size, specs.get('history_hidden') or self.hidden_size,
            num_subjects, num_objects, num_predicates)
        self.last_loss_parts = {}
        self._warned_flat_embedding = False

    def _init_set_marks(self, model_config):
        """Pooled mark embedding and the group heads (``model_config.set_marks``)."""
        distribution = getattr(model_config, 'set_distribution', 'count')
        if distribution not in DISTRIBUTIONS:
            raise ValueError(f"model_config.set_distribution must be 'count' or 'bernoulli', not {distribution!r}")
        self.set_distribution = distribution
        if not self.structured_marks:
            self.layer_type_emb = SetMarkEmbedding(
                self.num_event_types_pad, self.hidden_size, self.pad_token_id,
                getattr(model_config, 'set_pooling', 'mean'))
        self.set_heads = SetHeads(self.hidden_size, self.hidden_size, self.num_event_types, distribution)
        self.last_loss_parts = {}
        self._warned_set_window = False

    def _warn_set_window_once(self):
        if not self._warned_set_window:
            warnings.warn("set_marks: loglike_window='observation' evaluates the final window through a regrouped "
                          'history, which embeds each group by its first mark (the intensity term is unchanged).',
                          UserWarning, stacklevel=3)
            self._warned_set_window = True

    @staticmethod
    def _set_non_pad_mask(inputs):
        mask = inputs.get('seq_non_pad_mask')
        return inputs.get('batch_non_pad_mask') if mask is None else mask

    def _set_fields(self, inputs):
        """(type_set_seqs, set_mask) [B, L, M] of a call, or None without set-valued marks.

        Sets of structured triples (3-D subject/predicate/object) raise NotImplementedError.
        """
        if not isinstance(inputs, Mapping):
            return None
        group = self._structured_group(inputs)
        type_set, set_mask = inputs.get('type_set_seqs'), inputs.get('set_mask')
        if type_set is None:
            # the flat mark is the predicate (mark_projection: predicate): its groups are the event-type groups
            predicate = group['predicate'] if group is not None else inputs.get('predicate_seqs')
            if predicate is not None and predicate.dim() == 3:
                type_set = predicate
        if type_set is None:
            return None
        if set_mask is None:
            raise ValueError('set_marks needs set_mask together with type_set_seqs')
        return type_set, set_mask

    def _structured_group(self, inputs):
        """Subject, object and predicate sets [B, L, M] of grouped structured events, or None.

        Present when the batch holds set-valued (3-D) subject/object fields and the model has both
        ``structured_marks`` and ``set_marks``. With ``set_marks`` alone the subjects and objects are
        ignored (one warning) and the groups of event types are modelled; with ``structured_marks``
        alone grouped data cannot be scored and raise.
        """
        if not isinstance(inputs, Mapping):
            return None
        grouped = [key for key in ('subject_seqs', 'predicate_seqs', 'object_seqs')
                   if inputs.get(key) is not None and inputs[key].dim() != 2]
        if not grouped:
            return None
        if self.set_marks and not self.structured_marks:
            if not getattr(self, '_warned_ignored_structure', False):
                warnings.warn('set_marks without structured_marks: the set-valued subject/object fields of the '
                              'grouped events are ignored; only the groups of event types are modelled',
                              UserWarning, stacklevel=3)
                self._warned_ignored_structure = True
            return None
        if not (self.structured_marks and self.set_marks):
            raise NotImplementedError('groups of structured events (set-valued subject/predicate/object) need '
                                      'model_config.structured_marks and model_config.set_marks')
        subject, obj = inputs.get('subject_seqs'), inputs.get('object_seqs')
        if subject is None or obj is None or subject.dim() != 3 or obj.dim() != 3:
            raise ValueError('groups of structured events need set-valued subject_seqs and object_seqs')
        predicate = inputs.get('predicate_seqs')
        if predicate is None:
            predicate = inputs.get('type_set_seqs')
        if predicate is None or predicate.dim() != 3:
            raise ValueError('groups of structured events need set-valued type_set_seqs or predicate_seqs')
        return {'subject': subject, 'object': obj, 'predicate': predicate}

    def _group_binding(self, types, type_set, set_mask, group, gather=None):
        """Bind groups (flat, or structured when ``group`` is given) to the pooled mark embedding."""
        if group is None:
            return self.layer_type_emb.bind_set(types, type_set, set_mask)
        subject, obj = group['subject'], group['object']
        if gather is not None:
            subject, obj = gather(subject), gather(obj)
        return self.layer_type_emb.bind_set(types, type_set, set_mask, subject=subject, obj=obj)

    def _structured_group_nll(self, inputs, type_set, set_mask, valid, group):
        """-log p of the elements' subjects and objects given their predicates, minus the log number of
        orderings of each group (the set head scores the multiset of marks); parts for last_loss_parts."""
        types, dtimes = inputs['type_seqs'], inputs['time_delta_seqs']
        mask = self._set_non_pad_mask(inputs)
        h = self.structured_heads.history_from_embeddings(self.layer_type_emb(types[:, :-1]), dtimes, mask)
        predicate, subject, obj = (group[key][:, 1:] for key in ('predicate', 'subject', 'object'))
        heads = self.structured_heads
        elements = (set_mask[:, 1:].bool() & valid[..., None] & predicate.lt(heads.num_predicates)
                    & subject.lt(heads.num_subjects) & obj.lt(heads.num_objects))
        s_nll, o_nll = heads.group_nll(self.layer_type_emb, h, predicate, subject, obj, elements)
        tuples = torch.stack([predicate, subject, obj], dim=-1)
        arrangements = log_arrangements(type_set[:, 1:], tuples, set_mask[:, 1:])
        arrangements = torch.where(valid, arrangements, torch.zeros_like(arrangements)).sum()
        return s_nll + o_nll - arrangements, {'subject': s_nll, 'object': o_nll, 'arrangements': arrangements}

    @torch.no_grad()
    def _predict_set_counts(self, inputs, fields, result):
        """Predicted group counts [B, L - 1, K] from the base prediction ``result`` (dtime, type, ...).

        The per-type intensities are evaluated after each event at the predicted inter-event time,
        histories regrouped by length as in the base prediction.
        """
        time_seq, time_delta_seq, event_seq = inputs['time_seqs'], inputs['time_delta_seqs'], inputs['type_seqs']
        mask = self._set_non_pad_mask(inputs)
        if mask is None:
            mask = event_seq.ne(self.pad_token_id)
        mask = mask.bool()
        type_set, set_mask = fields
        batch, length = event_seq.shape
        lam = time_seq.new_ones(batch, length - 1, self.num_event_types)
        lengths = mask.sum(-1)
        for length_tensor in torch.unique(lengths):
            n = int(length_tensor.item())
            if n <= 1:
                continue
            rows = torch.nonzero(lengths == length_tensor, as_tuple=False).squeeze(-1)
            positions = torch.nonzero(mask.index_select(0, rows), as_tuple=True)[1].reshape(rows.numel(), n)
            times, dts, types = (v.index_select(0, rows).gather(1, positions)
                                 for v in (time_seq, time_delta_seq, event_seq))
            gather3 = lambda v: v.index_select(0, rows).gather(  # noqa: E731
                1, positions[..., None].expand(-1, -1, v.shape[-1]))
            samples = result[0][rows[:, None], positions[:, :-1]][..., None]
            with self._group_binding(types, gather3(type_set), gather3(set_mask),
                                     self._structured_group(inputs), gather3):
                intensity = self.compute_intensities_at_sample_times(
                    times[:, :-1], dts[:, :-1], types[:, :-1], samples)
            lam[rows[:, None], positions[:, :-1]] = intensity[:, :, 0, :self.num_event_types].to(lam.dtype)
        with self._group_binding(event_seq, type_set, set_mask, self._structured_group(inputs)):
            h = self.set_heads.history(self.layer_type_emb(event_seq[:, :-1]), time_delta_seq, mask)
        counts = self.set_heads.predict(h, (lam + self.eps).log(), result[1])
        return counts.masked_fill(~(mask[:, :-1] & mask[:, 1:])[..., None], 0)

    @torch.no_grad()
    def _predict_group_triples(self, inputs, fields, group, counts):
        """Predicted elements [B, L - 1, W, 3] of (mark, subject, object), -1 padded, from the predicted
        mark counts [B, L - 1, K]: each element of mark k gets the argmax subject given k and the argmax
        object given k and that subject (the heads condition on the predicate, the flat mark)."""
        type_set, set_mask = fields
        types, dtimes = inputs['type_seqs'], inputs['time_delta_seqs']
        mask = self._set_non_pad_mask(inputs)
        with self._group_binding(types, type_set, set_mask, group):
            h = self.structured_heads.history_from_embeddings(self.layer_type_emb(types[:, :-1]), dtimes, mask)
        subject, obj = self.structured_heads.predict_by_predicate(self.layer_type_emb, h)
        counts = counts.round().long().clamp_min(0)
        width = max(int(counts.sum(-1).max().item()), 1)
        cumulative = counts.cumsum(-1)                                     # [B, L - 1, K]
        slots = torch.arange(width, device=counts.device)
        mark = (cumulative[..., None, :] <= slots[:, None]).sum(-1)        # [B, L - 1, W]
        real = slots < cumulative[..., -1:]
        mark = mark.clamp(max=self.num_event_types - 1)
        triples = torch.stack([mark, subject.gather(-1, mark), obj.gather(-1, mark)], dim=-1)
        return triples.masked_fill(~real[..., None], -1)

    def _warn_flat_embedding_once(self):
        if not self._warned_flat_embedding:
            warnings.warn('structured_marks: score_mask and loglike_window=\'observation\' evaluate part of '
                          'the history through regrouped sequences, which use the flat mark embedding; the '
                          'subject/object terms are still scored.', UserWarning, stacklevel=3)
            self._warned_flat_embedding = True

    def _structured_fields(self, inputs):
        """Subject, object and predicate id tensors [B, L] of a call, or None without structured fields.

        Raises NotImplementedError for set-valued (3-D) fields and ValueError for only one of
        subject and object.
        """
        if not isinstance(inputs, Mapping):
            return None
        for key in _SET_VALUED_KEYS:
            value = inputs.get(key)
            if value is not None and (key in ('type_set_seqs', 'set_mask') or value.dim() != 2):
                if self.set_marks:
                    return None   # grouped events: handled by the set-marks wrappers
                raise NotImplementedError('set-valued marks need model_config.set_marks')
        subject, obj = inputs.get('subject_seqs'), inputs.get('object_seqs')
        if subject is None and obj is None:
            return None
        if subject is None or obj is None:
            raise ValueError('structured_marks needs both subject_seqs and object_seqs')
        predicate = inputs.get('predicate_seqs')
        return {'subject': subject, 'object': obj,
                'predicate': inputs['type_seqs'] if predicate is None else predicate}

    def _structured_binding(self, inputs, rows, positions, types):
        """Context binding the gathered ``rows``/``positions`` of a regrouped batch (no-op if flat)."""
        fields = self._structured_fields(inputs) if self.structured_marks else None
        if fields is None:
            return contextlib.nullcontext()
        gathered = [fields[key].index_select(0, rows).gather(1, positions)[:, :types.shape[1]]
                    for key in ('subject', 'object')]
        return self.layer_type_emb.bind(types, *gathered)

    def enable_nonfinite_debug(self):
        """Raise FloatingPointError naming the first submodule whose output is NaN/inf.

        Forward hooks fire in completion order, so the innermost module that
        first produces a non-finite value is the one reported. Idempotent.
        """
        self.disable_nonfinite_debug()
        handles = []
        for name, module in self.named_modules():
            def hook(mod, inputs, output, name=name or type(self).__name__):
                bad = next(_nonfinite_tensors(output), None)
                if bad is not None:
                    where, tensor = bad
                    raise FloatingPointError(
                        f"Non-finite value in output of module '{name}' ({type(mod).__name__}) at {where}: "
                        f"{int((~torch.isfinite(tensor)).sum())} of {tensor.numel()} entries are NaN/inf; "
                        f"input shapes {_shapes(inputs)}, output shapes {_shapes(output)}.")
            handles.append(module.register_forward_hook(hook))
        self._debug_hook_handles = handles

    def disable_nonfinite_debug(self):
        for handle in self._debug_hook_handles:
            handle.remove()
        self._debug_hook_handles = ()

    def __init__(self, model_config):
        """Initialize the BaseModel

        Args:
            model_config (EasyTPP.ModelConfig): model spec of configs
        """
        super(BaseModel, self).__init__()
        if getattr(model_config, 'event_fields', None) and not self.supports_event_fields:
            raise ValueError(f'event_fields is not supported by {type(self).__name__}')
        self.loss_integral_num_sample_per_step = model_config.loss_integral_num_sample_per_step
        self.hidden_size = model_config.hidden_size
        self.num_event_types = model_config.num_event_types  # not include [PAD], [BOS], [EOS]
        self.num_event_types_pad = model_config.num_event_types_pad  # include [PAD], [BOS], [EOS]
        self.pad_token_id = model_config.pad_token_id
        self.eps = torch.finfo(torch.float32).eps
        # Checked by __init_subclass__ once the concrete model has built all layers.
        self._debug_nonfinite = bool(getattr(model_config, 'debug_nonfinite', False))
        if getattr(model_config, 'tie_head', False) and not self.supports_tie_head:
            raise ValueError(f'model_config.tie_head is not supported by {type(self).__name__}; '
                             'it is only available for IntensityFree')

        self.structured_marks = bool(getattr(model_config, 'structured_marks', False))
        if self.structured_marks and not self.supports_structured_marks:
            raise ValueError(f'model_config.structured_marks is not supported by {type(self).__name__} '
                             '(it has no mark embedding)')
        self.set_marks = bool(getattr(model_config, 'set_marks', False))
        if self.set_marks and not self.supports_set_marks:
            raise ValueError(f'model_config.set_marks is not supported by {type(self).__name__} '
                             '(it has no mark embedding or per-type intensities)')
        if self.structured_marks:
            self._init_structured_marks(model_config)
        if self.set_marks:
            self._init_set_marks(model_config)
        if not (self.structured_marks or self.set_marks):
            self.layer_type_emb = nn.Embedding(self.num_event_types_pad,  # have padding
                                               self.hidden_size,
                                               padding_idx=self.pad_token_id)

        self.gen_config = model_config.thinning
        self.event_sampler = None
        self.device = set_device(model_config.gpu)
        self.use_mc_samples = model_config.use_mc_samples
        self.loglike_window = model_config.loglike_window
        self._warned_missing_window_end = False
        time_scale = getattr(model_config, 'time_scale', None)
        self.time_scale = 1.0 if time_scale is None else time_scale

        self.to(self.device)

        if self.gen_config:
            self.event_sampler = EventSampler(num_sample=self.gen_config.num_sample,
                                              num_exp=self.gen_config.num_exp,
                                              over_sample_rate=self.gen_config.over_sample_rate,
                                              patience_counter=self.gen_config.patience_counter,
                                              num_samples_boundary=self.gen_config.num_samples_boundary,
                                              dtime_max=self.gen_config.dtime_max,
                                              max_iterations=self.gen_config.max_iterations,
                                              bound_grid=self.gen_config.bound_grid,
                                              device=self.device)

    @staticmethod
    def generate_model_from_config(model_config):
        """Generate the model in derived class based on model config.

        Args:
            model_config (EasyTPP.ModelConfig): config of model specs.
        """
        model_id = model_config.model_id
        validate_model_id(model_id)

        pending = list(BaseModel.__subclasses__())  # includes models derived from other models
        while pending:
            subclass = pending.pop(0)
            if subclass.__name__ == model_id:
                return subclass(model_config)
            pending.extend(subclass.__subclasses__())

        raise RuntimeError('No model named ' + model_id)

    def forecast(self, history, t0, horizon, num_paths=100,
                 quantiles=(0.1, 0.5, 0.9), grid=None, *, generator=None, seed=None):
        """Forecast one nonempty history, in original units, conditional on
        survival to t0. See :class:`easy_tpp.model.ForecastResult` for outputs.

        Batches must contain one sequence and also use original units. Restore
        model_config.time_scale with the checkpoint when training used rescaling.
        generator must be on the model device; seed creates a private generator.
        """
        from easy_tpp.model.forecast import forecast
        return forecast(self, history, t0, horizon, num_paths, quantiles, grid, generator, seed)

    def hitting_probability(self, history, t0, horizon, types, num_paths=1000, method='importance',
                            num_nodes=64, *, generator=None, seed=None):
        """P(an event of a type in ``types`` occurs in (t0, t0 + horizon]) given one history, in
        original units, conditional on no event between the last history event and t0.

        ``method='importance'`` (default) samples paths of a proposal without those types and averages
        ``exp(-int lambda_types)`` (unbiased; Boyd et al., AISTATS 2023; for set-valued marks Chang,
        Boyd and Smyth, AISTATS 2024); ``'naive'`` counts sampled ``forecast()`` paths. Integrals use
        the trapezoid rule with ``num_nodes`` nodes per inter-event segment. Returns a
        :class:`easy_tpp.model.QueryResult` (probability and Monte Carlo standard error).
        """
        from easy_tpp.model.queries import hitting_probability
        return hitting_probability(self, history, t0, horizon, types, num_paths, method, num_nodes,
                                   generator, seed)

    def a_before_b_probability(self, history, t0, horizon, types_a, types_b, num_paths=1000,
                               method='importance', num_nodes=64, *, generator=None, seed=None):
        """P(the first event in (t0, t0 + horizon] with a type in A or B has a type in A and none in B).

        Same conventions as :meth:`hitting_probability`; A and B must be disjoint. With set-valued
        marks a group containing types of both A and B counts for neither.
        """
        from easy_tpp.model.queries import a_before_b_probability
        return a_before_b_probability(self, history, t0, horizon, types_a, types_b, num_paths, method,
                                      num_nodes, generator, seed)

    @staticmethod
    def has_score_mask(batch, kwargs):
        return (batch if isinstance(batch, Mapping) else kwargs).get('score_mask') is not None

    def _validate_prefix_intensity(self, operation):
        """Check whether intensity queries on partial histories are supported."""

    def compute_scored_loglike_loss(self, batch=None, **kwargs):
        """Conditional suffix NLL on [score_start, window_end].

        The first real event remains the conditioning anchor. All earlier
        events update the state, but contribute neither event terms nor hazard
        before score_start. Explicit masks must select a suffix of real events.
        An explicit end is honoured irrespective of loglike_window. Without an
        end integration stops at the last event, including for empty suffixes.
        """
        self._validate_prefix_intensity('score_mask likelihood')
        inputs = dict(batch) if isinstance(batch, Mapping) else dict(kwargs)
        times, deltas, types, mask, _ = self.resolve_batch_inputs(batch, kwargs)
        if not callable(getattr(self, 'compute_intensities_at_sample_times', None)):
            raise NotImplementedError(f'{type(self).__name__} does not support score_mask likelihood')
        mask = types.ne(self.pad_token_id) if mask is None else mask.bool()
        scores = torch.as_tensor(inputs['score_mask'], device=times.device).bool()
        if scores.shape != times.shape:
            raise ValueError('score_mask must have the same shape as time_seqs')
        # Keep zero-event suffix losses differentiable for training callers.
        # S2P2 replaces layer_type_emb and may expose a complex first parameter.
        loss = next(self.parameters()).real.sum() * 0
        count = 0
        for row in range(times.size(0)):
            ts, ds, ks = (v[row:row + 1, mask[row]] for v in (times, deltas, types))
            scored = scores[row, mask[row]]
            if ts.numel() == 0:
                raise ValueError('score_mask likelihood requires a conditioning event')
            if (scored[:-1] & ~scored[1:]).any():
                raise ValueError('score_mask must select a suffix of real events')
            indices = torch.nonzero(scored, as_tuple=True)[0]
            default_start = ts[0, max(int(indices[0]) - 1, 0)] if indices.numel() else ts[0, -1]
            start = torch.as_tensor(inputs['score_start'][row], device=ts.device, dtype=ts.dtype) \
                if inputs.get('score_start') is not None else default_start
            end = torch.as_tensor(inputs['window_end'][row], device=ts.device, dtype=ts.dtype) \
                if inputs.get('window_end') is not None else ts[0, -1]
            if torch.isnan(end):
                end = ts[0, -1]
            if (not torch.isfinite(start) or not torch.isfinite(end)
                    or start < ts[0, 0] or end < start or end < ts[0, -1]):
                raise ValueError('score_start/window_end must be finite and bound a span after the conditioning event')
            # A start at the preceding event is also the inferred fallback;
            # that event remains a conditioning anchor, with no event term.
            if (inputs.get('score_start') is not None and start != default_start
                    and (indices.numel() or start < end)
                    and not torch.equal(scored[1:], ts[0, 1:].ge(start))):
                raise ValueError('score_mask must select all events at or after score_start')
            for index in range(ts.size(1)):
                history = [v[:, :index + 1] for v in (ts, ds, ks)]
                if index and scored[index]:
                    prefix = [v[:, :index] for v in (ts, ds, ks)]
                    offset = ts[:, index:index + 1] - ts[:, index - 1:index]
                    intensity = self._intensities_after_history(*prefix, offset[..., None])
                    loss = loss - (intensity[0, 0, 0, ks[0, index]] + self.eps).log()
                    count += 1
                left = torch.maximum(start, ts[0, index])
                right = ts[0, index + 1] if index + 1 < ts.size(1) else end
                if right > left:
                    width = (right - left).reshape(1, 1)
                    offsets = self.make_dtime_loss_samples(width) + left - ts[0, index]
                    intensity = self._intensities_after_history(*history, offsets)
                    loss = loss + self.integrate_samples((intensity + self.eps).sum(-1), width).sum()
        return loss, count

    def _intensities_after_history(self, times, deltas, types, offsets):
        samples = offsets.expand(-1, times.size(1), -1).clone()
        return self.compute_intensities_at_sample_times(
            times, deltas, types, samples, compute_last_step_only=True,
            max_steps=times.size(1))[:, -1:]

    @staticmethod
    def resolve_batch_inputs(batch=None, kwargs=None):
        """Normalize model inputs.

        Returns (time_seqs, time_delta_seqs, type_seqs, seq_non_pad_mask,
        attention_mask). Accepts HF-style keyword arguments; a dict or
        BatchEncoding; or the legacy positional tuple/list (deprecated).
        """
        kwargs = kwargs or {}
        input_names = ('time_seqs', 'time_delta_seqs', 'type_seqs',
                       'seq_non_pad_mask', 'attention_mask')

        if batch is None or isinstance(batch, Mapping):
            inputs = kwargs if batch is None else batch
            values = [inputs.get(name) for name in input_names]
            if values[3] is None:
                values[3] = inputs.get('batch_non_pad_mask')
            return tuple(values)

        warnings.warn(
            'Passing a positional batch to a model is deprecated; pass keyword inputs '
            '(model.loglike_loss(**batch)) instead.',
            DeprecationWarning,
            stacklevel=2,
        )
        values = tuple(batch)
        return (values + (None,) * len(input_names))[:len(input_names)]

    @staticmethod
    def get_logits_at_last_step(logits, batch_non_pad_mask, sample_len=None):
        """Retrieve the hidden states of last non-pad events.

        Args:
            logits (tensor): [batch_size, seq_len, hidden_dim], a sequence of logits
            batch_non_pad_mask (tensor): [batch_size, seq_len], a sequence of masks
            sample_len (tensor): default None, use batch_non_pad_mask to find out the last non-mask position

        ref: https://medium.com/analytics-vidhya/understanding-indexing-with-pytorch-gather-33717a84ebc4

        Returns:
            tensor: retrieve the logits of EOS event
        """

        seq_len = batch_non_pad_mask.sum(dim=1)
        select_index = seq_len - 1 if sample_len is None else seq_len - 1 - sample_len
        # [batch_size, hidden_dim]
        select_index = select_index.unsqueeze(1).repeat(1, logits.size(-1))
        # [batch_size, 1, hidden_dim]
        select_index = select_index.unsqueeze(1)
        # [batch_size, hidden_dim]
        last_logits = torch.gather(logits, dim=1, index=select_index).squeeze(1)
        return last_logits

    def compute_loglikelihood(self, time_delta_seq, lambda_at_event, lambdas_loss_samples, seq_mask, type_seq):
        """Compute the loglikelihood of the event sequence based on Equation (8) of NHP paper.

        Args:
            time_delta_seq (tensor): [batch_size, seq_len], time_delta_seq from model input.
            lambda_at_event (tensor): [batch_size, seq_len, num_event_types], unmasked intensity at
            (right after) the event.
            lambdas_loss_samples (tensor): [batch_size, seq_len, num_sample, num_event_types],
            intensity at sampling times.
            seq_mask (tensor): [batch_size, seq_len], sequence mask vector to mask the padded events.
            type_seq (tensor): [batch_size, seq_len], sequence of mark ids, with padded events having a mark of self.pad_token_id

        Returns:
            tuple: event loglike, non-event loglike, number of valid non-padding target events
        """

        # First, add an epsilon to every marked intensity for stability
        lambda_at_event = lambda_at_event + self.eps
        lambdas_loss_samples = lambdas_loss_samples + self.eps

        log_marked_event_lambdas = lambda_at_event.log()
        total_sampled_lambdas = lambdas_loss_samples.sum(dim=-1)

        if self._set_mode:
            # set marks: the event term is log of the total intensity (the group term is added by the
            # wrapper); the per-type intensities at the scored events are handed to it
            self._set_lambda = lambda_at_event
            event_ll = torch.where(type_seq.ne(self.pad_token_id), torch.logsumexp(log_marked_event_lambdas, dim=-1),
                                   torch.zeros_like(type_seq, dtype=log_marked_event_lambdas.dtype))
        else:
            # Compute event LL - [batch_size, seq_len]
            event_ll = -F.nll_loss(
                log_marked_event_lambdas.permute(0, 2, 1),  # mark dimension needs to come second, not third to match nll_loss specs
                target=type_seq,
                ignore_index=self.pad_token_id,  # Padded events have a pad_token_id as a value
                reduction='none', # Does not aggregate, and replaces what would have been the log(marked intensity) with 0.
            )

        # Compute non-event LL [batch_size, seq_len]
        # interval_integral = length_interval * average of sampled lambda(t)
        # where (not *) so a padded step whose intensity overflowed cannot give inf * 0 = NaN
        integral = self.integrate_samples(total_sampled_lambdas, time_delta_seq)
        non_event_ll = torch.where(seq_mask.bool(), integral, torch.zeros_like(integral))

        num_events = (seq_mask.bool() & type_seq.ne(self.pad_token_id)).sum().item()
        return event_ll, non_event_ll, num_events

    def integrate_samples(self, total_intensities, intervals):
        """Integrate total intensity with the configured interval rule."""
        if self.use_mc_samples:
            average = total_intensities.mean(dim=-1)
        else:
            average = 0.5 * (total_intensities[..., 1:] + total_intensities[..., :-1]).mean(dim=-1)
        return average * intervals

    def compute_window_loss(self, batch=None, **kwargs):
        """Positive final compensator, conditional on all real observed events.

        Missing ends (including NaN entries in mixed batches) retain the
        last-event objective and emit one warning per model instance. Zero
        gaps bypass intensity evaluation and consume no additional MC draws.
        """
        if self.loglike_window == 'last_event':
            return 0
        inputs = batch if isinstance(batch, Mapping) else kwargs
        if batch is not None and not isinstance(batch, Mapping):
            names = ('time_seqs', 'time_delta_seqs', 'type_seqs',
                     'seq_non_pad_mask', 'attention_mask')
            inputs = dict(zip(names, batch), **kwargs)
        times, deltas, types, mask, _ = self.resolve_batch_inputs(inputs)
        loss = times.new_zeros(())
        ends = inputs.get('window_end')
        if ends is None:
            ends = times.new_full((times.size(0),), float('nan'))
        else:
            ends = torch.as_tensor(ends, dtype=times.dtype, device=times.device)
        if ends.shape != (times.size(0),):
            raise ValueError('window_end must have shape [batch_size]')
        missing = torch.isnan(ends)
        if missing.any() and not self._warned_missing_window_end:
            warnings.warn(
                "loglike_window='observation': missing window_end; falling back to "
                "the last event for those sequences.", UserWarning, stacklevel=2)
            self._warned_missing_window_end = True
        if torch.any(~missing & ~torch.isfinite(ends)):
            raise ValueError('window_end must be finite or NaN (missing)')
        if missing.all():
            return loss
        mask = types.ne(self.pad_token_id) if mask is None else mask.bool()
        lengths = mask.sum(-1)
        if torch.any(~missing & lengths.eq(0)):
            raise ValueError('window_end likelihood requires at least one observed event')
        positions = torch.arange(times.size(1), device=times.device).expand_as(mask)
        last_positions = positions.masked_fill(~mask, -1).max(-1).values.clamp_min(0)
        last_times = times.gather(1, last_positions[:, None]).squeeze(1)
        gaps = ends - last_times
        if torch.any(~missing & gaps.lt(0)):
            raise ValueError('window_end must be at least the last event time')
        active = ~missing & gaps.gt(0)
        # Gather complete, unpadded histories. This supports either padding
        # side and prevents padded events from changing the final state.
        for length_tensor in torch.unique(lengths[active]):
            length = int(length_tensor.item())
            rows = torch.nonzero(active & lengths.eq(length_tensor), as_tuple=False).squeeze(-1)
            group_mask = mask.index_select(0, rows)
            indices = torch.nonzero(group_mask, as_tuple=True)[1].reshape(rows.numel(), length)
            history = [value.index_select(0, rows).gather(1, indices)
                       for value in (times, deltas, types)]
            extra = {}
            if getattr(self, 'event_fields', None):
                extra['fields'] = {spec['name']: inputs['field_' + spec['name']].index_select(0, rows).gather(1, indices)
                                   for spec in self.event_fields}
            loss = loss + self._window_compensator(*history, gaps[rows, None], **extra).sum()
        return loss

    def _window_compensator(self, times, deltas, types, gaps):
        """Final interval for unpadded histories, with gaps shaped [B, 1]."""
        intensity_fn = getattr(self, 'compute_intensities_at_sample_times', None)
        if intensity_fn is None:
            raise NotImplementedError(
                f"{type(self).__name__} does not support loglike_window='observation'")
        samples = self.make_dtime_loss_samples(gaps)
        # Some intensity helpers require a sample axis at every history
        # position even when only the final position is returned.
        samples = samples.expand(-1, times.size(1), -1)
        intensities = intensity_fn(times, deltas, types, samples,
                                   compute_last_step_only=True)[:, -1:]
        return self.integrate_samples((intensities + self.eps).sum(-1), gaps)

    def make_dtime_loss_samples(self, time_delta_seq):
        """Generate the time point samples for every interval.

        Args:
            time_delta_seq (tensor): [batch_size, seq_len].

        Returns:
            tensor: [batch_size, seq_len, n_samples]
        """
        if self.use_mc_samples:
            # Each interval has independent uniform samples, excluding zero.
            dtimes_ratio_sampled = torch.rand(
                (*time_delta_seq.shape, self.loss_integral_num_sample_per_step),
                dtype=time_delta_seq.dtype, device=time_delta_seq.device,
            ).clamp_min(torch.finfo(time_delta_seq.dtype).tiny)
        else:
            # Keep the fixed endpoints for trapezoid integration.
            dtimes_ratio_sampled = torch.linspace(start=0.0,
                                                  end=1.0,
                                                  steps=self.loss_integral_num_sample_per_step,
                                                  device=self.device)[None, None, :]

        # [batch_size, max_len, n_samples]
        sampled_dtimes = time_delta_seq[:, :, None] * dtimes_ratio_sampled

        return sampled_dtimes

    def compute_states_at_sample_times(self, **kwargs):
        raise NotImplementedError('This need to implemented in inherited class ! ')

    def predict_one_step_at_every_event(self, batch=None, **kwargs):
        """One-step prediction for every event in the sequence.

        Args:
            batch (Mapping or tuple, optional): Legacy batch input. Prefer passing
                time_seqs, time_delta_seqs, type_seqs, seq_non_pad_mask, and
                attention_mask as keyword inputs.
            **kwargs: HF-style keyword model inputs.

        Returns:
            tuple: tensors of dtime and type prediction, [batch_size, seq_len].
                Quadrature returns the window-truncated mean and the most
                probable type conditional on an event before the window end.
                With thinning.predict_median, a third tensor contains the
                window-truncated median; the mean remains the first output.
        """
        time_seq, time_delta_seq, event_seq, batch_non_pad_mask, _ = \
            self.resolve_batch_inputs(batch, kwargs)
        struct_inputs = batch if isinstance(batch, Mapping) else kwargs

        # remove the last event, as the prediction based on the last event has no label
        # note: the first dts is 0
        # [batch_size, seq_len]
        full_time_seq, full_time_delta_seq, full_event_seq = time_seq, time_delta_seq, event_seq
        time_seq, time_delta_seq, event_seq = time_seq[:, :-1], time_delta_seq[:, :-1], event_seq[:, :-1]

        # [batch_size, seq_len]
        dtime_boundary = self._next_event_window(time_delta_seq)
        if batch_non_pad_mask is not None:
            # Each prediction is labelled by the next event. The last real
            # event before padding therefore has no prediction window either.
            prediction_mask = batch_non_pad_mask[:, :-1].bool() & batch_non_pad_mask[:, 1:].bool()
            dtime_boundary = dtime_boundary.masked_fill(~prediction_mask, 0)
            if not prediction_mask.all() or time_seq.size(1) == 0:
                dtimes_pred = torch.zeros_like(time_delta_seq)
                types_pred = torch.zeros_like(event_seq)
                with_median = (self.gen_config.one_step_predictor == 'quadrature'
                               and self.gen_config.predict_median)
                medians_pred = torch.zeros_like(time_delta_seq) if with_median else None
                # Gather real histories before intensity and mark queries so
                # neither padding side consumes random draws or reaches the API.
                lengths = batch_non_pad_mask.bool().sum(-1)
                for length_tensor in torch.unique(lengths):
                    length = int(length_tensor.item())
                    if length <= 1:
                        continue
                    rows = torch.nonzero(lengths == length_tensor, as_tuple=False).squeeze(-1)
                    positions = torch.nonzero(
                        batch_non_pad_mask.index_select(0, rows).bool(),
                        as_tuple=True)[1].reshape(rows.numel(), length)
                    group_structured = {}
                    if self.set_marks and struct_inputs.get('set_mask') is not None:
                        # groups: every set-valued field (flat or structured elements) follows the regrouping
                        group_structured = {key: struct_inputs[key].index_select(0, rows).gather(
                            1, positions[..., None].expand(-1, -1, struct_inputs[key].shape[-1]))
                            for key in ('type_set_seqs', 'predicate_seqs', 'subject_seqs', 'object_seqs', 'set_mask')
                            if struct_inputs.get(key) is not None and struct_inputs[key].dim() == 3}
                    group_fields = self._structured_fields(struct_inputs) if self.structured_marks else None
                    if group_fields is not None:
                        group_structured = {
                            'subject_seqs': group_fields['subject'].index_select(0, rows).gather(1, positions),
                            'object_seqs': group_fields['object'].index_select(0, rows).gather(1, positions)}
                    group_predictions = self.predict_one_step_at_every_event(
                        time_seqs=full_time_seq.index_select(0, rows).gather(1, positions),
                        time_delta_seqs=full_time_delta_seq.index_select(0, rows).gather(1, positions),
                        type_seqs=full_event_seq.index_select(0, rows).gather(1, positions),
                        **group_structured)
                    dtimes_pred[rows[:, None], positions[:, :-1]] = group_predictions[0]
                    types_pred[rows[:, None], positions[:, :-1]] = group_predictions[1]
                    if with_median:
                        medians_pred[rows[:, None], positions[:, :-1]] = group_predictions[2]
                predictions = (dtimes_pred.masked_fill(~prediction_mask, 0),
                               types_pred.masked_fill(~prediction_mask, 0))
                if with_median:
                    predictions += (medians_pred.masked_fill(~prediction_mask, 0),)
                return predictions

        if self.gen_config.one_step_predictor == 'quadrature':
            return self._predict_one_step_quadrature(
                time_seq, time_delta_seq, event_seq, dtime_boundary)

        # [batch_size, seq_len, num_sample]
        accepted_dtimes, weights = self.event_sampler.draw_next_time_one_step(time_seq,
                                                                              time_delta_seq,
                                                                              event_seq,
                                                                              dtime_boundary,
                                                                              self.compute_intensities_at_sample_times,
                                                                              compute_last_step_only=False)  # make it explicit

        # We should condition on each accepted time to sample event mark, but not conditioned on the expected event time.
        # 1. Use all accepted_dtimes to get intensity.
        # [batch_size, seq_len, num_sample, num_marks]
        intensities_at_times = self.compute_intensities_at_sample_times(time_seq,
                                                                        time_delta_seq,
                                                                        event_seq,
                                                                        accepted_dtimes)

        # 2. Normalize the intensity over last dim and then compute the weighted sum over the `num_sample` dimension.
        # Each of the last dimension is a categorical distribution over all marks.
        # [batch_size, seq_len, num_sample, num_marks]
        intensities_normalized = intensities_at_times / intensities_at_times.sum(dim=-1, keepdim=True)

        # 3. Compute weighted sum of distributions and then take argmax.
        # [batch_size, seq_len, num_marks]
        intensities_weighted = torch.einsum('...s,...sm->...m', weights, intensities_normalized)

        # [batch_size, seq_len]
        types_pred = torch.argmax(intensities_weighted, dim=-1)

        # [batch_size, seq_len]
        dtimes_pred = torch.sum(accepted_dtimes * weights, dim=-1)  # compute the expected next event time
        return dtimes_pred, types_pred

    @torch.no_grad()
    def _predict_one_step_quadrature(self, time_seq, time_delta_seq, event_seq, boundary):
        """Integrate survival and marked event densities without sampling.

        Use the thinning log-grid transform regardless of bound_grid. Stream
        grid chunks, retaining their shared endpoint so trapezoids across chunk
        boundaries are counted once and intensity memory is bounded. Prediction
        disables autograd so chunk accumulation never retains model graphs.
        """
        mean = torch.zeros_like(time_delta_seq)
        median = boundary.clone() if self.gen_config.predict_median else None
        if time_seq.size(1) == 0:
            predictions = (mean, torch.zeros_like(event_seq))
            return predictions + (median,) if median is not None else predictions
        fractions = torch.linspace(0, 1, self.gen_config.quadrature_points + 1,
                                   device=time_seq.device, dtype=time_seq.dtype)
        fractions = torch.expm1(6 * fractions) / fractions.new_tensor(6.).expm1()
        chunk_size = max(1, min(self.event_sampler.num_exp, 64))
        hazard = torch.zeros_like(time_delta_seq)
        mark_mass = None
        previous_times = previous_intensities = None
        for chunk in fractions.split(chunk_size):
            times = boundary[..., None] * chunk
            intensities = self.compute_intensities_at_sample_times(
                time_seq, time_delta_seq, event_seq, times,
                max_steps=time_seq.size(1), compute_last_step_only=False)
            if previous_times is not None:
                times = torch.cat((previous_times, times), dim=-1)
                intensities = torch.cat((previous_intensities, intensities), dim=-2)
            widths = times[..., 1:] - times[..., :-1]
            total = intensities.sum(-1)
            increments = (total[..., :-1] + total[..., 1:]) * widths / 2
            cumulative = torch.cat((hazard[..., None],
                                    hazard[..., None] + increments.cumsum(-1)), dim=-1)
            if median is not None and widths.size(-1):
                # First crossing of log(2), linearly interpolating cumulative
                # hazard inside its grid segment. No crossing leaves W.
                target = cumulative.new_tensor(2.).log()
                crossing = (cumulative[..., :-1] < target) & (cumulative[..., 1:] >= target)
                index = crossing.long().argmax(-1, keepdim=True)
                left = cumulative[..., :-1].gather(-1, index).squeeze(-1)
                step = increments.gather(-1, index).squeeze(-1)
                fraction = (target - left) / step.clamp_min(torch.finfo(step.dtype).tiny)
                candidate = (times[..., :-1].gather(-1, index).squeeze(-1)
                             + fraction * widths.gather(-1, index).squeeze(-1))
                median = torch.where(crossing.any(-1), candidate, median)
            survival = torch.exp(-cumulative)
            mean = mean + ((survival[..., :-1] + survival[..., 1:]) * widths / 2).sum(-1)
            density = intensities * survival[..., None]
            mass = ((density[..., :-1, :] + density[..., 1:, :]) * widths[..., None] / 2).sum(-2)
            mark_mass = mass if mark_mass is None else mark_mass + mass
            hazard = cumulative[..., -1]
            previous_times = times[..., -1:]
            previous_intensities = intensities[..., -1:, :]

        event_mass = -torch.expm1(-hazard)
        eps = torch.finfo(event_mass.dtype).eps
        probabilities = mark_mass / event_mass.clamp_min(eps)[..., None]
        types = torch.where(event_mass > eps, probabilities.argmax(-1),
                            previous_intensities[..., -1, :].argmax(-1))
        predictions = (mean, types)
        return predictions + (median,) if median is not None else predictions

    def _next_event_window(self, time_delta_seq):
        """Thinning window [batch_size, seq_len] after each event.

        Shared by one-step prediction and multi-step generation so both use the
        same window (and hence the same censoring) for the same history.
        """
        return torch.max(time_delta_seq * self.event_sampler.dtime_max,
                         time_delta_seq + self.event_sampler.dtime_max)

    def _draw_next_times_continuing_censored(self, time_seq, time_delta_seq, event_seq,
                                             dtime_boundary):
        """Draw next-event waits after the last event, never returning a censored value.

        The sampler returns the window end W for a stream with no event in
        [0, W] (censored). The exact continuation is to advance the clock to W
        with the history unchanged and sample again from W: the intensity at
        offset s of the new draw is the intensity at offset W + s after the same
        last event. This repeats with a window that doubles every round (W, 2W,
        4W, ...; shared by all censored streams of a row), so heavy-tailed waits
        are reached in few rounds, until every stream has an event, so the
        returned waits are exact draws of the time to the next event, strictly
        positive, and are never the boundary value of a censored draw. With
        num_sample > 1 each stream is continued independently, so the
        sample-weighted mean is a mean of true next-event waits (it is no
        longer biased by boundary values). Uncensored draws, and the random
        stream consumed when nothing is censored, are unchanged.

        If any stream of a row is still censored after ``max_censor_rounds``
        further windows (a searched horizon of W * (2 ** (max_censor_rounds + 1) - 1),
        about two million windows), the row is reported as terminated: the model's next-event
        distribution is defective there (probability mass at infinity, e.g.
        FullyNN with a saturated cumulative hazard, or an intensity that is
        effectively zero), so no finite next-event time exists within the
        searched horizon. No synthetic event is created for it.

        Returns:
            tuple: waits [batch_size, 1, num_sample] (placeholders for
                terminated rows), weights, and terminated [batch_size, 1] bool.
        """
        window = dtime_boundary[:, -1:].clamp_min(0)  # [batch_size, 1]
        draws, weights = self.event_sampler.draw_next_time_one_step(
            time_seq, time_delta_seq, event_seq, dtime_boundary,
            self.compute_intensities_at_sample_times, compute_last_step_only=True)
        censored = (draws >= window[..., None]) & (window[..., None] > 0)
        cursor = torch.zeros_like(window)
        rounds = 0
        while censored.any():
            if rounds >= self.max_censor_rounds:
                break
            cursor = cursor + window * (2.0 ** (rounds))   # end of the previous window
            rounds += 1
            width = window * (2.0 ** rounds)                 # this round's window
            shift = cursor[..., None]
            boundary = dtime_boundary * (2.0 ** rounds)

            def shifted_intensity(times, deltas, types, samples, **kwargs):
                return self.compute_intensities_at_sample_times(
                    times, deltas, types, samples + shift, **kwargs)

            redraws, _ = self.event_sampler.draw_next_time_one_step(
                time_seq, time_delta_seq, event_seq, boundary,
                shifted_intensity, compute_last_step_only=True)
            draws = torch.where(censored, shift + redraws, draws)
            censored = censored & (redraws >= width[..., None])
        terminated = censored.any(dim=-1)
        draws = torch.where(censored, window[..., None], draws)
        return draws.clamp_min(torch.finfo(draws.dtype).eps), weights, terminated

    max_censor_rounds = 20

    def predict_multi_step_since_last_event(self, batch=None, forward=False, **kwargs):
        """Multi-step prediction since last event in the sequence.

        Args:
            batch (Mapping or tuple, optional): Legacy batch input. Prefer passing
                time_seqs, time_delta_seqs, type_seqs, seq_non_pad_mask, and
                attention_mask as keyword inputs.
            forward (bool, optional): Whether to use the entire sequence for prediction. Defaults to False.
            **kwargs: HF-style keyword model inputs.

        Returns:
            tuple: predicted dtimes/types and label dtimes/types, each
                [batch_size, num_step_gen], excluding the observed anchor.
                Labels contain the last num_step_gen real observed events.
                With forward=True, shorter histories are right-aligned with
                leading NaN dtimes and pad_token_id types for missing events.
                A generated stream whose next-event distribution is defective
                (no event found within max_censor_rounds + 1 doubling windows, e.g.
                FullyNN with a saturated hazard) is terminated: its current and
                remaining steps are NaN dtimes with pad_token_id types, and one
                RuntimeWarning reports the count and searched horizon.
                With set_marks and set fields in the batch (tie_policy: group) every
                generated event is a group: its time and representative type as
                above, its elements from the set head (SetHeads.predict) at the
                predicted time, and the group is appended to the history (pooled
                mark embedding and set-head history). Two count tensors
                [batch_size, num_step_gen, num_event_types] are then appended to
                the result: predicted and label group counts (zero where the
                dtimes are NaN).
        """
        time_seq_label, time_delta_seq_label, event_seq_label, batch_non_pad_mask, _ = \
            self.resolve_batch_inputs(batch, kwargs)
        set_fields = self._set_fields(batch if isinstance(batch, Mapping) else kwargs) if self.set_marks else None
        structured_group = (self._structured_group(batch if isinstance(batch, Mapping) else kwargs)
                            if set_fields is not None else None)
        if structured_group is not None:
            # groups of structured events: carry (predicate, subject, object) per element [B, L, M, 3]
            set_fields = (torch.stack([set_fields[0], structured_group['subject'], structured_group['object']], -1),
                          set_fields[1])
            pred_elements, label_elements = [], []
        if batch_non_pad_mask is None:
            raise ValueError('seq_non_pad_mask is required for multi-step prediction.')

        num_step = self.gen_config.num_step_gen
        true_lengths = batch_non_pad_mask.sum(dim=-1)
        if not forward and torch.any(true_lengths <= num_step):
            raise ValueError('All sequences must contain more events than num_step_gen for multi-step prediction.')

        multi_inputs = batch if isinstance(batch, Mapping) else kwargs
        batch_size = time_seq_label.size(0)
        output_shape = (batch_size, num_step)
        pred_dtimes = time_delta_seq_label.new_empty(output_shape)
        pred_types = event_seq_label.new_empty(output_shape)
        label_dtimes = time_delta_seq_label.new_full(output_shape, float('nan'))
        label_types = event_seq_label.new_full(output_shape, self.pad_token_id)
        if set_fields is not None:
            pred_counts = time_delta_seq_label.new_zeros(output_shape + (self.num_event_types,))
            label_counts = time_delta_seq_label.new_zeros(output_shape + (self.num_event_types,))

        terminated_rows = torch.zeros(batch_size, dtype=torch.bool, device=true_lengths.device)
        terminated_horizon = 0.
        for true_length in torch.unique(true_lengths):
            length = int(true_length.item())
            row_indices = torch.nonzero(true_lengths == true_length, as_tuple=False).squeeze(-1)

            group_mask = batch_non_pad_mask.index_select(0, row_indices).bool()
            positions = torch.nonzero(group_mask, as_tuple=True)[1].reshape(row_indices.numel(), length)
            time_seq_group = time_seq_label.index_select(0, row_indices).gather(1, positions)
            time_delta_seq_group = time_delta_seq_label.index_select(0, row_indices).gather(1, positions)
            event_seq_group = event_seq_label.index_select(0, row_indices).gather(1, positions)
            group_non_pad_mask = group_mask.gather(1, positions)

            if not forward:
                time_seq = time_seq_group[:, :length - num_step]
                time_delta_seq = time_delta_seq_group[:, :length - num_step]
                event_seq = event_seq_group[:, :length - num_step]
                group_non_pad_mask = group_non_pad_mask[:, :length - num_step]
            else:
                time_seq, time_delta_seq, event_seq = time_seq_group, time_delta_seq_group, event_seq_group
            set_seq = set_seq_mask = None
            if set_fields is not None:
                set_group, set_mask_group = (
                    value.index_select(0, row_indices).gather(
                        1, positions.view(*positions.shape, *([1] * (value.dim() - 2))).expand(
                            -1, -1, *value.shape[2:]))
                    for value in set_fields)
                keep = length if forward else length - num_step
                set_seq, set_seq_mask = set_group[:, :keep], set_mask_group[:, :keep]
                step_counts, step_triples = [], []

            dead = torch.zeros(time_seq.size(0), 1, dtype=torch.bool, device=time_seq.device)
            dead_steps = []
            # structured marks: the history keeps its subjects and objects, generated events have none
            with self._structured_binding(multi_inputs, row_indices, positions, event_seq):
                for i in range(num_step):
                    # [batch_size, seq_len]
                    dtime_boundary = self._next_event_window(time_delta_seq)
                    # Generation predicts after the current anchor, so only the
                    # current mask applies (the future event has no label in forward mode).
                    dtime_boundary = dtime_boundary.masked_fill(~group_non_pad_mask, 0)
                    # Terminated rows draw nothing (window 0) and are masked at the end.
                    dtime_boundary = dtime_boundary.masked_fill(dead, 0)

                    # [batch_size, 1, num_sample]; censored streams are continued
                    # past the window, so every entry is a real next-event wait.
                    with self._bind_generated_sets(event_seq, set_seq, set_seq_mask):
                        accepted_dtimes, weights, newly_dead = self._draw_next_times_continuing_censored(
                            time_seq, time_delta_seq, event_seq, dtime_boundary)
                    if newly_dead.any():
                        terminated_horizon = max(
                            terminated_horizon,
                            (2.0 ** (self.max_censor_rounds + 1) - 1) * dtime_boundary[:, -1].max().item())
                    dead = dead | newly_dead
                    terminated_rows = terminated_rows | torch.zeros_like(terminated_rows).index_fill_(
                        0, row_indices[dead[:, 0]], True)
                    dead_steps.append(dead)

                    # [batch_size, 1]; placeholder 0 for terminated rows (their
                    # outputs are masked below and their window stays 0)
                    dtimes_pred = torch.sum(accepted_dtimes * weights, dim=-1).masked_fill(dead, 0.)

                    # [batch_size, seq_len, 1, event_num]
                    with self._bind_generated_sets(event_seq, set_seq, set_seq_mask):
                        intensities_at_times = self.compute_intensities_at_sample_times(
                            time_seq, time_delta_seq, event_seq, dtimes_pred[:, :, None],
                            max_steps=event_seq.size()[1], compute_last_step_only=True)

                    # [batch_size, seq_len, event_num]
                    intensities_at_times = intensities_at_times.squeeze(dim=-2)

                    # [batch_size, seq_len]
                    types_pred = torch.argmax(intensities_at_times, dim=-1)

                    # [batch_size, 1]
                    types_pred_ = types_pred[:, -1:]
                    dtimes_pred_ = dtimes_pred[:, -1:]
                    time_pred_ = time_seq[:, -1:] + dtimes_pred_
                    if set_fields is not None:
                        counts, types_pred_ = self._predict_generated_set(
                            time_delta_seq, event_seq, set_seq, set_seq_mask, dtimes_pred_,
                            intensities_at_times[:, -1:], types_pred_)
                        step_counts.append(counts.masked_fill(dead[..., None], 0))
                        if structured_group is not None:
                            triples, real = self._predict_generated_triples(
                                time_delta_seq, event_seq, set_seq, set_seq_mask, dtimes_pred_, counts[:, 0])
                            from easy_tpp.model.forecast import _append_triples
                            set_seq, set_seq_mask = _append_triples(self, set_seq, set_seq_mask, triples, real)
                            step_triples.append(triples.masked_fill(~real[..., None] | dead[..., None], -1))
                        else:
                            set_seq, set_seq_mask = self._append_set(set_seq, set_seq_mask, counts[:, 0])

                    # concat to the prefix sequence
                    time_seq = torch.cat([time_seq, time_pred_], dim=-1)
                    time_delta_seq = torch.cat([time_delta_seq, dtimes_pred_], dim=-1)
                    event_seq = torch.cat([event_seq, types_pred_], dim=-1)
                    group_non_pad_mask = torch.cat(
                        [group_non_pad_mask, torch.ones_like(types_pred_, dtype=torch.bool)], dim=-1)

            dead_mask = torch.cat(dead_steps, dim=-1)
            pred_dtimes.index_copy_(0, row_indices,
                                    time_delta_seq[:, -num_step:].masked_fill(dead_mask, float('nan')))
            pred_types.index_copy_(0, row_indices,
                                   event_seq[:, -num_step:].masked_fill(dead_mask, self.pad_token_id))
            label_count = min(length, num_step)
            label_start = length - label_count
            output_start = num_step - label_count
            label_dtimes[row_indices, output_start:num_step] = time_delta_seq_group[:, label_start:length]
            label_types[row_indices, output_start:num_step] = event_seq_group[:, label_start:length]
            if set_fields is not None:
                pred_counts.index_copy_(0, row_indices, torch.cat(step_counts, dim=1).to(pred_counts.dtype))
                marks_group = set_group[..., 0] if structured_group is not None else set_group
                label_counts[row_indices, output_start:num_step] = set_counts(
                    marks_group[:, label_start:length], set_mask_group[:, label_start:length],
                    self.num_event_types).to(label_counts.dtype)
                if structured_group is not None:
                    pred_elements.append((row_indices, step_triples))
                    labels = set_group[:, label_start:length].masked_fill(
                        ~set_mask_group[:, label_start:length, :, None].bool(), -1)
                    label_elements.append((row_indices, output_start, labels))

        if terminated_rows.any():
            warnings.warn(
                f'{int(terminated_rows.sum())} generated stream(s) terminated: no next event was '
                f'found within a searched horizon of {terminated_horizon:.6g} time units (the '
                'model\'s next-event distribution looks defective). Their remaining steps are '
                'NaN times with pad types.', RuntimeWarning, stacklevel=2)
        if structured_group is not None:
            width = max([t.shape[1] for _, steps in pred_elements for t in steps]
                        + [lab.shape[2] for _, _, lab in label_elements] + [1])
            pred_triples = event_seq_label.new_full(output_shape + (width, 3), -1)
            label_triples = event_seq_label.new_full(output_shape + (width, 3), -1)
            for rows, steps in pred_elements:
                for i, triples in enumerate(steps):
                    pred_triples[rows, i, :triples.shape[1]] = triples.to(pred_triples.dtype)
            for rows, start, labels in label_elements:
                label_triples[rows, start:num_step, :labels.shape[2]] = labels.to(label_triples.dtype)
            return (pred_dtimes, pred_types, label_dtimes, label_types, pred_triples, label_triples,
                    pred_counts, label_counts)
        if set_fields is not None:
            return pred_dtimes, pred_types, label_dtimes, label_types, pred_counts, label_counts
        return pred_dtimes, pred_types, label_dtimes, label_types

    def _bind_generated_sets(self, event_seq, set_seq, set_seq_mask):
        """Bind the groups of a (partly generated) history to the pooled mark embedding.

        Groups of structured events are [B, L, M, 3] (predicate, subject, object).
        """
        if set_seq is None:
            return contextlib.nullcontext()
        if set_seq.dim() == 4:
            return self.layer_type_emb.bind_set(event_seq, set_seq[..., 0], set_seq_mask,
                                                subject=set_seq[..., 1], obj=set_seq[..., 2])
        return self.layer_type_emb.bind_set(event_seq, set_seq, set_seq_mask)

    @torch.no_grad()
    def _predict_generated_triples(self, time_delta_seq, event_seq, set_seq, set_seq_mask, dtimes_pred, counts):
        """Elements [B, W, 3] and real slots [B, W] of the next generated groups: each element of predicate
        k (counts [B, K]) gets the argmax subject given k and the argmax object given k and that subject."""
        from easy_tpp.model.forecast import _group_slots
        with self._bind_generated_sets(event_seq, set_seq, set_seq_mask):
            embeddings = self.layer_type_emb(event_seq)
        h = self.structured_heads.history_from_embeddings(
            embeddings, torch.cat([time_delta_seq, dtimes_pred], dim=-1))[:, -1:]
        subject, obj = self.structured_heads.predict_by_predicate(self.layer_type_emb, h)
        predicate, real = _group_slots(counts)
        return torch.stack([predicate, subject[:, 0].gather(-1, predicate), obj[:, 0].gather(-1, predicate)], -1), real

    @torch.no_grad()
    def _predict_generated_set(self, time_delta_seq, event_seq, set_seq, set_seq_mask, dtimes_pred,
                               intensities, types_pred):
        """Group counts [B, 1, K] of the next generated event and its representative type [B, 1].

        ``intensities`` [B, 1, K_pad] are the per-type intensities at the predicted wait ``dtimes_pred``
        [B, 1]. The representative is the argmax type when it is in the group, otherwise the group's most
        frequent element.
        """
        with self._bind_generated_sets(event_seq, set_seq, set_seq_mask):
            embeddings = self.layer_type_emb(event_seq)
        # states before events 1..n from events 0..n-1; the last one precedes the generated event
        h = self.set_heads.history(embeddings, torch.cat([time_delta_seq, dtimes_pred], dim=-1))[:, -1:]
        log_lambda = (intensities[..., :self.num_event_types] + self.eps).log()
        counts = self.set_heads.predict(h, log_lambda, types_pred)
        top = types_pred.clamp(0, self.num_event_types - 1)
        in_group = counts.gather(-1, top[..., None]).squeeze(-1) > 0
        return counts, torch.where(in_group, types_pred, counts.argmax(-1))

    def _append_set(self, set_seq, set_seq_mask, counts):
        """Append one group per row, given as counts [B, K], to the set fields [B, L, M]."""
        counts = counts.round().long().clamp_min(0)
        width = max(int(counts.sum(-1).max().item()), 1, set_seq.shape[-1])
        batch = counts.shape[0]
        new = set_seq.new_full((batch, 1, width), self.pad_token_id)
        new_mask = set_seq_mask.new_zeros((batch, 1, width))
        for row in range(batch):
            members = torch.repeat_interleave(torch.arange(self.num_event_types, device=counts.device), counts[row])
            new[row, 0, :members.numel()] = members.to(new.dtype)
            new_mask[row, 0, :members.numel()] = 1
        if width > set_seq.shape[-1]:
            pad = width - set_seq.shape[-1]
            set_seq = torch.cat([set_seq, set_seq.new_full(set_seq.shape[:2] + (pad,), self.pad_token_id)], -1)
            set_seq_mask = torch.cat([set_seq_mask, set_seq_mask.new_zeros(set_seq_mask.shape[:2] + (pad,))], -1)
        return torch.cat([set_seq, new], dim=1), torch.cat([set_seq_mask, new_mask], dim=1)


BaseModel.predict_one_step_at_every_event = _padding_invariant(
    _structured_one_step(_set_one_step(BaseModel.predict_one_step_at_every_event)), restore=True)
TorchBaseModel = BaseModel
