"""FlexTPP time-then-type model (Draxler et al., NeurIPS 2025).

Spline and transformer code derived from czi-ai/FlexTPP and vislearn/FrEIA
(421249652c47), both MIT licensed. See THIRD_PARTY_NOTICES.
"""
import math
import json
import warnings
from functools import partial
from collections import OrderedDict
from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from easy_tpp.config_factory.schema import FlexTPPConfig
from easy_tpp.model.basemodel import BaseModel, _padding_invariant
from easy_tpp.preprocess.event_fields import validate_event_fields


class RationalQuadraticSpline(nn.Module):
    """Dense batched RQ spline with affine tails and official buffer layout."""

    def __init__(self, bins):
        super().__init__()
        self.nbins = bins
        self.register_buffer('bins', torch.tensor(bins, dtype=torch.int32))
        self.register_buffer('min_bin_sizes', torch.tensor([.1, .1]))
        self.register_buffer('default_domain', torch.tensor([-3., 3., -3., 3.]))
        self.register_buffer('identity_tails', torch.tensor(False))
        self.register_buffer('default_width', torch.tensor(6.))

    def forward(self, x, params, rev=False):
        dtype = torch.promote_types(x.dtype, params.dtype)
        dtype = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
        x, params = x.to(dtype), params.to(dtype)
        n = self.nbins
        w, h, bottom, left, d = params.split([n, n, 1, 1, n - 1], -1)
        shift = torch.log(torch.expm1(self.default_width / self.bins - self.min_bin_sizes))
        w = .1 + F.softplus(w + shift[0])
        h = .1 + F.softplus(h + shift[1])
        left, bottom = left + self.default_domain[0], bottom + self.default_domain[2]
        scale = h.sum(-1, keepdim=True) / w.sum(-1, keepdim=True)
        d = torch.cat((scale, F.softplus(d + math.log(math.e - 1)), scale), -1)
        kx = torch.cat((left, left + w.cumsum(-1)), -1)
        ky = torch.cat((bottom, bottom + h.cumsum(-1)), -1)
        knots = ky if rev else kx
        inside = (x > knots[..., 0]) & (x <= knots[..., -1])
        # Clamp the unused interior calculation too, so tails have finite gradients.
        value = x.maximum(knots[..., 0]).minimum(knots[..., -1])
        idx = (torch.searchsorted(knots.contiguous(), value[..., None].contiguous()) - 1).clamp(0, n - 1)
        def gather(t, offset=0):
            return t.gather(-1, idx + offset).squeeze(-1)
        a, b, c, e = gather(kx), gather(kx, 1), gather(ky), gather(ky, 1)
        dl, dr = gather(d), gather(d, 1)
        dx, dy = b - a, e - c
        slope = dy / dx
        bend = dr + dl - 2 * slope
        if rev:
            qa = dy * (slope - dl) + (value - c) * bend
            qb = dy * dl - (value - c) * bend
            qc = -slope * (value - c)
            xi = 2 * qc / (-qb - (qb.square() - 4 * qa * qc).clamp_min(0).sqrt())
            inner = a + xi * dx
        else:
            xi = (value - a) / dx
            inner = c + dy * (slope * xi.square() + dl * xi * (1 - xi)) / (slope + bend * xi * (1 - xi))
        jac = (slope.square() * (dr * xi.square() + 2 * slope * xi * (1 - xi) + dl * (1 - xi).square())).log()
        jac = jac - 2 * (slope + bend * xi * (1 - xi)).log()
        scale = scale.squeeze(-1)
        shift_tail = bottom.squeeze(-1) - scale * left.squeeze(-1)
        tail = (x - shift_tail) / scale if rev else scale * x + shift_tail
        return torch.where(inside, inner, tail), torch.where(inside, -jac if rev else jac, -scale.log() if rev else scale.log())


class Flow1D(nn.Module):
    def __init__(self, bins):
        super().__init__()
        self.spline = RationalQuadraticSpline(bins)

    def log_prob(self, x, params):
        z, jac = self.spline(x, params)
        return -.5 * z.square() - .5 * math.log(2 * math.pi) + jac

    def log_cdf(self, x, params):
        return torch.special.log_ndtr(self.spline(x, params)[0])

    def log_sf(self, x, params):
        return torch.special.log_ndtr(-self.spline(x, params)[0])

    def sample(self, z, params):
        return self.spline(z, params, rev=True)[0]

    def icdf(self, u, params):
        return self.sample(torch.special.ndtri(u), params)


class MultiHeadAttention(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        for name in ('q', 'k', 'v', 'out_proj'):
            layer = nn.Linear(width, width)
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
            self.add_module(name, layer)
        self.attn_dropout = nn.Dropout(dropout)

    def forward(self, x):
        b, l, d = x.shape
        q, k, v = [getattr(self, name)(x).reshape(b, l, self.heads, d // self.heads).transpose(1, 2)
                   for name in ('q', 'k', 'v')]
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                            dropout_p=self.dropout if self.training else 0.)
        return self.attn_dropout(self.out_proj(out.transpose(1, 2).reshape(b, l, d)))


class Transformer(nn.Module):
    def __init__(self, width, heads, depth, dropout, config):
        super().__init__()
        self.depth, self.normalize = depth, config.normalize
        for i in range(depth):
            if self.normalize:
                self.add_module(f'attn_norm_{i}', nn.LayerNorm(width))
                self.add_module(f'ff_norm_{i}', nn.LayerNorm(width))
            self.add_module(f'block_{i}', MultiHeadAttention(width, heads, dropout))
            self.add_module(f'ff_{i}', nn.Sequential(OrderedDict([
                ('0', nn.Linear(width, config.dim_ff)), ('1', getattr(nn, config.non_linearity)()),
                ('dropout', nn.Dropout(dropout)), ('2', nn.Linear(config.dim_ff, width))])))

    def forward(self, x):
        for i in range(self.depth):
            y = getattr(self, f'attn_norm_{i}')(x) if self.normalize else x
            x = x + getattr(self, f'block_{i}')(y)
            y = getattr(self, f'ff_norm_{i}')(x) if self.normalize else x
            x = x + getattr(self, f'ff_{i}')(y)
        return x


def make_param_net(width, out, config):
    if config.param_net_hidden_layers == 0:
        return nn.Linear(width, out)
    hidden = config.param_net_hidden_factor * max(width, out)
    layers = [nn.Linear(width, hidden), nn.ReLU()]
    # Preserve the official constructor's indexing, including its layer-count convention.
    for _ in range(1, config.param_net_hidden_layers - 1):
        layers.extend([nn.Linear(hidden, hidden), nn.ReLU()])
    return nn.Sequential(*layers, nn.Linear(hidden, out))


class _FieldModules(nn.ModuleDict):
    """ModuleDict whose validated field names may also be dict method names."""

    def train(self, mode=True):
        self.__dict__['training'] = mode
        for child in self.children():
            child.train(mode)
        return self

    def __setitem__(self, name, module):
        # Schema validation already forbids dots and empty names. Using the
        # registry directly permits legitimate fields named 'items' or 'values'.
        self._modules[name] = module


class _FieldStatistics(nn.Module):
    """Named scalar buffers (including names that coincide with Module attributes)."""

    def train(self, mode=True):
        self.__dict__['training'] = mode
        return self

    def add(self, name, value):
        self._buffers[name] = torch.tensor(value)

    def __getitem__(self, name):
        return self._buffers[name]


class FlexTPP(BaseModel):
    """Causal scalar-token transformer with a log-time spline and time-conditioned types."""
    supports_event_fields = True
    samples_directly = True
    supports_tie_head = False
    supports_structured_marks = False
    supports_set_marks = False

    def __init__(self, model_config):
        super().__init__(model_config)
        del self.layer_type_emb
        cfg = getattr(model_config, 'flextpp', None)
        self.flex = FlexTPPConfig(**dict(cfg)) if isinstance(cfg, Mapping) else (cfg or FlexTPPConfig())
        c = self.flex
        width = self.hidden_size
        num_heads = getattr(model_config, 'num_heads', 2)
        num_layers = getattr(model_config, 'num_layers', 2)
        if width % num_heads or (c.dim_k is not None and width != c.dim_k * num_heads):
            raise ValueError('FlexTPP hidden_size must equal dim_k * num_heads')
        self.event_fields = [dict(f) for f in (getattr(model_config, 'event_fields', None) or [])]
        validate_event_fields(self.event_fields)
        self.tokens_per_event = 2 + len(self.event_fields)
        self.field_weights = dict(c.field_weights or {})
        unknown = self.field_weights.keys() - {f['name'] for f in self.event_fields}
        if unknown:
            raise ValueError(f'flextpp.field_weights contains undeclared fields: {sorted(unknown)}')
        if c.max_positions is not None and c.max_positions < self.tokens_per_event:
            raise ValueError(f'flextpp.max_positions must be at least {self.tokens_per_event}')
        positions = c.max_positions or self.tokens_per_event * ((getattr(model_config, 'max_len', None) or 512) + 1)
        self.cont_embedding = nn.Linear(1, width)
        self.disc_embedding = nn.Embedding(self.num_event_types, width)
        self.dim_embedding = nn.Embedding(self.tokens_per_event if c.position_mode == 'event' else positions, width)
        self.type_embedding = nn.Embedding(3, width)
        self.nan_placeholder = nn.Parameter(torch.randn(width))
        dropout = getattr(model_config, 'dropout', None)
        if dropout is None:
            dropout = getattr(model_config, 'dropout_rate', 0.0)
        self.transformer = Transformer(width, num_heads, num_layers, dropout, c)
        self.monotonic_network = Flow1D(c.num_bins)
        self.cont_parameter_net = make_param_net(width, 3 * c.num_bins + 1, c)
        self.disc_parameter_net = make_param_net(width, self.num_event_types, c)
        final = self.cont_parameter_net[-1] if isinstance(self.cont_parameter_net, nn.Sequential) else self.cont_parameter_net
        nn.init.zeros_(final.weight)
        nn.init.zeros_(final.bias)
        if self.event_fields:
            self.field_embedding = _FieldModules()
            self.field_cont_embedding = _FieldModules()
            self.field_head = _FieldModules()
            self.field_flow = _FieldModules()
            self.field_loc = _FieldStatistics()
            self.field_scale = _FieldStatistics()
            for spec in self.event_fields:
                name = spec['name']
                if spec['kind'] == 'categorical':
                    self.field_embedding[name] = nn.Embedding(spec['num_classes'], width)
                    self.field_head[name] = make_param_net(width, spec['num_classes'], c)
                else:
                    self.field_cont_embedding[name] = nn.Linear(1, width)
                    self.field_head[name] = make_param_net(width, 3 * c.num_bins + 1, c)
                    self.field_flow[name] = Flow1D(c.num_bins)
                    final = self.field_head[name][-1] if isinstance(self.field_head[name], nn.Sequential) else self.field_head[name]
                    nn.init.zeros_(final.weight)
                    nn.init.zeros_(final.bias)
                    self.field_loc.add(name, 0.)
                    self.field_scale.add(name, 1.)
            self.register_buffer('field_stats_ready', torch.tensor(not bool(self.field_flow)))
            # Persist the ordered schema, including categorical class counts, without
            # adding an extra-state key to legacy two-token checkpoints.
            self.register_buffer('field_schema', torch.tensor(list(json.dumps(self.event_fields, sort_keys=True).encode()), dtype=torch.uint8))
        if c.mark_prediction == 'true_time':
            warnings.warn('FlexTPP true_time mark prediction uses the true target time; for parity only.', UserWarning)
        self._warned_ties = False
        self.to(self.device)

    def _log_time(self, tau):
        return (tau.clamp_min(0) + self.flex.log_epsilon).log()

    def _fields(self, inputs, types):
        result = {}
        for spec in self.event_fields:
            name = spec['name']
            value = inputs.get('field_' + name, inputs.get(name))
            if value is None:
                raise ValueError(f"history is missing declared event field '{name}'")
            value = torch.as_tensor(value, device=types.device)
            if value.shape != types.shape:
                raise ValueError(f"event field '{name}' must have shape {tuple(types.shape)}")
            if spec['kind'] == 'categorical' and value.dtype != torch.long:
                raise ValueError(f"event field '{name}' must be a long tensor")
            if spec['kind'] == 'continuous' and not value.is_floating_point():
                raise ValueError(f"event field '{name}' must be a floating point tensor")
            result[name] = value
        return result

    def _batch_fields(self, batch, kwargs, types):
        return self._fields(batch if isinstance(batch, Mapping) else kwargs, types)

    def set_field_statistics(self, stats):
        for spec in self.event_fields:
            if spec['kind'] != 'continuous':
                continue
            name = spec['name']
            if name not in stats:
                raise ValueError(f"missing training statistics for event field '{name}'")
            loc, scale = map(float, stats[name])
            if not math.isfinite(loc) or not math.isfinite(scale) or scale <= 0:
                raise ValueError(f"event field '{name}' requires finite location and positive scale")
        for name in getattr(self, 'field_flow', {}):
            loc, scale = stats[name]
            self.field_loc[name].fill_(float(loc))
            self.field_scale[name].fill_(float(scale))
        if self.event_fields:
            self.field_stats_ready.fill_(True)

    def _require_field_statistics(self):
        if self.event_fields and not bool(self.field_stats_ready):
            raise ValueError('continuous event fields require training statistics; call set_field_statistics')

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        schema = state_dict.get(prefix + 'field_schema')
        if self.event_fields and schema is not None and not torch.equal(schema.cpu(), self.field_schema.cpu()):
            error_msgs.append('FlexTPP checkpoint event field schema/order does not match configured event_fields')
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)

    def _tokens(self, x, k, extra=False, fields=None):
        b, l = k.shape
        valid = (k >= 0) & (k < self.num_event_types)
        cont = self.cont_embedding(torch.nan_to_num(x)[..., None])
        cont = torch.where((valid & torch.isfinite(x))[..., None], cont, self.nan_placeholder)
        disc = self.disc_embedding(k.clamp(0, self.num_event_types - 1))
        disc = torch.where(valid[..., None], disc, self.nan_placeholder)
        embeddings = [cont, disc]
        fields = self._fields(fields or {}, k)
        self._require_field_statistics()
        for spec in self.event_fields:
            name, v = spec['name'], fields[spec['name']]
            if spec['kind'] == 'categorical':
                present = valid & (v >= 0) & (v < spec['num_classes'])
                emb = self.field_embedding[name](v.clamp(0, spec['num_classes'] - 1))
            else:
                present = valid & torch.isfinite(v)
                z = (torch.where(present, v, 0.) - self.field_loc[name]) / self.field_scale[name]
                emb = self.field_cont_embedding[name](z.to(x.dtype)[..., None])
            embeddings.append(torch.where(present[..., None], emb, self.nan_placeholder))
        values = torch.stack(embeddings, 2).reshape(b, self.tokens_per_event * l, -1)
        start = self.disc_embedding.weight[0].expand(b, 1, -1)
        shifted = torch.cat((start, values), 1) if extra else torch.cat((start, values[:, :-1]), 1)
        n = shifted.size(1)
        if self.flex.position_mode == 'absolute' and n > self.dim_embedding.num_embeddings:
            raise ValueError(f'FlexTPP needs {n} token positions; increase flextpp.max_positions')
        pos = torch.arange(n, device=k.device)
        if not self.event_fields and self.flex.position_mode == 'absolute':
            return shifted + self.type_embedding(pos % 2) + self.dim_embedding(pos)
        modality = k.new_tensor([0, 1] + [int(f['kind'] == 'categorical') for f in self.event_fields])
        slots = pos % self.tokens_per_event
        position = self.dim_embedding(pos if self.flex.position_mode == 'absolute' else slots)
        if self.flex.position_mode == 'event':
            # Dynamic sinusoidal event indices support length extrapolation.
            freq = torch.exp(torch.arange(0, position.size(-1), 2, device=x.device, dtype=position.dtype)
                             * (-math.log(10000.) / position.size(-1)))
            phase = (pos // self.tokens_per_event)[:, None] * freq
            sinusoid = torch.zeros_like(position)
            sinusoid[:, 0::2] = phase.sin()
            sinusoid[:, 1::2] = phase[:, :sinusoid[:, 1::2].size(-1)].cos()
            position = position + sinusoid
        return shifted + self.type_embedding(modality[slots]) + position

    def _encode_all(self, deltas, types, extra=False, fields=None):
        return self.transformer(self._tokens(self._log_time(deltas), types, extra, fields))

    def _encode(self, deltas, types, extra=False, fields=None):
        out = self._encode_all(deltas, types, extra, fields)
        return out[:, ::self.tokens_per_event], out[:, 1::self.tokens_per_event]

    def field_log_probs(self, batch=None, **kwargs):
        _, ds, ks, mask, _ = self.resolve_batch_inputs(batch, kwargs)
        self._require_field_statistics()
        fields = self._batch_fields(batch, kwargs, ks)
        out = self._encode_all(ds, ks, fields=fields)
        valid = ks.ne(self.pad_token_id) if mask is None else mask.bool() & ks.ne(self.pad_token_id)
        parts = []
        for j, spec in enumerate(self.event_fields):
            name, v = spec['name'], fields[spec['name']]
            params = self.field_head[name](out[:, 2 + j::self.tokens_per_event])
            if spec['kind'] == 'categorical':
                present = valid & (v >= 0) & (v < spec['num_classes'])
                lp = params.log_softmax(-1).gather(-1, v.clamp(0, spec['num_classes'] - 1)[..., None]).squeeze(-1)
            else:
                present = valid & torch.isfinite(v)
                scale = self.field_scale[name]
                z = (torch.where(present, v, 0.) - self.field_loc[name]) / scale
                lp = self.field_flow[name].log_prob(z, params) - scale.log()
            parts.append(torch.where(present, lp, 0.))
        return torch.stack(parts, -1) if parts else ds.new_empty((*ds.shape, 0))

    def event_log_probs(self, batch=None, **kwargs):
        _, ds, ks, mask, _ = self.resolve_batch_inputs(batch, kwargs)
        ht, hm = self._encode(ds, ks, fields=self._batch_fields(batch, kwargs, ks))
        x = self._log_time(ds)
        lp = self.monotonic_network.log_prob(x, self.cont_parameter_net(ht)) - x
        marks = self.disc_parameter_net(hm).log_softmax(-1).gather(-1, ks.clamp(0, self.num_event_types - 1)[..., None]).squeeze(-1)
        valid = ks.ne(self.pad_token_id) if mask is None else mask.bool() & ks.ne(self.pad_token_id)
        return torch.where(valid, lp, 0.), torch.where(valid, marks, 0.)

    def loglike_loss(self, batch=None, **kwargs):
        inputs = dict(batch) if isinstance(batch, Mapping) else kwargs
        if inputs.get('score_mask') is not None:
            return self.compute_scored_loglike_loss(batch, **kwargs)
        _, ds, ks, mask, _ = self.resolve_batch_inputs(batch, kwargs)
        valid = ks.ne(self.pad_token_id) if mask is None else mask.bool() & ks.ne(self.pad_token_id)
        if not self._warned_ties and ((ds[:, 1:] == 0) & valid[:, 1:]).any():
            warnings.warn('FlexTPP has no point mass at zero; use a jitter/epsilon tie policy.', UserWarning)
            self._warned_ties = True
        t, k = self.event_log_probs(batch, **kwargs)
        valid = valid.clone()
        if not self.flex.score_first_event:
            valid[:, 0] = False
        base = -((t + k) * valid).sum() + self.compute_window_loss(batch, **kwargs)
        if not self.event_fields:
            return base, int(valid.sum().item())
        parts = {'time': -(t * valid).sum(), 'type': -(k * valid).sum()}
        parts['time'] = base - parts['type']
        parts['base'] = base
        loss = base
        fields = self.field_log_probs(batch, **kwargs)
        for j, spec in enumerate(self.event_fields):
            term = -torch.where(valid, fields[..., j], 0.).sum()
            parts['field_' + spec['name']] = term
            loss = loss + self.field_weights.get(spec['name'], 1.) * term
        self.last_loss_parts = {key: float(value.detach()) for key, value in parts.items()}
        return loss, int(valid.sum().item())

    def sample_next_fields(self, time_delta_seq, event_seq, field_seqs, tau, marks,
                           generator=None, deterministic=False):
        if not self.event_fields:
            return {}
        self._require_field_statistics()
        fields = self._fields(field_seqs, event_seq)
        ds = torch.cat((time_delta_seq, tau[:, None]), 1)
        ks = torch.cat((event_seq, marks[:, None]), 1)
        pending = {spec['name']: torch.cat((fields[spec['name']], fields[spec['name']].new_full(
            (ks.size(0), 1), -1 if spec['kind'] == 'categorical' else float('nan'))), 1)
                   for spec in self.event_fields}
        result = {}
        for j, spec in enumerate(self.event_fields):
            name = spec['name']
            out = self._encode_all(ds, ks, fields=pending)
            params = self.field_head[name](out[:, 2 + j::self.tokens_per_event][:, -1])
            if spec['kind'] == 'categorical':
                v = params.argmax(-1) if deterministic else torch.multinomial(params.softmax(-1), 1, generator=generator).squeeze(-1)
            else:
                z = torch.zeros_like(tau) if deterministic else torch.randn(tau.shape, device=tau.device, dtype=params.dtype, generator=generator)
                v = self.field_loc[name] + self.field_scale[name] * self.field_flow[name].sample(z, params)
            result[name] = v
            pending[name] = torch.cat((fields[name], v[:, None]), 1)
        return result

    @partial(_padding_invariant, restore=True)
    def predict_fields_at_every_event(self, batch=None, **kwargs):
        _, ds, ks, _, _ = self.resolve_batch_inputs(batch, kwargs)
        fields = self._batch_fields(batch, kwargs, ks)
        predicted = self.predict_one_step_at_every_event(batch, **kwargs)
        result = {name: [] for name in fields}
        for i in range(1, ks.size(1)):
            values = self.sample_next_fields(ds[:, :i], ks[:, :i], {n: v[:, :i] for n, v in fields.items()},
                                             predicted[0][:, i - 1], predicted[1][:, i - 1], deterministic=True)
            for name, v in values.items():
                result[name].append(v)
        return {name: torch.stack(v, 1) if v else fields[name][:, :0] for name, v in result.items()}

    def _log_sf(self, tau, params):
        return self.monotonic_network.log_sf(self._log_time(tau), params)

    def _window_compensator(self, times, deltas, types, gaps, fields=None):
        ht, _ = self._encode(deltas, types, extra=True, fields=fields)
        return -self._log_sf(gaps, self.cont_parameter_net(ht[:, -1:]))

    def mark_probs_at_times(self, deltas, types, candidates, positions=None, fields=None):
        """Reference prefix rerun; candidates [B,P,S], positions are target event indices."""
        fields = self._fields(fields or {}, types)
        b, p, s = candidates.shape
        if positions is None:
            positions = list(range(1, p + 1))
        outputs = []
        for col, index in enumerate(positions):
            ds = deltas[:, :index, None].expand(-1, -1, s).transpose(1, 2).reshape(b * s, index)
            ks = types[:, :index, None].expand(-1, -1, s).transpose(1, 2).reshape(b * s, index)
            ds = torch.cat((ds, candidates[:, col].reshape(b * s, 1)), 1)
            ks = torch.cat((ks, torch.zeros(b * s, 1, dtype=types.dtype, device=types.device)), 1)
            fs = {}
            for spec in self.event_fields:
                name = spec['name']
                v = fields[name][:, :index, None].expand(-1, -1, s).transpose(1, 2).reshape(b * s, index)
                fs[name] = torch.cat((v, v.new_full((b * s, 1), -1 if spec['kind'] == 'categorical' else float('nan'))), 1)
            _, hm = self._encode(ds, ks, fields=fs)
            outputs.append(self.disc_parameter_net(hm[:, -1]).softmax(-1).reshape(b, s, -1))
        return torch.stack(outputs, 1)

    def compute_intensities_at_sample_times(self, time_seqs, time_delta_seqs, type_seqs,
                                          sample_dtimes, attention_mask=None, compute_last_step_only=False, **kwargs):
        n = type_seqs.size(1)
        if compute_last_step_only:
            sample_dtimes = sample_dtimes[:, -1:]
        positions = [n] if compute_last_step_only else list(range(1, n + 1))
        fields = self._fields(kwargs.get('fields', kwargs), type_seqs)
        ht, _ = self._encode(time_delta_seqs, type_seqs, extra=True, fields=fields)
        ht = ht[:, positions]
        params = self.cont_parameter_net(ht)[:, :, None, :].expand(*sample_dtimes.shape, -1)
        x = self._log_time(sample_dtimes)
        hazard = (self.monotonic_network.log_prob(x, params) - x - self.monotonic_network.log_sf(x, params)).exp()
        probs = self.mark_probs_at_times(time_delta_seqs, type_seqs, sample_dtimes, positions, fields=fields)
        return hazard[..., None] * probs

    def sample_next_waits(self, time_delta_seq, event_seq, min_wait=None, generator=None, allowed=None, with_probs=False, fields=None):
        fields = self._fields(fields or {}, event_seq)
        ht, _ = self._encode(time_delta_seq, event_seq, extra=True, fields=fields)
        params = self.cont_parameter_net(ht[:, -1])
        if min_wait is None:
            z = torch.randn(params.shape[:-1], device=params.device, dtype=params.dtype, generator=generator)
        else:
            lower = torch.as_tensor(min_wait, device=params.device, dtype=torch.float64).expand(params.shape[:-1])
            z0 = self.monotonic_network.spline(self._log_time(lower), params.double())[0]
            # Invert survival rather than 1-survival, avoiding cancellation in deep right tails.
            u = torch.rand(z0.shape, device=z0.device, dtype=torch.float64, generator=generator).clamp_min(torch.finfo(torch.float64).tiny)
            logq = torch.special.log_ndtr(-z0) + u.log()
            # Newton inversion of log Phi remains stable even when exp(logq) underflows.
            y = -torch.sqrt((-2 * logq).clamp_min(1.))
            for _ in range(12):
                lc = torch.special.log_ndtr(y)
                y = y - (lc - logq) / torch.exp(-.5 * y.square() - .5 * math.log(2 * math.pi) - lc)
            z = -y
        tau = (self.monotonic_network.sample(z, params).exp() - self.flex.log_epsilon).clamp_min(0).to(time_delta_seq.dtype)
        if min_wait is not None:
            tau = tau.maximum(torch.as_tensor(min_wait, device=tau.device, dtype=tau.dtype))
        probs = self.mark_probs_at_times(time_delta_seq, event_seq, tau[:, None, None], [event_seq.size(1)], fields=fields)[:, 0, 0]
        restricted = probs if allowed is None else probs * allowed.to(probs)
        if (restricted.sum(-1) <= 0).any():
            raise ValueError('allowed must include at least one type')
        marks = torch.multinomial(restricted, 1, generator=generator).squeeze(-1)
        return (tau, marks, probs) if with_probs else (tau, marks)

    def predict_one_step_at_every_event(self, batch=None, **kwargs):
        _, ds, ks, _, _ = self.resolve_batch_inputs(batch, kwargs)
        fields = self._batch_fields(batch, kwargs, ks)
        fields = {name: v[:, :-1] for name, v in fields.items()}
        history_ds, history_ks = ds[:, :-1], ks[:, :-1]
        ht, _ = self._encode(history_ds, history_ks, extra=True, fields=fields)
        params = self.cont_parameter_net(ht[:, 1:])
        # Reset a local generator so predictions repeat without consuming global RNG.
        generator = torch.Generator(device=ds.device).manual_seed(0)
        draws = torch.stack([torch.randn((self.event_sampler.num_sample, ds.size(0)), device=ds.device, dtype=params.dtype, generator=generator)
                             for _ in range(params.size(1))], -1)
        samples = (self.monotonic_network.sample(draws, params.expand(draws.size(0), *params.shape)).exp() - self.flex.log_epsilon).clamp_min(0)
        window = self._next_event_window(history_ds)
        mean = torch.minimum(samples, window[None]).mean(0)
        candidates = mean[..., None]
        if self.flex.mark_prediction == 'true_time':
            candidates = ds[:, 1:, None]
        elif self.flex.mark_prediction == 'marginal':
            z = torch.randn((self.flex.num_mark_samples,) + params.shape[:-1], device=ds.device, dtype=params.dtype, generator=generator)
            candidates = (self.monotonic_network.sample(z, params.expand(z.size(0), *params.shape)).exp() - self.flex.log_epsilon).clamp_min(0).permute(1, 2, 0)
        marks = self.mark_probs_at_times(history_ds, history_ks, candidates, fields=fields).mean(2).argmax(-1)
        if getattr(self.gen_config, 'predict_median', False):
            median = (self.monotonic_network.sample(torch.zeros_like(mean), params).exp() - self.flex.log_epsilon).clamp_min(0)
            return mean, marks, torch.minimum(median, window)
        return mean, marks

    def predict_multi_step_since_last_event(self, batch=None, forward=False, return_fields=False, **kwargs):
        times, deltas, types, mask, _ = self.resolve_batch_inputs(batch, kwargs)
        if mask is None:
            raise ValueError('seq_non_pad_mask is required for multi-step prediction.')
        fields = self._batch_fields(batch, kwargs, types)
        steps = self.gen_config.num_step_gen
        lengths = mask.sum(-1)
        if not forward and (lengths <= steps).any():
            raise ValueError('All sequences must contain more events than num_step_gen for multi-step prediction.')
        shape = (times.size(0), steps)
        pred_d, pred_k = deltas.new_empty(shape), types.new_empty(shape)
        label_d = deltas.new_full(shape, float('nan'))
        label_k = types.new_full(shape, self.pad_token_id)
        pred_fields = {name: v.new_empty(shape) for name, v in fields.items()}
        label_fields = {name: v.new_full(shape, -1 if v.dtype == torch.long else float('nan')) for name, v in fields.items()}
        for length_tensor in torch.unique(lengths):
            length = int(length_tensor.item())
            rows = torch.nonzero(lengths == length_tensor, as_tuple=True)[0]
            indices = torch.nonzero(mask[rows].bool(), as_tuple=True)[1].reshape(rows.numel(), length)
            ts, ds, ks = [v[rows].gather(1, indices) for v in (times, deltas, types)]
            count = min(length, steps)
            label_d[rows, steps - count:] = ds[:, -count:]
            label_k[rows, steps - count:] = ks[:, -count:]
            fs = {name: v[rows].gather(1, indices) for name, v in fields.items()}
            for name, v in fs.items():
                label_fields[name][rows, steps - count:] = v[:, -count:]
            keep = length if forward else length - steps
            fs = {name: v[:, :keep] for name, v in fs.items()}
            ts, ds, ks = ts[:, :keep], ds[:, :keep], ks[:, :keep]
            for step in range(steps):
                pad = lambda v: torch.cat((v, v[:, -1:]), 1)
                out = self.predict_one_step_at_every_event(
                    time_seqs=pad(ts), time_delta_seqs=pad(ds), type_seqs=pad(ks),
                    seq_non_pad_mask=torch.ones_like(pad(ks), dtype=torch.bool),
                    **{'field_' + name: pad(v) for name, v in fs.items()})
                wait = (out[2] if getattr(self.gen_config, 'predict_median', False) else out[0])[:, -1:]
                kind = out[1][:, -1:]
                pred_d[rows, step], pred_k[rows, step] = wait[:, 0], kind[:, 0]
                sampled = self.sample_next_fields(ds, ks, fs, wait[:, 0], kind[:, 0], deterministic=True)
                for name, v in sampled.items():
                    pred_fields[name][rows, step] = v
                    fs[name] = torch.cat((fs[name], v[:, None]), 1)
                ts, ds, ks = torch.cat((ts, ts[:, -1:] + wait), 1), torch.cat((ds, wait), 1), torch.cat((ks, kind), 1)
        result = (pred_d, pred_k, label_d, label_k)
        return result + (pred_fields, label_fields) if return_fields else result

    def compute_scored_loglike_loss(self, batch=None, **kwargs):
        """Exact scored suffix: event hazards plus integrated flow hazards."""
        inputs = dict(batch) if isinstance(batch, Mapping) else dict(kwargs)
        times, deltas, types, mask, _ = self.resolve_batch_inputs(batch, kwargs)
        mask = types.ne(self.pad_token_id) if mask is None else mask.bool()
        scores = torch.as_tensor(inputs['score_mask'], device=times.device).bool()
        if scores.shape != times.shape:
            raise ValueError('score_mask must have the same shape as time_seqs')
        fields = self._batch_fields(batch, kwargs, types)
        loss, count = self.nan_placeholder.sum() * 0, 0
        type_loss = loss
        field_losses = {spec['name']: loss for spec in self.event_fields}
        for row in range(times.size(0)):
            ts, ds, ks = [v[row:row + 1, mask[row]] for v in (times, deltas, types)]
            scored = scores[row, mask[row]]
            if not ts.numel():
                raise ValueError('score_mask likelihood requires a conditioning event')
            if (scored[:-1] & ~scored[1:]).any():
                raise ValueError('score_mask must select a suffix of real events')
            indices = torch.nonzero(scored, as_tuple=True)[0]
            default = ts[0, max(int(indices[0]) - 1, 0)] if indices.numel() else ts[0, -1]
            start = torch.as_tensor(inputs['score_start'][row], device=ts.device, dtype=ts.dtype) if inputs.get('score_start') is not None else default
            end = torch.as_tensor(inputs['window_end'][row], device=ts.device, dtype=ts.dtype) if inputs.get('window_end') is not None else ts[0, -1]
            end = torch.where(torch.isnan(end), ts[0, -1], end)
            if not torch.isfinite(start) or not torch.isfinite(end) or start < ts[0, 0] or end < start or end < ts[0, -1]:
                raise ValueError('score_start/window_end must bound a finite span after the conditioning event')
            if inputs.get('score_start') is not None and start != default and (indices.numel() or start < end) and not torch.equal(scored[1:], ts[0, 1:].ge(start)):
                raise ValueError('score_mask must select all events at or after score_start')
            fs = {name: v[row:row + 1, mask[row]] for name, v in fields.items()}
            ht, _ = self._encode(ds, ks, extra=True, fields=fs)
            params = self.cont_parameter_net(ht)
            tl, kl = self.event_log_probs(time_seqs=ts, time_delta_seqs=ds, type_seqs=ks,
                                          **{'field_' + name: v for name, v in fs.items()})
            fl = self.field_log_probs(time_seqs=ts, time_delta_seqs=ds, type_seqs=ks,
                                      **{'field_' + name: v for name, v in fs.items()}) if self.event_fields else None
            for i in range(ts.size(1)):
                if i and scored[i]:
                    # log lambda_k = log f_tau + log p(k|tau) - log S(tau).
                    loss = loss - tl[0, i] - kl[0, i] + self._log_sf(ds[0, i], params[0, i])
                    type_loss = type_loss - kl[0, i]
                    for j, spec in enumerate(self.event_fields):
                        field_losses[spec['name']] = field_losses[spec['name']] - fl[0, i, j]
                    count += 1
                left = torch.maximum(start, ts[0, i])
                right = ts[0, i + 1] if i + 1 < ts.size(1) else end
                if right > left:
                    loss = loss + self._log_sf(left - ts[0, i], params[0, i + 1]) - self._log_sf(right - ts[0, i], params[0, i + 1])
        if self.event_fields:
            parts = {'base': loss, 'time': loss - type_loss, 'type': type_loss}
            for name, term in field_losses.items():
                parts['field_' + name] = term
                loss = loss + self.field_weights.get(name, 1.) * term
            self.last_loss_parts = {key: float(value.detach()) for key, value in parts.items()}
        return loss, count


def compute_field_statistics(dataloader, event_fields, pad_token_id=None):
    """Population mean/std from finite real training events, before padding/truncation.

    Read the dataset directly: shuffled/drop-last loaders must not bias statistics.
    This also leaves the training sampler's random stream untouched.
    """
    values = {f['name']: [] for f in event_fields if f['kind'] == 'continuous'}
    for row in dataloader.dataset:
        types = torch.as_tensor(row['type_seqs'])
        valid = types.ge(0)
        mask = row.get('seq_non_pad_mask', row.get('batch_non_pad_mask'))
        if mask is not None:
            valid &= torch.as_tensor(mask).bool()
        if pad_token_id is not None:
            valid &= types.ne(pad_token_id)
        for name in values:
            if 'field_' + name not in row:
                raise ValueError(f"training data is missing declared event field '{name}'")
            v = torch.as_tensor(row['field_' + name], dtype=torch.float64)
            values[name].append(v[valid & torch.isfinite(v)])
    result = {}
    for name, chunks in values.items():
        v = torch.cat(chunks) if chunks else torch.empty(0)
        if not v.numel():
            raise ValueError(f"event field '{name}' has no finite training values")
        std = float(v.std(unbiased=False))
        result[name] = (float(v.mean()), max(std, 1e-8) if std else 1.)
    return result
