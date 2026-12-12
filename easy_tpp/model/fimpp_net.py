# Re-implementation of the FIM-PP architecture (OpenFIM, MIT licence, Copyright (c) 2023 Kostadin Cvejoski); see THIRD_PARTY_NOTICES
"""Self-contained, checkpoint-compatible FIMHawkes inference modules."""
from collections import OrderedDict
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F


def released_config():
    """Architecture of FIM4Science/fim-pp at the pinned release (no Hub code)."""
    encoder = dict(encoder_layer=dict(nhead=4, dropout=0.0, batch_first=True), num_layers=4)
    return dict(hidden_dim=256, max_num_marks=22, normalize_times=True,
                normalize_by_max_time=False, time_encoder=dict(out_features=256),
                delta_time_encoder=dict(out_features=256), mark_encoder=dict(out_features=256),
                evaluation_mark_encoder={}, context_ts_encoder=encoder,
                context_summary_encoder=dict(encoder_layer=deepcopy(encoder['encoder_layer']), num_layers=2),
                context_summary_pooling=dict(attention=dict(nhead=4), num_res_layers=1,
                                             paths_block_attention=False),
                decoder_ts=dict(decoder_layer=deepcopy(encoder['encoder_layer']), num_layers=4),
                **{name: dict(hidden_layers=[256, 256], hidden_act=dict(name='torch.nn.GELU'))
                   for name in ('mu_decoder', 'alpha_decoder', 'beta_decoder')})


def _options(config):
    return {key: value for key, value in config.items() if key != 'name'}


def _activation(value):
    if isinstance(value, dict):
        value = value['name']
    choices = {'torch.nn.GELU': nn.GELU, 'torch.nn.ReLU': nn.ReLU,
               'gelu': nn.GELU, 'relu': nn.ReLU}
    if value not in choices:
        raise ValueError(f'Unsupported FIM-PP activation: {value}')
    return choices[value]()


class SinActivation(nn.Module):
    def forward(self, x):
        return x.sin()


class SineTimeEncoding(nn.Module):
    def __init__(self, out_features):
        super().__init__()
        self.linear_embedding = nn.Linear(1, 1)
        self.periodic_embedding = nn.Sequential(nn.Linear(1, out_features - 1), SinActivation())

    def forward(self, t):
        return torch.cat((self.linear_embedding(t), self.periodic_embedding(t)), dim=-1)


class MLP(nn.Module):
    def __init__(self, in_features, config):
        super().__init__()
        layers = OrderedDict()
        for i, width in enumerate(config['hidden_layers']):
            layers[f'linear_{i}'] = nn.Linear(in_features, width)
            layers[f'activation_{i}'] = _activation(config.get('hidden_act', 'relu'))
            layers[f'dropout_{i}'] = nn.Dropout(config.get('dropout', 0.0))
            in_features = width
        layers['output'] = nn.Linear(in_features, 1)
        self.layers = nn.Sequential(layers)
        # OpenFIM MLP.param_init, rather than torch Linear's default init.
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='leaky_relu')
                nn.init.zeros_(module.bias)

    def forward(self, x):
        return self.layers(x)


class ResidualAttentionLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1,
                 activation='torch.nn.ReLU', bias=True, batch_first=True, query_residual=True):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout,
                                          bias=bias, batch_first=batch_first)
        self.linear1 = nn.Linear(d_model, dim_feedforward, bias=bias)
        self.linear2 = nn.Linear(dim_feedforward, d_model, bias=bias)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = _activation(activation)
        self.query_residual = query_residual

    def forward(self, query, observations, mask):
        attended = self.dropout1(self.attn(query, observations, observations,
                                           key_padding_mask=mask)[0])
        x = self.norm1(query + attended if self.query_residual else attended)
        return self.norm2(x + self.dropout2(self.linear2(self.dropout(self.activation(self.linear1(x))))))


class AttentionOperator(nn.Module):
    def __init__(self, hidden_dim, config):
        super().__init__()
        if config.get('paths_block_attention', False) or config.get('projection'):
            raise ValueError('Only the released AttentionOperator configuration is supported')
        self.res_layers = nn.ModuleList([
            ResidualAttentionLayer(hidden_dim, **_options(config['attention']))
            for _ in range(config.get('num_res_layers', 1))])

    def forward(self, query, observations, mask):
        for layer in self.res_layers:
            query = layer(query, observations, mask)
        return query


class FIMHawkesNet(nn.Module):
    """The released inference architecture, with no OpenFIM/transformers dependency.

    Times/types have shape [B,P,L,1], lengths [B,P]. ``decode`` accepts
    original times and returns normalized parameters [B,M,P,L].
    """
    def __init__(self, config):
        super().__init__()
        config = deepcopy(config if isinstance(config, dict) else vars(config))
        self.hidden_dim = d = config['hidden_dim']
        self.max_num_marks = config['max_num_marks']
        self.normalize_times = config.get('normalize_times', True)
        self.normalize_by_max_time = config.get('normalize_by_max_time', False)
        self.mark_encoder = nn.Linear(self.max_num_marks, d, **{
            k: v for k, v in _options(config['mark_encoder']).items() if k != 'out_features'})
        self.time_encoder = SineTimeEncoding(d)
        self.delta_time_encoder = SineTimeEncoding(d)
        self.evaluation_mark_encoder = nn.Linear(self.max_num_marks, d,
                                                 **_options(config.get('evaluation_mark_encoder', {})))
        self.context_summary_pooling = AttentionOperator(d, _options(config['context_summary_pooling']))
        for name in ('context_ts_encoder', 'context_summary_encoder'):
            cfg = config.get(name)
            if cfg is None:
                setattr(self, name, None)
                continue
            opts = _options(cfg['encoder_layer'])
            opts.pop('d_model', None)
            layer = nn.TransformerEncoderLayer(d, **opts)
            setattr(self, name, nn.TransformerEncoder(layer, cfg['num_layers'], enable_nested_tensor=False))
        opts = _options(config['decoder_ts']['decoder_layer'])
        opts.pop('d_model', None)
        self.ts_decoder = nn.TransformerDecoder(nn.TransformerDecoderLayer(d, **opts),
                                                config['decoder_ts']['num_layers'])
        self.input_layernorm = nn.LayerNorm(d)
        for name in ('mu_decoder', 'alpha_decoder', 'beta_decoder'):
            setattr(self, name, MLP(2 * d, config[name]))
        self.path_summary_query = nn.Parameter(torch.randn(1, d))
        self.register_buffer('mark_one_hot', torch.eye(self.max_num_marks))

    @classmethod
    def from_config(cls, config):
        return cls(config)

    def _tokens(self, times, types, lengths, scale):
        b, p, length, _ = times.shape
        if (lengths < 1).any() or (lengths > length).any():
            raise ValueError('FIM-PP paths must contain at least one event and valid lengths')
        pad = torch.arange(length, device=times.device)[None, None, :] >= lengths[..., None]
        # Sanitize padding BEFORE the encodings, without writing into caller tensors.
        t = times.masked_fill(pad[..., None], 0) / scale[:, None, None, None]
        dt = torch.diff(t, dim=2, prepend=t[:, :, :1])
        marks = types.squeeze(-1).long().masked_fill(pad, 0)
        if ((marks < 0) | (marks >= self.max_num_marks)).any():
            raise ValueError('FIM-PP marks must be in [0, max_num_marks)')
        tokens = self.input_layernorm(self.time_encoder(t) + self.delta_time_encoder(dt)
                                      + self.mark_encoder(self.mark_one_hot[marks]))
        return tokens.masked_fill(pad[..., None], 0).reshape(b * p, length, -1), pad.reshape(b * p, length)

    def encode_context(self, times, types=None, lengths=None):
        if isinstance(times, dict):
            times, types, lengths = (times[k] for k in
                                     ('context_event_times', 'context_event_types', 'context_seq_lengths'))
        b, p, length, _ = times.shape
        pad = torch.arange(length, device=times.device)[None, None, :] >= lengths[..., None]
        if self.normalize_times:
            values = times.squeeze(-1) if self.normalize_by_max_time else torch.diff(
                times.squeeze(-1), dim=2, prepend=times[:, :, :1, 0])
            scale = values.masked_fill(pad, float('-inf')).amax(dim=(1, 2))
            if (~torch.isfinite(scale) | (scale <= 0)).any():
                raise ValueError('FIM-PP context must have a finite, positive time normalization constant')
        else:
            scale = times.new_ones(b)
        tokens, mask = self._tokens(times, types, lengths, scale)
        tokens = self.context_ts_encoder(tokens, src_key_padding_mask=mask)
        query = self.path_summary_query.expand(b * p, -1, -1)
        memory = self.context_summary_pooling(query, tokens, mask).reshape(b, p, -1)
        if self.context_summary_encoder is not None:
            memory = self.context_summary_encoder(memory)
        return memory, scale

    def decode(self, times, types, lengths, enhanced_context, norm_constants, num_marks=None):
        m = self.max_num_marks if num_marks is None else int(num_marks)
        if not 1 <= m <= self.max_num_marks:
            raise ValueError(f'FIM-PP supports 1..{self.max_num_marks} marks, got {m}')
        b, p, length, _ = times.shape
        tokens, pad = self._tokens(times, types, lengths, norm_constants)
        memory = enhanced_context[:, None].expand(-1, p, -1, -1).reshape(b * p, -1, self.hidden_dim)
        causal = torch.ones(length, length, device=times.device, dtype=torch.bool).triu(1)
        decoded = self.ts_decoder(tokens, memory, tgt_mask=causal, tgt_key_padding_mask=pad)
        decoded = decoded.reshape(b, 1, p, length, self.hidden_dim).expand(-1, m, -1, -1, -1)
        marks = self.evaluation_mark_encoder(self.mark_one_hot[:m])[None, :, None, None]
        combined = torch.cat((decoded, marks.expand(b, m, p, length, -1)), -1)
        return tuple(F.softplus(getattr(self, name)(combined).squeeze(-1))
                     for name in ('mu_decoder', 'alpha_decoder', 'beta_decoder'))

    @staticmethod
    def evaluate(query_times, event_times, lengths, params, norm_constants, normalized_times=False):
        """Reference P.evaluate left limits, including its token-0 fallback.

        Event times are normalized [B,P,L]; query times are [B,P,Q].
        Padded events are ignored. Outputs are [B,M,P,Q].
        """
        scale = norm_constants[:, None, None]
        query = query_times if normalized_times else query_times / scale
        pad = torch.arange(event_times.size(-1), device=event_times.device)[None, None] >= lengths[..., None]
        events = event_times.masked_fill(pad, float('inf'))
        index = torch.searchsorted(events.contiguous(), query.contiguous(), right=False) - 1
        selected = index.clamp_min(0)
        last = events.gather(-1, selected)
        last = torch.where(index < 0, torch.zeros_like(last), last)
        gather = selected[:, None].expand(-1, params[0].size(1), -1, -1)
        mu, alpha, beta = (value.gather(-1, gather) for value in params)
        values = mu + (alpha - mu) * torch.exp(-beta * (query - last)[:, None])
        return values if normalized_times else values / norm_constants[:, None, None, None]
