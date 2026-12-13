"""FIM-PP in EasyTPP, using an explicit, training-split context bank."""
from contextlib import nullcontext
from pathlib import Path
import warnings

import torch

from easy_tpp.config_factory.schema import FimppConfig
from easy_tpp.model.basemodel import BaseModel
from easy_tpp.model.fimpp_net import FIMHawkesNet, released_config


class FIMPP(BaseModel):
    """Zero-shot point-process inference. Call ``set_context(train_dataset)`` first.

    Records are EasyTPP dictionaries with ``time_seqs``/``type_seqs`` or a
    TPPDataset. Context must use the same time units as the target loader.
    Context buffers are nonpersistent: supply the train context after restoring
    an EasyTPP checkpoint. No target batch is ever used as implicit context.
    """
    supports_structured_marks = False
    supports_set_marks = False
    forecast_intensity = True

    def __init__(self, model_config):
        if model_config.num_event_types > 22:
            raise ValueError(f'FIMPP supports at most 22 event types, got {model_config.num_event_types}')
        super().__init__(model_config)
        del self.layer_type_emb
        options = getattr(model_config, 'fimpp', None)
        self.options = options if isinstance(options, FimppConfig) else FimppConfig(**dict(options or {}))
        self.fim = FIMHawkesNet.from_config(self.options.arch or released_config())
        if self.num_event_types > self.fim.max_num_marks:
            raise ValueError(f'FIMPP backend supports {self.fim.max_num_marks} marks')
        self.fim.requires_grad_(self.options.finetune)
        self._context_step = 0
        self._active_context = None
        self._weights_loaded = self.options.checkpoint is None
        for name in ('context_times', 'context_types', 'context_lengths', '_memory', '_scale'):
            self.register_buffer(name, None, persistent=False)
        self.to(self.device)
        self.train(self.training)
        warnings.warn('FIMPP uses its checkpoint architecture; hidden_size, num_layers and MC integration '
                      'settings do not configure this model.', UserWarning, stacklevel=2)

    def train(self, mode=True):
        changed = self.training != mode
        super().train(mode)
        if hasattr(self, 'fim'):
            if not self.options.finetune:
                self.fim.eval()
            if changed:
                self._memory = self._scale = None
        return self

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # A complete EasyTPP restore already supplies the backend weights.
        if prefix + 'fim.mark_one_hot' in state_dict:
            self._weights_loaded = True
        self._memory = self._scale = None
        return super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def _ensure_weights(self):
        if self._weights_loaded:
            return
        checkpoint = self.options.checkpoint
        path = Path(checkpoint).expanduser()
        if not path.is_file():
            if path.is_absolute() or checkpoint.startswith(('.', '~')) or checkpoint.endswith('.bin'):
                raise FileNotFoundError(f'FIMPP checkpoint not found: {path}')
            try:
                from huggingface_hub import hf_hub_download
            except ImportError as exc:
                raise ImportError('FIMPP Hub weights require huggingface_hub; install it or supply '
                                  'fimpp.checkpoint as a local pytorch_model.bin path') from exc
            path = hf_hub_download(repo_id=checkpoint, filename='pytorch_model.bin',
                                   revision=self.options.revision)
        state = torch.load(path, map_location=next(self.fim.parameters()).device, weights_only=True)
        self.fim.load_state_dict(state, strict=True)
        self._weights_loaded = True
        self._memory = self._scale = None

    def set_context(self, records):
        """Select train records, truncate, and invalidate the lazy context cache.

        ``first`` matches OpenFIM; ``random`` samples without replacement with
        context_seed. Pass ONLY training records, never validation/test records.
        Encoding is deferred until first use so no download happens here.
        """
        if hasattr(records, 'data_dict'):
            records = records.data_dict
        if isinstance(records, dict):
            records = [dict(time_seqs=t, type_seqs=k)
                       for t, k in zip(records['time_seqs'], records['type_seqs'])]
        records = list(records)
        if len(records) < self.options.context_min:
            raise ValueError(f'FIMPP requires at least {self.options.context_min} training context sequences')
        count = min(len(records), self.options.context_size)
        indices = list(range(len(records)))
        if self.options.context_policy == 'random':
            indices = torch.randperm(len(records), generator=torch.Generator().manual_seed(
                self.options.context_seed)).tolist()
        selected = [records[i] for i in indices[:count]]
        device = next(self.fim.parameters()).device
        paths = []
        for row in selected:
            t = torch.as_tensor(row['time_seqs'], dtype=torch.float32, device=device).flatten()
            k = torch.as_tensor(row['type_seqs'], dtype=torch.long, device=device).flatten()
            if t.numel() != k.numel():
                raise ValueError('FIMPP context times/types must have equal lengths')
            valid = k.ne(self.pad_token_id) & k.ge(0)
            t, k = t[valid][:self.options.max_len].clone(), k[valid][:self.options.max_len].clone()
            if t.numel() < 1 or (k >= self.num_event_types).any():
                raise ValueError('FIMPP context contains an empty path or invalid mark')
            if not torch.isfinite(t).all() or (torch.diff(t) < 0).any():
                raise ValueError('FIMPP context times must be finite and nondecreasing')
            paths.append((t - t[0], k))
        length = max(t.numel() for t, _ in paths)
        times = torch.zeros(1, count, length, 1, device=device)
        types = torch.zeros(1, count, length, 1, device=device, dtype=torch.long)
        lengths = torch.tensor([[t.numel() for t, _ in paths]], device=device)
        for i, (t, k) in enumerate(paths):
            times[0, i, :t.numel(), 0] = t
            types[0, i, :k.numel(), 0] = k
        self.context_times, self.context_types, self.context_lengths = times, types, lengths
        self._memory = self._scale = None
        if count < 400:
            warnings.warn('FIMPP pretraining used at least 400 context paths; this context is smaller.',
                          UserWarning, stacklevel=2)
        return self

    prepare_context = set_context

    def _context(self, target_times, target_types):
        if self._active_context is not None:
            return self._active_context
        if self.context_times is None:
            raise RuntimeError('FIMPP requires train context: call model.set_context(train_dataset) before use')
        self._ensure_weights()
        if self.options.finetune and self.training:
            # Compare full available prefixes (including truncated contexts) to
            # exclude targets even when context_max_len is smaller than a target.
            keep = []
            for i, length in enumerate(self.context_lengths[0].tolist()):
                match = False
                for t, k in zip(target_times, target_types):
                    n = int(k.ne(self.pad_token_id).sum())
                    size = min(n, length)
                    if size and torch.equal(k[:size], self.context_types[0, i, :size, 0]) and torch.equal(
                            t[:size] - t[0], self.context_times[0, i, :size, 0]):
                        match = True
                        break
                if not match:
                    keep.append(i)
            if len(keep) < self.options.context_min:
                raise ValueError('FIMPP has insufficient train context after excluding target sequences')
            generator = torch.Generator().manual_seed(self.options.context_seed + self._context_step)
            self._context_step += 1
            permutation = torch.randperm(len(keep), generator=generator).tolist()
            keep = [keep[i] for i in permutation[:self.options.finetune_context_size]]
            context = self.fim.encode_context(self.context_times[:, keep], self.context_types[:, keep],
                                              self.context_lengths[:, keep])
            self._last_training_context = context
            return context
        if self._memory is None:
            with torch.no_grad():
                self._memory, self._scale = self.fim.encode_context(
                    self.context_times, self.context_types, self.context_lengths)
        return self._memory, self._scale

    def _parameters_at_events(self, times, types):
        mask = types.ne(self.pad_token_id)
        lengths = mask.sum(-1)
        expected = torch.arange(types.size(1), device=types.device)[None] < lengths[:, None]
        if not torch.equal(mask, expected):
            raise ValueError('FIMPP intensity inputs must be right padded')
        if (lengths < 1).any():
            raise ValueError('FIMPP targets require a conditioning event')
        memory, scale = self._context(times, types)
        relative_times = times - times[:, :1]
        params = self.fim.decode(relative_times[None, ..., None], types[None, ..., None], lengths[None],
                                 memory, scale, self.num_event_types)
        return tuple(x[0].permute(1, 2, 0) for x in params), scale[0], lengths

    @staticmethod
    def _intensity(params, gap):
        mu, alpha, beta = params
        return mu + (alpha - mu) * torch.exp(-(beta * gap).clamp(max=80))

    @staticmethod
    def _integral(params, gap):
        mu, alpha, beta = params
        # expm1 is stable near zero; clamp the divisor only for underflow.
        transient = -torch.expm1(-(beta * gap).clamp(max=80)) / beta.clamp_min(torch.finfo(beta.dtype).tiny)
        transient = torch.where(beta < 1e-6, gap, transient)
        return (mu * gap + (alpha - mu) * transient).sum(-1)

    def compute_intensities_at_sample_times(self, time_seqs, time_delta_seqs, type_seqs,
                                           sample_dtimes, compute_last_step_only=False, **kwargs):
        """Intensities after each prefix at nonnegative offsets, in input time units.

        This prefix API uses the right limit at offset zero. Arbitrary absolute
        query left limits are available through FIMHawkesNet.evaluate.
        """
        scope = nullcontext() if self.options.finetune else torch.no_grad()
        with scope:
            params, scale, lengths = self._parameters_at_events(time_seqs, type_seqs)
            if compute_last_step_only:
                rows = torch.arange(type_seqs.size(0), device=type_seqs.device)
                index = lengths - 1
                params = tuple(x[rows, index][:, None] for x in params)
                if sample_dtimes.size(1) != 1:
                    sample_dtimes = sample_dtimes[rows, index][:, None]
            gap = sample_dtimes[..., None] / scale
            if (gap < 0).any():
                raise ValueError('FIMPP sample offsets must be nonnegative')
            return self._intensity(tuple(x[:, :, None] for x in params), gap) / scale

    def loglike_loss(self, batch=None, **kwargs):
        times, deltas, types, mask, _ = self.resolve_batch_inputs(batch, kwargs)
        if mask is None:
            mask = types.ne(self.pad_token_id)
        scope = nullcontext() if self.options.finetune else torch.no_grad()
        with scope:
            params, scale, lengths = self._parameters_at_events(times, types)
            valid = mask[:, 1:].bool()
            gaps = torch.where(valid, times[:, 1:] - times[:, :-1], 0) / scale
            if (gaps < 0).any():
                raise ValueError('FIMPP target times must be nondecreasing')
            previous = tuple(x[:, :-1] for x in params)
            intensity = self._intensity(previous, gaps[..., None]) / scale
            marks = types[:, 1:].masked_fill(~valid, 0)
            event_log = intensity.gather(-1, marks[..., None]).squeeze(-1).clamp_min(
                torch.finfo(intensity.dtype).tiny).log()
            inputs = kwargs if batch is None else batch
            if hasattr(inputs, 'get') and (inputs.get('score_mask') is not None
                                           or inputs.get('score_start') is not None):
                score = inputs.get('score_mask')
                if score is not None:
                    score = torch.as_tensor(score, device=times.device).bool()
                    valid = valid & score[:, 1:]
                rows = torch.arange(times.size(0), device=times.device)
                last_times = times[rows, lengths - 1][:, None]
                start = inputs.get('score_start')
                if start is None:
                    # A mask alone starts at the event preceding its suffix;
                    # an empty suffix starts at the last observed event.
                    positions = torch.arange(times.size(1), device=times.device)[None]
                    first = positions.expand_as(times).masked_fill(
                        ~(score & mask.bool()), times.size(1)).min(-1).values
                    anchor = (first - 1).clamp_min(0).minimum(lengths - 1)
                    start = times[rows, anchor][:, None]
                else:
                    start = torch.as_tensor(start, device=times.device, dtype=times.dtype).reshape(-1, 1)
                end = inputs.get('window_end')
                end = last_times if end is None else torch.as_tensor(
                    end, device=times.device, dtype=times.dtype).reshape(-1, 1)
                end = torch.where(torch.isnan(end), last_times, end)
                valid = valid & (times[:, 1:] >= start) & (times[:, 1:] <= end)
                # Integrate every real interval's intersection with the window,
                # independently of whether its terminating event is scored.
                right = torch.cat((times[:, 1:], last_times), dim=1)
                positions = torch.arange(times.size(1), device=times.device)[None]
                right = torch.where(positions == lengths[:, None] - 1, end, right)
                lower = (start - times).clamp_min(0) / scale
                upper = (torch.minimum(right, end) - times).clamp_min(0) / scale
                upper = torch.maximum(upper, lower)
                comp = self._integral(params, upper[..., None]) - self._integral(params, lower[..., None])
                loss = torch.where(mask.bool(), comp, 0).sum() - torch.where(valid, event_log, 0).sum()
                return loss, int(valid.sum().item())
            comp = self._integral(previous, gaps[..., None])
            loss = torch.where(valid, comp - event_log, 0).sum()
            # Window grouping must use the SAME context/scale as the event
            # intervals, including during stochastic-context fine-tuning.
            if self.options.finetune and self.training:
                self._active_context = self._last_training_context
            try:
                loss = loss + self.compute_window_loss(batch, **kwargs)
            finally:
                self._active_context = None
                self._last_training_context = None
            return loss, int(valid.sum().item())

    def _window_compensator(self, times, deltas, types, gaps):
        params, scale, lengths = self._parameters_at_events(times, types)
        rows = torch.arange(types.size(0), device=types.device)
        last = tuple(x[rows, lengths - 1][:, None] for x in params)
        return self._integral(last, gaps[..., None] / scale)
