"""Typed defaults and transitional validation for public config objects."""
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from difflib import get_close_matches
from typing import Any, Dict, List, Optional
import warnings
import math

from omegaconf import OmegaConf
from omegaconf.errors import OmegaConfBaseException


@dataclass
class BaseConfig:
    stage: Optional[str] = None
    backend: Optional[str] = None
    dataset_id: Optional[str] = None
    runner_id: Optional[str] = None
    model_id: Optional[str] = None
    exp_id: Optional[str] = None
    base_dir: Optional[str] = None
    specs: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DataSpecs:
    num_event_types: Optional[int] = None
    pad_token_id: Optional[int] = None
    padding_side: Optional[str] = None
    truncation_side: Optional[str] = None
    padding_strategy: Optional[str] = None
    truncation_strategy: Optional[str] = None
    max_len: Optional[int] = None
    num_event_types_pad: Optional[int] = None
    model_input_names: Optional[List[str]] = None
    rescale_time: bool = False
    time_scale: Optional[float] = None
    prepend_bos: bool = False  # prepend a beginning-of-stream event (id num_event_types + 1) to every sequence
    # structured / set-valued events; the padding id of each field is its vocabulary size
    dim_subject: Optional[int] = None
    dim_object: Optional[int] = None
    dim_entity: Optional[int] = None  # shared subject/object vocabulary
    dim_predicate: Optional[int] = None
    mark_projection: str = 'type_event'  # type_event | predicate: field behind the flat type_seqs
    max_set_size: Optional[int] = None  # larger sets are truncated (one warning per split)
    # Ordered generic attributes, independent of structured marks and models.
    event_fields: Optional[List[Dict[str, Any]]] = None

    def __post_init__(self):
        from easy_tpp.preprocess.event_fields import validate_event_fields
        validate_event_fields(self.event_fields)
        from easy_tpp.preprocess.bos import validate_bos_specs
        from easy_tpp.preprocess.structured import validate_structured_specs
        validate_bos_specs(self.prepend_bos, self.num_event_types, self.pad_token_id, self.truncation_side)
        validate_structured_specs(self.dim_subject, self.dim_object, self.dim_entity, self.dim_predicate,
                                  self.mark_projection, self.max_set_size)


@dataclass
class DataConfig:
    train_dir: Optional[str] = None
    valid_dir: Optional[str] = None
    test_dir: Optional[str] = None
    data_format: Optional[str] = None
    source: str = 'auto'  # auto | hub | json | jsonl | pkl
    data_specs: DataSpecs = field(default_factory=DataSpecs)
    specs: Optional[DataSpecs] = None  # public constructor alias
    tie_policy: str = 'keep'  # keep | error | jitter | epsilon | group
    tie_resolution: Optional[float] = None  # jitter window; required for jitter
    tie_epsilon: Optional[float] = None  # spacing for epsilon; required for epsilon
    tie_order: str = 'original'  # original | type
    tie_seed: int = 0

    def __post_init__(self):
        from easy_tpp.preprocess.ties import validate_tie_options
        validate_tie_options(self.tie_policy, self.tie_resolution, self.tie_epsilon,
                             self.tie_order, self.tie_seed)


def plateau_options(options):
    """Validate and fill defaults for the opt-in plateau scheduler."""
    prefix = 'trainer_config.lr_scheduler'
    if not isinstance(options, Mapping):
        raise ValueError(f'{prefix} must be a mapping')
    defaults = dict(name='plateau', factor=0.3, patience=5, threshold=1.e-3,
                    threshold_mode='abs', min_lr=1.e-6)
    unknown = set(options) - set(defaults)
    if unknown:
        raise ValueError(f'{prefix}: unknown keys {sorted(unknown)}')
    values = {**defaults, **options}
    if values['name'] != 'plateau':
        raise ValueError(f"{prefix}.name must be 'plateau'")
    for key, condition, description in (
            ('factor', lambda v: 0 < v < 1, 'must be > 0 and < 1'),
            ('patience', lambda v: isinstance(v, int) and not isinstance(v, bool) and v >= 0,
             'must be a non-negative integer'),
            ('threshold', lambda v: v >= 0, 'must be >= 0'),
            ('min_lr', lambda v: v >= 0, 'must be >= 0')):
        try:
            valid = condition(values[key])
        except TypeError:
            valid = False
        if not valid:
            raise ValueError(f'{prefix}.{key} {description}')
    if values['threshold_mode'] not in ('abs', 'rel'):
        raise ValueError(f"{prefix}.threshold_mode must be 'abs' or 'rel'")
    return values


def divergence_options(options):
    """Validate and fill defaults for the opt-in divergence guard."""
    prefix = 'trainer_config.divergence_guard'
    if not isinstance(options, Mapping):
        raise ValueError(f'{prefix} must be a mapping')
    defaults = dict(max_retries=3, lr_factor=0.3)
    unknown = set(options) - set(defaults)
    if unknown:
        raise ValueError(f'{prefix}: unknown keys {sorted(unknown)}')
    values = {**defaults, **options}
    retries = values['max_retries']
    if not isinstance(retries, int) or isinstance(retries, bool) or retries < 0:
        raise ValueError(f'{prefix}.max_retries must be a non-negative integer')
    try:
        valid = 0 < values['lr_factor'] < 1
    except TypeError:
        valid = False
    if not valid:
        raise ValueError(f'{prefix}.lr_factor must be > 0 and < 1')
    return values


def lr_probe_options(options):
    """Validate the opt-in probe and compute its full candidate-epoch budget."""
    prefix = 'trainer_config.lr_probe'
    if not isinstance(options, Mapping):
        raise ValueError(f'{prefix} must be a mapping')
    defaults = dict(multipliers=[1.0, 3.0, 10.0], rungs=[3, 9], keep_fraction=0.5,
                    max_probe_epochs=None)
    if set(options) - set(defaults):
        raise ValueError(f'{prefix}: unknown keys {sorted(set(options) - set(defaults))}')
    values = {**defaults, **options}
    multipliers, rungs = values['multipliers'], values['rungs']
    if (not isinstance(multipliers, list) or not multipliers
            or any(isinstance(v, bool) or not isinstance(v, (int, float))
                   or not math.isfinite(v) or v <= 0 for v in multipliers)
            or 1.0 not in multipliers):
        raise ValueError(f'{prefix}.multipliers must be a list of positive finite numbers containing 1.0')
    if (not isinstance(rungs, list) or not rungs
            or any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in rungs)
            or any(a >= b for a, b in zip(rungs, rungs[1:]))):
        raise ValueError(f'{prefix}.rungs must be a strictly increasing list of positive integers')
    fraction = values['keep_fraction']
    if (isinstance(fraction, bool) or not isinstance(fraction, (int, float))
            or not 0 < fraction < 1):
        raise ValueError(f'{prefix}.keep_fraction must be > 0 and < 1')
    if 'max_probe_epochs' not in options:
        count, previous, budget = len(multipliers), 0, 0
        for target in rungs:
            budget += count * (target - previous)
            count, previous = max(1, math.ceil(fraction * count)), target
        values['max_probe_epochs'] = budget
    budget = values['max_probe_epochs']
    if isinstance(budget, bool) or not isinstance(budget, int) or budget <= 0:
        raise ValueError(f'{prefix}.max_probe_epochs must be a positive integer')
    return values


@dataclass
class TrainerConfig:
    """Training options; early stopping patience counts validations, not epochs."""

    seed: int = 9899
    gpu: int = -1
    batch_size: int = 256
    max_epoch: int = 10
    early_stopping_patience: Optional[int] = None
    early_stopping_unit: str = 'validations'  # validations | epochs
    shuffle: bool = False
    optimizer: str = 'adam'
    learning_rate: float = 1.e-3
    lr_scheduler: Optional[Dict[str, Any]] = None
    divergence_guard: Optional[Dict[str, Any]] = None
    lr_probe: Optional[Dict[str, Any]] = None
    run_report_path: Optional[str] = None
    early_stopping_lr_grace: int = 5  # validations after an actual LR reduction
    grad_clip_norm: Optional[float] = None
    valid_freq: int = 1
    use_tfb: bool = False
    metrics: Optional[List[str]] = field(default_factory=lambda: ['acc', 'rmse'])
    selection_metric: str = 'loglike'
    report_baselines: bool = False  # add training-split baselines to evaluation output
    evaluate_test_during_training: bool = False  # opt in to test metrics at each validation
    restore_best: bool = True  # after train(), keep the weights of the best validation epoch (False: last epoch)

    def __post_init__(self):
        if not isinstance(self.selection_metric, str):
            raise ValueError('trainer_config.selection_metric must be a string')
        if self.selection_metric != 'loglike' and self.selection_metric not in (self.metrics or []):
            raise ValueError(f'trainer_config.selection_metric {self.selection_metric!r} must also appear in '
                             'trainer_config.metrics')
        if self.lr_probe is not None:
            lr_probe_options(self.lr_probe)
        if self.divergence_guard is not None:
            divergence_options(self.divergence_guard)
        if self.early_stopping_unit not in ('validations', 'epochs'):
            raise ValueError("trainer_config.early_stopping_unit must be 'validations' or 'epochs', "
                             f"got {self.early_stopping_unit!r}")
        if self.grad_clip_norm is not None and not self.grad_clip_norm > 0:
            raise ValueError('trainer_config.grad_clip_norm must be None or > 0')
        if self.lr_scheduler is not None:
            plateau_options(self.lr_scheduler)
            if (not isinstance(self.early_stopping_lr_grace, int)
                    or isinstance(self.early_stopping_lr_grace, bool)
                    or self.early_stopping_lr_grace < 0):
                raise ValueError('trainer_config.early_stopping_lr_grace must be a non-negative integer')


@dataclass
class ThinningConfig:
    num_seq: int = 10
    num_sample: int = 1
    num_exp: int = 500
    look_ahead_time: float = 10
    patience_counter: int = 5
    max_iterations: int = 10000
    over_sample_rate: float = 5
    num_samples_boundary: int = 21
    dtime_max: float = 5
    num_step_gen: int = 1
    bound_grid: str = 'log'  # linear | log; default changed in 0.6.0
    one_step_predictor: str = 'thinning'  # thinning | quadrature
    quadrature_points: int = 128  # positive grid points, plus zero
    predict_median: bool = False

    def __post_init__(self):
        if self.one_step_predictor not in ('thinning', 'quadrature'):
            raise ValueError("model_config.thinning.one_step_predictor must be 'thinning' or 'quadrature'")
        if self.quadrature_points < 2:
            raise ValueError('model_config.thinning.quadrature_points must be at least 2')


@dataclass
class StructuredConfig:
    """model_config.structured: heads and embeddings of structured marks (#155).

    The vocabulary sizes and shared_entity are filled from data_specs by the runner;
    set them by hand only when building a model directly.
    """
    factorisation: str = 'pso'  # predicate (the flat mark) first, then subject, then object
    history_encoder: str = 'gru'
    history_hidden: Optional[int] = None  # default: model_config.hidden_size
    embed_combine: str = 'concat'  # concat (learned merge, default) | sum
    num_subjects: Optional[int] = None
    num_objects: Optional[int] = None
    num_predicates: Optional[int] = None
    shared_entity: bool = False

    def __post_init__(self):
        if self.factorisation != 'pso':
            raise ValueError("model_config.structured.factorisation must be 'pso'")
        if self.history_encoder != 'gru':
            raise ValueError("model_config.structured.history_encoder must be 'gru'")
        if self.embed_combine not in ('sum', 'concat'):
            raise ValueError("model_config.structured.embed_combine must be 'sum' or 'concat'")
        if self.history_hidden is not None and self.history_hidden < 1:
            raise ValueError('model_config.structured.history_hidden must be a positive integer')


@dataclass
class PromptConfig:
    """model_config.prompt: retrieval prompt pool of PromptNHP (PromptTPP, Xue et al., NeurIPS 2023).

    pool_size=0 (or enabled=False) turns the prompts off: the model is then exactly NHP.
    """
    enabled: bool = True
    pool_size: int = 10  # M: number of (key, prompt) pairs
    top_n: int = 4  # N: prompts retrieved per event
    prompt_length: int = 10  # Lp: rows of one prompt (even; the two halves become prompt keys and values)
    key_loss_weight: float = 0.1  # alpha
    refresh_every: int = 2  # C: epochs between updates of prompts and keys in a stream (easy_tpp.continual)
    time_emb_size: Optional[int] = None  # D2, width of the temporal prompt; default model_config.time_emb_size

    def __post_init__(self):
        if self.pool_size < 0:
            raise ValueError('model_config.prompt.pool_size must be non-negative')
        if self.pool_size > 0:
            if self.top_n < 1:
                raise ValueError('model_config.prompt.top_n must be a positive integer')
            if self.prompt_length < 2 or self.prompt_length % 2:
                raise ValueError('model_config.prompt.prompt_length must be a positive even integer')
        if not self.key_loss_weight >= 0:
            raise ValueError('model_config.prompt.key_loss_weight must be a non-negative number')
        if self.refresh_every < 1:
            raise ValueError('model_config.prompt.refresh_every must be a positive integer')
        if self.time_emb_size is not None and self.time_emb_size < 1:
            raise ValueError('model_config.prompt.time_emb_size must be a positive integer')


@dataclass
class FimppConfig:
    """Self-contained FIM-PP inference and training-split context options."""
    checkpoint: Optional[str] = 'FIM4Science/fim-pp'
    revision: str = '9b43be14fc922bb389c873bf242fa9dd642662a5'
    finetune: bool = False
    context_size: int = 2000
    context_min: int = 2
    max_len: int = 100  # first events retained in each context path
    context_policy: str = 'first'
    context_seed: int = 0
    finetune_context_size: int = 256
    arch: Optional[Dict[str, Any]] = None  # checkpoint=None: offline random architecture

    def __post_init__(self):
        if self.context_min < 2 or self.context_size < self.context_min:
            raise ValueError('model_config.fimpp.context_size must be >= context_min >= 2')
        if self.max_len < 2:
            raise ValueError('model_config.fimpp.max_len must be >= 2')
        if self.context_policy not in ('first', 'random'):
            raise ValueError("model_config.fimpp.context_policy must be 'first' or 'random'")
        if self.finetune_context_size < self.context_min:
            raise ValueError('model_config.fimpp.finetune_context_size must be >= context_min')


@dataclass
class FlexTPPConfig:
    """Scalar-token FlexTPP, event times and discrete types."""
    dim_k: Optional[int] = None
    dim_ff: int = 256
    non_linearity: str = 'GELU'
    normalize: bool = True
    num_bins: int = 10
    param_net_hidden_layers: int = 1
    param_net_hidden_factor: int = 2
    log_epsilon: float = 1e-5
    max_positions: Optional[int] = None
    mark_prediction: str = 'predicted_time'
    num_mark_samples: int = 32
    score_first_event: bool = False
    field_weights: Optional[Dict[str, float]] = None
    position_mode: str = 'absolute'

    def __post_init__(self):
        if self.position_mode not in ('absolute', 'event'):
            raise ValueError('model_config.flextpp.position_mode must be absolute or event')
        if self.field_weights is not None:
            import math
            if not isinstance(self.field_weights, dict) or any(
                    isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0
                    for v in self.field_weights.values()):
                raise ValueError('model_config.flextpp.field_weights must be a dict of finite nonnegative weights')
        if self.mark_prediction not in ('predicted_time', 'marginal', 'true_time'):
            raise ValueError('model_config.flextpp.mark_prediction must be predicted_time, marginal or true_time')
        if not 2 <= self.num_bins < 60:
            raise ValueError('model_config.flextpp.num_bins must be between 2 and 59')
        if self.log_epsilon <= 0 or self.num_mark_samples < 1 or self.dim_ff < 1:
            raise ValueError('model_config.flextpp requires positive epsilon, sample count and dim_ff')
        if self.param_net_hidden_layers < 0 or self.param_net_hidden_factor < 1:
            raise ValueError('model_config.flextpp requires nonnegative hidden layers and positive hidden factor')
        if self.max_positions is not None and self.max_positions < 2:
            raise ValueError('model_config.flextpp.max_positions must be at least 2')


@dataclass
class ModelConfig:
    rnn_type: str = 'LSTM'
    hidden_size: int = 32
    time_emb_size: int = 16
    num_layers: int = 2
    num_heads: int = 2
    sharing_param_layer: bool = False
    use_mc_samples: bool = True
    loglike_window: str = 'last_event'  # last_event | observation
    loss_integral_num_sample_per_step: int = 20
    dropout_rate: float = 0.0
    dropout: Optional[float] = None
    use_ln: bool = False
    thinning: Optional[ThinningConfig] = None
    training: Optional[bool] = False
    is_training: Optional[bool] = None
    num_event_types_pad: Optional[int] = None
    num_event_types: Optional[int] = None
    event_pad_index: Optional[int] = None
    pad_token_id: Optional[int] = None
    model_id: Optional[str] = None
    pretrained_model_dir: Optional[str] = None
    gpu: int = -1
    seed: Optional[int] = None
    model_specs: Optional[Dict[str, Any]] = field(default_factory=dict)
    max_len: Optional[int] = None
    event_fields: Optional[List[Dict[str, Any]]] = None
    mean_log_inter_time: Optional[float] = None
    std_log_inter_time: Optional[float] = None
    time_scale: Optional[float] = None
    debug_nonfinite: bool = False  # forward hooks raise FloatingPointError at the first NaN/inf module
    tie_head: bool = False  # IntensityFree only: zero-inflated head for P(tau = 0 | history)
    tie_tolerance: float = 0.0  # inter-event times <= tie_tolerance count as ties when tie_head is on
    structured_marks: bool = False  # subject/predicate/object heads and embeddings (see model_config.structured)
    structured: Optional[StructuredConfig] = None
    flextpp: Optional[FlexTPPConfig] = None
    fimpp: Optional[FimppConfig] = None
    prompt: Optional[PromptConfig] = None  # PromptNHP only: retrieval prompt pool
    set_marks: bool = False  # events are groups of flat marks (data tie_policy: group); see model_config.set_distribution
    set_distribution: str = 'count'  # count (multiset, Poisson counts) | bernoulli (set, no repeated marks)
    set_pooling: str = 'mean'  # embedding of a group: mean | sum of its element embeddings
    rmtpp_time_input: str = 'time'  # RMTPP only: RNN time input time (absolute, default) | dtime | log_dtime

    def __post_init__(self):
        from easy_tpp.preprocess.event_fields import validate_event_fields
        validate_event_fields(self.event_fields)
        if self.set_distribution not in ('count', 'bernoulli'):
            raise ValueError("model_config.set_distribution must be 'count' or 'bernoulli'")
        if self.set_pooling not in ('mean', 'sum'):
            raise ValueError("model_config.set_pooling must be 'mean' or 'sum'")
        if self.set_marks and self.model_id in ('S2P2', 'IntensityFree', 'FullyNN', 'WSMTHP'):
            raise ValueError(f'model_config.set_marks is not supported by {self.model_id}')
        if self.rmtpp_time_input not in ('time', 'dtime', 'log_dtime'):
            raise ValueError("model_config.rmtpp_time_input must be 'time', 'dtime' or 'log_dtime'")
        if self.loglike_window not in ('last_event', 'observation'):
            raise ValueError("model_config.loglike_window must be 'last_event' or 'observation'")
        if not self.tie_tolerance >= 0:
            raise ValueError('model_config.tie_tolerance must be a non-negative number')
        if self.tie_head and self.model_id not in (None, 'IntensityFree'):
            raise ValueError(f"model_config.tie_head is only supported by IntensityFree, not {self.model_id!r}")
        if self.model_id in ('PromptNHP', 'FlexTPP'):
            for name in ('structured_marks', 'set_marks'):
                if getattr(self, name):
                    raise ValueError(f'model_config.{name} is not supported by {self.model_id}')
        if self.structured_marks and self.model_id == 'S2P2':
            raise ValueError('model_config.structured_marks is not supported by S2P2 (it has no mark embedding)')


@dataclass
class HPOConfig:
    framework_id: str = 'optuna'
    storage_uri: Optional[str] = None
    is_continuous: bool = True
    num_trials: int = 50
    num_jobs: int = 1


def validate(schema, values, section):
    """Warn and ignore unknown keys; coerce known values using OmegaConf.

    Nested sections are validated here too, so errors always carry their full
    public path. Free dictionaries (specs/model_specs) remain unrestricted.
    """
    if values is not None and not isinstance(values, Mapping):
        raise ValueError(f'Invalid value for {section}: expected a mapping, got {type(values).__name__}')
    values = {} if values is None else dict(values)
    nested = {DataConfig: {'data_specs': DataSpecs, 'specs': DataSpecs},
              ModelConfig: {'thinning': ThinningConfig, 'structured': StructuredConfig, 'prompt': PromptConfig, 'fimpp': FimppConfig, 'flextpp': FlexTPPConfig}}.get(schema, {})
    known = {item.name for item in fields(schema)}
    result = OmegaConf.structured(schema)
    for key, value in values.items():
        if key not in known:
            matches = get_close_matches(key, known, n=1, cutoff=0.5)
            suggestion = f"; did you mean '{matches[0]}'?" if matches else ''
            warnings.warn(
                f"Unknown key '{section}.{key}'{suggestion}. Unknown keys will become errors in a future release.",
                FutureWarning, stacklevel=3)
            continue
        if key in nested and value is not None:
            value = validate(nested[key], value, f'{section}.{key}')
        if schema is TrainerConfig and key == 'selection_metric' and not isinstance(value, str):
            raise ValueError('trainer_config.selection_metric must be a string')
        try:
            result = OmegaConf.merge(result, {key: value})
        except (OmegaConfBaseException, TypeError) as exc:
            raise ValueError(f'Invalid value for {section}.{key}: {exc}') from exc
    validated = OmegaConf.to_container(result, resolve=True)
    if schema in (TrainerConfig, ThinningConfig, StructuredConfig, PromptConfig, FimppConfig, FlexTPPConfig, ModelConfig, DataConfig, DataSpecs):
        schema(**validated)
    return validated
