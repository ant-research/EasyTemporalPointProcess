# Changelog

## Unreleased

### Fixed
- The frequent-types set baseline now excludes the empty BOS set when computing the median
  training group size.

## 0.13.1

A small release: opt-in model selection on a ranking metric, two bug fixes from community contributions, and test and
documentation updates. Without `selection_metric`, training behaves as in 0.13.0.

### Added
- Opt-in model selection via `trainer_config.selection_metric`, using the registered metric direction for
  checkpoints, early stopping, and best-state restoration; defaults to validation log-likelihood (#217, #298).

### Fixed
- Ranking baselines now score the first real event with `prepend_bos` enabled instead of
  indexing the type bigram table with the beginning-of-stream token (#300).
- `HawkesProcess.loglik` preserves finite log intensities for zero-baseline types after long gaps
  where the excitation would underflow to zero (#299).

### Changed
- Tests write missing JSON values as `null`; `datasets` 5.2 rejects `NaN` tokens in JSON files. The data-loading guide
  states that missing values in JSON/JSONL files must be `null` (#297).
- FIM-PP: a test that padded batches give the same intensities as unpadded sequences, and documentation of the
  confirmed difference from the reference closed-form likelihood (#251, #296).

## 0.13.0

Automatic-training controls and agent support. Everything new is opt-in: without the new options, training behaves as
in 0.12.0, except that it no longer loads or evaluates the test split (see Fixed).

### Added
- Opt-in learning-rate schedule (`trainer_config.lr_scheduler`, reduce on plateau of the validation log-likelihood)
  with schedule-aware early stopping and learning-rate history (#276).
- Opt-in divergence guard (`trainer_config.divergence_guard`): on a non-finite loss or gradient, restore the best
  training state and lower the learning rate (#277).
- Opt-in learning-rate probe (`trainer_config.lr_probe`): successive halving over multiples of the learning rate on the
  validation log-likelihood, within an epoch budget (#278).
- Structured run report (`runner.get_run_report()`, optional JSON file via `trainer_config.run_report_path`),
  `easy_tpp.diagnostics.diagnose` for training curves, and training controllers via `train(controllers=[...])` (#282).
- `AGENTS.md` for coding agents and an `llms.txt` index for the documentation (#280).
- Agent skills for training/evaluation and forecasting/queries, with a plugin manifest (#281).
- Optional MCP server: `pip install 'easy-tpp[mcp]'` (MCP SDK 1.x) adds `easytpp-mcp`, exposing data, run, prediction
  and opt-in training tools; read-only by default, test data never exposed, outputs confined to the run directory,
  pickle sources rejected and resource limits enforced (#283, #292).

### Fixed
- Training does not load or evaluate the test split unless `trainer_config.evaluate_test_during_training` is enabled;
  test metrics come from `evaluate(split='test')`. When enabled, the test pass no longer changes the training
  randomness (#275, #292).
- Invalid list values for mapping configuration fields raise a `ValueError` naming the field.

## 0.12.0

FlexTPP models extra per-event fields. Models without fields, and FlexTPP without fields, behave exactly as in 0.11.1.

### Added
- FlexTPP models categorical and continuous event fields declared with `data_specs.event_fields`: per-field
  embeddings and heads, continuous fields standardised with training-split statistics (saved in the checkpoint),
  field-aware generation, forecasts and queries, and a separate time/type likelihood (`loglike_time_type`) that is
  comparable with models without fields (#256, #271).
- Experiment notebook 13, *Model extra per-event fields*: synthetic fields with known distributions and GDELT entity
  ids as fields (#256, #272).

## 0.11.1

Fixes from a code review: FIM-PP time-split likelihood, A-before-B query probabilities, the time scale of restored
checkpoints, collated set-valued histories, IntensityFree conditional sampling in the tail and the event count used
for normalisation; plus a data format for extra per-event fields. Behaviour change: the reported per-event
log-likelihood now counts every valid event (#262), so values can shift slightly where an event's log-intensity was
exactly zero.

### Added
- `data_specs.event_fields`: optional categorical and continuous per-event fields that stay aligned with their events
  through loading, padding, truncation, ties and time splits; no model uses them yet (#256, #268).

### Fixed
- FIM-PP: the scored-suffix likelihood integrates only the scoring window, including explicit window ends and the
  survival time of suffixes without events (#257).
- A-before-B queries: the first-hit mass is integrated exactly per grid cell, so probabilities stay in [0, 1] (#258).
- Restoring a checkpoint also restores the model's time scale, so `forecast()`, queries and speculative sampling use
  original time units (#259).
- `forecast()` and queries accept collated set-valued and structured-group histories with either padding side (#260).
- IntensityFree: conditional wait sampling inverts the mixture log-survival, without a spurious atom at the elapsed
  wait far in the tail (#261).
- Events are counted from the mask of valid targets, not from non-zero log-likelihoods (#262).

## 0.11.0

New models and faster sampling: FIM-PP for zero-shot inference, FlexTPP with a spline-flow time head, TPP-SD
speculative sampling with a transformer encoder for IntensityFree, and count-based baselines for ranking and
set-valued metrics.

### Added
- `FIMPP`: FIM-PP (foundation inference model for point processes, arXiv:2509.24762) as a self-contained
  re-implementation that loads the released weights; zero-shot by default, with context sequences taken from the
  training split automatically; at most 22 event types (#219, #250). Differences from the reference code: #251.
- `FlexTPP`: transformer with a rational-quadratic spline flow on the log inter-event time and a type head
  conditioned on the time (Draxler et al., NeurIPS 2025); exact likelihood, direct sampling for prediction,
  generation and `forecast()` (#252).
- `speculative_sample` / `autoregressive_sample`: TPP-SD speculative sampling (Gong et al., NeurIPS 2025) for
  IntensityFree models; the output distribution equals plain sampling from the target (#253).
- IntensityFree `model_specs.encoder: thp`: an optional causal transformer encoder; `gru` (default) is unchanged
  (#253).
- `trainer_config.report_baselines` also reports count-based baselines for ranking metrics (`train_frequency`,
  `train_conditional`) and set-valued marks (`repeat_previous`, `train_frequent_types`) (#247, #248).

### Changed
- PromptNHP docs: use `selection='last'` on bursty data such as `easytpp/gdelt_stream`; results vary strongly
  between seeds (#249).

## 0.10.1

Stabilisation release: fixes from a code review (AttNHP with structured and set marks, best weights after
training, log-likelihood units with rescaled time, baselines, checkpoint loading, small robustness fixes), an
opt-in RMTPP time input, and last-epoch selection for streaming evaluation. Behaviour changes: `train()` now
ends with the best validation weights; with `rescale_time` the reported log-likelihood is in original time
units; mismatching checkpoints raise instead of loading partly.

### Added
- `model_config.rmtpp_time_input`: RMTPP can feed its RNN the inter-event time (`dtime`) or `log(1 + dtime)`
  instead of the absolute time (`time`, the default and earlier behaviour), which makes it invariant to shifting
  all times (#235).
- `run_stream(..., selection='last')` keeps each task's last-epoch weights instead of the best validation
  epoch (`best_valid`, the default); useful when validation parts are not representative, e.g. on GDELT.

### Fixed
- Robustness (#236): `gpu >= 0` without CUDA or MPS falls back to the CPU with a warning; SAHP's positional
  encoding works beyond 5000 events and rejects odd hidden sizes clearly; IntensityFree with `tie_head` scores
  gaps below 1e-5 exactly; right truncation warns when it drops scored events.
- Restoring a checkpoint maps it to the configured device (GPU checkpoints load on CPU) and raises with the key
  names when it does not match the configured model, instead of silently leaving those weights at their
  initial values (#234).
- `trainer_config.report_baselines` adds the training-split baselines to `evaluate()` with the usual metrics;
  before, it only acted with ranking-only metrics (#233).
- AttNHP with `structured_marks` or `set_marks`: intensities at sample times (the likelihood's integral term,
  thinning, quadrature, `forecast()`, queries and ranking) now use the subject/object and group embeddings like
  the event term; before, they fell back to the flat mark embedding (#230).
- `runner.train()` restores the weights of the best validation epoch at the end of training, so a following
  `evaluate()` scores the selected model, as the saved checkpoint does; `trainer_config.restore_best: false` keeps
  the last epoch (#231).
- With `data_specs.rescale_time`, the reported log-likelihood is in original time units (per event, minus
  `log(time_scale)`), like RMSE and MAE; the value in rescaled units is reported as `loglike_rescaled`. Results
  with rescaling (e.g. the retweet and amazon_text presets) change by this constant (#232).

## 0.10.0

Streaming (continual) learning: PromptNHP, a reimplementation of PromptTPP on NHP, the `easy_tpp.continual` tools to
train on time-window tasks and measure forgetting, calendar-time streams of GDELT and Amazon text reviews on the Hub,
and `time_split` for data with same-time events.

### Added
- Notebook 11 (streaming evaluation with PromptNHP); the PromptNHP page describes its behaviour in a drifting
  stream and the calendar-time Hub streams `easytpp/amazon_text_stream` and `easytpp/gdelt_stream`.
- `PromptNHP` (model id `PromptNHP`): NHP with a retrieval prompt pool, a reimplementation of the prompt mechanism
  of PromptTPP (Xue et al., NeurIPS 2023, arXiv:2310.04993); `model_config.prompt` (pool size, top-N, prompt
  length, key-loss weight, refresh period), `freeze_prompts()` / `unfreeze_prompts()`, and the preset
  `PromptNHP.yaml`. With `pool_size: 0` it equals NHP.
- `easy_tpp.continual`: `make_tasks` cuts event data into consecutive time windows with a chronological 70/10/20
  split per task, and `run_stream` trains on the stream (`prompt`, `finetune`, `pretrained`, `retrain`) and reports
  per-task scores, averages and forgetting.
- Datasets: `easytpp/amazon_text_stream` (10 half-year tasks, 2013-2017) and `easytpp/gdelt_stream` (10 windows of
  about three weeks in 2022) on the Hugging Face Hub, one configuration per task.
- Notebooks: 09 (GDELT and Amazon text reviews) and 10 (probabilistic queries); 06 and 08 show generation and
  forecasting with same-time events and groups. All pin `easy-tpp==0.9.0`.

### Changed
- Model lookup by `model_id` also finds models derived from other models (e.g. `PromptNHP`, a subclass of NHP).

### Fixed
- `time_split` (and `easy_tpp.continual.make_tasks`) accept sequences with same-time events; events at one time
  always fall in the same split (#225).

## 0.9.0

Prediction with simultaneous events and new real-world data: multi-step generation and `forecast()` for set-valued
marks and the IntensityFree tie head, groups of subject-predicate-object events, hitting-time and A-before-B queries,
ranking metrics (MRR, Hits@k, NDCG), the GDELT and Amazon text-review datasets from LAMP on the Hub with presets,
`runner.evaluate(split=...)`, a docs refresh, and fixes (THP `use_ln`, histories with same-time events, memory of
grouped structured events).

### Added
- `runner.evaluate(split=...)`: evaluate on the `valid` (default), `test` or `train` split; the docs state that
  `evaluate()` scores the validation split by default.
- Ranking metrics: `mrr` and `hits_at_{1,3,10}` for event types, `subject_*` / `object_*` versions for
  structured marks (time-aware filtered within groups), and `ndcg_at_{5,10}` for set-valued marks (#211).
- Datasets: GDELT and Amazon text reviews from LAMP (Shi et al., NeurIPS 2023) on the Hugging Face Hub as
  `easytpp/gdelt` and `easytpp/amazon_text`, with data presets `gdelt` and `amazon_text`; their dataset cards
  document the source, conversion and interpretation.
- Groups of structured events: `set_marks` with `structured_marks` scores grouped subject-predicate-object
  data (e.g. daily GDELT events with `tie_policy: group`): pooled structured embeddings, the set head for the
  multiset of predicates, the structured heads for each element's subject and object, and the exact ordering
  term of an unordered group. One-step prediction returns the predicted triples; new metric `set_triple_f1` (#194).
  Multi-step generation and `forecast()` generate groups of triples (#200).
- `model.hitting_probability` and `model.a_before_b_probability`: probability that an event of given types occurs
  within a horizon, and that types A occur before types B, by importance sampling (Boyd et al., AISTATS 2023;
  Chang, Boyd and Smyth, AISTATS 2024 for set-valued marks) or by counting `forecast()` paths (#195);
  IntensityFree with the tie head is queried by direct sampling (#201).
- Set-valued marks: multi-step generation and `forecast()` generate groups. Each event's group is
  predicted (generation) or sampled (forecast, following Chang, Boyd and Smyth, AISTATS 2024) from the set
  distribution at the event time and appended to the history; generation also returns predicted and label group
  counts (#192).
- IntensityFree tie head: `model.tie_probability(batch)` (P(next event at the same time)); multi-step
  generation with IntensityFree's own predictor (the median generates same-time events when P(tie) >= 1/2); and
  `forecast()` by direct sampling from the zero-inflated next-event distribution (#193).

### Fixed
- `set_marks` without `structured_marks` accepts grouped structured data (e.g. the `gdelt` preset with
  `tie_policy: group`): the subjects and objects are ignored with a warning and the groups of event types (or of
  predicates) are modelled (#205).
- `forecast()`, `hitting_probability()` and `a_before_b_probability()` accept histories with same-time events
  (non-decreasing times, as kept by `tie_policy: keep`) for every model, not only with the tie head (#206).
- Groups of structured events: the subject and object heads run on the real elements of the groups only, not on
  padded slots, so GDELT with `tie_policy: group` (groups of up to 100 triples, 2279 entities) fits in memory (#207).
- `model_config.set_marks` is rejected at configuration time for WSMTHP, whose loss does not go through the
  shared likelihood (it previously failed only when training started).
- THP now applies `model_config.use_ln` (a layer norm after each encoder layer, as in SAHP and AttNHP); the setting
  previously had no effect. The default (`false`) is unchanged (#190).

### Changed
- The `amazon_text` preset rescales time (`rescale_time: true`): its times are days up to about 4,400 with long
  gaps, and without rescaling some models' intensities collapse or blow up.
- Documentation brought up to date with 0.8.0 (#186, #187) and the example notebooks made easier to find from the
  README and the docs (#188).

## 0.8.0

Set-valued and multiset marks for simultaneous events, an opt-in beginning-of-stream event, FullyNN
learning event types by default, and fixes: results no longer depend on the padding side, IntensityFree predicts
a window-truncated mean (and its exact median), multi-step generation finds long waits, and `forecast()` handles
waits below the float resolution.

### Added
- Opt-in beginning-of-stream event (`data_specs.prepend_bos`, default off and unchanged when off): the loader
  prepends to every sequence an event at the observation start with the type id `num_event_types + 1`, so the
  first real event is scored by every model. `num_event_types_pad` grows by one, the optional per-sequence
  `window_start` column sets the BOS time (default 0), and data no longer need to start at time 0.
- Set-valued and multiset marks in the models (`model_config.set_marks`, default off and bit-identical when
  off; `set_distribution: count | bernoulli`, `set_pooling: mean | sum`): the embedding of a group is the pooled
  embedding of its elements (`SetMarkEmbedding`), the likelihood of a group event is
  `log lambda(t) + log p(X | t, H)` with exact conditioned-on-non-empty Poisson-count (multiset) or Bernoulli
  (set) terms built from the model's per-type intensities (one hook in `compute_loglikelihood`) and a causal GRU
  head, one-step prediction appends the predicted counts per mark, and the metrics `set_f1`, `set_jaccard` and
  `set_exact`. Not supported by S2P2, IntensityFree and FullyNN; multi-step generation, `forecast()`,
  `score_mask` and sets of structured triples raise `NotImplementedError`.

### Changed
- FullyNN's preset (and the example config) set `proper_marked_intensities: true`, so every event type has its
  own hazard and the model learns marks. With the previous `false` the total intensity was split equally among
  the types: every type had the same intensity, the mark term of the likelihood was the constant `-log K`, and
  type predictions always returned type 0. Training costs one backward pass per event type.

### Fixed
- Multi-step generation searches for the next event with a window that doubles every round (W, 2W, 4W, ...)
  instead of a fixed 21-window horizon, so long or heavy-tailed waits (low rates, poorly scaled time, log-normal
  tails) are found instead of ending the stream; a stream ends only when no event is found within about two
  million windows (a defective next-event distribution, which FullyNN and intensities that decay to zero, such as
  THP's with a negative time slope, can have).
- IntensityFree's one-step time prediction is the window-truncated mean, like the thinning and quadrature
  predictors of the intensity models: the untruncated sample mean of its heavy-tailed log-normal mixture could be
  dominated by a few extreme draws. With `thinning.predict_median` it also returns the exact median of the mixture.
- `forecast()` no longer raises 'made no time progress' when a sampled waiting time is smaller than the float
  spacing at the current time (bursty processes in float32); such events are placed at the next representable time.
- `data_specs.padding_side: left` no longer changes results: every model's `loglike_loss` scored the first real
  event of each left-padded row (and the recurrent/continuous-time models read the leading pads as history). Left-padded
  batches are now shifted to start at position 0 at the entry of `loglike_loss` and
  `predict_one_step_at_every_event` (per-position outputs are shifted back to the caller's layout), so losses and
  predictions equal those of the right-padded batch of the same data. Right-padded and unpadded batches take the
  unchanged code path (#175).

## 0.7.0

New prediction and forecasting tools (quadrature one-step prediction, `forecast()`,
time-based splits, observation-window likelihood), exact multi-step generation,
simultaneous events (tie policies, IntensityFree tie head, grouping), structured
subject–predicate–object events, new metrics, numerical-stability fixes, and
dependency bounds with CI for Python 3.13 and the oldest supported torch.

### Added
- Structured marks in the models (`model_config.structured_marks`, default off and bit-identical when off):
  subject/object embeddings added to the mark embedding of every model (`MarkEmbedding`), a causal GRU
  history encoder with subject and object heads whose negative log-likelihood is added to `loglike_loss`
  (`model.last_loss_parts`), subject/object predictions appended to `predict_one_step_at_every_event`, and the
  metrics `subject_acc`, `object_acc` and `triple_acc`. Keys under `model_config.structured`:
  `factorisation`, `history_encoder`, `history_hidden`, `embed_combine`. Not supported by S2P2; set-valued
  fields raise `NotImplementedError`.
- Per-model notebooks in `notebooks/models/` (training, evaluation, prediction, generation,
  forecasting, model-specific options and checks), linked from the README model table.
- Data format for structured and set-valued events (data only; models still see the flat projection).
  Optional record fields: `type` (alias of `type_event`), `subject`/`predicate`/`object` (an int per event, or
  equally long lists for a set of triples), `type_event` as a list of ints (set/multiset of marks) and `text`.
  New `data_specs` keys `dim_subject`, `dim_object`, `dim_entity` (shared vocabulary), `dim_predicate`,
  `mark_projection` (`type_event` | `predicate`) and `max_set_size`; the padding id of each field is its
  vocabulary size. Batches gain `subject_seqs`/`predicate_seqs`/`object_seqs` ([B, L] or [B, L, M]),
  `type_set_seqs`, `set_mask`, `set_size` and `text` (python lists, never tensorised) only when such fields are
  present; flat data produces identical batches.
- `tie_policy: group`: events with equal timestamps become one event with list-valued fields, keeping
  multiplicities (multiset) in canonical order; `group_tie_statistics` reports group sizes and multiplicities
  (`TPPDataLoader.tie_stats[...]['groups']`). `time_split` slices the new per-event fields.
- `data_config.tie_policy` (`keep` default | `error` | `jitter` | `epsilon` | `group`) with
  `tie_resolution`, `tie_epsilon`, `tie_order` (`original` | `type`) and `tie_seed`: handles simultaneous
  events in every split before tokenization and rescaling. `keep` logs one warning per split with tie
  statistics; per-split statistics are available as `TPPDataLoader.tie_stats`. See `easy_tpp/preprocess/ties.py`.
- `model_config.tie_head` (default `false`, IntensityFree only) with `tie_tolerance`: an optional
  zero-inflated head for `P(tau = 0 | history)`, so exactly simultaneous events are modelled as ties
  (log-likelihood, observation-window survival, one-step prediction, log-time statistics); other
  models reject the key, and `forecast` and `score_mask` likelihoods raise `NotImplementedError` with it.
- `model_config.debug_nonfinite` (default `false`): registers forward hooks that
  raise `FloatingPointError` naming the first module (qualified name, input and
  output shapes) whose output contains NaN or inf; no hooks and no overhead when off.
- `tests/test_numerical_stability.py`: extreme gaps and scaled-up weights per model.
- Experiment notebooks 03 (synthetic data against the exact likelihood), 04 (trapezoid
  versus Monte Carlo likelihood integration), 05 (one-step predictors, multi-step
  generation, `model.forecast` and time-based splits) and 06 (simultaneous events: tie
  policies and the IntensityFree tie head on simulated data).
- `trainer_config.early_stopping_unit` (`validations` default, or `epochs`)
  selects whether `early_stopping_patience` counts validations or epochs since
  the last improvement.
- `mae` and `medae` next-interval metrics (original time units, same scored positions as
  `rmse`) and `trainer_config.report_baselines`, which adds training-split mean/median
  interval and most-frequent-type baselines under `baselines` in the evaluation result.
- `BaseModel.forecast` and `ForecastResult` provide survival-conditioned
  time-point forecasts, marked sample paths, occurrence probabilities, count
  and waiting-time quantiles, original-unit outputs, and seeded sampling.
- `easy_tpp.preprocess.time_split` preserves entity history and scores disjoint
  time suffixes using `score_mask` and `score_start`, including exact split
  boundaries for the compensator, loading, padding, rescaling and metrics.
- Opt-in deterministic quadrature for one-step intensity-based prediction,
  with a window-truncated mean, integrated type probabilities and an optional
  median; prediction disables autograd and recursive generation continues to
  use thinning.
- Optional per-sequence `window_end` data and `model_config.loglike_window:
  observation` include survival through the end of observation, with simulation
  export, time rescaling, and model coverage. Right truncation caps explicit
  observation ends at the last retained event; left truncation preserves them.
  IntensityFree computes survival in log space, preserving extreme-tail penalties.

### Changed
- Packaged model presets set `thinning.num_sample: 20` so one-step time
  predictions average several draws instead of a single random sample; the
  schema default is unchanged.
- Runtime dependencies now have lower bounds (`torch>=2.0`, `numpy>=1.23`, `datasets>=2.14`, `omegaconf>=2.3`); CI adds Python 3.13 and a job on the oldest supported versions.

### Fixed
- `ScaledSoftplus` no longer returns inf or NaN when `beta * x` or `exp(log_beta)`
  overflows (identical values otherwise); the non-event term of the shared
  log-likelihood is masked with `where`, so an overflowed padded step cannot
  produce `inf * 0 = NaN`; WSM-THP uses `expm1` for `1 - exp(-integral)`.
- Multi-step generation no longer appends a fake event at the thinning window
  end for censored draws (no event in the window): censored streams are
  continued from the window end with the history unchanged, so generated waits
  are exact, strictly positive and strictly increasing, and the sample-weighted
  mean no longer mixes boundary values with accepted times. If no event is found
  within `max_censor_rounds + 1` windows (a defective next-event distribution,
  e.g. FullyNN with a saturated hazard) the stream is terminated: its current and
  remaining steps are NaN times with pad types, one `RuntimeWarning` is issued,
  and the `rmse`/`acc` metrics skip those steps. Multi-step and one-step
  prediction now share the same window, `max(dt * dtime_max, dt + dtime_max)`.
- Forward multi-step prediction supports histories shorter than the generation
  horizon, right-aligning real observed labels with leading NaN time labels and
  padding type labels only for missing events; longer histories retain their labels.
- One-step evaluation scores only adjacent real events, making RMSE and type
  accuracy independent of padding side for both thinning and quadrature.

## 0.6.0

Training and sampling robustness, fixes to ODETPP and S2P2, and a redesigned
documentation site. ANHN is removed, so this is a minor release.

### Breaking changes
- ANHN (attentive neural Hawkes network) is removed. A config with
  `model_id: ANHN` raises an error naming supported alternatives (#138).

### Fixed
- ODETPP scores events and computes its integral and thinning with the same
  ODE discretisation, so its next-event density integrates to one (#143).
- S2P2 prediction memory grows linearly with the number of sample times, and
  several numerical hazards are fixed (#140).
- A non-finite training loss raises an error naming the model, epoch and
  batch instead of silently using up the early-stopping patience (#144).
- Prediction skips padded positions in thinning, for left and right padding
  (#145).

### Changed
- Thinning uses a log-spaced bound grid by default (`thinning.bound_grid:
  log`), which keeps sampling efficient on long prediction windows;
  `bound_grid: linear` reproduces the previous grid exactly (#145).
- The ODETPP preset trains stably: learning rate 1e-3, shuffled batches,
  bounded (tanh) dynamics and an RK4 step count that grows with the interval
  length. Configs without these options keep the previous behaviour and
  checkpoints load unchanged (#146).
- Early-stopping patience counts validations, not epochs; this is now
  documented and the stopping message reports both (#144).

### Added
- Optional gradient clipping: `trainer_config.grad_clip_norm` (off by default),
  with the epoch's maximum pre-clip gradient norm reported as
  `grad_norm_max` (#144).
- Property tests for time scaling, gradients and event accounting across all
  models (#139).
- Redesigned documentation site with technical details per model, a user
  manual and the API reference; old page URLs redirect (#141, #142).

## 0.5.1

Fixes from a review of 0.5.0.

### Fixed
- Custom metrics registered with `MetricsHelper.register` are computed during
  validation again; prediction runs whenever a registered metric is
  configured (#136).
- Thinning no longer fails with mixed precision when every proposal falls
  outside the window, and `thinning.max_iterations` can be set in the config
  (#134).
- Presets run on CPU-only machines (three selected CUDA) (#135).
- With `data_format` omitted, the reader follows the resolved data source, so
  directory sources work; URLs ending in `.json`/`.jsonl` load again (#135).
- HPO configs resolve interpolations over the full config (#135).
- The self-correcting simulator avoids overflow for very large rates (#135).

### Changed
- Presets share one training budget: 100 epochs with early stopping after 10
  validations without improvement (new `trainer_config.early_stopping_patience`,
  off by default). ANHN has a full preset (#135).
- Docs: thinning is exact when the per-segment bounds dominate the intensity;
  for general neural intensities the grid-derived bounds are an approximation
  (#134).
- The experiment notebooks pin `easy-tpp==0.5.1`.

## 0.5.0

Faster and more reliable next-event prediction, validated configs with
ready-made presets, and more flexible data loading.

### Changed
- Thinning uses a piecewise-constant intensity bound over the prediction
  window and draws proposals across segments in one pass. RMTPP prediction no
  longer hangs, and models need about one sampling pass per interval
  (validation of ITHP, AttNHP and ANHN is about 4-6x faster) (#125, #130).
- `thinning.num_samples_boundary` is a lower bound: the bound grid uses at
  least 21 points (default 21). `max_iterations` (default 10000) raises a
  clear error instead of looping forever (#125).
- Validation runs next-event prediction only when `rmse` or `acc` is in
  `trainer_config.metrics` (#128).
- Routine runner and config messages are logged at INFO instead of CRITICAL,
  so they can be silenced without hiding errors (#132).
- Unknown config keys raise a `FutureWarning` with a suggestion; they become
  errors in 0.6.0. Values are type-checked and coerced where possible (#126).

### Added
- Typed config schemas, packaged presets for the five Hub datasets and all 12
  models, and `Config.preset(model, dataset, overrides=...)` with dict or
  dotlist overrides (#126).
- `data_config.source` (`auto`, `hub`, `json`, `jsonl`, `pkl`); local paths
  are resolved before Hub ids, and `.jsonl` files and split directories are
  accepted (#124).
- `easy_tpp.simulation`: Poisson, multivariate Hawkes and self-correcting
  processes with exact simulation and log-likelihoods, writing splits that
  `TPPDataLoader` reads directly (#131).
- Experiment notebooks in `notebooks/experiments/`: dataset validation and
  model checks for all 12 models (#123, #129).

### Fixed
- NHP and ODETPP no longer crash on single-event histories (#122, thanks
  @chenyangsu).
- Removed the unused `mc_num_sample_per_step` key from the example config
  (#126).
- A test failed on torch 2.8 because of mask indexing (#127).

## 0.4.0

A correctness release. A code review found likelihood, sampling and
prediction bugs in several models; they are fixed here, each with
regression tests, and a shared contract test suite now runs on every model.

### Breaking changes
- Python 3.10 or newer is required (3.9 is end-of-life).
- `Runner.evaluate()`, and `Runner.run()` in evaluation mode, return the
  metrics dict instead of the RMSE value (#101).
- Multi-step prediction returns `[batch, num_step_gen]` arrays; the copied
  last observed event is no longer included (#100).
- IntensityFree's mark head no longer has an output for the PAD token, so
  checkpoints saved by 0.3.x do not load (#107).
- FullyNN's likelihood subtracts H(0) from the integral. Set
  `model_specs.subtract_zero_hazard: false` for the previous behaviour (#96).
- With `use_mc_samples: true` the log-likelihood integral uses random sample
  times, so values vary between runs unless seeded (#108).
- Optuna is an optional extra: `pip install 'easy_tpp[hpo]'` (#109).

### Fixed
- ANHN: the likelihood no longer sees future events, and prediction no
  longer crashes (#93).
- AttNHP: one-step prediction no longer treats time offsets as absolute
  timestamps (#94).
- FullyNN: the shipped config no longer crashes (#95), and prediction works
  under `no_grad` (#103).
- iTHP: multi-step prediction no longer crashes, and events are counted
  correctly (#92).
- ODETPP: parameter gradients are correct when time steps differ within a
  batch (#97).
- Thinning sampler: the intensity bound covers the sampled window, samples
  are independent, and a bound violation triggers a retry (#98).
- ScaledSoftplus no longer has a flat, zero-gradient region (#99).
- S2P2: no NaN with `complex_values: false` (#105).
- Generation runs in eval mode without gradients (#103).
- Config: `get`/`pop` defaults, saving and reloading, and `copy()` keep every
  field. `dropout` is accepted as an alias of `dropout_rate` (#102).
- Tokenizer: masks respect left padding, and truncation shortens padded
  length (#104).
- HPO: trials use their own data loaders, so a tuned batch size takes
  effect (#109). Fixed crashes in `OptunaTuner` (#91).
- Evaluation and generation from a checkpoint no longer need the training
  set; IntensityFree statistics and `time_scale` are saved with the
  checkpoint (#110).

### Added
- Interpretable Transformer Hawkes Process (iTHP) (#88).
- Model contract tests for all 12 models, plus data pipeline and end-to-end
  runner tests (#119).
- CI tests Python 3.10–3.12, and builds and tests the installed wheel
  before every PyPI upload (#112, #117).
- README and Sphinx docs updated for the current API (#113).
