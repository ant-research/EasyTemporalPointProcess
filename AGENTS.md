# Working on EasyTPP

## What EasyTPP is

EasyTPP is a Python toolkit for neural temporal point processes built on PyTorch.
It provides shared configuration, data loading, training, evaluation, prediction,
forecasting and probabilistic queries across multiple model implementations.
It also includes known-process simulation and optional Optuna hyperparameter
optimization. Preserve the shared contracts while respecting each model's
objective, numerical integration method and supported event representations.

## Repository layout

- Use `easy_tpp/config_factory/` for public config objects, schemas and presets.
- Read `easy_tpp/config_factory/schema.py` for typed defaults and validation.
- Keep packaged YAML presets in `easy_tpp/configs/`.
- Use `easy_tpp/preprocess/` for loading, tokenization, collation and splitting.
- Use `easy_tpp/model/` for models, shared likelihoods and sampling.
- Read `easy_tpp/model/basemodel.py` before changing shared model contracts.
- Read `easy_tpp/model/forecast.py` and `easy_tpp/model/queries.py` for inference.
- Use `easy_tpp/runner/` for orchestration, checkpointing and reported metrics.
- Read `easy_tpp/runner/tpp_runner.py` for training and evaluation behavior.
- Use `easy_tpp/simulation/` for NumPy process simulators and record export.
- Use `easy_tpp/hpo/` for optional Optuna search integration.
- Use `tests/` for regression, contract and integration tests.
- Reuse the small local fixtures in `tests/conftest.py`.
- Use `docs/` for Sphinx documentation; edit sources in `docs/source/`.
- Use `examples/` for scripts and example experiment configurations.
- Use `notebooks/` for walkthroughs; experiments live in `notebooks/experiments/`.

## Setup and running tests

Work from the repository root in an isolated Python environment.
Use Python 3.10 or newer; CI tests Python 3.10 through 3.13.
Use PyTorch 2.0 or newer, as specified in `requirements.txt`.
Read `setup.py` for packaging and extras; this checkout uses setuptools.
Read `setup.cfg` for packaged YAML data.

Install the source checkout:

```sh
pip install -e .
```

Install the optional HPO extra when working on search:

```sh
pip install -e '.[hpo]'
```

Match the dependency installation in `.github/workflows/tests.yaml`:

```sh
python -m pip install --upgrade pip
pip install -r requirements.txt pytest optuna
```

Use the CI test command for a complete check:

```sh
python -m pytest tests/ -q
```

The full suite is long; run the relevant focused tests during development.
For example, use this offline documentation-contract check:

```sh
python -m pytest tests/test_agents_md.py -q
```

A GPU is optional. Use `trainer_config.gpu=-1` for CPU runs.
Keep regression tests small, deterministic and independent of Hub downloads.
Read `.github/actions/package-check/action.yml` for installed-wheel checks.
Do not confuse editable-source coverage with packaged-preset coverage.

Install documentation dependencies using `requirements-doc.txt`.
Read `.github/workflows/docs.yaml` for the docs environment, including Pandoc.
Its HTML build command is:

```sh
sphinx-build -b html --keep-going docs/source docs/build/html
```

## Data format

Read `docs/source/user_manual/data_loading.rst` before modifying data handling.
Represent each JSON sequence as one record with four core columns:

```python
record = {
    "time_since_start": [0.0, 1.2, 2.5],
    "time_since_last_event": [0.0, 1.2, 1.3],
    "type_event": [0, 1, 0],
    "dim_process": 2,
}
```

Keep the three event arrays aligned and equally sized.
Use zero-based type IDs; let `dim_process` count unpadded event types.
Set `data_specs.num_event_types` and `data_specs.pad_token_id` consistently.
Support local JSON arrays, JSON lines and the documented legacy pickle format.
Legacy pickle stores a split containing lists of event dictionaries plus the
top-level process dimension; do not substitute the JSON record structure.

Use Hugging Face Hub dataset identifiers in the split paths for Hub loading.
The Taxi preset uses the easytpp organization's taxi dataset.
Hub loading maps the internal dev split to validation.
Keep explicit local sources local; preserve source selection and error messages.

Declare optional ordered attributes through `data_specs.event_fields`.
Each declaration has `name` and `kind`; categorical fields also need `num_classes`.
Use categorical or continuous kinds and keep values aligned through every transform.
Read `easy_tpp/preprocess/event_fields.py` for validation and missing values.
Do not assume every model consumes the fields merely because the loader carries them.

## Typical workflows

### Training controls (opt-in)

Enable `trainer_config.lr_scheduler`, `trainer_config.divergence_guard` and
`trainer_config.lr_probe` explicitly; all are off by default.
Set `trainer_config.run_report_path` to save reports; file output is off by default.
Inspect `runner.get_run_report()` and diagnose it with easy_tpp.diagnostics.diagnose.
Import it with `from easy_tpp.diagnostics import diagnose`.
Pass controllers through `train(controllers=[...])`; none run by default.
Use validation data only for control and model-selection decisions.
Read `docs/source/user_manual/training.rst` for controls and diagnostics.

### MCP server (optional)

Install with `pip install 'easy-tpp[mcp]'` for mcp 1.x support.
Start the server with the `easytpp-mcp` console script.
Select comma-separated groups through `EASYTPP_MCP_TOOLS`.
Keep `data`, `runs` and `predict` as the defaults; enable `train` explicitly.
Read `docs/source/user_manual/mcp.rst` for setup and tool limits.

Agent skills in [skills/](skills/README.md) provide portable instructions and CLI
helpers for validation-based training/evaluation and checkpoint-based forecasts
and probability queries. Read the SKILL.md file of the relevant skill before using its script.

Start with a packaged model/dataset pair and explicit overrides.
Use nested dictionaries or dotlist strings accepted by `Config.preset`.
Read `docs/source/user_manual/configuration.rst` for config composition.
Read `docs/source/user_manual/training.rst` for the training pipeline.

```python
from easy_tpp.config_factory import Config
from easy_tpp.runner import Runner

config = Config.preset("NHP", "taxi", overrides={
    "trainer_config": {"max_epoch": 1, "gpu": -1},
})
runner = Runner.build_from_config(config)
runner.train()
validation = runner.evaluate(split="valid")
```

Training never touches the test split by default; `trainer_config.evaluate_test_during_training` opts in (avoid for model selection), and test metrics come from `evaluate(split='test')` at the end.
Select models and hyperparameters using validation only.
Keep `trainer_config.restore_best` enabled to restore the best validation weights.
Evaluate the test split once at the end, using the matching preset and checkpoint:

```python
eval_config = Config.preset("NHP", "taxi", stage="eval", overrides={
    "trainer_config": {"gpu": -1},
    "model_config": {"pretrained_model_dir": runner.get_model_dir()},
})
evaluator = Runner.build_from_config(eval_config)
test_metrics = evaluator.evaluate(split="test")
```

Read `docs/source/user_manual/evaluation.rst` for metrics and checkpoint loading.
Keep checkpoint sidecar files with the model for restored scales and statistics.
Use `model_config.pretrained_model_dir` with compatible architecture and data settings.

Forecast or query one nonempty history using the restored model:

```python
model = evaluator.model
history = {"times": [0.0, 1.2, 2.5], "types": [0, 1, 0]}
future = model.forecast(history, t0=4.0, horizon=3.0, num_paths=100, seed=42)
hit = model.hitting_probability(
    history, t0=4.0, horizon=3.0, types=[0], num_paths=100, seed=42)
race = model.a_before_b_probability(
    history, t0=4.0, horizon=3.0, types_a=[0], types_b=[1], seed=42)
```

Read `docs/source/user_manual/prediction.rst` for result fields and restrictions.
Use original time units for forecast and query inputs, including batch inputs.
Condition on survival to the forecast origin; do not insert a synthetic event there.
Keep the two type sets in an A-before-B query disjoint.
Do not query groups of structured events; that combination is unsupported.

Generate known-process data with the simulation API:

```python
from easy_tpp.simulation import HawkesProcess

process = HawkesProcess(
    mu=[0.5, 0.8], alpha=[[0.2, 0.1], [0.1, 0.3]], beta=1.5)
sequences = process.simulate(t_end=100.0, num_sequences=10, rng=42)
records = process.to_records(sequences)
```

Read `docs/source/user_manual/simulation.rst` before comparing analytic likelihoods.
Keep Hawkes branching-matrix spectral radius below one.
Simulation scores from empty history; model likelihoods condition on an anchor.

## Correctness pitfalls

- Respect `data_specs.rescale_time`: divide times by a single training-derived scale.
  Use `data_specs.time_scale` for an explicit divisor; otherwise average training
  gaps excluding the first entry of each sequence.
  Preserve the resolved `model_config.time_scale` and checkpoint statistics.
  Report time metrics in original units. Reported `loglike` is per scored event,
  with densities in original time units: subtract log of the scale from
  `loglike_rescaled`.
- Treat the first real event as a conditioning anchor, not a scored target.
  Preserve that convention through padding, truncation and scored suffixes.
  Keep `score_mask`, `score_start` and `window_end` aligned with their events.
- Respect simultaneous events and the data config's `tie_policy`.
  Preserve keep, error, jitter, epsilon and group behavior and their validation.
  Grouping preserves multiplicity and makes marks list-valued.
  Do not silently jitter times or turn multisets into sets.
- Check class attributes before enabling optional model features.
  `supports_set_marks` excludes FullyNN, IntensityFree, WSMTHP, S2P2,
  PromptNHP, FIMPP and FlexTPP. ITHP also rejects set scoring with fixed-grid integration.
  `supports_structured_marks` excludes S2P2, PromptNHP, FIMPP and FlexTPP.
  Only FlexTPP has `supports_event_fields=True`; other models reject declared fields.
  Only IntensityFree supports `model_config.tie_head`.
  Check `model_config.set_marks` and `model_config.structured_marks` together:
  grouped structured forecasts are supported, but their queries are not.
- Preserve observation-window semantics in `model_config.loglike_window`.
  An observation window includes survival after the last event; a last-event window does not.
  Compare likelihoods only with matching scored events, windows and time units.

## Contribution conventions

Add a focused regression test with every fix; reuse local synthetic data.
Keep public imports, signatures, config defaults and checkpoint behavior backwards compatible.
Update schemas and validation alongside new configuration options.
Update packaged presets in `easy_tpp/configs/` when their behavior changes.
Document user-visible additions and fixes under `## Unreleased` in `CHANGELOG.md`.
Update the relevant user-manual page listed above when changing behavior.
Update `docs/source/technical/models/index.rst` and individual model pages for capabilities.
Update `docs/source/api/` for public API documentation changes.
Keep runnable examples and notebooks consistent with the public API.
