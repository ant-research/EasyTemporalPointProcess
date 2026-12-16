---
name: easytpp-train-evaluate
description: Use when training, selecting, or evaluating an EasyTPP model on a packaged dataset or local JSON splits, with validation early stopping and an explicitly requested final held-out test.
---

1. Read [AGENTS.md](../../AGENTS.md) and inspect the data using the
   [data contract](../../docs/source/user_manual/data_loading.rst). Count sequences,
   events and eligible scored events per split; identify empty/one-event sequences,
   missing types, ties, zero/negative/nonfinite gaps and observation ends. Check aligned
   arrays, consistent `dim_process`, zero-based types and `pad_token_id = num_event_types`.
   Confirm the actual time unit and that gaps agree with absolute times. Keep splits
   disjoint; choose models and hyperparameters using validation only.
2. Choose a [preset](../../docs/source/user_manual/configuration.rst) matching the
   model and dataset. For local JSON arrays or JSON lines, provide `--train`, `--valid`
   and `--num-event-types`; `--test` is optional. The script uses the taxi preset as
   a template in local mode and replaces its paths and type vocabulary. Install the
   checkout (`pip install -e .`) before invoking either script, including plugin copies.
   For large gaps, consider `data_config.data_specs.rescale_time=true`: divide every
   split by one training-derived mean gap excluding each sequence's first entry, or
   supply `data_config.data_specs.time_scale` explicitly. Never fit scales on test.
3. Run from the repository root (or use the script's absolute path):

   ```sh
   python skills/easytpp-train-evaluate/scripts/train_evaluate.py \
     --model NHP --train data/train.json --valid data/dev.json \
     --num-event-types 2 --out runs/selection --gpu -1 --max-epoch 20 --seed 42 \
     --overrides trainer_config.early_stopping_patience=3 data_config.data_specs.rescale_time=true
   ```

   For a hosted preset, replace the local arguments with `--dataset taxi`.
   `--overrides` accepts dotlist tokens, a quoted JSON dotlist array, or a nested
   JSON object such as `'{"model_config":{"hidden_size":32}}'`.
   Explicit CLI options take precedence. The script requires
   positive early-stopping patience, forces `restore_best=true`, and removes the test
   path before constructing the training runner. See [training](../../docs/source/user_manual/training.rst).
4. Inspect `OUT/report.json` and stderr logs before accepting a model. Check finite
   validation `loglike`, positive `num_events`, the resolved configuration and scale,
   and `best_epoch` (zero-based). This epoch comes from the runner's log, since there
   is no documented getter; if null, inspect the saved log. `loglike` is per scored
   event with density in original time units: `loglike_rescaled - log(time_scale)`.
   RMSE uses original units. Undefined metrics serialize as null. Keep the checkpoint
   **file** named by `checkpoint_dir` and all its sidecars. See
   [evaluation](../../docs/source/user_manual/evaluation.rst).
5. Only after validation selection, score held-out test once. To run a full, fixed
   final experiment, repeat the chosen command with a new output directory,
   `--test data/test.json` (local mode) and `--final-test`. This retrains the frozen
   configuration and uses a separate eval-stage runner on its best saved checkpoint;
   test is never evaluated during training. To test the already selected checkpoint
   without retraining, read `OUT/checkpoint_config.json`, pass its model/dataset and
   overrides to `Config.preset(..., stage="eval")`, build `Runner`, and call
   `evaluate(split="test")` once. Supply the local test path in the recipe if absent.
   Do not use test results to choose another model. The report has `test_metrics`
   only when `--final-test` was supplied.

Keep these [correctness pitfalls](../../AGENTS.md#correctness-pitfalls) in view:

- The first event is a conditioning anchor; preserve `score_mask`, `score_start`,
  `window_end`, padding and truncation alignment. Simulation likelihoods start with
  empty history, so align conditioning before comparisons ([simulation](../../docs/source/user_manual/simulation.rst)).
- Preserve ties and multiplicity; choose `keep`, `error`, `jitter`, `epsilon` or
  `group` deliberately. Grouping makes marks list-valued; do not deduplicate.
- Check class capabilities: set marks exclude FullyNN, IntensityFree, WSMTHP,
  S2P2, PromptNHP, FIMPP and FlexTPP; ITHP also rejects set scoring with fixed-grid
  integration. Structured marks exclude S2P2, PromptNHP, FIMPP and FlexTPP.
  Only FlexTPP consumes declared event fields; only IntensityFree supports `tie_head`.
  See [model capabilities](../../docs/source/technical/models/index.rst).
- Match `loglike_window`: `observation` includes survival after the last event;
  `last_event` does not. Compare matching scored events, windows and units. Preserve
  training scales, statistics and sidecars. Grouped structured forecasts work but
  their probability queries do not ([prediction](../../docs/source/user_manual/prediction.rst)).
