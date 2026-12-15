---
name: easytpp-forecast-query
description: Use when forecasting future EasyTPP event paths or estimating hitting and A-before-B probabilities from a trained checkpoint and one observed history, with uncertainty in original time units.
---

1. Read [prediction and query semantics](../../docs/source/user_manual/prediction.rst)
   and [AGENTS.md](../../AGENTS.md#correctness-pitfalls). Install EasyTPP in the active
   environment. Restore the matching architecture, data settings, training scale and
   checkpoint sidecars using an eval preset. Prefer the training skill's
   `OUT/checkpoint_config.json` to avoid losing architecture overrides. The JSON recipe is:

   ```json
   {
     "model": "NHP",
     "dataset": "taxi",
     "pretrained_model_dir": "/absolute/path/to/models/saved_model",
     "overrides": {"model_config": {"hidden_size": 64}}
   }
   ```

   `overrides` is a nested mapping accepted by `Config.preset`; put matching local
   `data_config` and any other training overrides there. Paths are relative to the
   current working directory; absolute paths make the recipe portable across working
   directories. The script also accepts `--model NHP --dataset taxi --checkpoint FILE`
   for unchanged preset architectures. It restores weights without evaluating a split.
2. Validate `--history`: an inline JSON object or a JSON file containing nonempty,
   equally sized `times` and `types` arrays. Times must be finite, nonnegative,
   non-decreasing and **strictly before `t0`**; ties are allowed as documented.
   Use original time units even if training rescaled time. Check zero-based mark IDs,
   positive finite horizon and positive path count. The first event conditions the
   model; condition on survival from the last event to `t0`, without inserting a
   synthetic event there. Preserve grouped marks and any required `field_NAME` values.
3. Choose the question and run the script:

   ```sh
   python skills/easytpp-forecast-query/scripts/forecast_query.py \
     --checkpoint-config runs/selection/checkpoint_config.json \
     --history '{"times":[0.0,1.2,2.5],"types":[0,1,0]}' \
     --t0 4 --horizon 3 --num-paths 1000 --seed 42 --query hitting --types 0
   ```

   - `hitting --types 0 1`: probability of any target occurrence in the horizon,
     allowing intervening events of other types.
   - `a_before_b --types-a 0 --types-b 1`: probability that the first event touching
     either set touches A and not B. Sets must be nonempty and disjoint. A group
     touching both ends the race without A winning; no hit in the horizon is no win.
   - `forecast`: future sample paths, occurrence probabilities, expected counts,
     intensity curve and 0.1/0.5/0.9 count and waiting-time quantiles per type.
4. Check model capabilities before interpreting output. Queries on groups of
   structured events (`set_marks` plus `structured_marks`) are unsupported; their
   forecasts are supported. A thinning configuration and compatible marked
   intensity/hazard or direct sampler are required; respect capability errors.
   WSMTHP with survival requires an explicit `max_observed_time`.
   Set marks exclude FullyNN, IntensityFree, WSMTHP, S2P2, PromptNHP, FIMPP and FlexTPP;
   ITHP also excludes fixed-grid set scoring. Structured marks exclude S2P2,
   PromptNHP, FIMPP and FlexTPP. Only FlexTPP supports declared event fields and only
   IntensityFree supports `tie_head`. See [capabilities](../../docs/source/technical/models/index.rst).
5. Report probability together with `std_error`, `num_paths`, `method`, seed,
   horizon and original time unit. The default importance queries use numerical
   integration; standard errors measure Monte Carlo sampling error, excluding
   integration error and model uncertainty. One path gives undefined error (JSON
   null); use multiple paths and increase the count to check stability. A normal
   approximation `p ± 1.96 * std_error`, clipped to [0,1], is only approximate and
   can be unreliable for rare events or very small samples.
   Forecast quantiles describe predictive spread, not confidence intervals on
   estimated means. JSON string `"Infinity"` means a wait quantile is censored beyond
   the horizon; increase the horizon to resolve it. Output grids and path times are
   absolute; waiting quantiles are measured from `t0`, all in original units.
   Intensity is per original unit, conditional on no additional events, rather than
   averaged over future paths. Keep count/group multiplicities and distinguish a
   probability from an expected count.
