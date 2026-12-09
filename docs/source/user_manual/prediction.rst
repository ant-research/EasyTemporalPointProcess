Prediction and generation
=========================

Next-event prediction
---------------------

Evaluation computes predictions when a configured metric requires them.
Intensity-based models default to :doc:`/technical/thinning_algo` to sample
the next inter-event time and derive a mark prediction. IntensityFree samples
its inter-event-time distribution directly and predicts the window-truncated
mean of the sampled waits (the same estimand as the other models, see below);
with ``thinning.predict_median: true`` it also returns its exact mixture
median, with no quadrature needed. Enable
``rmse`` and ``acc`` in ``trainer_config.metrics``; see :doc:`evaluation`
for checkpoint and test-split loading.

Choosing the one-step predictor
--------------------------------

Set ``model_config.thinning.one_step_predictor`` to ``thinning`` (the default)
or ``quadrature``. Quadrature evaluates intensities on a deterministic time
grid and integrates the survival function, without drawing random samples:

.. code-block:: yaml

   model_config:
     thinning:
       one_step_predictor: quadrature
       quadrature_points: 128
       predict_median: false
       dtime_max: 5

Both paths use the same per-position window
``W = max(previous_interval * dtime_max, previous_interval + dtime_max)``.
The time estimand is the mean of ``min(next_interval, W)``, including the
probability of surviving to the window end. It is not the mean conditional
on observing an event inside the window, nor the unrestricted waiting-time
mean. Comparisons with labels beyond the window therefore retain truncation
effects under either predictor.

Quadrature uses ``quadrature_points`` positive grid points (default 128,
minimum 2) plus zero. The grid follows the thinning log-grid transform
``W * expm1(6*u) / expm1(6)`` for equally spaced ``u`` in ``[0, 1]``,
including both endpoints, regardless of ``thinning.bound_grid``. Cumulative
trapezoids integrate the total intensity to obtain the cumulative hazard
``H(t)``; survival is ``S(t) = exp(-H(t))``. A second trapezoid integration
computes ``integral_0^W S(t) dt`` for the mean. Padded prediction positions
are zero and never reach the intensity API.

Thinning estimates this same time mean with ``num_sample`` random draws.
A single draw (``num_sample: 1``) is one sample from the predictive
distribution, so RMSE then includes the predictive variance as well as the
error of the mean. The packaged model presets therefore use
``thinning.num_sample: 20``, which averages 20 draws per position; the schema
default is unchanged, so configs that set ``num_sample`` themselves (or none)
keep their behaviour. The trade-off is cost: the thinning samples and
intensity queries scale with ``num_sample`` (proposal chunking by ``num_exp``
bounds memory per query, but peak memory and time still grow), and the same
sampler runs at every validation epoch, so lower ``num_sample`` or increase
``valid_freq`` if validation is slow. For a deterministic, noise-free
estimate of the same mean, use the quadrature predictor described here
instead of raising ``num_sample`` further.
With sufficiently fine quadrature and valid thinning bounds, differences
in time means reflect Monte Carlo noise. Finite quadrature also introduces
integration error: increase ``quadrature_points`` to check convergence,
especially for rapidly changing intensities or long windows. Quadrature
evaluates ``quadrature_points + 1`` times per real history position in chunks
of at most ``min(num_exp, 64)``; its cost is fixed by the grid rather than
the number of accepted proposals. More grid points increase computation;
chunking bounds intensity-query memory. Use evaluation mode for deterministic
model intensities, as the runner does.

For type prediction, quadrature integrates each marked density
``lambda_k(t) * S(t)`` and normalises by ``1 - S(W)``. ``acc`` uses the type
with the largest resulting probability, conditional on an event before
``W``. If the event probability is at most machine epsilon, it uses the
largest intensity at ``W``. The default thinning path also assigns types to
draws censored at ``W``; consequently type predictions can differ when the
survival probability at the window end is appreciable.

The model method normally returns ``(mean, type)``. With
``thinning.predict_median: true``, quadrature additionally returns
``(mean, type, median)``. The median is the first survival crossing of 0.5,
interpolated in cumulative hazard within its grid segment, or ``W`` when
there is no crossing. ``rmse`` always uses the first output, the truncated
mean, which minimises squared error for the truncated waiting time. The
median minimises absolute error for that waiting time. Custom metrics receive
the extra median as ``predictions[2]``; both time outputs are restored to
the original time units by the runner. For example, register a median-based
MAE and include ``median_mae`` in ``trainer_config.metrics``:

.. code-block:: python

   import numpy as np
   from easy_tpp.utils import MetricsHelper

   @MetricsHelper.register("median_mae", MetricsHelper.MINIMIZE)
   def median_mae(predictions, labels, **kwargs):
       errors = np.abs(predictions[2] - labels[0])
       return errors[kwargs["seq_mask"]].mean()

Custom time metrics using ``predictions[0]`` continue to score the mean.
``predict_median`` adds a third output with quadrature and with IntensityFree;
the default thinning predictor does not return a median. IntensityFree keeps
its own distribution-based one-step predictor and ignores the other quadrature
options (``quadrature_points``); its median is the exact median of the
log-normal mixture (computed by bisection on the mixture CDF) clipped to the
window ``W``. With ``tie_head: true`` the median is 0 when the tie probability
is at least one half. Recursive multi-step generation continues to use thinning
for all models, including when one-step quadrature is selected.

See the notebook: `Predict the next event and forecast ahead <https://github.com/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/05_prediction_forecasting.ipynb>`__ (`Colab <https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/05_prediction_forecasting.ipynb>`__).

Recursive generation
--------------------

Use ``stage="gen"`` and supply a compatible checkpoint. Keep its sidecar
files so saved time scales and IntensityFree statistics can be restored.
Generation recursively appends sampled events to the observed history:

.. code-block:: python

   from easy_tpp.config_factory import Config
   from easy_tpp.runner import Runner

   config = Config.preset(
       "NHP", "taxi", stage="gen",
       overrides={"model_config": {
           "pretrained_model_dir": "./checkpoints/<run-id>/models/saved_model",
           "thinning": {"num_step_gen": 5},
       }},
   )
   Runner.build_from_config(config).run()

The standard runner writes the generated output to ``pred.pkl`` in the
working directory.

``thinning.num_step_gen`` sets the horizon; generated arrays have shape
``[batch, num_step_gen]`` and exclude the last observed event. Generation
uses evaluation mode without parameter gradients. IntensityFree uses its
distribution-derived hazard for recursive thinning.

Each step samples the next wait with the shared window
``W = max(dt * dtime_max, dt + dtime_max)``, where ``dt`` is the last
inter-event time, the same window as one-step prediction. A draw that finds no
event in ``W`` is censored. The sampler does not return the boundary for it.
It continues the draw from ``W`` with the history unchanged and a window that
doubles each round (``W``, ``2W``, ``4W``, ...), until an event is found, so
every generated wait is a true next-event wait. A stream ends only when no
event is found within about two million windows (the class attribute ``BaseModel.max_censor_rounds``,
default 20). Such a stream is reported as terminated: its current and
remaining steps have NaN times and the pad type, and one ``RuntimeWarning``
gives the count and the searched horizon. ``rmse`` and ``acc`` skip these
steps; ``mae`` and ``medae`` ignore NaN. Models whose next-event distribution
puts mass at infinity can end streams this way: FullyNN with a saturated
cumulative hazard, and intensities that decay to zero, such as THP with a
negative time slope. Consult the thinning page for grid-bound limitations.
With ``set_marks`` and grouped data (``tie_policy: group``) every generated event is a
group: its time and representative type as above, its elements from the set
head at the predicted time, and the group is appended to the history before the
next step. ``predict_multi_step_since_last_event`` then also returns predicted
and label group counts, each ``[batch_size, num_step_gen, num_event_types]``.
IntensityFree with ``tie_head`` generates with its own predictor instead of
thinning: each step's wait is the window-truncated mean, or with
``thinning.predict_median: true`` the exact median, which is 0 (an event at the
same time as the previous one) when P(tie) >= 1/2; the step, zero waits
included, is appended to the history. ``model.tie_probability(batch)`` returns
P(next event at the same time) after every event, e.g. the probability that
the next event in daily data falls on the same day.

See :doc:`notebooks` for a walkthrough of multi-step generation and
:doc:`simulation` for known-process simulation with analytic likelihoods.
See the notebook: `Predict the next event and forecast ahead <https://github.com/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/05_prediction_forecasting.ipynb>`__ (`Colab <https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/05_prediction_forecasting.ipynb>`__).

Forecasting from a time point
------------------------------

``BaseModel.forecast(history, t0, horizon, num_paths=100,
quantiles=(0.1, 0.5, 0.9), grid=None, *, generator=None, seed=None)``
forecasts one sequence from an arbitrary time point. Build a runner from an
evaluation preset to restore a trained model; the model is ``runner.model``:

.. code-block:: python

   from easy_tpp.config_factory import Config
   from easy_tpp.runner import Runner

   config = Config.preset(
       "NHP", "taxi", stage="eval",
       overrides={"model_config": {
           "pretrained_model_dir": "./checkpoints/<run-id>/models/saved_model",
       }},
   )
   model = Runner.build_from_config(config).model

   forecast = model.forecast(
       {"times": [0., 1.2, 2.5], "types": [0, 1, 0]},
       t0=4., horizon=3., num_paths=1000, seed=42,
   )
   probability = forecast.event_probability  # [number of types]
   counts = forecast.expected_count           # [number of types]
   median_counts = forecast.count_quantiles[1]

History is a nonempty mapping with ``times`` and ``types`` vectors, an
EasyTPP record (``time_since_start`` and ``type_event``), or a single-row
batch using the usual model input names. Padding is removed from batches.
Times must increase strictly and precede ``t0``; type IDs start at zero.
The first event serves as the conditioning anchor. Dictionary inputs set its
inter-event interval to zero. Empty-history models are not assumed.
Records and batches preserve their supplied inter-event intervals.

Every input, including a batch, uses original time units. When training used
``rescale_time``, restore ``model_config.time_scale`` with the checkpoint;
forecast divides inputs by this scale and restores all output times. Intensity
is divided by the scale to give rate per original time unit. A loader batch
that was already rescaled must first have its times restored to original units.

The model conditions on survival from the final observed event to ``t0``.
Thinning begins at ``t0``, but intensity queries use elapsed times measured
from the final event. It does not insert a fictitious event or reset the
elapsed time at ``t0``. Each accepted time gets a sampled categorical mark
and is appended to its path before further sampling. A draw censored at the
horizon ends the path without creating an event. Sampling continues through
the horizon, independently of ``thinning.num_step_gen`` and ``num_sample``.
The existing thinning grid and envelope limitations still apply.
Times are accumulated in the model's float precision. A positive waiting time
smaller than the float spacing at the current absolute time (for example in a
burst, or with large absolute times in float32) is placed at the next
representable time so paths stay strictly increasing. When typical waits are
comparable to that spacing, rescale or shift time (``rescale_time``) to keep
forecasts accurate.

``ForecastResult`` (exported from ``easy_tpp.model``) contains tensors on the
model device, in event-type order:

* ``grid``: absolute timestamps, shape ``[G]``. The default is 101 equally
  spaced points; a custom grid must increase from ``t0`` to ``t0+horizon``.
* ``intensity``: shape ``[G, K]``, conditional on the observed history and no
  additional events. This is a conditional curve, not an average over future
  paths. IntensityFree returns ``None`` and uses its distribution-derived
  hazard internally for sampling.
* ``event_probability`` and ``expected_count``: shape ``[K]``, respectively
  the fraction of paths with at least one event of each type and mean counts.
* ``count_quantiles``: shape ``[Q, K]``, inverse empirical CDF of path counts.
* ``time_to_next_event_quantiles``: shape ``[Q, K]``, waiting time from
  ``t0`` to the first future occurrence of each type, including intervening
  events of other types. ``time_to_next_event_quantiles_overall`` has shape
  ``[Q]`` and describes the first event of any type.
* ``sample_paths``: list of ``num_paths`` pairs ``(times, types)`` containing
  only simulated events strictly inside the horizon, with absolute times.
* ``quantiles``: the requested quantile levels in their supplied order.

Next-event waits beyond the horizon are right censored and represented by
positive infinity when computing the inverse empirical CDF; quantiles are
unconditional, not conditional on an event occurring inside the horizon.
Increase the horizon to resolve an infinite quantile. More paths reduce
sampling uncertainty in all path summaries. In particular, occurrence
probabilities come from full paths, so repeated events and intervening marks
are included.

Pass either ``seed`` or a ``torch.Generator`` on the model device for
repeatability with the same model and device. Forecast uses evaluation mode,
disables parameter gradients, restores the previous training mode, and
preserves global random states. An explicit generator advances its state.
Models without thinning generation support raise ``NotImplementedError``
with the missing capability named. With ``set_marks``
each sampled event is a group, as in Chang, Boyd and Smyth (AISTATS 2024): the
time is drawn by thinning the total intensity, then the group from the set
distribution at that time, and the group is appended to the path. A history may
give a list of types per event (``{'times': [...], 'types': [[0, 2], [1], ...]}``)
or a grouped batch. Sample-path marks are lists of types, and counts and
first-occurrence times count every element of a group. IntensityFree with
``tie_head`` samples its paths directly from its next-event distribution
(thinning cannot sample the point mass at a zero wait): the first wait is
conditioned on no event before ``t0``, later waits are a same-time event with
probability P(tie) or a draw from the continuous part. A path stops after 10,000 consecutive same-time events
with a ``RuntimeWarning``.
For every model the history may contain same-time events (non-decreasing
times, as kept by ``tie_policy: keep``); sampled events come strictly after it.
WSMTHP with ``model_specs.with_survival: true`` additionally requires an
explicit ``model_specs.max_observed_time``; a partial history cannot determine
its survival horizon.

Hitting-time and "A before B" queries
-------------------------------------

Two queries answer "will an event of these types happen, and which first?" for one history, in
original units, conditional on no event between the last history event and ``t0``:

.. code-block:: python

   # P(an event of type 3 or 5 occurs in (t0, t0 + horizon])
   result = model.hitting_probability(history, t0=10.0, horizon=7.0, types=[3, 5], num_paths=1000, seed=0)
   result.probability, result.std_error

   # P(the first event of type 3 or 5 comes before any event of type 1)
   model.a_before_b_probability(history, 10.0, 7.0, types_a=[3, 5], types_b=[1], seed=0)

The default ``method='importance'`` follows Boyd, Chang, Mandt and Smyth (AISTATS 2023,
`arXiv:2211.08499 <https://arxiv.org/abs/2211.08499>`__): paths are sampled from a proposal in which
the queried types never occur, and each path contributes ``exp(-int lambda_A)`` (hitting) or the
integral of the rate of the first A event against the survival of A and B ("A before B"). The
estimators are unbiased and need far fewer paths than counting events on sampled paths, which
``method='naive'`` does with ``forecast()``. Integrals use the trapezoid rule with ``num_nodes``
(default 64) nodes per inter-event segment. The result holds the probability, its Monte Carlo
standard error and the number of paths.

With ``set_marks`` an event hits A when its group contains a type of A, following Chang, Boyd and
Smyth (AISTATS 2024): the rate is ``lambda(t) (1 - P(no element in A | t))`` under the set
distribution, and proposal groups are drawn conditioned on avoiding the queried types. In "A before
B" a group containing types of both A and B ends the race without A winning. IntensityFree with
``tie_head`` (same-time events) is queried by direct sampling: waits come from the model, ties
included, types only from the types not queried, and each path is weighted by the product over its
events of ``1 - P(queried type | history)``; this is exact because the type of an event is
independent of its wait given the history. Queries are not implemented for groups of structured
events.

See the notebook: `Ask probabilistic questions about the future <https://github.com/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/10_probabilistic_queries.ipynb>`__ (`Colab <https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/10_probabilistic_queries.ipynb>`__).

See the notebook: `Predict the next event and forecast ahead <https://github.com/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/05_prediction_forecasting.ipynb>`__ (`Colab <https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/05_prediction_forecasting.ipynb>`__).
