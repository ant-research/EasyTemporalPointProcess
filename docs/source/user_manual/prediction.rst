Prediction and generation
=========================

Next-event prediction
---------------------

Evaluation computes predictions when a configured metric requires them.
Intensity-based models default to :doc:`/technical/thinning_algo` to sample
the next inter-event time and derive a mark prediction. IntensityFree samples
its inter-event-time distribution directly for one-step prediction. Enable
``rmse`` and ``acc`` in ``trainer_config.metrics``; see :doc:`evaluation`
for checkpoint and test-split loading.

Choosing the one-step predictor
------------------------------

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
``predict_median`` only adds an output with quadrature. IntensityFree keeps
its own distribution-based one-step predictor and ignores these quadrature
options. Recursive multi-step generation continues to use thinning for all
models, including when one-step quadrature is selected.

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
uses evaluation mode without parameter gradients. The sampler has a finite
window and can return its boundary when no event is accepted; consult the
thinning page for censoring and grid-bound limitations. IntensityFree uses
its distribution-derived hazard for recursive thinning.

See :doc:`notebooks` for a walkthrough of multi-step generation and
:doc:`simulation` for known-process simulation with analytic likelihoods.

Forecasting from a time point
----------------------------

``BaseModel.forecast(history, t0, horizon, num_paths=100,
quantiles=(0.1, 0.5, 0.9), grid=None, *, generator=None, seed=None)``
forecasts one sequence from an arbitrary time point:

.. code-block:: python

   from easy_tpp.model import ForecastResult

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
with the missing capability named.
WSMTHP with ``model_specs.with_survival: true`` additionally requires an
explicit ``model_specs.max_observed_time``; a partial history cannot determine
its survival horizon.
