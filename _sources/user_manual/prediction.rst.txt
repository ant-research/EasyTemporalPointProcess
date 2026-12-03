Prediction and generation
=========================

Next-event prediction
---------------------

Evaluation computes predictions when a configured metric requires them.
Intensity-based models use :doc:`/technical/thinning_algo` to sample the
next inter-event time and derive a mark prediction. IntensityFree samples
its inter-event-time distribution directly for one-step prediction. Enable
``rmse`` and ``acc`` in ``trainer_config.metrics``; see :doc:`evaluation`
for checkpoint and test-split loading.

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
