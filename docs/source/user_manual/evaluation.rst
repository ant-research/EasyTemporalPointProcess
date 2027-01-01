================
Evaluate a Model
================

Evaluation uses the same config and runner API as training. Keep the dataset
entry and architecture settings used for training, set ``stage`` to ``eval``,
and point ``model_config.pretrained_model_dir`` at the saved model.


Evaluation configuration
========================

The following experiment can live beside the ``data.taxi`` entry shown in
`Training a Model <./training.html>`_:

.. code-block:: yaml

    NHP_eval:
      base_config:
        stage: eval
        backend: torch
        dataset_id: taxi
        runner_id: std_tpp
        model_id: NHP
        base_dir: ./checkpoints/
      trainer_config:
        seed: 2019
        gpu: -1
        batch_size: 256
        max_epoch: 1
        shuffle: false
        metrics: [acc, rmse]
      model_config:
        hidden_size: 64
        time_emb_size: 16
        num_layers: 2
        num_heads: 2
        use_mc_samples: true
        loss_integral_num_sample_per_step: 20
        dropout_rate: 0.0
        use_ln: false
        pretrained_model_dir: ./checkpoints/<run-id>/models/saved_model
        thinning:
          num_sample: 20
          num_exp: 500
          over_sample_rate: 5
          num_samples_boundary: 21
          dtime_max: 5
          patience_counter: 5
          num_step_gen: 1

The thinning values above are those of the packaged presets (``num_sample: 20``,
``num_samples_boundary: 21``). The schema defaults are ``num_sample: 1`` and
``num_samples_boundary: 21``; with ``num_sample: 1`` the time prediction is a
single draw and RMSE includes its variance (see :doc:`prediction`).

The architecture and time-rescaling settings must match the checkpoint.
Checkpoint statistics and the saved time scale allow evaluation without
the training split; keep the checkpoint sidecar files together. See
:doc:`data_loading` for cases that still require training statistics. ``stage: eval`` uses ``valid_dir`` by default; to evaluate the
held-out test split from local files, point ``valid_dir`` at the test file.
For a Hub dataset, explicitly pass a test loader as shown below. Thinning is used for next-event
time prediction by intensity-based models. The supported thinning keys are
``num_sample``, ``num_exp``, ``over_sample_rate``,
``num_samples_boundary``, ``dtime_max``, ``patience_counter``, and
``num_step_gen``.


Run evaluation
==============

Edit ``NHP_eval`` in ``examples/configs/experiment_config.yaml`` (set
``pretrained_model_dir`` to your run) and run the following from the
repository root. Use ``Config``, not a separate evaluation config class:

.. code-block:: python

    from easy_tpp.config_factory import Config
    from easy_tpp.runner import Runner

    config = Config.build_from_yaml_file(
        "examples/configs/experiment_config.yaml",
        experiment_id="NHP_eval",
    )
    runner = Runner.build_from_config(config)
    runner.run()

Metrics are printed and written to the log below ``base_dir``. When dataset
time rescaling is active, predicted and target times are restored to their
original units before RMSE is calculated.

Evaluate with a preset
----------------------

A packaged preset needs only the checkpoint path. ``stage="eval"`` selects
evaluation, and ``Runner.build_from_config(config)`` restores the model from
``pretrained_model_dir``:

.. code-block:: python

    from easy_tpp.config_factory import Config
    from easy_tpp.runner import Runner

    config = Config.preset(
        "NHP", "taxi", stage="eval",
        overrides={"model_config": {
            "pretrained_model_dir": "./checkpoints/<run-id>/models/saved_model",
        }},
    )
    runner = Runner.build_from_config(config)
    metrics = runner.evaluate()

The preset must use the same model and dataset settings as the training run.
``runner.evaluate()`` scores the **validation** split by default; use
``runner.evaluate(split="test")`` for the test split (``"train"`` is also accepted). It returns a dictionary with the configured metrics plus
``loglike`` (per-event log-likelihood) and ``num_events`` (the number of scored
events). When ``trainer_config.metrics`` lists the structured-mark or set-mark
metrics, those are returned as well: ``subject_acc``, ``object_acc`` and
``triple_acc`` (see :ref:`structured-marks`) and ``set_f1``, ``set_jaccard`` and
``set_exact`` (see :ref:`set-marks`).

Ranking metrics
^^^^^^^^^^^^^^^

With many event types or entities (for example GDELT: 20 predicates, 2279 entities) the rank of the
true answer is more informative than top-1 accuracy. The ranking metrics use the ranks of the true
marks, not the point predictions (tied scores share the average rank):

- ``mrr``, ``hits_at_1``, ``hits_at_3``, ``hits_at_10``: the true event type among all types, ranked
  by ``P(type | true next time, history)``, the per-type intensities at the true time.
- ``subject_mrr``, ``object_mrr`` and ``subject_hits_at_{1,3,10}``, ``object_hits_at_{1,3,10}``
  (structured marks): the true subject given the true predicate, and the true object given the true
  predicate and subject. For groups of structured events the other true answers of the same group
  are filtered out (time-aware filtered setting).
- ``ndcg_at_5``, ``ndcg_at_10`` (set-valued marks): the types ranked by their expected count in the
  next group, with the true counts as relevance.

When only ranking metrics are requested no thinning predictions are made.


Next-event time metrics and baselines
=====================================

Next-event time is scored against the true interval at every scored position
(padding and positions outside ``score_mask`` are skipped), in original time
units. Available metric names for ``trainer_config.metrics``:

* ``rmse``: root mean squared error; dominated by heavy-tailed gaps.
* ``mae``: mean absolute error.
* ``medae``: median absolute error; robust to heavy tails.
* ``acc``: next-event type accuracy.

``mae`` and ``medae`` ignore NaN steps and return NaN if nothing is scored.

Each metric pairs with a predictor. Squared error is minimised by the
predictive mean, absolute error by the predictive median. The built-in
``rmse``, ``mae`` and ``medae`` all score the first prediction output, the
(window-truncated) mean. The median is an additional output: set
``model_config.thinning.one_step_predictor: quadrature`` and
``predict_median: true`` (or ``predict_median: true`` for IntensityFree, which
returns its exact mixture median) and score it with a custom metric that reads
``predictions[2]``; see :doc:`prediction` for an example. Without that, ``mae``
and ``medae`` measure the distance of the mean prediction to the observed
interval.

Set ``trainer_config.report_baselines: true`` (default ``false``) to add
data baselines to the evaluation result under ``baselines``. They are computed
from the training split only (cached per runner), scored at the same
positions as the model, and only for metrics listed in ``metrics``:

.. code-block:: python

    metrics = runner.evaluate()
    metrics["baselines"]
    # {"train_mean": {"rmse": ..., "mae": ..., "medae": ...},
    #  "train_median": {"rmse": ..., "mae": ..., "medae": ...},
    #  "train_mode_type": {"acc": ...}}

``train_mean`` and ``train_median`` always predict the training mean and median
interval; ``train_mode_type`` predicts the most frequent training type. A
model that does not beat them adds little over the data distribution.

Ranking metrics also report ``train_frequency`` (marginal training counts) and
``train_conditional`` (type bigrams and predicate-conditioned subject/object counts,
with object back-off and add-0.5 smoothing), using the model's masks and filtered ranks.
With ``data_specs.prepend_bos`` enabled, the type bigram baseline uses marginal training
counts for the first real event because BOS has no event type in the bigram table.
For set marks, NDCG uses type frequencies or the previous group's counts; requested
``set_f1``, ``set_jaccard`` and ``set_exact`` also score ``repeat_previous`` and
``train_frequent_types`` (top types, with size given by the training median group size).
The empty BOS set does not contribute to this median.


To evaluate the Hub test split, replace ``runner.run()`` with:

.. code-block:: python

    from easy_tpp.preprocess import TPPDataLoader

    data_loader = TPPDataLoader(
        config.data_config,
        backend="torch",
        batch_size=config.trainer_config.batch_size,
        shuffle=False,
    )
    runner.evaluate(valid_loader=data_loader.test_loader())
