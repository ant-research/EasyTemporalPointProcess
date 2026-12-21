==============================================
Training a Model and Configuring the Pipeline
=============================================

An EasyTPP experiment file contains one ``data`` mapping and one or more
named experiments. ``pipeline_config_id: runner_config`` selects
``RunnerConfig``; the experiment's ``runner_id: std_tpp`` selects the standard
torch TPP runner.

Optional training controls include a :ref:`reduce-on-plateau learning-rate
schedule <training-lr-schedule>`, :ref:`divergence guard
<training-divergence-guard>`, :ref:`learning-rate probe <training-lr-probe>`
and :ref:`training controllers <training-controllers>`; each requires explicit
opt-in. :ref:`Run reports and curve diagnostics <training-run-reports>` provide
structured training/validation evidence, with JSON file output enabled through
``trainer_config.run_report_path``. Reports are available in memory by default.


Minimal training configuration
==============================

The quickest way to train a packaged model is ``Config.preset(model, dataset)``
(see :doc:`configuration` and :doc:`quick_start`); it needs no YAML file. Use
a YAML experiment file, as below, to control every setting or to train a custom
model.

This complete example trains NHP on the hosted Taxi dataset:

.. code-block:: yaml

    pipeline_config_id: runner_config

    data:
      taxi:
        data_format: json
        train_dir: easytpp/taxi
        valid_dir: easytpp/taxi
        test_dir: easytpp/taxi
        data_specs:
          num_event_types: 10
          pad_token_id: 10
          padding_side: right
          truncation_side: right
          rescale_time: false

    NHP_train:
      base_config:
        stage: train
        backend: torch
        dataset_id: taxi
        runner_id: std_tpp
        model_id: NHP
        base_dir: ./checkpoints/
      trainer_config:
        seed: 2019
        gpu: -1
        batch_size: 256
        max_epoch: 10
        shuffle: true
        optimizer: adam
        learning_rate: 0.001
        valid_freq: 1
        early_stopping_patience: 10
        use_tfb: false
        metrics: [acc, rmse]
      model_config:
        hidden_size: 64
        time_emb_size: 16
        num_layers: 2
        num_heads: 2
        use_mc_samples: true
        sharing_param_layer: false
        loss_integral_num_sample_per_step: 20
        dropout_rate: 0.0
        use_ln: false
        thinning:
          num_sample: 20
          num_exp: 500
          over_sample_rate: 5
          num_samples_boundary: 21
          dtime_max: 5
          patience_counter: 5
          num_step_gen: 1

The thinning values match the packaged presets. ``data_format`` is either ``json`` or ``pkl``. See `Dataset
<./data_loading.html>`_ for local layouts, hosted datasets, and the optional
``rescale_time`` / ``time_scale`` settings.

The thinning keys above match ``ThinningConfig`` and the current generation
path. ``num_sample`` controls the number of next-time samples, ``num_exp`` the
number of exponential proposals, ``over_sample_rate`` the upper-bound
multiplier, ``num_samples_boundary`` the number of intensity probes used for
the bound, ``dtime_max`` the fallback interval, and ``num_step_gen`` the
generation horizon. ``patience_counter`` remains part of the public config
and is passed to the sampler.

Model-specific options belong in ``model_config.model_specs``. The shared
options shown above are parsed by ``ModelConfig``; training options such as
``gpu`` and ``seed`` belong in ``trainer_config``.

Other options in ``model_config`` select the likelihood and the data model:
``loglike_window`` (observation window, see :doc:`data_loading`), ``tie_head``
and ``tie_tolerance`` (IntensityFree, see :doc:`data_loading`),
``structured_marks`` and ``set_marks`` (see :doc:`data_loading`). The
:doc:`configuration` page lists their defaults.

To start from saved weights, set ``model_config.pretrained_model_dir`` to the
``saved_model`` file of an earlier run. The runner loads the model weights
(not the optimizer state) before training. The same key restores a model for
evaluation or generation; see :doc:`evaluation`.


Gradient clipping
-----------------

Set ``trainer_config.grad_clip_norm`` to a positive value (for example,
``1.0``) to clip the total gradient norm before each optimizer step. The
default is ``null`` (disabled), including in the RMTPP preset, pending a
multi-seed experiment. When enabled, the epoch's maximum norm before clipping
is logged at INFO and included in the training metrics as ``grad_norm_max``.
Non-finite gradient norms raise an error before the optimizer step.

A non-finite training loss raises ``FloatingPointError`` with the model ID,
epoch when available, and batch index (both indices start at zero). Try
lowering ``trainer_config.learning_rate`` or enabling gradient clipping.

To find the module that first produces a NaN or infinite value, set
``model_config.debug_nonfinite: true`` (default ``false``). Forward hooks then
raise ``FloatingPointError`` naming the first module with a non-finite output.
The hooks slow training, so use the option only for debugging.


Early stopping
--------------

``trainer_config.early_stopping_patience`` counts consecutive validation
checks without improvement in the model selection metric (validation
log-likelihood by default). Set it to ``null``
to disable early stopping. ``valid_freq`` determines the spacing between
checks; the runner first validates at epoch index 0. For example,
``valid_freq: 2`` and ``early_stopping_patience: 2`` stop after four epochs
without improvement: if the best result is at epoch 0, ties at epochs 2 and 4
trigger stopping at epoch 4 (five training epochs in total). An improvement
resets patience. The INFO stop message reports both the validation count and
the number of epochs since the last improvement.

Set ``trainer_config.early_stopping_unit: epochs`` to count patience in epochs
instead (default ``validations``). Training then stops at the first validation
point where at least ``early_stopping_patience`` epochs have passed since the
last improvement; stopping is still only checked at validation points. With
``valid_freq: 2``, ``early_stopping_unit: epochs`` and patience 3, a best
result at epoch 0 stops training at epoch 4, the first validation with at
least three stalled epochs. Other values raise ``ValueError``.


Model selection metric
----------------------

``trainer_config.selection_metric`` defaults to ``loglike``, preserving the
existing selection behavior. Set it to any registered metric also listed in
``trainer_config.metrics`` to select checkpoints, reset early-stopping patience,
and restore the best weights and controller/divergence-guard state using that
metric. Log-likelihood is maximised; other metrics follow their registered
direction (for example, ``rmse`` is minimised and ``object_mrr`` is maximised).
Missing or non-finite selection values never count as improvements. The
divergence guard still requires finite validation log-likelihood for a snapshot.

.. code-block:: yaml

    trainer_config:
      metrics: [acc, rmse, object_mrr]
      selection_metric: object_mrr

The plateau LR scheduler and ``lr_probe`` continue to use validation
``loglike``, regardless of this setting. With a metric other than ``loglike``,
the run report adds ``selection_metric`` and ``best_valid_selection`` (``null``
until an improvement). ``best_epoch`` follows the selected metric, while
``best_valid_loglike`` records the log-likelihood at that selected epoch.
The default report fields are unchanged when selecting ``loglike``.


.. _training-lr-schedule:

Learning-rate schedule
----------------------

The torch runner can optionally reduce the learning rate when validation
log-likelihood plateaus. Add these settings under ``trainer_config``;
omitting ``lr_scheduler`` (or setting it to ``null``) preserves the existing
training behavior and logs. Missing scheduler keys use the defaults below.

.. code-block:: yaml

    trainer_config:
      lr_scheduler:
        name: plateau
        factor: 0.3
        patience: 5
        threshold: 1.0e-3
        threshold_mode: abs
        min_lr: 1.0e-6
      early_stopping_lr_grace: 5

The scheduler maximises validation log-likelihood, including negative values,
using PyTorch's ``ReduceLROnPlateau``. It steps only after validation, so its
patience counts validation checks even with ``valid_freq > 1``. A reduction
occurs after more than ``patience`` checks without sufficient improvement;
``threshold_mode`` accepts ``abs`` or ``rel``.

Each actual LR reduction prevents early stopping at that check and for the
next ``early_stopping_lr_grace`` validations (default 5). Further reductions
restart this grace window without resetting the best score or usual patience
counter. At ``min_lr``, attempts to reduce the LR do not restart grace; once
any active grace expires, usual patience applies. Grace counts validations
even with ``early_stopping_unit: epochs`` and never extends ``max_epoch``.
Restoring the best validation weights is unchanged.

When enabled, each validation log line includes ``lr`` and reductions produce
an INFO message. ``runner.lr_history`` records ``(epoch, lr)`` pairs after each
validation (zero-based epoch; ``lr`` is a list for multiple optimizer groups).


.. _training-lr-probe:

Learning-rate probe
-------------------

The torch runner can try a few multiples of the configured learning rate
before normal training. This is off by default: omit ``lr_probe`` or set it
to ``null`` to keep existing training behavior. An empty mapping enables the
defaults below.

.. code-block:: yaml

    trainer_config:
      learning_rate: 0.001
      max_epoch: 50
      lr_probe:
        multipliers: [1.0, 3.0, 10.0]
        rungs: [3, 9]
        keep_fraction: 0.5
        max_probe_epochs: 21

Each candidate starts from identical model and optimizer state, with the
trainer seed and the same shuffled data order. Rungs are cumulative epoch
targets: candidates train to epoch count 3, then survivors continue their
own model and optimizer state to epoch count 9. Each epoch is scored on
validation log-likelihood, regardless of ``valid_freq``. The best validation
score reached so far wins; non-finite scores or a ``TrainingDiverged`` error
eliminate a candidate. The top ``ceil(keep_fraction * candidate_count)``
survive each rung (at least one), with smaller learning rates winning ties.
The probe uses validation metrics only and never evaluates the test split.

Compute is measured in **candidate-epochs**, including failed training epochs.
These defaults cost ``3 * 3 + 2 * (9 - 3) = 21`` candidate-epochs. If omitted,
``max_probe_epochs`` defaults to the full schedule's cost. A smaller budget
shrinks a rung equally for all remaining candidates, or stops if it cannot
fund another epoch for every survivor; unused budget is possible. A budget
too small for the first rung leaves candidates unscored and selects the
smallest learning rate. Rungs are also capped by ``max_epoch``. If every
candidate fails, the initial model and optimizer are restored and training
raises an error.

Normal training continues from the winner's final model and optimizer state
and learning rate. **The winner's probe epochs count toward** ``max_epoch``;
other candidates' epochs are extra compute. A configured ``lr_scheduler``
is built afterward and starts fresh, as do early-stopping counters and
normal best-checkpoint tracking. The winner's state is saved before normal
training, including when the probe exhausts ``max_epoch``. A configured
``divergence_guard`` applies its usual recovery during normal training;
during the probe, divergence eliminates the candidate instead.

``multipliers`` must be positive finite numbers and include ``1.0``;
``rungs`` must be strictly increasing positive integers, ``keep_fraction``
must be between zero and one, and ``max_probe_epochs`` must be a positive
integer. Unknown keys are rejected. The logged ``runner.lr_probe_report``
contains each candidate's multiplier, learning rate, best score per rung,
zero-based ``eliminated_at`` rung (or ``null``), and winner flag, plus the
winning multiplier, ``winner_epochs``, and ``total_probe_epochs`` across all
candidates.


.. _training-divergence-guard:

Divergence guard
----------------

The torch runner can recover from a non-finite training loss or gradient norm
before the optimizer step. The guard is opt-in: omit ``divergence_guard`` or
set it to ``null`` to preserve existing training behavior.

.. code-block:: yaml

    trainer_config:
      divergence_guard:
        max_retries: 3
        lr_factor: 0.3

An empty mapping enables these defaults. Recovery restores deep copies of the
model, optimizer, and active LR scheduler from the latest finite training
state with a new best finite validation score, or the initial state (epoch
``-1``) before any such validation. Each optimizer group's smaller current or
restored LR is multiplied by ``lr_factor``, respecting the scheduler's
``min_lr``, so repeated recoveries
continue reducing the LR until the floor.
Recovery does not restore RNG state, so training resumes with fresh randomness.

Training resumes at the next epoch; failed epochs count toward ``max_epoch``.
Early-stopping counters and scheduler grace return to the snapshot's state;
discarded epochs do not consume early-stopping patience, including in epochs
mode. ``runner.divergence_events`` records and logs the zero-based epoch,
batch, reason, restored epoch, and new LR (a list for multiple groups).
After ``max_retries`` recoveries, the next divergence raises
``TrainingDiverged``; ``max_retries: 0`` detects without recovery. Other errors
propagate unchanged. The existing ``restore_best`` setting still controls
the final model weights.


.. _training-run-reports:

Run report and diagnostics
--------------------------

After ``runner.train()``, ``runner.run_report`` contains an in-memory JSON
report. ``runner.get_run_report()`` returns a detached copy. Reporting adds no
logs or files by default and does not change training or checkpoint selection.
Set ``trainer_config.run_report_path: ./reports/run.json`` to write JSON after
training; parent directories are created. The default is ``null``.

The report includes ``easy_tpp_version``, model/dataset IDs, the resolved YAML
``config``, ``config_hash`` (SHA256 of UTF-8 JSON with sorted keys and compact
separators), seed, ``records``, best epoch and validation log-likelihood,
``epochs_run``, ``stop_reason``, ``wall_time`` in seconds, and
``checkpoint_path`` (the same path as ``runner.get_model_dir()``). Epochs are
zero-based. Each validation record contains ``epoch``, that epoch's ``train``
and ``valid`` metric dictionaries, plus the post-scheduler ``lr`` when active.
``lr_history``, ``divergence_events`` and ``lr_probe_report`` are included when
those features run. Probe winner epochs count in ``epochs_run``; probe curves
remain in ``lr_probe_report`` rather than normal validation records.

``stop_reason`` is ``max_epoch``, ``early_stopping``, or ``controller``.
There is no built-in time limit; diagnostics also accept ``time_limit`` in
externally produced reports. Test metrics appear only under the separate
``test_during_training`` key, and only with
``evaluate_test_during_training: true``. Optional test passes preserve torch
(CPU and initialized CUDA), NumPy and Python RNG states, keeping subsequent
training and validation randomness unchanged. Non-finite numbers are represented as
strings (``"nan"``, ``"inf"``, ``"-inf"``) for strict JSON compatibility.

.. code-block:: python

    from easy_tpp.diagnostics import diagnose

    runner.train()
    diagnosis = diagnose(runner.get_run_report())
    print(diagnosis['labels'], diagnosis['evidence'])

``diagnose`` uses deterministic log-likelihood rules and returns ``labels``
and supporting ``evidence``. Labels may overlap:

* ``still_improving``: an epoch/time cap was hit, or gain over the
  ``improvement_window=20`` validations before the best exceeds
  ``improvement_threshold=0.01``.
* ``unstable``: at least ``max(minimum_drops=2, n // 50)`` validation drops
  exceed ``drop_multiplier=8.0`` times the median absolute validation step.
* ``overfitting``: after the best recorded epoch, training improves while the
  train/valid gap grows by more than ``gap_threshold=0.05``.
* ``peaks_early``: the best epoch is at most ``early_epoch=5`` and later
  validation records exist.
* ``non_finite``: a recorded training/validation log-likelihood is non-finite.
* ``converged``: none of these rules applies; this is a heuristic, not proof
  of convergence.

Thresholds are keyword arguments. Windows count recorded validations; best
curve points are matched by actual epoch, so sparse ``valid_freq`` works.
Short or empty curves skip rules without enough observations.


.. _training-controllers:

Training controllers
--------------------

External controllers compose with the existing scheduler, divergence guard,
and LR probe. They run at normal validation checks, after the built-in
scheduler and best-checkpoint update and before early stopping. The probe
continues to run independently. Controllers are opt-in and require torch.

.. code-block:: python

    from easy_tpp.runner.training_control import Action, TrainingController

    class BudgetController(TrainingController):
        def on_validation_end(self, state):
            if state['epoch'] >= 20:
                return Action.stop('validation budget reached')
            return Action()  # continue

    runner.train(controllers=[BudgetController()])
    # Alternatively, register for subsequent train calls:
    # runner.add_controller(BudgetController())

The deeply read-only snapshot has ``epoch``, ``validation_metrics``,
``best_epoch``, ``best_valid_loglike``, current ``lr`` and ``report`` so far.
Its report view includes training and validation metrics and excludes all test
observations, even when test evaluation is enabled. Snapshots remain detached from future
updates. Controllers never receive loaders, model weights or test metrics.

Return ``Action()`` to continue, ``Action.set_lr(value)`` to set a positive
finite learning rate on every optimizer group, ``Action.stop(reason)`` to
stop with ``stop_reason: controller``, or ``Action.restore_best()`` to restore
in-memory best validation weights, optimizer, active scheduler and early-stopping
counters when available. Elapsed epochs since the snapshot do not consume
patience, and scheduler grace returns to its saved value. Without a
best snapshot it is a recorded no-op. Extra optimizer snapshots are taken
only when controllers are supplied. The usual final ``restore_best`` option
still applies to weights.

Registered controllers run first, followed by the controllers supplied to
that ``train`` call, in list order. Each sees changes from earlier controllers;
a stop skips subsequent controllers. Every non-continue action is recorded
in ``controller_actions``, including its epoch, controller class, value and
reason. Controller LR changes do not create scheduler grace. Controller
exceptions propagate to the caller.


Run the experiment
==================

Save the configuration above as ``examples/configs/experiment_config.yaml``
in a source checkout, or pass your own path with ``--config_dir``. Run from
the repository root. The current API constructs the registered config with ``Config`` and the
registered runner with ``Runner``:

.. code-block:: python

    import argparse

    from easy_tpp.config_factory import Config
    from easy_tpp.runner import Runner


    parser = argparse.ArgumentParser()
    parser.add_argument("--config_dir", default="examples/configs/experiment_config.yaml")
    parser.add_argument("--experiment_id", default="NHP_train")
    args = parser.parse_args()

    config = Config.build_from_yaml_file(
        args.config_dir,
        experiment_id=args.experiment_id,
    )
    runner = Runner.build_from_config(config)
    runner.run()

This is the same entry-point pattern used by `examples/train_nhp.py
<https://github.com/ant-research/EasyTemporalPointProcess/blob/main/examples/train_nhp.py>`_.
The run directory below ``base_dir`` contains logs, the saved model, and the
resolved output configuration. Set ``use_tfb: true`` to produce TensorBoard
logs; see :doc:`tensorboard`.
