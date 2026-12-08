Hyperparameter optimization
===========================

Install the optional Optuna integration:

.. code-block:: bash

   pip install 'easy-tpp[hpo]'

Use ``pipeline_config_id: hpo_runner_config`` with the same ``data`` and
experiment blocks as :doc:`training`, then add a top-level ``hpo`` block:

.. code-block:: yaml

   hpo:
     storage_uri: sqlite://hpo_test.db
     is_continuous: false
     framework_id: optuna
     num_trials: 10
     num_jobs: 1

The ``hpo`` keys are ``framework_id`` (``optuna``), ``storage_uri`` (the
SQLite file that stores the study), ``is_continuous`` (``true`` resumes an
existing study of the same experiment, ``false`` deletes it first),
``num_trials`` (default 50) and ``num_jobs`` (parallel jobs, default 1).

From the repository root:

.. code-block:: bash

   python examples/train_nhp_hpo.py --config_dir examples/configs/hpo_config.yaml --experiment_id NHP_train

The example calls ``Config.build_from_yaml_file``, then
``HyperTuner.build_from_config(config).run()``. The config is read from an HPO
config YAML (``examples/configs/hpo_config.yaml``), not from a preset. Trials
construct their own loaders, so a tuned batch size applies to that trial. See
:doc:`/api/hpo` for the tuner interface and supported configuration.

Default search space
--------------------

``easy_tpp/default_registers/register_optuna_trials.py`` registers a trial
function under the id ``default``. It is used for every experiment that has no
function of its own, and it suggests:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Key
     - Search space
   * - ``trainer_config.max_epoch``
     - ``suggest_int(40, 100, log=True)``
   * - ``trainer_config.learning_rate``
     - ``suggest_float(5e-4, 1e-2, log=True)``
   * - ``model_config.hidden_size``
     - ``suggest_int(16, 32)``
   * - ``trainer_config.batch_size``, ``trainer_config.optimizer``
     - fixed at ``256`` and ``adam``

The objective is the validation ``rmse`` (minimized) when the model has a
thinning config, and ``loglike`` (maximized) otherwise.

Custom search space
-------------------

Register a trial function with ``OptunaTuner.register_trial_func``. The
function name is looked up by the experiment id (``base_config.exp_id``, which
is the experiment name in the YAML file, for example ``NHP_train``). It receives
the Optuna trial and keyword arguments and returns a nested dictionary of
config values. A value written as a string such as ``"suggest_float(1e-4,
1e-2, log=True)"`` is evaluated as a ``trial.suggest_*`` call named after its
key. Only keys that already exist in the config are updated.

.. code-block:: python

    from easy_tpp.hpo.optuna_hpo import OptunaTuner

    @OptunaTuner.register_trial_func(model_id="NHP_train", overwrite=True)
    def nhp_trial(trial, **kwargs):
        return {
            "trainer_config": {"learning_rate": "suggest_float(1e-4, 1e-2, log=True)"},
            "model_config": {"hidden_size": "suggest_categorical([32, 64, 128])"},
        }

Import the module that registers the function before calling
``HyperTuner.build_from_config``.

Best configuration
------------------

``tuner.run()`` returns ``(best_metric, best_runner_config)``. Trials that are
not the best so far have their saved model directory deleted. To read the best
configuration of a finished study from the SQLite file, build the tuner with
the same config and call:

.. code-block:: python

    from easy_tpp.hpo import HyperTuner
    from easy_tpp.runner import Runner

    tuner = HyperTuner.build_from_config(config)
    best_config = tuner.get_best_runner_config_by_name("NHP_train")
    Runner.build_from_config(best_config).run()

The returned object is a ``RunnerConfig`` that you can pass to
``Runner.build_from_config`` or save with ``save_to_yaml_file``.
