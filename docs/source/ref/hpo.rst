.. _api-hpo:

EasyTPP Hyper-parameter Optimization Modules
============================================


Use ``pipeline_config_id: hpo_runner_config`` with the same ``data`` and
experiment sections as a normal runner configuration. Add:

.. code-block:: yaml

    hpo:
      storage_uri: sqlite://hpo_test.db
      is_continuous: false
      framework_id: optuna
      num_trials: 10
      num_jobs: 1

The trial-count key is ``num_trials``. Runner construction initializes its
data loader and reads training statistics; ``skip_data_loader`` has been
removed.

From the repository root, run the provided example:

.. code-block:: bash

    python examples/train_nhp_hpo.py --config_dir examples/configs/hpo_config.yaml --experiment_id NHP_train

The script builds a config through ``Config.build_from_yaml_file``, then
calls ``HyperTuner.build_from_config(config).run()``. Optuna must be installed
to run HPO.

.. automodule:: easy_tpp.hpo
    :members:
    :undoc-members:
    :show-inheritance:
