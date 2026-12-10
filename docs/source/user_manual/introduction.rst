Introduction
============

EasyTPP is a PyTorch toolkit for temporal point processes: models of when
events occur and which event types occur next. Its configurable pipeline
covers data processing, training, evaluation, and generation.

Framework
---------

The package separates the experiment into modules that can be customized.
Packaged presets (:doc:`configuration`) assemble them for the supported models
and datasets. Data loading (:doc:`data_loading`) covers local and Hub sources,
simultaneous events, structured and set-valued marks, a beginning-of-stream
event, and time-based splits. The models offer several likelihood options
(observation windows, a tie head; see :doc:`training`). Prediction and
forecasting (:doc:`prediction`), evaluation metrics (:doc:`evaluation`),
simulation of known processes (:doc:`simulation`) and hyperparameter
optimization (:doc:`hpo`) complete the pipeline.

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Module
     - Role
   * - Preprocessing
     - Loads event sequences, pads batches, and creates masks.
   * - Models
     - Implements the :doc:`twelve reference models </technical/models/index>`.
   * - Configuration
     - Combines dataset, model, trainer, and runner settings.
   * - Runner
     - Controls training, evaluation, and recursive generation.

Prepare an experiment
---------------------

1. :doc:`Install EasyTPP <installation>` from PyPI or a source checkout.
2. Choose a :doc:`preset <configuration>` and a :doc:`dataset </technical/datasets>`.
3. Run the :doc:`quick start <quick_start>` or adapt the :doc:`YAML pipeline <training>`.

The loader accepts local pickle, JSON, and JSON lines files, as well as
Hub datasets. Both representations supply event times, inter-event times,
event types, and the number of types; :doc:`data_loading` describes their
schemas and preprocessing.

Explore :doc:`/technical/index` for intensity formulations and numerical
choices, or :doc:`/api/index` for the public interfaces. New models inherit
from ``easy_tpp.model.BaseModel``; see :doc:`model_custom` for the required
methods and registration steps.
