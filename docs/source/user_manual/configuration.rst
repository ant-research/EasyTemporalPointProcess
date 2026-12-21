Configuration and presets
=========================

Packaged presets
----------------

``Config.preset(model, dataset)`` combines a model YAML, a dataset YAML, and
the shared trainer preset. The supported datasets are ``taxi``, ``taobao``,
``amazon``, ``retweet``, and ``stackoverflow``. Model names are case-sensitive;
see :doc:`/technical/models/index` for the twelve registered IDs.

.. code-block:: python

   from easy_tpp.config_factory import Config
   from easy_tpp.runner import Runner

   config = Config.preset(
       "NHP", "taxi",
       overrides=["trainer_config.max_epoch=5", "trainer_config.gpu=-1"],
       base_dir="./checkpoints/",
   )
   Runner.build_from_config(config).run()

A preset is assembled in this order, later layers overriding earlier ones:
the schema defaults, the shared trainer preset
(``easy_tpp/configs/trainer/default.yaml``: ``max_epoch: 100``,
``early_stopping_patience: 10``), the model YAML, and finally your
``overrides``. The model YAML can carry its own ``trainer_config`` (for
example ``batch_size``, ``learning_rate``, ``seed: 2019``, ``metrics``), and
those values override the shared trainer preset. Packaged presets exist only
for the packaged models and datasets; a custom model needs a YAML experiment
file (see :doc:`model_custom`).

Overrides
---------

``overrides`` accepts either a nested dictionary or a list of OmegaConf
``path=value`` strings. Paths use the assembled config sections:
``base_config``, ``data_config``, ``trainer_config``, and ``model_config``.
For example, set ``data_config.data_specs.rescale_time=true``, or supply
``{"trainer_config": {"batch_size": 32}}`` as a dictionary.
``apply_overrides(config_dict, dotlist)`` also returns a fresh merged
dictionary without changing its input. YAML experiment files use a
``data`` mapping and named experiment blocks as shown in :doc:`training`.

Early stopping
--------------

The shared preset caps training at 100 epochs and sets
``trainer_config.early_stopping_patience: 10``. The patience counts validation
checks without improvement in the selection metric (validation log-likelihood by default), not training
epochs. ``valid_freq`` controls validation frequency. The standard runner saves
the best validation checkpoint and, at the end of ``train()``, restores its weights in memory, so a following
``evaluate()`` scores the selected model (``trainer_config.restore_best: false`` keeps the last epoch instead). Set patience to ``null`` to disable early
stopping; the bare trainer schema defaults to disabled.

.. literalinclude:: ../../../easy_tpp/configs/trainer/default.yaml
   :language: yaml

Schema warnings
---------------

Typed sections validate values with OmegaConf. Unknown keys issue a
``FutureWarning`` containing the full config path and, when possible, a
suggested spelling; they are ignored in the current implementation. Unknown
keys currently warn and will become errors in a future release. Values are
coerced where possible and invalid types raise ``ValueError``. Free-form
``model_specs`` dictionaries remain unrestricted. Read warnings before
launching a long run.

Commonly used keys
------------------

The table lists keys added since 0.5 that you are likely to set. Defaults are
those of the typed schema in ``easy_tpp/config_factory/schema.py``; presets
may set other values.

.. list-table::
   :header-rows: 1
   :widths: 34 20 46

   * - Key
     - Default
     - Meaning and where documented
   * - ``trainer_config.early_stopping_unit``
     - ``validations``
     - ``validations`` or ``epochs``. :doc:`training`
   * - ``trainer_config.selection_metric``
     - ``loglike``
     - Metric for best checkpoints and early stopping; other names must also appear in ``metrics``. :doc:`training`
   * - ``trainer_config.report_baselines``
     - ``false``
     - Adds training-split baselines to the evaluation result. :doc:`evaluation`
   * - ``trainer_config.grad_clip_norm``
     - ``null``
     - Clips the total gradient norm when positive. :doc:`training`
   * - ``trainer_config.valid_freq``
     - ``1``
     - Epochs between validation checks. :doc:`training`
   * - ``model_config.loglike_window``
     - ``last_event``
     - ``last_event`` or ``observation``. :doc:`data_loading` (Observation window)
   * - ``model_config.use_ln``
     - ``false``
     - Layer norm after each encoder layer in THP, SAHP and AttNHP; other models ignore it.
   * - ``model_config.debug_nonfinite``
     - ``false``
     - Raises ``FloatingPointError`` at the first module with NaN or inf output. :doc:`training`
   * - ``model_config.tie_head``
     - ``false``
     - IntensityFree only: zero-inflated head for ties. :doc:`data_loading`
   * - ``model_config.tie_tolerance``
     - ``0.0``
     - Inter-event times up to this value count as ties with ``tie_head``.
   * - ``model_config.structured_marks``
     - ``false``
     - Subject, predicate and object heads; options in ``model_config.structured.*``
       (``factorisation``, ``history_encoder``, ``history_hidden``, ``embed_combine``).
       :ref:`structured-marks`
   * - ``model_config.set_marks``
     - ``false``
     - Events are groups of flat marks. :ref:`set-marks`
   * - ``model_config.set_distribution``
     - ``count``
     - ``count`` (multiset) or ``bernoulli`` (set).
   * - ``model_config.set_pooling``
     - ``mean``
     - ``mean`` or ``sum`` of the element embeddings of a group.
   * - ``model_config.thinning.one_step_predictor``
     - ``thinning``
     - ``thinning`` or ``quadrature``. :doc:`prediction`
   * - ``model_config.thinning.quadrature_points``
     - ``128``
     - Grid points of the quadrature predictor (at least 2).
   * - ``model_config.thinning.predict_median``
     - ``false``
     - Adds the median as a third prediction output.
   * - ``model_config.thinning.bound_grid``
     - ``log``
     - ``linear`` or ``log`` grid for the intensity bound.
   * - ``model_config.thinning.num_sample``
     - ``1``
     - Next-time draws; the model presets use 20. :doc:`prediction`
   * - ``data_config.source``
     - ``auto``
     - ``auto``, ``hub``, ``json``, ``jsonl`` or ``pkl``. :doc:`data_loading`
   * - ``data_config.tie_policy``
     - ``keep``
     - ``keep``, ``error``, ``jitter``, ``epsilon`` or ``group``.
   * - ``data_config.tie_resolution``
     - ``null``
     - Jitter window; required for ``jitter``.
   * - ``data_config.tie_epsilon``
     - ``null``
     - Spacing; required for ``epsilon``.
   * - ``data_config.tie_order``
     - ``original``
     - ``original`` or ``type``: order inside a tie group.
   * - ``data_config.tie_seed``
     - ``0``
     - Seed of the jitter draws.
   * - ``data_specs.prepend_bos``
     - ``false``
     - Prepends a beginning-of-stream event. :doc:`data_loading`
   * - ``data_specs.mark_projection``
     - ``type_event``
     - ``type_event`` or ``predicate``: the field behind the flat marks.
   * - ``data_specs.dim_subject``, ``dim_object``, ``dim_entity``, ``dim_predicate``
     - ``null``
     - Vocabulary sizes of the structured fields (``dim_entity`` is shared by
       subject and object).
   * - ``data_specs.max_set_size``
     - ``null``
     - Larger sets are truncated, with one warning per split.
   * - ``data_specs.padding_side``
     - ``null`` (tokenizer default ``right``)
     - ``left`` or ``right``. Results do not depend on it.

See :doc:`/api/config` for the configuration classes.
