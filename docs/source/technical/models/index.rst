Models
======

The reference implementations share the EasyTPP runner and data pipeline.
Their training objectives and likelihood integration paths differ; consult
the individual page before comparing evaluations.

Feature matrix
--------------

Derived from the model classes (``supports_*`` flags and the config checks in
``easy_tpp/config_factory/schema.py``). "Quadrature" is
``thinning.one_step_predictor: quadrature`` (:doc:`../thinning_algo`);
``forecast()`` is ``BaseModel.forecast``; ``structured_marks``, ``set_marks``
and ``tie_head`` are ``model_config`` switches (see :doc:`/user_manual/data_loading`);
"score_mask" is the scored-suffix likelihood (:doc:`../likelihood_integration`).

.. list-table::
   :header-rows: 1

   * - Model
     - Quadrature one-step prediction
     - ``forecast()``
     - ``structured_marks``
     - ``set_marks``
     - ``tie_head``
     - ``score_mask`` scoring
   * - RMTPP
     - yes
     - yes
     - yes
     - yes
     - no
     - yes
   * - NHP
     - yes
     - yes
     - yes
     - yes
     - no
     - yes
   * - PromptNHP
     - yes
     - yes
     - no (d)
     - no (d)
     - no (d)
     - yes (e)
   * - FullyNN
     - yes
     - yes
     - yes
     - no
     - no
     - yes
   * - SAHP
     - yes
     - yes
     - yes
     - yes
     - no
     - yes
   * - THP
     - yes
     - yes
     - yes
     - yes
     - no
     - yes
   * - FlexTPP
     - no (own predictor)
     - yes (direct sampling)
     - no
     - no
     - no
     - yes (exact)
   * - IntensityFree
     - no (own predictor)
     - yes (no ``tie_head``)
     - yes
     - no
     - yes
     - yes (no ``tie_head``)
   * - ODETPP
     - yes
     - yes
     - yes
     - yes
     - no
     - yes
   * - AttNHP
     - yes
     - yes
     - yes
     - yes
     - no
     - yes
   * - WSMTHP
     - yes
     - yes (a)
     - yes
     - no (b)
     - no
     - yes (a)
   * - S2P2
     - yes
     - yes
     - no
     - no
     - no
     - yes
   * - ITHP
     - yes
     - yes
     - yes
     - yes (c)
     - no
     - yes

Notes.

* ``forecast()`` also needs a ``thinning`` configuration. With
  ``set_marks`` it samples a group at every event; IntensityFree with
  ``tie_head`` samples forecast paths directly from its own distribution.
* ``set_marks`` does not support ``score_mask`` batches; multi-step generation
  and ``forecast()`` generate groups. Combined with ``structured_marks`` it
  scores, predicts, generates and forecasts groups of subject-predicate-object events.
* (a) WSMTHP with ``model_specs.with_survival: true`` needs
  ``model_specs.max_observed_time`` for ``forecast()`` and ``score_mask``
  scoring; otherwise ``NotImplementedError``.
* (b) WSMTHP does not support ``set_marks``: its training loss is score
  matching and does not pass through the shared likelihood, so the option is
  rejected at configuration time.
* (c) ITHP with ``model_specs.integration_method: fixed_grid`` does not
  expose per-type intensities at the events and raises ``NotImplementedError``
  with ``set_marks``.

* (d) PromptNHP rejects ``structured_marks``, ``set_marks`` and ``tie_head`` at configuration time.
* (e) PromptNHP scores ``score_mask`` batches with the prompts, but the key loss is added only to the
  plain likelihood.

.. toctree::
   :maxdepth: 1

   rmtpp
   nhp
   prompt_nhp
   fimpp
   fullynn
   sahp
   thp
   intensityfree
   flextpp
   odetpp
   attnhp
   wsmthp
   s2p2
   ithp
