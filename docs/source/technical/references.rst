Features and references
=======================

EasyTPP reimplements published methods and adds its own extensions. This page lists, for
each feature beyond the models themselves, where it comes from and where it is documented.
Reimplementations are EasyTPP's own code: numbers are not comparable to the original papers.
The models are listed with their papers in :doc:`models/index`.

Sampling, prediction and likelihood
-----------------------------------

.. list-table::
   :header-rows: 1
   :widths: 24 24 26 26

   * - Feature
     - Configuration
     - Documentation
     - Source
   * - Thinning sampler with piecewise segment bounds
     - ``thinning.*``
     - :doc:`thinning_algo`
     - Lewis and Shedler (1979); Ogata (1981)
   * - Quadrature one-step prediction (window-truncated mean, median, type probabilities)
     - ``thinning.one_step_predictor: quadrature``, ``predict_median``
     - :doc:`../user_manual/prediction`
     - Standard point-process survival analysis [DVJ]_
   * - Forecasting from a time point (survival-conditioned sample paths)
     - ``model.forecast(...)``
     - :doc:`../user_manual/prediction`
     - Standard point-process theory [DVJ]_
   * - Likelihood over the observation window (survival after the last event)
     - ``model_config.loglike_window: observation``
     - :doc:`likelihood_integration`
     - Standard point-process likelihood [DVJ]_
   * - Multi-step generation with continued censored draws and a doubling search window
     - ``thinning.num_step_gen``
     - :doc:`../user_manual/prediction`
     - EasyTPP
   * - IntensityFree window-truncated mean and exact mixture median
     - ``thinning.predict_median``
     - :doc:`models/intensityfree`
     - EasyTPP, on the model of Shchur et al. (ICLR 2020)

Data and event representations
------------------------------

.. list-table::
   :header-rows: 1
   :widths: 24 24 26 26

   * - Feature
     - Configuration
     - Documentation
     - Source
   * - Beginning-of-stream event (every real event is scored)
     - ``data_specs.prepend_bos``, ``window_start``
     - :doc:`../user_manual/data_loading`
     - Mei and Eisner, *The Neural Hawkes Process*, NeurIPS 2017,
       `arXiv:1612.09328 <https://arxiv.org/abs/1612.09328>`__; also implemented in
       `HoTPP <https://github.com/ivan-chai/hotpp-benchmark>`__
   * - Structured events: subject, predicate, object and text per event
     - ``subject``, ``predicate``, ``object``, ``text`` fields; ``data_specs.dim_*``
     - :doc:`../user_manual/data_loading`
     - Event representation of LAMP (Shi et al., NeurIPS 2023,
       `arXiv:2305.16646 <https://arxiv.org/abs/2305.16646>`__)
   * - Structured marks in the models (subject and object heads, merged mark embedding)
     - ``model_config.structured_marks``
     - :doc:`../user_manual/data_loading`
     - EasyTPP
   * - Tie statistics and tie policies ``keep``, ``error``, ``jitter``, ``epsilon``
     - ``data_config.tie_policy``
     - :doc:`../user_manual/data_loading`
     - EasyTPP
   * - Grouping simultaneous events (``tie_policy: group``) into set-valued marks;
       Bernoulli set likelihood
     - ``model_config.set_marks``, ``set_distribution: bernoulli``
     - :doc:`../user_manual/data_loading`
     - Chang, Boyd and Smyth, *Probabilistic Modeling for Sequences of Sets in
       Continuous-Time*, AISTATS 2024,
       `arXiv:2312.15045 <https://arxiv.org/abs/2312.15045>`__
   * - Multiset (Poisson-count) marks for groups with repeated types
     - ``set_distribution: count``
     - :doc:`../user_manual/data_loading`
     - EasyTPP
   * - Zero-inflated tie head for IntensityFree
     - ``model_config.tie_head``
     - :doc:`models/intensityfree`
     - Yuan, Grigori and van der Aa (2026),
       `arXiv:2609.21382 <https://arxiv.org/abs/2609.21382>`__
   * - Time-based splits with per-event scoring masks
     - ``easy_tpp.preprocess.time_split``
     - :doc:`../user_manual/data_loading`
     - EasyTPP

Synthetic data
--------------

.. list-table::
   :header-rows: 1
   :widths: 24 24 26 26

   * - Feature
     - Configuration
     - Documentation
     - Source
   * - Poisson, multivariate Hawkes and self-correcting simulators with exact likelihoods
     - ``easy_tpp.simulation``
     - :doc:`../user_manual/simulation`
     - Hawkes (1971); Isham and Westcott (1979); simulation by thinning [DVJ]_

References
----------

.. [DVJ] D. J. Daley and D. Vere-Jones. *An Introduction to the Theory of Point Processes*,
   Volume I, second edition. Springer, 2003.

P. A. W. Lewis and G. S. Shedler. Simulation of nonhomogeneous Poisson processes by thinning.
*Naval Research Logistics Quarterly*, 26(3), 1979.

Y. Ogata. On Lewis' simulation method for point processes. *IEEE Transactions on Information
Theory*, 27(1), 1981.

A. G. Hawkes. Spectra of some self-exciting and mutually exciting point processes.
*Biometrika*, 58(1), 1971.

V. Isham and M. Westcott. A self-correcting point process. *Stochastic Processes and their
Applications*, 8(3), 1979.
