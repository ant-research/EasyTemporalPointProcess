:html_theme.sidebar_secondary.remove: true

Home
====

.. raw:: html

   <div class="easytpp-hero">
     <h2>EasyTPP</h2>
     <p class="hero-description">A PyTorch toolkit for temporal point processes (TPPs): train, evaluate and generate event sequences with 14 neural TPP models, shared presets and reproducible evaluation.</p>
     <div class="hero-actions">
       <a class="hero-primary" href="user_manual/quick_start.html">Start an experiment <span aria-hidden="true">↗</span></a>
       <div class="install-command"><code id="install-command">pip install easy-tpp</code><button id="copy-install" type="button" aria-label="Copy pip install command">Copy</button></div>
     </div>
     <p id="copy-status" class="visually-hidden" role="status"></p>
     <div class="hero-badges" aria-label="Project links">
       <a class="hero-pill" href="https://pypi.org/project/easy-tpp/">PyPI <span aria-hidden="true">↗</span></a>
       <a class="hero-pill" href="https://github.com/ant-research/EasyTemporalPointProcess/blob/main/LICENCE">Apache-2.0</a>
       <a class="hero-pill" href="https://github.com/ant-research/EasyTemporalPointProcess/actions/workflows/tests.yaml">CI status <span aria-hidden="true">↗</span></a>
     </div>
   </div>

Features
--------

* **14 neural TPP models** behind one API: :doc:`model details <technical/models/index>`.
* **Presets and typed configs**: ``Config.preset(model, dataset)`` gives a ready-to-run setup, see :doc:`configuration <user_manual/configuration>`.
* **Training controls**: opt-in reduce-on-plateau learning-rate schedule, divergence guard, learning-rate probe and training controllers; run reports with curve diagnostics and opt-in JSON export, see :doc:`training <user_manual/training>`.
* **Data**: Hugging Face Hub datasets, local files, time rescaling and time-based splits, see :doc:`data loading <user_manual/data_loading>`.
* **Extra per-event fields**: categorical and continuous attributes via ``data_specs.event_fields``, modeled by FlexTPP, see :doc:`data loading <user_manual/data_loading>`.
* **Prediction and generation**: thinning or exact quadrature, multi-step generation and forecasting, see :doc:`prediction <user_manual/prediction>`.
* **Simulation** of Poisson, Hawkes and self-correcting processes with exact likelihoods, see :doc:`simulation <user_manual/simulation>`.
* **Simultaneous events, set-valued marks and beginning-of-stream events**, see :doc:`features and references <technical/references>`.
* **Hyper-parameter optimisation** with Optuna, see :doc:`hpo <user_manual/hpo>`.
* **Agent support**: ``AGENTS.md``, agent skills, an optional MCP server and ``llms.txt``, see :doc:`using EasyTPP with agents <user_manual/agents>`.

Quick start
-----------

.. code-block:: python

   from easy_tpp.config_factory import Config
   from easy_tpp.runner import Runner

   config = Config.preset(
       "NHP", "taxi",
       overrides=["trainer_config.max_epoch=1", "trainer_config.gpu=-1"],
   )
   runner = Runner.build_from_config(config)
   runner.run()

Notebooks
---------

Task-oriented walkthroughs, from loading a dataset to simultaneous events and forecasting,
all runnable on a free Colab CPU: see the :doc:`notebooks page <user_manual/notebooks>`.

What's new
----------

:doc:`Version 0.8.0 <changelog>` adds set-valued and multiset marks, an opt-in
beginning-of-stream event and fixes to left padding, IntensityFree prediction and
multi-step generation.

Build your next experiment
--------------------------

.. grid:: 1 1 3 3
   :gutter: 3
   :class-container: home-cards

   .. grid-item-card:: Features
      :link: user_manual/configuration
      :link-type: doc

      Start from packaged presets. Configure data, early stopping, evaluation,
      and hyperparameter search in one pipeline.

      +++
      Configure a run →

   .. grid-item-card:: Models
      :link: technical/models/index
      :link-type: doc

      Explore recurrent, attention, ODE, and state-space implementations,
      with code-grounded objectives and shipped presets.

      +++
      Meet the models →

   .. grid-item-card:: Notebooks
      :link: user_manual/notebooks
      :link-type: doc

      Load a dataset, inspect a training run, or walk through multi-step
      generation on GitHub and Colab.

      +++
      Open a notebook →

Cite
----

If EasyTPP supports your work, please use the ICLR 2024 citation:

.. code-block:: bibtex

   @inproceedings{xue2024easytpp,
         title={EasyTPP: Towards Open Benchmarking Temporal Point Processes},
         author={Siqiao Xue and Xiaoming Shi and Zhixuan Chu and Yan Wang and Hongyan Hao and Fan Zhou and Caigao Jiang and Chen Pan and James Y. Zhang and Qingsong Wen and Jun Zhou and Hongyuan Mei},
         booktitle = {International Conference on Learning Representations (ICLR)},
         year = {2024},
         url ={https://arxiv.org/abs/2307.08097}
   }

.. toctree::
   :hidden:
   :maxdepth: 2

   Home <self>
   Technical details <technical/index>
   User manual <user_manual/index>
   API reference <api/index>
   Changelog <changelog>
