:html_theme.sidebar_secondary.remove: true

Home
====

.. raw:: html

   <div class="easytpp-hero">
     <h2>EasyTPP</h2>
     <p class="hero-description">A PyTorch toolkit for temporal point processes (TPPs): train, evaluate and generate event sequences with 11 neural models, shared presets and reproducible evaluation.</p>
     <div class="hero-actions">
       <a class="hero-primary" href="user_manual/quick_start.html">Start an experiment <span aria-hidden="true">↗</span></a>
       <div class="install-command"><code id="install-command">pip install easy-tpp</code><button id="copy-install" type="button" aria-label="Copy pip install command">Copy</button></div>
     </div>
     <p id="copy-status" class="visually-hidden" role="status"></p>
     <div class="hero-badges" aria-label="Project links">
       <a class="hero-pill" href="https://pypi.org/project/easy-tpp/">PyPI <span aria-hidden="true">↗</span></a>
       <a class="hero-pill" href="https://github.com/ant-research/EasyTemporalPointProcess/blob/main/LICENCE">Apache-2.0</a>
       <a class="hero-pill" href="https://github.com/ant-research/EasyTemporalPointProcess/actions/workflows/tests.yaml">CI status <span aria-hidden="true">↗</span></a>
       <img class="hero-visitors" src="https://visitor-badge.laobi.icu/badge?page_id=ant-research.EasyTemporalPointProcess.docs&amp;left_text=Visitors&amp;left_color=%23317873&amp;right_color=%23555555" alt="Visitor count" height="20" loading="lazy">
     </div>
   </div>

Leaderboard
-----------

One place to compare models across datasets, with explicit metric definitions
and seed-level uncertainty. Release results will appear here when available.

.. raw:: html

   <div id="leaderboard" class="leaderboard" aria-label="EasyTPP model leaderboard">
     <div id="dataset-tabs" class="dataset-tabs" role="tablist" aria-label="Dataset"></div>
     <div class="leaderboard-toolbar">
       <div class="metric-control">
         <label for="leaderboard-metric">Evaluation metric</label>
         <div class="metric-input"><select id="leaderboard-metric" aria-describedby="metric-description" disabled><option>Loading metrics…</option></select><button id="metric-help" type="button" class="metric-help" aria-label="Explain selected metric" aria-expanded="false" aria-controls="metric-description">?</button></div>
       </div>
       <button id="download-csv" type="button" class="download-csv" disabled>Download CSV <span aria-hidden="true">↓</span></button>
     </div>
     <p id="metric-description" class="metric-description"></p>
     <div id="dataset-panel" role="tabpanel" tabindex="0">
       <div id="leaderboard-state" class="leaderboard-state" role="status" aria-live="polite">
         <span class="state-symbol" aria-hidden="true">↗</span>
         <p class="state-eyebrow">Next release</p>
         <p id="leaderboard-message" class="state-message">Benchmark results are coming with the next release.</p>
         <p id="leaderboard-detail">Explore the models and evaluation conventions while the release runs are prepared.</p>
         <a href="technical/models/index.html">Explore the models <span aria-hidden="true">→</span></a>
       </div>
       <div id="leaderboard-table" aria-label="Ranked model results" hidden></div>
     </div>
     <noscript><p class="leaderboard-noscript">Benchmark results are coming with the next release. Enable JavaScript for dataset filters and CSV export.</p></noscript>
   </div>

:doc:`How metrics are computed <technical/likelihood_integration>` ·
:doc:`Datasets <technical/datasets>` ·
:doc:`Leaderboard data contract <technical/leaderboard_schema>`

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
