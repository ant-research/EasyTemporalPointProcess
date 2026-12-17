Notebooks
=========

Every notebook runs on a free Colab CPU runtime and uses public data. The experiment and
model notebooks pin their ``easy-tpp`` version in the first cell; the older tutorials install
the latest release, so check the installed version when reproducing a workflow. Open a
notebook in Colab to run it, or on GitHub to read it.
The experiment notebooks (``01`` to ``08``) have two budgets, selected with the
``EASYTPP_BUDGET`` environment variable: ``colab`` (default, a few minutes) and ``full``.

Getting started
---------------

.. list-table::
   :header-rows: 1
   :widths: 28 44 14 14

   * - Notebook
     - What it shows
     - Colab
     - GitHub
   * - **Load and inspect a dataset**
     - Tutorial: load Hub and local data, inspect sequences, build loaders.
     - `Colab <https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/easytpp_1_dataset.ipynb>`__
     - `GitHub <https://github.com/ant-research/EasyTemporalPointProcess/blob/main/notebooks/easytpp_1_dataset.ipynb>`__
   * - **Train and evaluate a model**
     - Tutorial: the train, evaluate and predict pipeline from a config.
     - `Colab <https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/easytpp_3_train_eval.ipynb>`__
     - `GitHub <https://github.com/ant-research/EasyTemporalPointProcess/blob/main/notebooks/easytpp_3_train_eval.ipynb>`__
   * - **Log a run to TensorBoard or Weights & Biases**
     - Tutorial: built-in experiment tracking.
     - `Colab <https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/easytpp_2_tfb_wb.ipynb>`__
     - `GitHub <https://github.com/ant-research/EasyTemporalPointProcess/blob/main/notebooks/easytpp_2_tfb_wb.ipynb>`__

Data and real-world events
--------------------------

.. list-table::
   :header-rows: 1
   :widths: 28 44 14 14

   * - Notebook
     - What it shows
     - Colab
     - GitHub
   * - **Validate the benchmark datasets**
     - Integrity checks and statistics of the five Hub datasets.
     - `Colab <https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/01_datasets.ipynb>`__
     - `GitHub <https://github.com/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/01_datasets.ipynb>`__
   * - **Model simultaneous events (ties)**
     - Tie statistics, loader tie policies, and the IntensityFree tie head against the exact likelihood on simulated data; P(same-time next event), generation and forecasts with ties.
     - `Colab <https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/06_simultaneous_events.ipynb>`__
     - `GitHub <https://github.com/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/06_simultaneous_events.ipynb>`__
   * - **Add a beginning-of-stream event**
     - The opt-in BOS event: batch layout, scored events and the exact likelihood with and without it.
     - `Colab <https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/07_beginning_of_stream.ipynb>`__
     - `GitHub <https://github.com/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/07_beginning_of_stream.ipynb>`__
   * - **Model set-valued marks**
     - Group simultaneous events into sets and recover inclusion probabilities, checked against the exact likelihood; generate and forecast groups.
     - `Colab <https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/08_set_marks.ipynb>`__
     - `GitHub <https://github.com/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/08_set_marks.ipynb>`__
   * - **Explore GDELT and Amazon text reviews**
     - The LAMP datasets from the Hub: fields, time units, same-time events, entity names, presets, and ranking metrics (MRR, Hits@k).
     - `Colab <https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/09_lamp_datasets.ipynb>`__
     - `GitHub <https://github.com/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/09_lamp_datasets.ipynb>`__

Likelihood and simulation
-------------------------

.. list-table::
   :header-rows: 1
   :widths: 28 44 14 14

   * - Notebook
     - What it shows
     - Colab
     - GitHub
   * - **Check models on synthetic Hawkes data**
     - Simulate with `easy_tpp.simulation`, train NHP and THP, and compare with the exact likelihood.
     - `Colab <https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/03_synthetic.ipynb>`__
     - `GitHub <https://github.com/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/03_synthetic.ipynb>`__
   * - **Choose a likelihood integration method**
     - Trapezoid versus Monte Carlo integration of the intensity: bias and variance against exact and dense references.
     - `Colab <https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/04_likelihood_integration.ipynb>`__
     - `GitHub <https://github.com/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/04_likelihood_integration.ipynb>`__

Prediction and forecasting
--------------------------

.. list-table::
   :header-rows: 1
   :widths: 28 44 14 14

   * - Notebook
     - What it shows
     - Colab
     - GitHub
   * - **Predict the next event and forecast ahead**
     - One-step predictors (thinning, quadrature mean and median), multi-step generation, `model.forecast` and time-based splits.
     - `Colab <https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/05_prediction_forecasting.ipynb>`__
     - `GitHub <https://github.com/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/05_prediction_forecasting.ipynb>`__
   * - **Generate multi-step event sequences**
     - Multi-step generation with the padding fix and intensity-free thinning.
     - `Colab <https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/easytpp_multistep_generation.ipynb>`__
     - `GitHub <https://github.com/ant-research/EasyTemporalPointProcess/blob/main/notebooks/easytpp_multistep_generation.ipynb>`__
   * - **Ask probabilistic questions about the future**
     - Hitting-time and A-before-B queries by importance sampling: exact checks, variance against path counting, and an Amazon example.
     - `Colab <https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/10_probabilistic_queries.ipynb>`__
     - `GitHub <https://github.com/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/10_probabilistic_queries.ipynb>`__
   * - **Learn from a stream of tasks with PromptTPP**
     - Streaming (continual) evaluation: time-window tasks, PromptNHP vs fine-tuning, forgetting, and the Hub stream easytpp/amazon_text_stream.
     - `Colab <https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/11_streaming_prompt_tpp.ipynb>`__
     - `GitHub <https://github.com/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/11_streaming_prompt_tpp.ipynb>`__
   * - **Faster sampling with speculative decoding (TPP-SD)**
     - TPP-SD: a small draft model proposes events and a transformer target verifies them in one pass; speed-up, acceptance rate and equality of the sampled distributions.
     - `Colab <https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/12_speculative_sampling.ipynb>`__
     - `GitHub <https://github.com/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/12_speculative_sampling.ipynb>`__

   * - **Model extra per-event fields**
     - FlexTPP categorical and continuous fields: known synthetic distributions, missing values, causality, generated fields, and GDELT entity IDs.
     - `Colab <https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/13_event_fields.ipynb>`__
     - `GitHub <https://github.com/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/13_event_fields.ipynb>`__

   * - **Use EasyTPP from an agent (MCP server)**
     - Discover stdio tools, inspect Hawkes data, train a tiny NHP, read and diagnose reports, and forecast with uncertainty through MCP.
     - `Colab <https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/14_mcp_server.ipynb>`__
     - `GitHub <https://github.com/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/14_mcp_server.ipynb>`__

Models
------

One notebook per model: train on a small dataset, evaluate, predict, generate and forecast, show a model-specific feature, and run the checks the model passes. Each row also links the model's page in the technical details.

.. list-table::
   :header-rows: 1
   :widths: 22 40 12 12 14

   * - Notebook
     - What it shows
     - Colab
     - GitHub
     - Model page
   * - **Train and use RMTPP**
     - Train, evaluate, predict and forecast; the exponential intensity and its exact integral.
     - `Colab <https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/models/rmtpp.ipynb>`__
     - `GitHub <https://github.com/ant-research/EasyTemporalPointProcess/blob/main/notebooks/models/rmtpp.ipynb>`__
     - :doc:`RMTPP <../technical/models/rmtpp>`
   * - **Train and use NHP**
     - Train, evaluate, predict and forecast; the continuous-time cell decay between events.
     - `Colab <https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/models/nhp.ipynb>`__
     - `GitHub <https://github.com/ant-research/EasyTemporalPointProcess/blob/main/notebooks/models/nhp.ipynb>`__
     - :doc:`NHP <../technical/models/nhp>`
   * - **Train and use FullyNN**
     - Train, evaluate, predict and forecast; the cumulative hazard network and defective next-event distributions.
     - `Colab <https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/models/fullynn.ipynb>`__
     - `GitHub <https://github.com/ant-research/EasyTemporalPointProcess/blob/main/notebooks/models/fullynn.ipynb>`__
     - :doc:`FullyNN <../technical/models/fullynn>`
   * - **Train and use SAHP**
     - Train, evaluate, predict and forecast; intensity curves after different histories.
     - `Colab <https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/models/sahp.ipynb>`__
     - `GitHub <https://github.com/ant-research/EasyTemporalPointProcess/blob/main/notebooks/models/sahp.ipynb>`__
     - :doc:`SAHP <../technical/models/sahp>`
   * - **Train and use THP**
     - Train, evaluate, predict and forecast; intensity curves after different histories.
     - `Colab <https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/models/thp.ipynb>`__
     - `GitHub <https://github.com/ant-research/EasyTemporalPointProcess/blob/main/notebooks/models/thp.ipynb>`__
     - :doc:`THP <../technical/models/thp>`
   * - **Train and use IntensityFree**
     - Train, evaluate, predict and forecast; the log-normal mixture and direct sampling.
     - `Colab <https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/models/intensityfree.ipynb>`__
     - `GitHub <https://github.com/ant-research/EasyTemporalPointProcess/blob/main/notebooks/models/intensityfree.ipynb>`__
     - :doc:`IntensityFree <../technical/models/intensityfree>`
   * - **Train and use ODETPP**
     - Train, evaluate, predict and forecast; the ODE settings (tanh dynamics, RK4 substeps).
     - `Colab <https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/models/odetpp.ipynb>`__
     - `GitHub <https://github.com/ant-research/EasyTemporalPointProcess/blob/main/notebooks/models/odetpp.ipynb>`__
     - :doc:`ODETPP <../technical/models/odetpp>`
   * - **Train and use AttNHP**
     - Train, evaluate, predict and forecast; intensity curves from query-time attention.
     - `Colab <https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/models/attnhp.ipynb>`__
     - `GitHub <https://github.com/ant-research/EasyTemporalPointProcess/blob/main/notebooks/models/attnhp.ipynb>`__
     - :doc:`AttNHP <../technical/models/attnhp>`
   * - **Train and use WSMTHP**
     - Train, evaluate, predict and forecast; the score-matching settings.
     - `Colab <https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/models/wsmthp.ipynb>`__
     - `GitHub <https://github.com/ant-research/EasyTemporalPointProcess/blob/main/notebooks/models/wsmthp.ipynb>`__
     - :doc:`WSMTHP <../technical/models/wsmthp>`
   * - **Train and use S2P2**
     - Train, evaluate, predict and forecast; the state-space layer stack and intensity curves.
     - `Colab <https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/models/s2p2.ipynb>`__
     - `GitHub <https://github.com/ant-research/EasyTemporalPointProcess/blob/main/notebooks/models/s2p2.ipynb>`__
     - :doc:`S2P2 <../technical/models/s2p2>`
   * - **Train and use ITHP**
     - Train, evaluate, predict and forecast; the attention and decoder configuration.
     - `Colab <https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/models/ithp.ipynb>`__
     - `GitHub <https://github.com/ant-research/EasyTemporalPointProcess/blob/main/notebooks/models/ithp.ipynb>`__
     - :doc:`ITHP <../technical/models/ithp>`
   * - **Zero-shot inference with FIM-PP**
     - Released weights, zero-shot evaluation with training sequences as context, a small NHP for reference.
     - `Colab <https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/models/fimpp.ipynb>`__
     - `GitHub <https://github.com/ant-research/EasyTemporalPointProcess/blob/main/notebooks/models/fimpp.ipynb>`__
     - :doc:`FIM-PP <../technical/models/fimpp>`
   * - **Train and use FlexTPP**
     - Train, evaluate, predict and forecast; the learned spline-flow inter-event density.
     - `Colab <https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/models/flextpp.ipynb>`__
     - `GitHub <https://github.com/ant-research/EasyTemporalPointProcess/blob/main/notebooks/models/flextpp.ipynb>`__
     - :doc:`FlexTPP <../technical/models/flextpp>`

Model-specific walkthroughs
---------------------------

.. list-table::
   :header-rows: 1
   :widths: 28 44 14 14

   * - Notebook
     - What it shows
     - Colab
     - GitHub
   * - **Use log-space statistics in IntensityFree**
     - Why IntensityFree needs log-space inter-event time statistics.
     - `Colab <https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/easytpp_intensityfree_log_stats.ipynb>`__
     - `GitHub <https://github.com/ant-research/EasyTemporalPointProcess/blob/main/notebooks/easytpp_intensityfree_log_stats.ipynb>`__
   * - **Preprocess EHRSHOT for S2P2**
     - Build an event-sequence dataset from the raw EHRSHOT data, with procedure codes as marks.
     - `Colab <https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/s2p2_preprocess_ehrshot_cpt4.ipynb>`__
     - `GitHub <https://github.com/ant-research/EasyTemporalPointProcess/blob/main/notebooks/s2p2_preprocess_ehrshot_cpt4.ipynb>`__
   * - **Check that every model trains and reloads**
     - Every model trains, improves, reloads identically and is scored on the same events; parameter counts and timing.
     - `Colab <https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/02_model_checks.ipynb>`__
     - `GitHub <https://github.com/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/02_model_checks.ipynb>`__
