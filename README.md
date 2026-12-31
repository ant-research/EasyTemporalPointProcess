# EasyTPP [ICLR 2024]

<div align="center">
  <a href="https://ant-research.github.io/EasyTemporalPointProcess/"><img alt="Project site" src="https://img.shields.io/badge/project%20site-docs-317873"></a>
  <a href="https://pypi.org/project/easy-tpp/"><img alt="PyPI version" src="https://img.shields.io/pypi/v/easy-tpp.svg?color=b7534"></a>
  <a href="https://pypi.org/project/easy-tpp/"><img alt="Python version" src="https://img.shields.io/badge/python-3.10+-blue.svg"></a>
  <a href="LICENCE"><img alt="Code license" src="https://img.shields.io/badge/license-Apache%202.0-000000.svg?color=f5de53"></a>
  <a href="https://github.com/ant-research/EasyTemporalPointProcess/actions/workflows/tests.yaml"><img alt="Tests" src="https://github.com/ant-research/EasyTemporalPointProcess/actions/workflows/tests.yaml/badge.svg"></a>
</div>
<div align="center">
  <a href="https://pepy.tech/project/easy-tpp"><img alt="Downloads" src="https://static.pepy.tech/personalized-badge/easy-tpp?period=total&units=international_system&left_color=black&right_color=blue&left_text=Downloads"></a>
  <a href="https://huggingface.co/easytpp"><img alt="Hugging Face" src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-EasyTPP-ffc107?color=ffc107"></a>
  <a href="https://github.com/ant-research/EasyTemporalPointProcess/commits/main"><img alt="Last commit" src="https://img.shields.io/github/last-commit/ant-research/EasyTemporalPointProcess"></a>
  <a href="https://github.com/ant-research/EasyTemporalPointProcess/issues"><img alt="Open issues" src="https://img.shields.io/github/issues-raw/ant-research/EasyTemporalPointProcess"></a>
</div>
<p align="center">
  <b><a href="https://ant-research.github.io/EasyTemporalPointProcess/">Documentation</a></b> |
  <b><a href="https://ant-research.github.io/EasyTemporalPointProcess/user_manual/notebooks.html">Notebooks</a></b> |
  <b><a href="https://ant-research.github.io/EasyTemporalPointProcess/changelog.html">Changelog</a></b> |
  <b><a href="https://pypi.org/project/easy-tpp/">PyPI</a></b>
</p>

`EasyTPP` is a PyTorch toolkit for [temporal point processes](https://mathworld.wolfram.com/TemporalPointProcess.html)
(TPPs): train, evaluate, predict and generate event sequences with 14 neural TPP models, ready-made presets,
public benchmark datasets and reproducible evaluation.

```shell
pip install easy-tpp
```

Documentation: **https://ant-research.github.io/EasyTemporalPointProcess/**

<span id='top'/>

| <a href='#news'>News</a> | <a href='#features'>Features</a> | <a href='#model-list'>Models</a> | <a href='#dataset'>Datasets</a> | <a href='#quick-start'>Quick Start</a> | <a href='#notebooks'>Notebooks</a> | <a href='#experiments'>Running Experiments</a> | <a href='#doc'>Documentation</a> | <a href='#citation'>Citation</a> | <a href='#acknowledgment'>Acknowledgment</a> |

## News <a href='#top'>[Back to Top]</a>
<span id='news'/>

- ![new](https://img.alicdn.com/imgextra/i4/O1CN01kUiDtl1HVxN6G56vN_!!6000000000764-2-tps-43-19.png) [12-31-2026] Released `EasyTPP` [v0.13.1](https://github.com/ant-research/EasyTemporalPointProcess/releases/tag/v0.13.1) on PyPI: opt-in model selection on a ranking metric (`trainer_config.selection_metric`) and two bug fixes from community contributions (Hawkes log-likelihood after long gaps; ranking baselines with `prepend_bos`).
- [12-16-2026] Released `EasyTPP` [v0.13.0](https://github.com/ant-research/EasyTemporalPointProcess/releases/tag/v0.13.0) on PyPI: opt-in automatic-training controls (learning-rate schedule, divergence guard, learning-rate probe), run reports and diagnostics, and agent support (AGENTS.md, agent skills and an optional MCP server).
- ![new](https://img.alicdn.com/imgextra/i4/O1CN01kUiDtl1HVxN6G56vN_!!6000000000764-2-tps-43-19.png) [12-14-2026] Released `EasyTPP` [v0.12.0](https://github.com/ant-research/EasyTemporalPointProcess/releases/tag/v0.12.0) on PyPI: FlexTPP models extra per-event fields (categorical and continuous), with a [notebook](notebooks/experiments/13_event_fields.ipynb).
- ![new](https://img.alicdn.com/imgextra/i4/O1CN01kUiDtl1HVxN6G56vN_!!6000000000764-2-tps-43-19.png) [12-14-2026] Released `EasyTPP` [v0.11.1](https://github.com/ant-research/EasyTemporalPointProcess/releases/tag/v0.11.1) on PyPI: fixes for FIM-PP time-split likelihoods, A-before-B queries, restored time scales and IntensityFree tail sampling, and a data format for extra per-event fields.
<details>
  <summary>Click to see previous news</summary>
  <p>
- [12-13-2026] Released `EasyTPP` [v0.11.0](https://github.com/ant-research/EasyTemporalPointProcess/releases/tag/v0.11.0) on PyPI: [FIM-PP](https://arxiv.org/abs/2509.24762) for zero-shot inference, FlexTPP with a spline-flow time head, [TPP-SD](https://arxiv.org/abs/2507.09252) speculative sampling, and count-based baselines for ranking and set metrics.
- [12-10-2026] Released `EasyTPP` [v0.10.1](https://github.com/ant-research/EasyTemporalPointProcess/releases/tag/v0.10.1) on PyPI: a stabilisation release with fixes for AttNHP with structured marks, best-checkpoint weights after training, log-likelihood units with rescaled time and checkpoint loading.
- [12-10-2026] Released `EasyTPP` [v0.10.0](https://github.com/ant-research/EasyTemporalPointProcess/releases/tag/v0.10.0) on PyPI: PromptNHP for streaming event data (a reimplementation of [PromptTPP](https://arxiv.org/abs/2310.04993)), streaming evaluation tools, and calendar-time GDELT and Amazon streams on the Hub.
- [12-09-2026] Released `EasyTPP` [v0.9.0](https://github.com/ant-research/EasyTemporalPointProcess/releases/tag/v0.9.0) on PyPI: generation and forecasting with simultaneous events, groups of subject-predicate-object events, hitting-time queries, ranking metrics, and the GDELT and Amazon text-review datasets.
- [12-09-2026] GDELT and Amazon text reviews from [LAMP](https://arxiv.org/abs/2305.16646) are on the Hugging Face Hub ([`easytpp/gdelt`](https://huggingface.co/datasets/easytpp/gdelt), [`easytpp/amazon_text`](https://huggingface.co/datasets/easytpp/amazon_text)) with presets.
- [12-08-2026] Released `EasyTPP` [v0.8.0](https://github.com/ant-research/EasyTemporalPointProcess/releases/tag/v0.8.0) on PyPI: set-valued and multiset marks for simultaneous events, an opt-in beginning-of-stream event, FullyNN learning event types by default, and fixes for left padding, IntensityFree prediction, long waits in multi-step generation and `forecast()`.
- [12-07-2026] Released `EasyTPP` [v0.7.0](https://github.com/ant-research/EasyTemporalPointProcess/releases/tag/v0.7.0) on PyPI: quadrature one-step prediction, `model.forecast()` and time-based splits; exact multi-step generation; simultaneous events (tie policies and an IntensityFree tie head); structured subject–predicate–object events; new metrics and per-model notebooks.
- [12-04-2026] Released `EasyTPP` [v0.6.0](https://github.com/ant-research/EasyTemporalPointProcess/releases/tag/v0.6.0) on PyPI: training guards (optional gradient clipping, clear errors on non-finite loss), a log-spaced thinning bound grid, a stable ODETPP preset, S2P2 memory fixes and a [redesigned documentation site](https://ant-research.github.io/EasyTemporalPointProcess/).
- [12-02-2026] Released `EasyTPP` [v0.5.0](https://github.com/ant-research/EasyTemporalPointProcess/releases/tag/v0.5.0) and [v0.5.1](https://github.com/ant-research/EasyTemporalPointProcess/releases/tag/v0.5.1) on PyPI: typed configs and ready-made presets for every model and dataset (`Config.preset`), `easy_tpp.simulation` (Poisson, multivariate Hawkes and self-correcting processes with exact likelihoods), much faster thinning, and [experiment notebooks](notebooks/experiments/).
- [12-01-2026] Released `EasyTPP` [v0.4.0](https://github.com/ant-research/EasyTemporalPointProcess/releases/tag/0.4.0) on PyPI: a correctness release with fixes across models, a contract test suite for every model, and the [iTHP](https://arxiv.org/abs/2405.16059) model (KDD'24). Python 3.10+ is required.
- [04-10-2026] Added the [WSMTHP](https://arxiv.org/abs/2410.04037) model, based on the WSM method presented at NeurIPS'2024.
- [11-06-2025] `EasyTPP` became PyTorch-only; TensorFlow support was removed.
- [11-05-2025] Added the [S2P2](https://openreview.net/pdf?id=74SvE2GZwW) model, presented at NeurIPS'2025.
- [02-17-2024] All datasets are published on the [Hugging Face Hub](https://huggingface.co/easytpp) and load through the `datasets` API.
- [01-16-2024] [EasyTPP: Towards Open Benchmarking Temporal Point Process](https://arxiv.org/abs/2307.08097) was accepted by ICLR'2024.
- [09-30-2023] We published two textual event sequence datasets [GDELT](https://drive.google.com/drive/folders/1Ms-ATMMFf6v4eesfJndyuPLGtX58fCnk) and [Amazon-text-review](https://drive.google.com/drive/folders/1-SLYyrl7ucEG7NpSIF0eSoG9zcbZagZw) that are used in [LAMP](https://arxiv.org/abs/2305.16646), where LLM can be applied for event prediction! See [Documentation](https://ant-research.github.io/EasyTemporalPointProcess/technical/datasets.html) for more details.
- [09-30-2023] [Language Model Can Improve Event Prediction by Few-Shot Abductive Reasoning](https://arxiv.org/abs/2305.16646) (LAMP) and [Prompt-augmented Temporal Point Process for Streaming Event Sequence](https://arxiv.org/abs/2310.04993) (PromptTPP) were accepted by NeurIPS'2023!
- [09-02-2023] We published two non-anthropogenic datasets [earthquake](https://drive.google.com/drive/folders/1ubeIz_CCNjHyuu6-XXD0T-gdOLm12rf4) and [volcano eruption](https://drive.google.com/drive/folders/1KSWbNi8LUwC-dxz1T5sOnd9zwAot95Tp?usp=drive_link)! See <a href='#dataset'>Dataset</a> for details.
- [05-29-2023] We released ``EasyTPP`` v0.0.1!
- [12-27-2022] [Bellman Meets Hawkes: Model-Based Reinforcement Learning via Temporal Point Processes](https://arxiv.org/abs/2201.12569) was accepted by AAAI'2023!
- [10-01-2022] [HYPRO: A Hybridly Normalized Probabilistic Model for Long-Horizon Prediction of Event Sequences](https://arxiv.org/abs/2210.01753) was accepted by NeurIPS'2022!
- [05-01-2022] We started to develop `EasyTPP`.</p>
</details>

## Features <a href='#top'>[Back to Top]</a>
<span id='features'/>

- **14 neural TPP models in PyTorch**, from RMTPP and the Neural Hawkes Process to transformer, ODE and state-space models, behind one model API.
- **Configurable with presets**: typed configs validate keys and values; `Config.preset(model, dataset)` gives a ready-to-run configuration for every model and benchmark dataset, with dict or command-line style overrides.
- **Training controls**: opt-in reduce-on-plateau learning-rate schedule, divergence guard, learning-rate probe and training controllers; run reports with curve diagnostics and opt-in JSON export. See [training](https://ant-research.github.io/EasyTemporalPointProcess/user_manual/training.html).
- **Data**: seven real-world datasets on the Hugging Face Hub (including GDELT and Amazon reviews with text from LAMP), plus local JSON, JSON Lines and pickle files; time rescaling; time-based splits.
- **Extra per-event fields**: categorical and continuous attributes via `data_specs.event_fields`, modeled by FlexTPP. See [data loading](https://ant-research.github.io/EasyTemporalPointProcess/user_manual/data_loading.html).
- **Prediction and generation**: next-event prediction by thinning or by exact quadrature, multi-step generation and forecasting from any time point.
- **Simulation**: synthetic Poisson, Hawkes and self-correcting processes with exact log-likelihoods, for testing and benchmarking.
- **Real-world event data**: events at the same timestamp (tie policies, grouping into set-valued marks following [Chang et al., AISTATS 2024](https://arxiv.org/abs/2312.15045) ([notebook 08](notebooks/experiments/08_set_marks.ipynb)), and an IntensityFree tie head following [Yuan et al., 2026](https://arxiv.org/abs/2609.21382); [notebook 06](notebooks/experiments/06_simultaneous_events.ipynb)); structured subject–predicate–object events with text, as in [LAMP](https://arxiv.org/abs/2305.16646); an optional beginning-of-stream event as in the [Neural Hawkes Process](https://arxiv.org/abs/1612.09328) ([notebook 07](notebooks/experiments/07_beginning_of_stream.ipynb)).
- **Hyper-parameter optimisation** with [Optuna](https://github.com/optuna/optuna) (`pip install 'easy-tpp[hpo]'`).
- **Agent support**: [AGENTS.md](AGENTS.md), [agent skills](skills/), optional MCP server (`pip install 'easy-tpp[mcp]'`, `easytpp-mcp`) and `llms.txt`. See [using EasyTPP with agents](https://ant-research.github.io/EasyTemporalPointProcess/user_manual/agents.html).
- **Tested**: contract and property tests on every model, CI on Python 3.10–3.13.

Where each feature comes from, and which ones are EasyTPP's own additions, is listed on the [features and references](https://ant-research.github.io/EasyTemporalPointProcess/technical/references.html) page.

## Model List <a href='#top'>[Back to Top]</a>
<span id='model-list'/>

| No  | Publication |     Model     | Paper                                                                                                                                    | Implementation | Notebook |
|:---:|:-----------:|:-------------:|:-----------------------------------------------------------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------- |:--------:|
|  1  |   KDD'16    |     RMTPP     | [Recurrent Marked Temporal Point Processes: Embedding Event History to Vector](https://www.kdd.org/kdd2016/papers/files/rpp1081-duA.pdf) | [PyTorch](easy_tpp/model/rmtpp.py) | [Notebook](notebooks/models/rmtpp.ipynb) |
|  2  | NeurIPS'17  |      NHP      | [The Neural Hawkes Process: A Neurally Self-Modulating Multivariate Point Process](https://arxiv.org/abs/1612.09328)                     | [PyTorch](easy_tpp/model/nhp.py) | [Notebook](notebooks/models/nhp.ipynb) |
|  3  | NeurIPS'19  |    FullyNN    | [Fully Neural Network based Model for General Temporal Point Processes](https://arxiv.org/abs/1905.09690)                                | [PyTorch](easy_tpp/model/fullynn.py) | [Notebook](notebooks/models/fullynn.ipynb) |
|  4  |   ICML'20   |     SAHP      | [Self-Attentive Hawkes process](https://arxiv.org/abs/1907.07561)                                                                        | [PyTorch](easy_tpp/model/sahp.py) | [Notebook](notebooks/models/sahp.ipynb) |
|  5  |   ICML'20   |      THP      | [Transformer Hawkes process](https://arxiv.org/abs/2002.09291)                                                                           | [PyTorch](easy_tpp/model/thp.py) | [Notebook](notebooks/models/thp.ipynb) |
|  6  |   ICLR'20   | IntensityFree | [Intensity-Free Learning of Temporal Point Processes](https://arxiv.org/abs/1909.12127)                                                  | [PyTorch](easy_tpp/model/intensity_free.py) | [Notebook](notebooks/models/intensityfree.ipynb) |
|  7  |   ICLR'21   |    ODETPP     | [Neural Spatio-Temporal Point Processes (simplified)](https://arxiv.org/abs/2011.04583)                                                  | [PyTorch](easy_tpp/model/ode_tpp.py) | [Notebook](notebooks/models/odetpp.ipynb) |
|  8  |   ICLR'22   |    AttNHP     | [Transformer Embeddings of Irregularly Spaced Events and Their Participants](https://arxiv.org/abs/2201.00044)                           | [PyTorch](easy_tpp/model/attnhp.py) | [Notebook](notebooks/models/attnhp.ipynb) |
|  9  | NeurIPS'24  |    WSMTHP     | [Is Score Matching Suitable for Estimating Point Processes?](https://arxiv.org/abs/2410.04037)                                           | [PyTorch](easy_tpp/model/wsm_thp.py) | [Notebook](notebooks/models/wsmthp.ipynb) |
| 10  | NeurIPS'25  |     S2P2      | [Deep Continuous-Time State-Space Models for Marked Event Sequences](https://openreview.net/pdf?id=74SvE2GZwW)                           | [PyTorch](easy_tpp/model/s2p2.py) | [Notebook](notebooks/models/s2p2.ipynb) |
| 11  | KDD'24 | ITHP (iTHP) | [Interpretable Transformer Hawkes Process](https://arxiv.org/abs/2405.16059) | [PyTorch](easy_tpp/model/ithp.py) | [Notebook](notebooks/models/ithp.ipynb) |
| 12  | NeurIPS'23 |  PromptNHP    | [Prompt-augmented Temporal Point Process for Streaming Event Sequence](https://arxiv.org/abs/2310.04993) | [PyTorch](easy_tpp/model/prompt_nhp.py) | [Notebook](notebooks/experiments/11_streaming_prompt_tpp.ipynb) |
| 13  | ICLR'26 |    FIM-PP     | [In-Context Learning of Temporal Point Processes with Foundation Inference Models](https://arxiv.org/abs/2509.24762) | [PyTorch](easy_tpp/model/fimpp.py) | [Notebook](notebooks/models/fimpp.ipynb) |
| 14  | NeurIPS'25 |   FlexTPP     | [Transformers for Mixed-type Event Sequences](https://openreview.net/forum?id=MtwsRjPZhf) | [PyTorch](easy_tpp/model/flextpp.py) | [Notebook](notebooks/models/flextpp.ipynb) |

Each model has a page with its formulation, reference and preset in the [technical details](https://ant-research.github.io/EasyTemporalPointProcess/technical/models/index.html). Each model also has a short notebook (runs on a free Colab CPU) showing how to train, evaluate, predict, generate and forecast with it, plus the checks it passes; see [notebooks/models](notebooks/models/README.md).

## Dataset <a href='#top'>[Back to Top]</a>
<span id='dataset'/>

Seven real-world datasets are available on the [Hugging Face Hub](https://huggingface.co/easytpp) and load by name (for example `easytpp/taxi`):

- **Retweet** ([Zhou, 2013](http://proceedings.mlr.press/v28/zhou13.pdf)): user retweet events.
- **Taxi** ([Whong, 2014](https://chriswhong.com/open-data/foil_nyc_taxi/)): taxi pick-up events.
- **StackOverflow** ([Leskovec, 2014](https://snap.stanford.edu/data/)): user badge rewards.
- **Taobao** and **Amazon** ([Xue et al., 2022](https://arxiv.org/abs/2210.01753)): online shopping behaviour.
- **GDELT** and **Amazon text reviews** ([LAMP, Shi et al., NeurIPS 2023](https://arxiv.org/abs/2305.16646)): political subject-predicate-object events with headlines ([`easytpp/gdelt`](https://huggingface.co/datasets/easytpp/gdelt)), and review events with text ([`easytpp/amazon_text`](https://huggingface.co/datasets/easytpp/amazon_text)); presets `gdelt` and `amazon_text`.

Additional datasets: [Earthquake](https://drive.google.com/drive/folders/1ubeIz_CCNjHyuu6-XXD0T-gdOLm12rf4) (conterminous U.S., 1996–2023, from [USGS](https://www.usgs.gov/programs/earthquake-hazards/science/earthquake-data)), [Volcano eruption](https://drive.google.com/drive/folders/1KSWbNi8LUwC-dxz1T5sOnd9zwAot95Tp?usp=drive_link) (from [the Smithsonian Institution](https://volcano.si.edu/)), and legacy pickle files on [Google Drive](https://drive.google.com/drive/u/0/folders/1f8k82-NL6KFKuNMsUwozmbzDSFycYvz7). Synthetic data can be generated with `easy_tpp.simulation`. See the [datasets page](https://ant-research.github.io/EasyTemporalPointProcess/technical/datasets.html) for formats and statistics.

## Quick Start <a href='#top'>[Back to Top]</a>
<span id='quick-start'/>

Train NHP on Taxi with the packaged preset (CPU, one epoch):

```python
from easy_tpp.config_factory import Config
from easy_tpp.runner import Runner

config = Config.preset(
    "NHP", "taxi",
    overrides=["trainer_config.max_epoch=1", "trainer_config.gpu=-1"],
)
runner = Runner.build_from_config(config)
runner.run()
```

The first run downloads the dataset from the Hugging Face Hub. Continue with the [user manual](https://ant-research.github.io/EasyTemporalPointProcess/user_manual/index.html) for configuration, data loading, evaluation, prediction and forecasting.

## Examples and notebooks <a href='#top'>[Back to Top]</a>
<span id='notebooks'/>

Every notebook runs on a free Colab CPU runtime and uses public data. The full, topic-grouped list is on the [notebooks page](https://ant-research.github.io/EasyTemporalPointProcess/user_manual/notebooks.html); each model also has its own notebook in the Notebook column of the [model list](#model-list).

**Getting started**

| Notebook | What it shows | Colab |
| --- | --- | --- |
| [Load and inspect a dataset](notebooks/easytpp_1_dataset.ipynb) | Tutorial: load Hub and local data, inspect sequences, build loaders. | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/easytpp_1_dataset.ipynb) |
| [Train and evaluate a model](notebooks/easytpp_3_train_eval.ipynb) | Tutorial: the train, evaluate and predict pipeline from a config. | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/easytpp_3_train_eval.ipynb) |
| [Log a run to TensorBoard or Weights & Biases](notebooks/easytpp_2_tfb_wb.ipynb) | Tutorial: built-in experiment tracking. | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/easytpp_2_tfb_wb.ipynb) |

**Data and real-world events**

| Notebook | What it shows | Colab |
| --- | --- | --- |
| [Validate the benchmark datasets](notebooks/experiments/01_datasets.ipynb) | Integrity checks and statistics of the five Hub datasets. | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/01_datasets.ipynb) |
| [Model simultaneous events (ties)](notebooks/experiments/06_simultaneous_events.ipynb) | Tie statistics, loader tie policies, and the IntensityFree tie head against the exact likelihood on simulated data; P(same-time next event), generation and forecasts with ties. | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/06_simultaneous_events.ipynb) |
| [Add a beginning-of-stream event](notebooks/experiments/07_beginning_of_stream.ipynb) | The opt-in BOS event: batch layout, scored events and the exact likelihood with and without it. | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/07_beginning_of_stream.ipynb) |
| [Model set-valued marks](notebooks/experiments/08_set_marks.ipynb) | Group simultaneous events into sets and recover inclusion probabilities, checked against the exact likelihood; generate and forecast groups. | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/08_set_marks.ipynb) |
| [Explore GDELT and Amazon text reviews](notebooks/experiments/09_lamp_datasets.ipynb) | The LAMP datasets from the Hub: fields, time units, same-time events, entity names, presets, and ranking metrics (MRR, Hits@k). | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/09_lamp_datasets.ipynb) |

**Likelihood, simulation, prediction and forecasting**

| Notebook | What it shows | Colab |
| --- | --- | --- |
| [Check models on synthetic Hawkes data](notebooks/experiments/03_synthetic.ipynb) | Simulate with `easy_tpp.simulation`, train NHP and THP, and compare with the exact likelihood. | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/03_synthetic.ipynb) |
| [Choose a likelihood integration method](notebooks/experiments/04_likelihood_integration.ipynb) | Trapezoid versus Monte Carlo integration of the intensity: bias and variance against exact and dense references. | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/04_likelihood_integration.ipynb) |
| [Predict the next event and forecast ahead](notebooks/experiments/05_prediction_forecasting.ipynb) | One-step predictors (thinning, quadrature mean and median), multi-step generation, `model.forecast` and time-based splits. | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/05_prediction_forecasting.ipynb) |
| [Generate multi-step event sequences](notebooks/easytpp_multistep_generation.ipynb) | Multi-step generation with the padding fix and intensity-free thinning. | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/easytpp_multistep_generation.ipynb) |
| [Ask probabilistic questions about the future](notebooks/experiments/10_probabilistic_queries.ipynb) | Hitting-time and A-before-B queries by importance sampling: exact checks, variance against path counting, and an Amazon example. | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/10_probabilistic_queries.ipynb) |
| [Learn from a stream of tasks with PromptTPP](notebooks/experiments/11_streaming_prompt_tpp.ipynb) | Streaming (continual) evaluation: time-window tasks, PromptNHP vs fine-tuning, forgetting, and the Hub stream easytpp/amazon_text_stream. | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/11_streaming_prompt_tpp.ipynb) |
| [Faster sampling with speculative decoding (TPP-SD)](notebooks/experiments/12_speculative_sampling.ipynb) | TPP-SD: a small draft model proposes events and a transformer target verifies them in one pass; speed-up, acceptance rate and equality of the sampled distributions. | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/12_speculative_sampling.ipynb) |

**Model-specific walkthroughs**

| Notebook | What it shows | Colab |
| --- | --- | --- |
| [Use log-space statistics in IntensityFree](notebooks/easytpp_intensityfree_log_stats.ipynb) | Why IntensityFree needs log-space inter-event time statistics. | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/easytpp_intensityfree_log_stats.ipynb) |
| [Preprocess EHRSHOT for S2P2](notebooks/s2p2_preprocess_ehrshot_cpt4.ipynb) | Build an event-sequence dataset from the raw EHRSHOT data, with procedure codes as marks. | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/s2p2_preprocess_ehrshot_cpt4.ipynb) |
| [Check that every model trains and reloads](notebooks/experiments/02_model_checks.ipynb) | Every model trains, improves, reloads identically and is scored on the same events; parameter counts and timing. | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/02_model_checks.ipynb) |

## Running Experiments <a href='#top'>[Back to Top]</a>
<span id='experiments'/>

Any model–dataset pair runs from its preset; change settings with overrides:

```python
config = Config.preset("THP", "retweet", overrides=["trainer_config.max_epoch=50", "trainer_config.gpu=0"])
Runner.build_from_config(config).run()
```

Full YAML experiment files are also supported, e.g. [examples/configs/experiment_config.yaml](examples/configs/experiment_config.yaml):

```shell
python examples/train_nhp.py --config_dir examples/configs/experiment_config.yaml --experiment_id NHP_train
```

## Documentation <a href='#top'>[Back to Top]</a>
<span id='doc'/>

The documentation is at **https://ant-research.github.io/EasyTemporalPointProcess/**: a user manual (including [training controls and diagnostics](https://ant-research.github.io/EasyTemporalPointProcess/user_manual/training.html) and [using EasyTPP with agents](https://ant-research.github.io/EasyTemporalPointProcess/user_manual/agents.html)), technical details for each model, and the API reference. To build it locally:

```shell
pip install -r requirements.txt -r requirements-doc.txt
sphinx-build -b html docs/source docs/build/html
```

## License <a href='#top'>[Back to Top]</a>

This project is licensed under the [Apache License 2.0](LICENCE). It also contains code adapted from other open-source projects under their own licences; see [NOTICE](NOTICE).

## Citation <a href='#top'>[Back to Top]</a>
<span id='citation'/>

If you find `EasyTPP` useful for your research or development, please cite:

```
@inproceedings{xue2024easytpp,
      title={EasyTPP: Towards Open Benchmarking Temporal Point Processes}, 
      author={Siqiao Xue and Xiaoming Shi and Zhixuan Chu and Yan Wang and Hongyan Hao and Fan Zhou and Caigao Jiang and Chen Pan and James Y. Zhang and Qingsong Wen and Jun Zhou and Hongyuan Mei},
      booktitle = {International Conference on Learning Representations (ICLR)},
      year = {2024},
      url ={https://arxiv.org/abs/2307.08097}
}
```

## Acknowledgment <a href='#top'>[Back to Top]</a>
<span id='acknowledgment'/>

The project is jointly initiated by Machine Intelligence Group, Alipay and DAMO Academy, Alibaba. 

The following repositories are used in `EasyTPP`, either in close to original form or as an inspiration:

- [EasyRec](https://github.com/alibaba/EasyRec)
- [EasyNLP](https://github.com/alibaba/EasyNLP)
- [FuxiCTR](https://github.com/xue-pai/FuxiCTR)
- [Neural Hawkes Process](https://github.com/hongyuanmei/neurawkes)
- [Neural Hawkes Particle Smoothing](https://github.com/hongyuanmei/neural-hawkes-particle-smoothing)
- [Attentive Neural Hawkes Process](https://github.com/yangalan123/anhp-andtt)
- [Huggingface - transformers](https://github.com/huggingface/transformers)

## Star History <a href='#top'>[Back to Top]</a>
<span id='star-history'/>

![Star History Chart](https://star-history.dera.page/svg?repos=ant-research/EasyTemporalPointProcess&type=Date)
