# EasyTPP experiment notebooks

Each notebook is a reproducible experiment to validate EasyTPP and compare models. Open it in Colab and run all
cells on a CPU runtime. The first cell installs the pinned `easy-tpp` release (0.6.0 for notebooks 1–2, 0.7.0 for 3–6, 0.8.0 for 7–8); datasets download from the Hugging Face Hub.

Each notebook has two budgets, selected with the `EASYTPP_BUDGET` environment variable:

- `colab` (default) finishes in a few minutes on a CPU runtime.
- `full` runs all checks and produces the complete tables and figures.

Where the budgets differ, the notebook says which steps are reduced. Outputs (JSON results, Markdown and LaTeX
tables, PNG and PDF figures) are written to `easytpp_out/<name>/`.

| Notebook | What it shows | Colab |
| --- | --- | --- |
| [1 · Validate the benchmark datasets](01_datasets.ipynb) | Integrity checks and statistics of the five Hub datasets. | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/01_datasets.ipynb) |
| [2 · Check that every model trains and reloads](02_model_checks.ipynb) | Every model trains, improves, reloads identically and is scored on the same events; parameter counts and timing. | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/02_model_checks.ipynb) |
| [3 · Check models on synthetic Hawkes data](03_synthetic.ipynb) | Simulate with `easy_tpp.simulation`, train NHP and THP, and compare with the exact likelihood. | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/03_synthetic.ipynb) |
| [4 · Choose a likelihood integration method](04_likelihood_integration.ipynb) | Trapezoid versus Monte Carlo integration of the intensity: bias and variance against exact and dense references. | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/04_likelihood_integration.ipynb) |
| [5 · Predict the next event and forecast ahead](05_prediction_forecasting.ipynb) | One-step predictors (thinning, quadrature mean and median), multi-step generation, `model.forecast` and time-based splits. | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/05_prediction_forecasting.ipynb) |
| [6 · Model simultaneous events (ties)](06_simultaneous_events.ipynb) | Tie statistics, loader tie policies, and the IntensityFree tie head against the exact likelihood on simulated data; P(same-time next event), generation and forecasts with ties. | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/06_simultaneous_events.ipynb) |
| [7 · Add a beginning-of-stream event](07_beginning_of_stream.ipynb) | The opt-in BOS event: batch layout, scored events and the exact likelihood with and without it. | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/07_beginning_of_stream.ipynb) |
| [8 · Model set-valued marks](08_set_marks.ipynb) | Group simultaneous events into sets and recover inclusion probabilities, checked against the exact likelihood; generate and forecast groups. | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/08_set_marks.ipynb) |
| [9 · Explore GDELT and Amazon text reviews](09_lamp_datasets.ipynb) | The LAMP datasets from the Hub: fields, time units, same-time events, entity names, presets, and ranking metrics (MRR, Hits@k). | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/09_lamp_datasets.ipynb) |
| [10 · Ask probabilistic questions about the future](10_probabilistic_queries.ipynb) | Hitting-time and A-before-B queries by importance sampling: exact checks, variance against path counting, and an Amazon example. | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/10_probabilistic_queries.ipynb) |
| [11 · Learn from a stream of tasks with PromptTPP](11_streaming_prompt_tpp.ipynb) | Streaming (continual) evaluation: time-window tasks, PromptNHP vs fine-tuning, forgetting, and the Hub stream easytpp/amazon_text_stream. | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/11_streaming_prompt_tpp.ipynb) |

The broader walkthroughs live in [notebooks/](../) and are listed, with the per-model notebooks, on the [notebooks page](https://ant-research.github.io/EasyTemporalPointProcess/user_manual/notebooks.html).
