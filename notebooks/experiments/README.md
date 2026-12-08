# EasyTPP experiment notebooks

Each notebook is a reproducible experiment to validate EasyTPP and compare models. Open it in Colab and run all
cells on a CPU runtime. The first cell installs the pinned `easy-tpp` release (0.6.0 for notebooks 1–2, 0.7.0 for 3–6, 0.8.0 for 7–8); datasets download from the Hugging Face Hub.

Each notebook has two budgets, selected with the `EASYTPP_BUDGET` environment variable:

- `colab` (default) finishes in a few minutes on a CPU runtime.
- `full` runs all checks and produces the complete tables and figures.

Where the budgets differ, the notebook says which steps are reduced. Outputs (JSON results, Markdown and LaTeX
tables, PNG and PDF figures) are written to `easytpp_out/<name>/`.

| Notebook | Experiment | Colab |
| --- | --- | --- |
| [1 · Datasets](01_datasets.ipynb) | Dataset table: integrity checks and statistics of the five Hub datasets | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/01_datasets.ipynb) |
| [2 · Model checks](02_model_checks.ipynb) | Every model trains, improves, reloads identically and is scored on the same events; parameter counts, timing and thinning behaviour | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/02_model_checks.ipynb) |
| [3 · Synthetic data](03_synthetic.ipynb) | Simulate Hawkes processes with `easy_tpp.simulation`, train NHP and THP, and compare their test log-likelihood with the exact likelihood under the same scoring convention | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/03_synthetic.ipynb) |
| [4 · Likelihood integration](04_likelihood_integration.ipynb) | Trapezoid versus Monte Carlo integration of the intensity: bias and variance against an exact integral on bursty data and against a dense reference for a trained model | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/04_likelihood_integration.ipynb) |
| [5 · Prediction and forecasting](05_prediction_forecasting.ipynb) | One-step predictors (thinning, quadrature mean and median) with RMSE, MAE and median absolute error; multi-step generation; `model.forecast` from a time point; time-based splits | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/05_prediction_forecasting.ipynb) |
| [6 · Simultaneous events](06_simultaneous_events.ipynb) | Events with the same timestamp: tie statistics, the loader tie policies, and IntensityFree with and without the zero-inflated tie head against the exact likelihood on simulated data | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/06_simultaneous_events.ipynb) |
| [7 · Beginning-of-stream event](07_beginning_of_stream.ipynb) | The opt-in BOS event (as in the Neural Hawkes Process): batch layout, scored events and the exact likelihood with and without it on simulated data | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/07_beginning_of_stream.ipynb) |
| [8 · Set-valued marks](08_set_marks.ipynb) | Simultaneous events grouped into sets (following Chang, Boyd and Smyth, AISTATS 2024): recovered inclusion probabilities and the exact likelihood on simulated data | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/08_set_marks.ipynb) |
