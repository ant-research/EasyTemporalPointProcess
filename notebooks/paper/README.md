# EasyTPP technical report notebooks

Each notebook reproduces one section of the EasyTPP 0.4.0 technical report. Open it in Colab and run all
cells on a CPU runtime. The first cell installs `easy-tpp==0.4.0`; datasets download from the Hugging Face Hub.

Each notebook has two budgets, selected with the `EASYTPP_BUDGET` environment variable:

- `colab` (default) finishes in a few minutes on a CPU runtime.
- `paper` is the full run used for the report's tables and figures.

Where the budgets differ, the notebook says which steps are reduced. Outputs (JSON results, Markdown and LaTeX
tables, PNG and PDF figures) are written to `easytpp_paper_out/<section>/`.

| Notebook | Report section | Colab |
| --- | --- | --- |
| [1 · Datasets](01_datasets.ipynb) | Table 1: integrity checks and statistics of the five Hub datasets | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/paper/01_datasets.ipynb) |
