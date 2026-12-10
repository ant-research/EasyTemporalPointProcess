==================
Installation
==================


``EasyTPP`` provides an open-source library for `Neural TPP`, with a fully automated pipeline for model training and prediction.


Requirements
=============

EasyTPP 0.10.0 requires Python 3.10 or newer and uses PyTorch (2.0 or newer) as its only
model backend. Python 3.10 to 3.13 are tested. Create an isolated Python environment before installing the package.
For example:

.. code-block:: bash

    conda create -n easytpp python=3.11
    conda activate easytpp

A standard virtual environment works as well:

.. code-block:: bash

    python3 -m venv .venv
    source .venv/bin/activate

For a GPU, install the CUDA build of PyTorch first, following the selector on
`pytorch.org <https://pytorch.org/get-started/locally/>`_, then install
EasyTPP. A plain ``pip install easy-tpp`` pulls the default PyTorch wheel of
your platform. The configs run on the CPU with ``trainer_config.gpu: -1``.


Install
=====================


Install with pip
--------------------------


.. code-block:: bash

    pip install easy-tpp

Hyperparameter optimization needs the optional Optuna extra (see :doc:`hpo`):

.. code-block:: bash

    pip install 'easy-tpp[hpo]'


Install with the source
--------------------------

Setup from the source：

.. code-block:: bash

    git clone https://github.com/ant-research/EasyTemporalPointProcess.git
    cd EasyTemporalPointProcess
    pip install -e .

With the extra: ``pip install -e '.[hpo]'``.

Build the documentation
-----------------------

The documentation requirements are in ``requirements-doc.txt`` at the
repository root:

.. code-block:: bash

    pip install -r requirements-doc.txt
    sphinx-build -b html docs/source docs/build/html
