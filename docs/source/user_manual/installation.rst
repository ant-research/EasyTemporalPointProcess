==================
Installation
==================


``EasyTPP`` provides an open-source library for `Neural TPP`, with a fully automated pipeline for model training and prediction.


Requirements
=============

EasyTPP 0.8.0 requires Python 3.10 or newer and uses PyTorch (2.0 or newer) as its only
model backend. Python 3.10 to 3.13 are tested. Create an isolated Python environment before installing the package.
For example:

.. code-block:: bash

    conda create -n easytpp python=3.11
    conda activate easytpp



Install
=====================


Install with pip
--------------------------


.. code-block:: bash

    pip install easy-tpp


Install with the source
--------------------------

Setup from the source：

.. code-block:: bash

    git clone https://github.com/ant-research/EasyTemporalPointProcess.git
    cd EasyTemporalPointProcess
    pip install -e .
