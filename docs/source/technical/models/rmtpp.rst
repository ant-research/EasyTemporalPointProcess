RMTPP
=====

Summary
-------

A recurrent history encoder with an exponential, elapsed-time-dependent
intensity for each event type.

Intensity and objective
-----------------------

For elapsed time :math:`u` after a history state :math:`h`,
``evolve_and_get_intentsity`` computes

.. math::

   \lambda_k(u\mid h)=\exp\!\left(\min\{[Wh]_k+w_k u+b_k,\log(10^5)\}\right).

The clamp is part of this implementation. The loss is the negative marked event log-intensity sum plus the integrated
total intensity, using the shared :doc:`../likelihood_integration` helper.

Implementation: `easy_tpp/model/rmtpp.py <https://github.com/ant-research/EasyTemporalPointProcess/blob/main/easy_tpp/model/rmtpp.py>`_.
The formulas above summarize this implementation, including its numerical
choices, rather than asserting equivalence to every variant in the reference.

Original reference
------------------

`Recurrent Marked Temporal Point Processes: Embedding Event History to Vector <https://www.kdd.org/kdd2016/papers/files/rpp1081-duA.pdf>`_ (as listed in the repository README).

Shipped preset
--------------

This is the packaged model fragment. :doc:`/user_manual/configuration`
explains how it merges with the dataset and shared trainer presets.

.. literalinclude:: ../../../../easy_tpp/configs/model/RMTPP.yaml
   :language: yaml

API
---

:class:`easy_tpp.model.RMTPP` · :doc:`/api/models`

Notebook: `RMTPP notebook <https://github.com/ant-research/EasyTemporalPointProcess/blob/main/notebooks/models/rmtpp.ipynb>`__ (`Colab <https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/models/rmtpp.ipynb>`__).
