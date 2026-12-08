FullyNN
=======

Summary
-------

A recurrent encoder and a cumulative-hazard network, with intensities
obtained by differentiating the hazard with respect to elapsed time.

Intensity and objective
-----------------------

``CumulHazardFunctionNetwork._hazard_and_intensity`` computes a
cumulative-hazard output :math:`H_k(u\mid h)` and its time derivative.
With ``proper_marked_intensities: true``, the derivative is computed
separately for each mark:

.. math::

   \lambda_k(u\mid h)=\frac{\partial H_k(u\mid h)}{\partial u}.

The shipped preset uses this setting (each output of the hazard network is
non-decreasing in time, so every :math:`\lambda_k` is a valid intensity); it costs one
backward pass per event type. With ``proper_marked_intensities: false`` the model
differentiates the sum of the hazard outputs and divides it equally among the event
types, which models event times only: every type has the same intensity, the
likelihood's mark term is the constant :math:`-\log K`, and type predictions are not
informative. With :math:`K` event types, that variant uses

.. math::

   \lambda_k(u\mid h)=\frac{1}{K}\frac{\partial}{\partial u}
      \sum_j H_j(u\mid h).

``FullyNN.loglike_loss`` uses :math:`\sum_k[H_k(u)-H_k(0)]` as the
integrated total intensity when ``subtract_zero_hazard: true`` (the
default). The event term selects the observed mark's log derivative with
a numerical epsilon. Setting ``subtract_zero_hazard: false`` retains
the legacy integral. No numerical likelihood quadrature is needed in
either mode of this loss.

Limitations: when the key is absent, the code default of
``proper_marked_intensities`` is ``False`` (the packaged presets set it to
``true``). FullyNN does not support ``set_marks``. The next-event distribution
can be defective (the cumulative hazard may saturate), so multi-step generated
streams can end; see "Multi-step generation" in :doc:`../thinning_algo`.

Implementation: `easy_tpp/model/fullynn.py <https://github.com/ant-research/EasyTemporalPointProcess/blob/main/easy_tpp/model/fullynn.py>`_.
The formulas above summarize this implementation, including its numerical
choices, rather than asserting equivalence to every variant in the reference.

Original reference
------------------

`Fully Neural Network based Model for General Temporal Point Processes <https://arxiv.org/abs/1905.09690>`_ (as listed in the repository README).

Shipped preset
--------------

This is the packaged model fragment. :doc:`/user_manual/configuration`
explains how it merges with the dataset and shared trainer presets.

.. literalinclude:: ../../../../easy_tpp/configs/model/FullyNN.yaml
   :language: yaml

API
---

:class:`easy_tpp.model.FullyNN` · :doc:`/api/models`

Notebook: `FullyNN notebook <https://github.com/ant-research/EasyTemporalPointProcess/blob/main/notebooks/models/fullynn.ipynb>`__ (`Colab <https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/models/fullynn.ipynb>`__).
