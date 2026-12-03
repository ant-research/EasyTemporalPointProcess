IntensityFree
=============

Summary
-------

A recurrent context encoder parameterizes a log-normal mixture for the
next inter-event time and a categorical distribution for its mark.

Intensity and objective
-----------------------

``loglike_loss`` adds the time distribution's ``log_prob`` and the
categorical mark ``log_prob`` for valid target events:

.. math::

   \ell_i=\log f(u_i\mid h_i)+\log p(k_i\mid h_i).

Marks and times are conditionally independent given the context. The mixture
uses saved log-inter-event-time statistics. For thinning,
``compute_intensities_at_sample_times`` derives a marked hazard:

.. math::

   \lambda_k(u\mid h)=\frac{f(u\mid h)}{S(u\mid h)}p(k\mid h).

The code adds a numerical epsilon and clamps elapsed times away from zero.
One-step prediction samples the mixture directly; recursive generation uses
the distribution-derived hazard with thinning. The implementation does not
use a learned initial RNN context.

Implementation: `easy_tpp/model/intensity_free.py <https://github.com/ant-research/EasyTemporalPointProcess/blob/main/easy_tpp/model/intensity_free.py>`_.
The formulas above summarize this implementation, including its numerical
choices, rather than asserting equivalence to every variant in the reference.

Original reference
------------------

`Intensity-Free Learning of Temporal Point Processes <https://arxiv.org/abs/1909.12127>`_ (as listed in the repository README).

Shipped preset
--------------

This is the packaged model fragment. :doc:`/user_manual/configuration`
explains how it merges with the dataset and shared trainer presets.

.. literalinclude:: ../../../../easy_tpp/configs/model/IntensityFree.yaml
   :language: yaml

API
---

:class:`easy_tpp.model.IntensityFree` · :doc:`/api/models`
