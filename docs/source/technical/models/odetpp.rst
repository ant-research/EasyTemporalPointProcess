ODETPP
======

Summary
-------

A temporal-only simplification of a neural spatio-temporal process, with
neural ODE evolution between additive event updates.

Intensity and objective
-----------------------

``forward`` evolves the previous right-limit state with
``layer_neural_ode``, then adds the current event-type embedding:

.. math::

   h_i^-&=\operatorname{NeuralODE}(h_{i-1}^+,\Delta t_i),\\
   h_i^+&=h_i^-+e_{k_i},\\
   \lambda_k(t)&=\operatorname{softplus}([Wh(t)+b]_k).

The solver is ``rk4_step_method``; ``ode_num_sample_per_step``
controls its discretization. This implementation has no spatial density.
The loss is the negative marked event log-intensity sum plus the integrated
total intensity, using the shared :doc:`../likelihood_integration` helper.

Implementation: `easy_tpp/model/ode_tpp.py <https://github.com/ant-research/EasyTemporalPointProcess/blob/main/easy_tpp/model/ode_tpp.py>`_.
The formulas above summarize this implementation, including its numerical
choices, rather than asserting equivalence to every variant in the reference.

Original reference
------------------

`Neural Spatio-Temporal Point Processes (simplified) <https://arxiv.org/abs/2011.04583>`_ (as listed in the repository README).

Shipped preset
--------------

This is the packaged model fragment. :doc:`/user_manual/configuration`
explains how it merges with the dataset and shared trainer presets.

.. literalinclude:: ../../../../easy_tpp/configs/model/ODETPP.yaml
   :language: yaml

API
---

:class:`easy_tpp.model.ODETPP` · :doc:`/api/models`
