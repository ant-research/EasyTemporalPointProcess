IntensityFree
=============

Summary
-------

A history encoder (GRU by default) parameterizes a log-normal mixture for the
next inter-event time and a categorical distribution for its mark.

History encoder
---------------

``model_config.model_specs.encoder`` selects ``gru`` (the default, retaining
existing checkpoint compatibility) or ``thp``. The latter uses THP's event
embeddings, sinusoidal temporal encoding and causal attention layers. Times
are reconstructed by cumulatively summing the input inter-event times,
relative to the history origin. Each context includes only events up to and
including its position; padding keys are masked.

With ``thp``, set ``model_config.num_layers``, ``num_heads``, ``hidden_size``
(divisible by ``num_heads``), ``dropout_rate`` and ``use_ln`` as for THP.
Use this option for a transformer history with a log-normal-mixture time
decoder and categorical mark head, including TPP-SD-style targets. The time,
mark and optional tie heads, likelihood and prediction interfaces are shared
by both encoders. Transformer checkpoints require ``encoder: thp`` when loaded;
other encoder values raise ``ValueError``. Use evaluation mode for sampling
with a dedicated ``torch.Generator`` so attention dropout is disabled.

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

Prediction
----------

One-step prediction samples the mixture and averages the waits truncated at the
prediction window (the same window as the thinning and quadrature predictors of the
intensity models), so heavy-tailed components cannot dominate the mean. With
``thinning.predict_median: true`` the exact median of the mixture is returned as a
third tensor (bisection on the mixture CDF; with the tie head, 0 when the tie
probability is at least one half).

IntensityFree uses this own predictor and has no quadrature predictor
(``thinning.one_step_predictor: quadrature`` does not apply). It does not
support ``set_marks``; ``structured_marks`` is allowed.

Implementation: `easy_tpp/model/intensity_free.py <https://github.com/ant-research/EasyTemporalPointProcess/blob/main/easy_tpp/model/intensity_free.py>`_.
The formulas above summarize this implementation, including its numerical
choices, rather than asserting equivalence to every variant in the reference.

Tie head (optional)
-------------------

Data with exactly simultaneous events (``tau = 0``) has no density under a
log-normal mixture. With ``model_config.tie_head: true`` (IntensityFree only,
default off) a linear head on the same context gives
``pi(h) = P(tau = 0 | h)`` and the objective becomes zero-inflated:

.. math::

   \ell_i=\begin{cases}
   \log\pi(h_i)+\log p(k_i\mid h_i), & u_i\le\epsilon,\\
   \log(1-\pi(h_i))+\log f(u_i\mid h_i)+\log p(k_i\mid h_i), & u_i>\epsilon,
   \end{cases}

where ``epsilon`` is ``model_config.tie_tolerance`` (default ``0.0``, i.e.
exact zeros). With ``loglike_window: observation`` the censored final interval
contributes ``log(1-pi) + log S(u)``. One-step prediction returns
``(1-pi) * E[tau | no tie]``; ``sample_inter_times`` draws the tie from
Bernoulli(``pi``) first and then, if there is none, from the mixture. The
log-time normalisation statistics computed by the runner exclude ties.
``tie_probability(batch)`` returns ``pi`` after every event. Multi-step
generation uses IntensityFree's own predictor at each step (with
``thinning.predict_median`` the median is 0, a same-time event, when
``pi >= 1/2``) and appends zero waits to the history; ``forecast()`` samples
paths directly from the zero-inflated distribution (see
:doc:`../../user_manual/prediction`). ``score_mask`` likelihoods are not
supported with the tie head and raise ``NotImplementedError``. Method source:
Yuan, Grigori and van der Aa (2026), arXiv:2609.21382.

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

Notebook: `IntensityFree notebook <https://github.com/ant-research/EasyTemporalPointProcess/blob/main/notebooks/models/intensityfree.ipynb>`__ (`Colab <https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/models/intensityfree.ipynb>`__).
