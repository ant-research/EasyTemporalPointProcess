FlexTPP
=======

FlexTPP (Draxler et al., NeurIPS 2025) flattens each event into two
scalar tokens: log inter-event time, then discrete type. A causal pre-LN
transformer predicts the time from the preceding history and the type from
the history **and that event's time**:

.. math::

   p(\tau,k\mid H)=p(\tau\mid H)p(k\mid\tau,H).

The continuous head maps ``log(tau + 1e-5)`` through a monotone
rational-quadratic spline to a standard normal variable. Affine tails make
the map globally invertible. Density includes the log-time Jacobian;
CDF, survival, window likelihood and scored suffix integration are closed
form. The first real event is a conditioning anchor; set
``flextpp.score_first_event: true`` only for official-code parity.

Prediction uses window-capped flow samples for the mean and the exact flow
median when ``thinning.predict_median`` is enabled. Types default to the
most likely type at the predicted time. ``mark_prediction: marginal``
averages probabilities over ``num_mark_samples`` flow draws.
``true_time`` uses the target time, emits a warning and is for parity only;
its accuracy is not comparable to ordinary prediction.

``forecast()`` samples the time and then the conditional type directly.
Marked intensity is the flow hazard in time units multiplied by the type
probability at the candidate time. Queries use this marked intensity for
importance sampling; the type/wait independence shortcut is invalid here.
Candidate types use full prefix reruns; no KV cache is implemented.

Unsupported: tie heads, set marks, structured marks, continuous attributes,
conditioning inputs (FlexTPP-C), EOS, Gaussian and ordinal heads. A continuous
flow cannot assign probability mass to simultaneous events; use jitter or
epsilon tie handling. Zero scored waits emit a warning. Times use the input
data units without log-time standardisation, so rescaling changes the effective
epsilon. ``max_positions`` must fit twice the event length, including generated
slots; its default is ``2 * (max_len + 1)`` (max_len defaults to 512 when absent).

Module and buffer names follow the released FlexTPP model, excluding its
unused ``ordinal_parameter_net``. Remove that head (and any Lightning
``model.`` prefix) before strict checkpoint loading. Match architecture and
position-table size. Evaluation dropout follows PyTorch's ``eval()``;
official-code parity requires dropout zero. Paper metric definitions and
training recipes differ from EasyTPP; this integration does not establish
reproduction of the published numbers.

Differences from the released code. With the same weights and inputs, this
implementation gives the same per-event log-densities as the released code
after two changes to the latter, where EasyTPP follows the model described in
the paper: (1) the released ``embed_data`` shifts the token values by one
position but not their modalities, so the previous type is embedded with the
continuous embedding and the previous log inter-event time with the type
embedding; EasyTPP embeds every token with its own modality; (2) the released
categorical log-probability calls ``cross_entropy`` with its default mean
reduction, which assigns the batch mean to every type token; EasyTPP scores
each type token separately.

.. literalinclude:: ../../../../easy_tpp/configs/model/FlexTPP.yaml
   :language: yaml

Reference: Draxler et al., *FlexTPP*, NeurIPS 2025.
Code: `czi-ai/FlexTPP <https://github.com/czi-ai/FlexTPP>`__ (MIT).
Spline code: `FrEIA <https://github.com/vislearn/FrEIA>`__ (MIT), pinned commit
``421249652c47``. Both license notices are in ``THIRD_PARTY_NOTICES``.

:class:`easy_tpp.model.FlexTPP` · :doc:`/api/models`

Notebook: `Train and use FlexTPP <https://github.com/ant-research/EasyTemporalPointProcess/blob/main/notebooks/models/flextpp.ipynb>`__ (`Colab <https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/models/flextpp.ipynb>`__).
