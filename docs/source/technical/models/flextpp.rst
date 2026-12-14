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

Unsupported: tie heads, set marks, structured marks,
conditioning inputs (FlexTPP-C), EOS, Gaussian and ordinal heads. A continuous
flow cannot assign probability mass to simultaneous events; use jitter or
epsilon tie handling. Zero scored waits emit a warning. Times use the input
data units without log-time standardisation, so rescaling changes the effective
epsilon. ``max_positions`` must fit ``(2 + F) * L + 1`` token positions, including
generated slots; its default is ``(2 + F) * (max_len + 1)`` (max_len defaults
to 512 when absent, F is the number of declared fields).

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

Event fields
------------

Declare aligned attributes in the data schema; record columns use the declared
names and model batches use ``field_<name>`` tensors:

.. code-block:: yaml

   data:
     data_specs:
       event_fields:
         - {name: status, kind: categorical, num_classes: 3}
         - {name: amount, kind: continuous}
   model_config:
     flextpp:
       field_weights: {amount: 0.5}  # unspecified fields have weight 1
       position_mode: absolute     # default; event is optional

Each event has ``2 + F`` tokens: time, type, then fields in declaration order.
The type sees its event's time and all past fields. A field sees its event's
time, type and earlier fields. Each categorical field has its own embedding
and head, normalised over exactly its own ``num_classes``. Each continuous
field has its own embedding, parameter head and spline flow. Missing values
(categorical ``-1``, continuous NaN) use ``nan_placeholder`` as input and are
never scored; padded events contribute nothing. Fields of the first event
are conditioning inputs unless ``score_first_event`` is enabled.

Continuous values are standardised with population mean and standard deviation
from finite values of real events in the training split only. The runner sets
these before training, freezes them thereafter (including continual fits), and
restores them from checkpoint buffers for evaluation. Direct model users call
``set_field_statistics({'amount': (mean, std)})``; a constant field uses scale 1.
Scoring or sampling continuous fields before statistics are set raises an error.
The density includes ``-log(std)`` and is measured in original field units.
Time rescaling does not rescale field values.

``loglike`` reports the negative total loss per scored event: time + type +
weighted field terms, including any observation-window compensator.
``loglike_time_type`` reports just time + type and the compensator; this is the
part comparable with models without fields. Compare total likelihoods only
with identical field declarations and weights. ``last_loss_parts`` exposes
unweighted NLL sums under ``time``, ``type``, ``base`` (time + type, including
the compensator in ``time``), and ``field_<name>``. Weight zero removes a
field's loss while retaining its input tokens. ``event_log_probs`` retains its
time/type tuple; ``field_log_probs`` returns ``[B, L, F]`` in declaration order.

Forecast and query histories must include every declared ``field_<name>``
(with missing-value sentinels allowed), in original units. Intensity remains
``hazard * p(type | time, history)``; current-event fields follow the type and
are integrated out. Generation samples fields after each time/type pair and
appends all fields to the history. With fields, each ``forecast().sample_paths``
entry is ``{'times': [...], 'types': [...], 'fields': {name: [...]}}``;
without fields it retains the existing ``(times, types)`` pair.
``predict_fields_at_every_event`` returns deterministic field predictions
conditioned on predicted times/types. Multi-step prediction retains its
four-tensor tuple; ``return_fields=True`` appends prediction and label dicts
of shape ``[B, steps]``. These use mean time (or configured median), argmax type,
and median/argmax fields, rather than a jointly sampled path.

Absolute position embeddings are unchanged by default. ``position_mode: event``
is an opt-in parity mode using within-event slot embeddings plus sinusoidal
event indices; it supports lengths beyond the training length without a fixed
event-index table. Field order, kind and class count are checkpoint contracts;
loading a different schema raises an error. With no fields and default positions,
the existing module names, state dictionary and computations are preserved.

Compared with the released property model, EasyTPP uses per-field heads instead
of shared unmasked categorical logits, standardises continuous fields with the
density correction, and defaults to absolute positions. Event-type-specific
schemas are unsupported; represent inapplicable fields as missing (absence is
not itself modelled). Attention cost grows quadratically with ``(2 + F)``;
sampling requires F extra full transformer passes per event, without a KV cache.
Per-field log transforms are outside this interface.

.. literalinclude:: ../../../../easy_tpp/configs/model/FlexTPP.yaml
   :language: yaml

Reference: Draxler et al., *FlexTPP*, NeurIPS 2025.
Code: `czi-ai/FlexTPP <https://github.com/czi-ai/FlexTPP>`__ (MIT).
Spline code: `FrEIA <https://github.com/vislearn/FrEIA>`__ (MIT), pinned commit
``421249652c47``. Both license notices are in ``THIRD_PARTY_NOTICES``.

:class:`easy_tpp.model.FlexTPP` · :doc:`/api/models`

Notebook: `Train and use FlexTPP <https://github.com/ant-research/EasyTemporalPointProcess/blob/main/notebooks/models/flextpp.ipynb>`__ (`Colab <https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/models/flextpp.ipynb>`__).
