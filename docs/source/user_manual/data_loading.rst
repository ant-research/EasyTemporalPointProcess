===========================================
Data loading
===========================================

Supported formats
=================

``TPPDataLoader`` supports ``pkl`` and ``json``. In both formats event type
indices start at 0, and ``dim_process`` is the number of event types without
the padding type configured by ``pad_token_id``.

Legacy pickle files
-------------------

A pickle file contains ``dim_process`` and one split named ``train``, ``dev``,
or ``test``. The split is a list of event sequences, and every event must
provide the three fields read by the loader:

.. code-block:: python

    {
        "dim_process": 5,
        "train": [
            [
                {
                    "time_since_start": 1.0267814,
                    "time_since_last_event": 1.0267814,
                    "type_event": 3,
                },
                {
                    "time_since_start": 1.4297082,
                    "time_since_last_event": 0.4029268,
                    "type_event": 0,
                },
            ],
        ],
    }

Use one file per split and configure ``train_dir``, ``valid_dir``, and
``test_dir`` accordingly.

JSON and Hugging Face datasets
------------------------------

JSON data represents each event sequence as one record. The loader always reads
four core columns: ``time_since_start``, ``time_since_last_event``,
``type_event``, and ``dim_process``. The first three are equally sized arrays;
``dim_process`` is the same scalar number of unpadded event types for every
record. Records may also carry the optional fields listed in
:ref:`optional-record-fields`. Local ``.json``
and ``.jsonl`` files support both JSON arrays and JSON lines.

The optional data config field ``source`` accepts ``auto`` (default), ``hub``,
``json``, ``jsonl``, or ``pkl``; ``data_format`` remains ``json`` or ``pkl``.
In auto mode, existing local paths take priority. A directory is searched for
``<split>.json``, ``<split>.jsonl``, or ``<split>.pkl``; validation filenames may
use ``dev``, ``validation``, or ``valid``. Otherwise, an identifier of the form
``owner/name`` without a file suffix selects the Hugging Face Hub. Missing
paths raise ``FileNotFoundError`` with the accepted forms (or directory contents).
Explicit ``source: hub`` selects the Hub directly; ``source: json``, ``jsonl``,
or ``pkl`` selects a local reader even when a file has a different extension.
Per-split ``train_dir``, ``valid_dir``, and ``test_dir`` remain supported.
For a Hugging Face dataset, ``dev`` is mapped to its ``validation`` split.

All EasyTPP benchmark datasets are published under the `EasyTPP Hugging Face
organization <https://huggingface.co/easytpp>`_. Set all three paths to a
dataset identifier such as ``easytpp/taxi``; the loader selects ``train``,
``validation``, and ``test`` automatically:

.. code-block:: yaml

    data:
      taxi:
        data_format: json
        train_dir: easytpp/taxi
        valid_dir: easytpp/taxi
        test_dir: easytpp/taxi
        data_specs:
          num_event_types: 10
          pad_token_id: 10
          padding_side: right
          truncation_side: right

Internally, either input format becomes ``time_seqs`` (from
``time_since_start``), ``time_delta_seqs`` (from
``time_since_last_event``), and ``type_seqs`` (from ``type_event``).

See the notebook: `Validate the benchmark datasets <https://github.com/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/01_datasets.ipynb>`__ (`Colab <https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/01_datasets.ipynb>`__).

.. _optional-record-fields:

Optional record fields
----------------------

Besides the core columns, a record (a JSON object, or the first event
dictionary of a pickle sequence for ``window_start``) may carry these optional
fields. Flat data without them is unchanged.

.. list-table::
   :header-rows: 1
   :widths: 18 30 52

   * - Field
     - Shape
     - Used by
   * - ``window_end``
     - scalar per sequence
     - Observation end of the sequence; the survival term of
       ``model_config.loglike_window: observation`` and the end of a scored
       span. See `Observation window`_ and :doc:`../technical/likelihood_integration`.
   * - ``window_start``
     - scalar per sequence
     - Time of the beginning-of-stream event with ``data_specs.prepend_bos``.
       See `Beginning-of-stream event`_.
   * - ``score_mask``
     - boolean per event
     - Selects the events scored by the likelihood and metrics. Written by
       ``time_split``. See `Time-based splits`_.
   * - ``score_start``
     - scalar per sequence
     - Start of the scored span, written by ``time_split`` together with
       ``score_mask``. See `Time-based splits`_.
   * - ``subject``, ``predicate``, ``object``
     - integer per event, or list for a set of triples
     - Structured marks. See `Structured and set-valued events`_ and
       :ref:`structured-marks`.
   * - ``text``
     - string per event, or list of strings for sets
     - Carried along as a Python list per sequence; never tensorised.
   * - ``type``
     - same as ``type_event``
     - Alias of ``type_event``. An error if both are present and differ.

``type_event`` may also be a list of integers per event for set-valued marks
(see :ref:`set-marks`). ``window_end``, ``window_start`` and ``score_start`` are
divided by the time scale when ``rescale_time`` is on.


Beginning-of-stream event
-------------------------

The beginning-of-stream event follows the Neural Hawkes Process (Mei and Eisner, NeurIPS 2017, `arXiv:1612.09328 <https://arxiv.org/abs/1612.09328>`__), where the model starts from a BOS state; EasyTPP adds it on the data side, so every model can use it.

By default the first event of every sequence only conditions the model: it is
never scored, and by convention the data start with ``time_since_start`` 0 and
``time_since_last_event`` 0. Setting ``data_specs.prepend_bos: true`` (default
``false``; with it off, batches are unchanged) lets the models score the first
real event as well.

The loader prepends to every sequence a synthetic beginning-of-stream (BOS)
event placed at the start of the observation window:

* type id ``bos_token_id = num_event_types + 1``; the padding id stays
  ``num_event_types``. ``data_specs.num_event_types_pad`` becomes
  ``num_event_types + 2`` so the type embedding has a row for the BOS id (the
  runner copies it into the model config; set it the same way when you build a
  model by hand);
* time ``window_start``: an optional per-sequence column of the records
  (``null`` or missing means 0; JSON/JSONL/Hub data and pickle files whose first
  event dictionary carries ``window_start``). It must not exceed the first event
  time;
* ``time_since_last_event`` of the BOS event is 0 and that of the first real event
  becomes ``t_1 - window_start`` (the absolute event times are unchanged). The
  data therefore no longer need to start at time 0;
* structured fields of the BOS event hold the padding id of their vocabulary (an
  empty set, ``set_size`` 0, when the field is set-valued), and ``score_mask`` is
  false there.

Position 0 only conditions, so every real event is scored and the number of
scored events grows by one per sequence. The BOS id is an input id only: the
intensities, the mark distributions and the predictions cover the
``num_event_types`` real types, and labels start at position 1, so the BOS event
is never a label or a prediction.

The BOS event is added after the tie policy is applied and after time rescaling
(its time is rescaled with the other times and the automatic time scale does not
depend on it). ``max_len`` counts the BOS event, and ``truncation_side: left`` is
rejected because it would drop it. Split files produced by ``time_split`` keep a
copy of the source record: set ``window_start`` per split yourself if the BOS
event should sit at the split start instead of the start of the source sequence.

.. code-block:: yaml

    data_specs:
      num_event_types: 10
      pad_token_id: 10      # BOS id is 11, num_event_types_pad is 12
      prepend_bos: true

See the notebook: `Add a beginning-of-stream event <https://github.com/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/07_beginning_of_stream.ipynb>`__ (`Colab <https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/07_beginning_of_stream.ipynb>`__).


Observation window
------------------

By default the likelihood ends at the last event of each sequence. If a
sequence was observed through a known end time, store it as the optional
``window_end`` (an absolute time in the units of ``time_since_start``, at least
the last event time) and set ``model_config.loglike_window: observation``
(default ``last_event``). The likelihood then includes the survival term from
the last event to ``window_end``. Records without ``window_end`` fall back to
the last event, with one warning. ``simulation.to_records`` writes
``window_end`` for simulated sequences (see :doc:`simulation`).

.. code-block:: yaml

    model_config:
      loglike_window: observation

The integration is described in :doc:`../technical/likelihood_integration`.


.. _simultaneous-events:

Simultaneous events
-------------------

Some datasets contain several events with an identical timestamp. Under a
simple (orderly) point process such an outcome has probability zero, and the
intensity likelihood is unbounded for it because a zero inter-event time pairs
with a finite density; models such as IntensityFree only avoid this through
the floor applied to inter-event times. The loader therefore reports ties and
lets you choose how to handle them with ``data_config.tie_policy``:

* ``keep`` (default): data are unchanged; one warning per split gives the tie
  statistics (zero gaps, events in tie groups, sequences with ties, largest
  group, smallest positive gap).
* ``error``: raise ``ValueError`` with the statistics and the first offending
  sequence index.
* ``jitter``: the first event of a tie group stays at ``t``; the others are
  spread uniformly inside ``[t, t + tie_resolution)``, clipped so the group stays
  before the next distinct timestamp. ``tie_resolution`` is required and
  ``tie_seed`` makes the draws reproducible per sequence.
* ``epsilon``: the k-th event of a group moves to ``t + k * tie_epsilon``
  (required); a ``ValueError`` is raised if the group would reach the next
  distinct time.
* ``group``: events with an identical timestamp are merged into one event whose
  per-event fields become lists; see :ref:`structured-events` below.

``tie_order`` (``original`` or ``type``) sets the order inside a group. The
policy is applied to every split before tokenization and time rescaling, and
the statistics are stored in ``TPPDataLoader.tie_stats``. Policies change the
data, so metrics are not comparable across policies.

``IntensityFree`` can also model ties directly. With ``model_config.tie_head: true``
(default ``false``) a linear head predicts ``P(tau = 0 | history)`` and the
objective becomes zero-inflated; ``model_config.tie_tolerance`` (default ``0.0``)
sets the largest inter-event time that counts as a tie. Use it with
``tie_policy: keep``. ``model.tie_probability(batch)`` returns P(tie) after
every event; multi-step generation and ``forecast()`` produce same-time events
(see :doc:`prediction`). ``score_mask`` likelihoods are not supported with the
tie head. See
:doc:`../technical/models/intensityfree`.

See the notebook: `Model simultaneous events (ties) <https://github.com/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/06_simultaneous_events.ipynb>`__ (`Colab <https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/06_simultaneous_events.ipynb>`__).


Extra event fields
------------------

Declare an ordered list of generic per-event attributes in ``data_specs``:

.. code-block:: yaml

   data_specs:
     event_fields:
       - {name: status, kind: categorical, num_classes: 3}
       - {name: amount, kind: continuous}

A JSON/Hub record (or a sequence-shaped pickle record) supplies one list per
field, aligned with ``type_event``:

.. code-block:: json

   {
     "dim_process": 3,
     "time_since_start": [0.0, 1.0, 2.0],
     "time_since_last_event": [0.0, 1.0, 1.0],
     "type_event": [0, 2, 1],
     "status": [1, null, 2],
     "amount": [12.5, 8.0, null]
   }

Legacy pickle sequences instead put ``status`` and ``amount`` in each event
dictionary. Categorical values must be integers in ``[0, num_classes)``;
continuous values must be finite numbers. ``None`` (JSON ``null``) is missing
for either kind; continuous values may also use NaN in pickle files only.
JSON/JSONL files must use ``null`` for missing values: NaN is not valid JSON
and recent ``datasets`` releases reject it. Each declared list is required
and must match the number of events. Names must be unique Python
identifiers, cannot use reserved record/batch keys,
and categorical vocabularies must have at least two classes.

Batches contain exactly one extra tensor per declaration, in declaration order:
``field_status`` is ``long`` [B, L], with -1 for missing values and padding;
``field_amount`` is ``float32`` [B, L], with NaN for missing values and padding.
Padding on either side, truncation on either side, and tie reordering preserve
alignment. Synthetic BOS events use the same missing values. Extra undeclared
record keys are ignored; the default ``event_fields: null`` leaves batches
unchanged. These tensors are data only; this option adds no model behavior.

Pass the same declarations as ``event_fields=...`` to ``time_split``,
``continual.make_tasks`` and direct ``apply_tie_policy`` calls. Time splits
retain field values for conditioning history as well as scored events. The
loader passes declarations to tie handling automatically. ``keep``, ``jitter``
and ``epsilon`` preserve attributes. ``group`` raises ``NotImplementedError`` when
fields are declared, even for records without ties.


.. _structured-events:

Structured and set-valued events
--------------------------------

The subject–predicate–object event representation with text follows LAMP (Shi et al., NeurIPS 2023, `arXiv:2305.16646 <https://arxiv.org/abs/2305.16646>`__).

Besides the flat integer mark ``type_event``, records may carry optional
per-event fields (all optional, flat data is unaffected):

* ``type`` is accepted as an alias of ``type_event`` (an error if both are
  present and differ).
* ``subject``, ``predicate``, ``object``: one integer per event, or, for a set
  of triples at one time, equally long lists (element ``j`` is the triple
  ``(subject[j], predicate[j], object[j])``).
* ``type_event`` may also be a list of integers per event (a set or multiset of
  flat marks).
* ``text``: a string per event, or a list of strings for set events. It is
  carried as a Python list per sequence and never tensorised.

Within one column an event is either always an integer or always a list
(write singletons as one-element lists when a column holds sets). Set events
must be non-empty. Without ``type_event`` the predicate is the flat mark.

``data_specs`` keys: ``dim_subject`` and ``dim_object`` (or ``dim_entity`` for a
shared vocabulary; mutually exclusive with the other two), ``dim_predicate``,
``mark_projection`` (``type_event``, default, or ``predicate``) and
``max_set_size`` (larger sets keep the first elements after the canonical sort;
one warning per split). The vocabulary size of a field is also its padding id,
like ``pad_token_id = num_event_types``; declare the size of every field present
in the data. Ids must lie in ``[0, size)`` (``-1`` is tolerated as an end marker).

Elements of a set event are sorted canonically by (projected mark, subject,
object, predicate, type); repeated identical elements are kept (multiset).

Batches contain, only when the fields exist: ``subject_seqs``,
``predicate_seqs``, ``object_seqs`` ([B, L] for one id per event, [B, L, M] for
sets), ``type_set_seqs`` [B, L, M] for set-valued ``type_event``, ``set_mask``
[B, L, M] (bool), ``set_size`` [B, L] and ``text`` (list of lists, not padded).
The model-facing ``type_seqs`` stays [B, L] integers: it is the projected field
(``type_event`` or, with ``mark_projection: predicate``, the predicate), and for
set events the first element after the canonical sort. It is a representative
id only. Models use this flat projection alone unless ``model_config.structured_marks``
is on (see :ref:`structured-marks`); set-valued marks are modelled with
``model_config.set_marks`` (see :ref:`set-marks`).

``tie_policy: group`` merges events with equal timestamps into one event.
Multiplicities are kept, so the group ``{a, a, b}`` stays three elements, ordered
canonically; ``time_since_last_event`` is recomputed; the ``score_mask`` of a group
is true if any member is scored (``any``); ``window_end`` is unchanged; ``text``
follows its element (or is concatenated in event order when it has one entry per
event). With ``group`` every event becomes list-valued, so ``type_set_seqs``,
``set_mask`` and ``set_size`` are produced even for flat data. Group sizes and
multiplicities are reported in ``TPPDataLoader.tie_stats['splits'][split]['groups']``
(also available as ``easy_tpp.preprocess.structured.group_tie_statistics``).
Use ``group`` for truly concurrent, unordered events; use ``keep`` with a tie
head or ``jitter`` when the order is real and only the time is rounded.
``time_split`` slices the new per-event fields together with the events.

.. _structured-marks:

Structured marks in the models
------------------------------

This model of structured marks (merged mark embedding, causal subject and object heads) is EasyTPP's own; see :doc:`../technical/references`.

With ``model_config.structured_marks: true`` and data with ``subject`` and ``object``
fields (``data_specs.mark_projection: predicate``, plus ``dim_subject``/``dim_object``
or ``dim_entity``) every model gains the following; models without the flag, and
batches without the fields, are unchanged (same parameters and numbers).

*Input.* ``layer_type_emb`` becomes a ``MarkEmbedding`` (still an ``nn.Embedding`` with
the same ``weight``). Inside ``loglike_loss`` and the prediction calls the batch is bound
to it, so the model's own lookups of the flat marks return
a linear map of the concatenation of ``E_k[k_i]``, ``E_s[s_i]`` and ``E_o[o_i]``
(``embed_combine: concat``, the default) or their sum (``sum``; it triples the input
variance, which some models such as RMTPP train poorly on); subject and object tables share weights with
``dim_entity``. Padding ids (the vocabulary size) embed to zero. Lookups that are not
the bound ``type_seqs`` (or a prefix or extension of them) use the flat table, so
generated events in multi-step prediction carry no subject and object.

*Likelihood.* The base model scores the flat mark, which is the predicate ``p``; the heads add the
other fields conditionally, for every event scored by the base likelihood (including
``score_mask``)::

    log L = sum_i [ log lambda_p_i(t_i | H_i) ] - integral of lambda
            + sum_i [ log P(s_i | p_i, h_i) + log P(o_i | s_i, p_i, h_i) ]
    P(s | p, h)    = softmax(W_s [h; E_k[p]])
    P(o | s, p, h) = softmax(W_o [h; E_k[p]; E_s[s]])

``h_i`` is the state of a GRU over the embedded events and ``log1p`` gaps strictly
before event ``i`` (a learned initial state for ``i = 0``). ``loglike_loss`` returns the
sum of both parts; the parts of the last call are in ``model.last_loss_parts``
(``base``, ``subject``, ``object``). The event count is unchanged.

*Prediction.* ``predict_one_step_at_every_event`` returns two more arrays when the batch
has subject and object fields: the argmax subject given the predicted predicate and the
argmax object given both, always the last two elements of the tuple. The runner
adds ``subject`` and ``object`` labels; register ``subject_acc``, ``object_acc`` and
``triple_acc`` (predicate, subject and object all right) under ``trainer_config.metrics``.

Keys of ``model_config.structured`` (vocabulary sizes come from ``data_specs``):
``factorisation: pso`` (the only value: predicate, then subject, then object),
``history_encoder: gru``, ``history_hidden`` (default ``hidden_size``) and
``embed_combine: sum | concat``. S2P2 does not support the flag (it has no mark
embedding) and raises a ``ValueError``; set-valued fields raise
``NotImplementedError``. With ``loglike_window: observation`` or ``score_mask`` the
regrouped histories use the flat embedding (a warning is issued once).


.. _set-marks:

Set-valued and multiset marks
-----------------------------

Set-valued marks with a Bernoulli set distribution follow Chang, Boyd and Smyth (AISTATS 2024, `arXiv:2312.15045 <https://arxiv.org/abs/2312.15045>`__); the multiset (Poisson-count) distribution is EasyTPP's extension for groups with repeated types.

Groups of simultaneous events (``tie_policy: group``, see above) can be modelled as one event
whose mark is a set or multiset of flat marks. Set ``model_config.set_marks: true`` (default
``false``; everything else is unchanged and bit-identical when it is off). The batch must carry
``type_set_seqs`` and ``set_mask`` ([batch, len, max_set_size]); batches without them are scored by
the flat likelihood. Models: all except S2P2, IntensityFree and FullyNN (they need a mark
embedding and per-type intensities at the events).

**Groups of structured events.** With ``structured_marks`` and ``set_marks`` together, grouped
subject-predicate-object data (e.g. daily GDELT or ICEWS events with ``tie_policy: group``) are
scored as groups of triples. The embedding of a group is the pooled structured embedding of its
elements (``StructuredSetEmbedding``), and the log-likelihood of a group event is

.. math::

   \log\lambda(t) + \log p(\{k_j\} \mid t, H) + \sum_j \big[\log P(s_j \mid k_j, h) +
   \log P(o_j \mid s_j, k_j, h)\big] + \log \frac{\prod_k n_k!}{\prod_e m_e!},

where the set head scores the multiset of predicates (the flat marks ``k_j``), the structured heads
score each element's subject and object, ``n_k`` counts elements with predicate ``k`` and ``m_e``
identical elements: the last term counts the orderings of an unordered group, so the value is the
probability of the group as a multiset of triples. One-step prediction appends the predicted
elements ``[batch, len - 1, W, 3]`` of (predicate, subject, object), ``-1`` padded, before the
predicted counts; register ``set_triple_f1`` (micro F1 over matched triples) next to ``set_f1``.
Multi-step generation predicts each group's predicates with the set head and gives every element
the argmax subject and object; it returns predicted and label elements ``[batch, num_step_gen, W,
3]`` before the counts. ``forecast()`` samples the predicates from the set distribution and each
element's subject and object from the structured heads; a history gives a list of
``(predicate, subject, object)`` triples per event, and sample-path marks are such lists.

Keys: ``model_config.set_distribution`` (``count``, the default: multisets; ``bernoulli``: sets
without repeated marks, data with a repeated mark raise ``ValueError``) and
``model_config.set_pooling`` (``mean``, the default, or ``sum``).

*Input.* ``layer_type_emb`` becomes a ``SetMarkEmbedding`` (an ``nn.Embedding`` with the same
``weight``). The model's own lookups of the bound ``type_seqs`` return the mean (or sum) of the
embeddings of the elements of each group, so singleton groups embed as the flat mark.

*Likelihood.* With the model's own per-type intensities ``lambda_k(t | H)``,
``lambda = sum_k lambda_k`` and ``p_k = lambda_k / lambda``, a group ``X`` at time ``t`` has the
exact likelihood, conditioned on a non-empty group::

    log L = sum_i [ log lambda(t_i) + log p(X_i | t_i, H_i) ] - integral of lambda

``count`` (``n_k`` = multiplicity of mark ``k``): independent Poisson counts conditioned on a
non-empty group::

    mu_k     = p_k * s(h)                                (s(h) > 0: expected group size, exp of a linear head)
    log p(n) = sum_k [ n_k log mu_k - mu_k - log n_k! ] - log(1 - exp(-s(h)))

``bernoulli``::

    q_k      = sigmoid( b_k(h) + log p_k )
    log p(X) = sum_k [ x_k log q_k + (1 - x_k) log(1 - q_k) ] - log(1 - prod_k (1 - q_k))

``h`` is the state of a causal GRU over the pooled event embeddings and ``log1p`` gaps before
the event. A singleton group reduces to the flat mark term ``log p_k`` plus a term that depends
only on the size head. The window term of ``loglike_window: observation`` is unchanged; ``score_mask``
raises ``NotImplementedError``. The model's ``compute_loglikelihood`` records the per-type
intensities of the scored events when it is called in set mode (one hook, no per-model code). The
two parts of the loss of the last call are in ``model.last_loss_parts`` (``base``, ``set``).

*Prediction.* ``predict_one_step_at_every_event`` appends a tensor [batch, len - 1, num_event_types]
of predicted counts per mark (the last element of the tuple): ``count``: ``round(mu_k)``, or just
the predicted mark when all are zero; ``bernoulli``: ``{k : q_k >= 1/2}`` together with the
predicted mark; intensities are evaluated at the predicted inter-event time. The runner adds the
true counts to the labels; register ``set_f1`` (micro F1 over marks, ``2 sum min / (sum pred + sum
true)``), ``set_jaccard`` (mean of ``sum min / sum max``) and ``set_exact`` under
``trainer_config.metrics``. Multi-step generation and ``forecast()`` generate groups: see
:doc:`prediction`.

.. code-block:: yaml

    data_config:
      tie_policy: group
    model_config:
      set_marks: true
      set_distribution: count     # or bernoulli (sets)

See the notebook: `Model set-valued marks <https://github.com/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/08_set_marks.ipynb>`__ (`Colab <https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/08_set_marks.ipynb>`__).


Time rescaling
--------------

Temporal encodings are not scale-invariant, so rescaling is recommended for
datasets whose raw inter-event times are large. ``rescale_time`` is a boolean
and defaults to ``false``. When enabled, both absolute event times and
inter-event times are divided by a single scale:

* if ``time_scale`` is supplied, its floating-point value is the divisor;
* otherwise the divisor is the mean of the training inter-event times after
  the first entry of each sequence, making the mean training interval
  approximately 1.

Time predictions and their labels are converted back to the original units
before metrics such as RMSE are computed, and the reported log-likelihood per
event is converted too (it is ``log(time_scale)`` lower than in the rescaled
units, reported as ``loglike_rescaled``), so runs with and without rescaling
are comparable. The resolved divisor is also copied
to ``model_config.time_scale`` so the model configuration used by the run
retains the scale. Training reads training data to compute inter-event statistics. Evaluation
and generation can restore statistics and the time scale from a checkpoint
without the training split. Reuse the training ``rescale_time`` settings and
checkpoint sidecar files. Without saved statistics, IntensityFree may need
the training data; without a resolved scale, rescaling also needs it.

.. code-block:: yaml

    data:
      taxi:
        data_format: json
        train_dir: easytpp/taxi
        valid_dir: easytpp/taxi
        test_dir: easytpp/taxi
        data_specs:
          num_event_types: 10
          pad_token_id: 10
          padding_side: right
          truncation_side: right
          rescale_time: true
          # time_scale: 3600.0  # optional explicit divisor


Data processing
===================================

The data processing follows the similar pipeline as in official code of `AttNHP <https://github.com/yangalan123/anhp-andtt>`_. We name it the process of `event tokenize`.

Time-based splits
-----------------

Use ``time_split`` on EasyTPP records to split each entity by its absolute
``time_since_start`` values while retaining earlier events as history:

.. code-block:: python

   import json
   from easy_tpp.preprocess import time_split

   splits = time_split(records, train_end=100., valid_end=150.)
   for name, rows in splits.items():
       with open(name + ".json", "w") as stream:
           json.dump(rows, stream)

The returned mapping has ``train``, ``valid``, and ``test`` record lists:

* Train retains events before ``train_end`` and scores that prefix.
* Validation retains all events before ``valid_end`` and scores only events
  in ``[train_end, valid_end)``.
* Test retains the full history and scores only events at or after ``valid_end``.

No entity is shuffled or moved between splits. Scored event sets are disjoint
and together cover the original events. The boolean per-event ``score_mask``
selects events for scoring; earlier events still update model state. As in
ordinary EasyTPP likelihoods, the first real event is a conditioning anchor
and contributes no event term, even when its mask is true. An entity needs
a real conditioning event before the portion whose first event is to be
scored. Empty prefixes are retained by the helper; remove these from loaders
when there is no conditioning history.

``score_start`` records the split boundary, and ``window_end`` records the
end of the scored interval. Train ends at ``train_end``, validation at
``valid_end``, and test at the supplied observation end, or the last event
when no end is supplied. Existing per-record observation ends cap these
intervals: a split never extends an explicitly observed window. The first
conditioning event also bounds the left edge of the scored span.

With ``score_mask``, the loss is the negative conditional log likelihood
``-sum_scored log(lambda_type(t)) + integral_score_start^window_end sum_k lambda_k(t) dt``.
For a boundary between two events, only the part of that inter-event interval
after the boundary contributes to the compensator. Intensity is evaluated at
the true elapsed time from the preceding event. All complete intervals
before the boundary are excluded. The final interval contributes even if no
events occur in the scored span. Explicit scored observation ends apply
regardless of ``model_config.loglike_window``. The shared intensity/hazard
integration uses the configured MC or trapezoid rule, including for models
whose default loss uses a specialised integration or training objective.
If an entire evaluation split has no scored events, its event count is zero
and its per-event ``loglike`` metric is undefined (NaN).

The loader and collator carry ``score_mask`` and ``score_start`` automatically
from JSON records. Score masks are truncated with events, padded with false,
and applied to event counts and evaluation metrics. ``score_start`` and
``window_end`` are rescaled with times. Right truncation caps the scored
window at the last retained event; left truncation starts scoring no earlier
than the first retained conditioning event. Truncation removes history and
therefore changes the conditioning information; disable it for a full-history
evaluation.

Custom batches may supply a suffix ``score_mask`` without ``score_start``;
in that case the span begins at the event immediately preceding the first
scored event. Supply ``score_start`` for a boundary inside an interval.
Without ``window_end``, the span ends at the final event. With no
``score_mask``, the original loss and metric behavior are unchanged.
WSMTHP suffix scoring with ``model_specs.with_survival: true`` requires an
explicit ``model_specs.max_observed_time`` for intensity queries on prefixes.

See the notebook: `Predict the next event and forecast ahead <https://github.com/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/05_prediction_forecasting.ipynb>`__ (`Colab <https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/05_prediction_forecasting.ipynb>`__).


Sequence padding
----------------


By default, ``time_seqs``, ``time_delta_seqs``, and ``type_seqs`` are padded
to the longest sequence in each batch. Setting ``padding_strategy`` to
``max_length`` uses the configured ``max_len`` instead.

.. code-block:: bash

    input: raw event sequence (e_0, e_1, e_2, e_3) and max_len=6 # the max length among all data seqs

    output:

            index:    0,          1,         2,         3，      4         5
            dtimes:   0，     t_1-t_0,    t_2-t_1,   t_3-t_2， time_pad, time_pad
            types:    e_0,      e_1,        e_2,       e_3，  type_pad, type_pad


With ``padding_side: left`` the padding is placed before the events instead. Results do not depend on
``padding_side``: ``loglike_loss`` and ``predict_one_step_at_every_event`` move left-padded events to the start of
the sequence internally (and move per-position predictions back), so losses and predictions equal those of the
right-padded batch of the same data.

By default, we set the value of time_pad and type_pad to be the *num_event_types* (because we assume the event type index starts from 0, therefore the integer value of num_event_types is unused).

Sequence masking
----------------


After padding, we generate two masks for the event sequences:

1. ``seq_non_pad_mask``: ``True`` for real events and ``False`` for padding.
2. ``attention_mask``: ``True`` blocks attention to future events and padding;
   an event can attend to itself and earlier real events.

Each ``BatchEncoding`` contains five core inputs: ``time_seqs``,
``time_delta_seqs``, ``type_seqs``, ``seq_non_pad_mask``, and ``attention_mask``.
Optional record fields add further entries when the data carry them
(``window_end``, ``score_mask``, ``score_start``, and the structured and set
fields described above).
Models accept these as keyword arguments, for example
``loss, num_events = model.loglike_loss(**batch)``.
``BaseModel.resolve_batch_inputs`` also accepts ``batch_non_pad_mask`` as an
alias; positional tuple batches are deprecated. The padding mechanism
is implemented in `event_tokenizer <https://github.com/ant-research/EasyTemporalPointProcess/blob/main/easy_tpp/preprocess/event_tokenizer.py>`_.



An example
----------------

We take a real event sequence for example. Assume we have an input sequence $[ 1,  9,  5,  0]$ with num_event_types=11 and max_len=6.

Then the padded time_seqs, time_delta_seqs and type_seqs become

.. code-block:: bash

    # time_seqs
    [ 0.0000,  0.8252,  1.3806,  1.8349, 11.0000, 11.0000]

    # time_delta_seqs
    [ 0.0000,  0.8252,  0.5554,  0.4542, 11.0000, 11.0000]

    # type_seqs
    [ 1,  9,  5,  0, 11, 11]


The mask sequences are

.. code-block:: bash

    # seq_non_pad_mask
    [ True,  True,  True,  True, False, False]

    # attention_mask
    [[False, True,  True,  True,  True,  True],
    [False, False, True,  True,  True,  True],
    [False, False, False, True,  True,  True],
    [False, False, False, False, True,  True],
    [False, False, False, False,  True,  True],
    [False, False, False, False,  True,  True]]

The runnable examples of constructing and iterating the dataset object can be found at `examples/event_tokenizer.py <https://github.com/ant-research/EasyTemporalPointProcess/blob/main/examples/event_tokenizer.py>`_


See :doc:`/technical/datasets` for the dataset catalog and
:doc:`simulation` to create synthetic data.
