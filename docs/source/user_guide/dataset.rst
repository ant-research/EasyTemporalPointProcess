===========================================
Expected Dataset Format and Data Processing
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

JSON data represents each event sequence as one record. The loader reads four
columns: ``time_since_start``, ``time_since_last_event``, ``type_event``, and
``dim_process``. The first three are equally sized arrays; ``dim_process`` is
the same scalar number of unpadded event types for every record. Local ``.json``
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
before metrics such as RMSE are computed. The resolved divisor is also copied
to ``model_config.time_scale`` so the model configuration used by the run
retains the scale. Runner construction always reads training data to compute
inter-event statistics, including for evaluation and generation, so keep
``train_dir`` available. Reuse the training ``rescale_time`` and ``time_scale``
settings when evaluating a checkpoint.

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


By default, we set the value of time_pad and type_pad to be the *num_event_types* (because we assume the event type index starts from 0, therefore the integer value of num_event_types is unused).

Sequence masking
----------------


After padding, we generate two masks for the event sequences:

1. ``seq_non_pad_mask``: ``True`` for real events and ``False`` for padding.
2. ``attention_mask``: ``True`` blocks attention to future events and padding;
   an event can attend to itself and earlier real events.

Each ``BatchEncoding`` contains five named inputs: ``time_seqs``,
``time_delta_seqs``, ``type_seqs``, ``seq_non_pad_mask``, and ``attention_mask``.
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


Preprocessed Datasets
===================================

We have preprocessed several widely used open-source datasets. Current JSON
versions are available from `Hugging Face <https://huggingface.co/easytpp>`_;
legacy Gatech-format pickle files remain available from `Google Drive
<https://drive.google.com/drive/folders/0BwqmV0EcoUc8UklIR1BKV25YR1U?resourcekey=0-OrlU87jyc1m-dVMmY5aC4w>`_.

- Retweet (`Zhou, 2013 <http://proceedings.mlr.press/v28/zhou13.pdf>`_). This dataset contains time-stamped user retweet event sequences.  The events are categorized into 3 types: retweets by “small,” “medium” and “large” users. Small users have fewer than 120 followers, medium users have fewer than 1363, and the rest are large users. We work on a subset of 5200 most active users with an average sequence length of 70.
- Taxi (`Whong, 2014 <https://chriswhong.com/open-data/foil_nyc_taxi>`_). This dataset tracks the time-stamped taxi pick-up and drop-off events across the five boroughs of the New York City; each (borough, pick-up or drop-off) combination defines an event type, so there are 10 event types in total. We work on a randomly sampled subset of 2000 drivers and each driver has a sequence. We randomly sampled disjoint train, dev and test sets with 1400, 200 and 400 sequences.
- StackOverflow ( `Leskovec, 2014 <https://snap.stanford.edu/data/>`_). This dataset has two years of user awards on a question-answering website: each user received a sequence of badges and there are 22 different kinds of badges in total. We randomly sampled disjoint train, dev and test sets with 1400,400 and 400 sequences from the dataset.
- Taobao (`Xue et al, 2022 <https://arxiv.org/abs/2210.01753>`_). This dataset contains time-stamped user click behaviors on Taobao shopping pages from November 25 to December 03, 2017. Each user has a sequence of item click events with each event containing the timestamp and the category of the item. The categories of all items are first ranked by frequencies and the top 19 are kept while the rest are merged into one category, with each category corresponding to an event type. We work on a subset of 4800 most active users with an average sequence length of 150 and then end up with 20 event types.
- Amazon (`Xue et al, 2022 <https://arxiv.org/abs/2210.01753>`_). This dataset includes time-stamped user product reviews behavior from January, 2008 to October, 2018. Each user has a sequence of produce review events with each event containing the timestamp and category of the reviewed product, with each category corresponding to an event type. We work on a subset of 5200 most active users with an average sequence length of 70 and then end up with 16 event types.

Besides, we also published two textual event sequence datasets:

- GDELT (`Shi et al, 2023  <https://arxiv.org/abs/2305.16646>`_). The GDELT Project monitors events all over the world, with live datasets updated every 15 minutes. We only focused on the political events that happened in G20 countries from 2022-01-01 to 2022-07-31, ending up with a corpus of 109000 time-stamped event tokens. The event type of each token has a structured name of the format subject-predicate-object. Each {predicate} is one of the twenty CAMEO codes such as {CONSULT} and {INVESTIGATE}; each {subject} or {object} is one of the 2279 political entities (individuals, groups, and states) such as {Tesla} and {Australia}. We split the dataset into disjoint train, dev, and test sets based on their dates: the 83100 events that happened before 2022-07-05 are training data; the 16650 events after 2022-07-19 are test data; the 9250 events between these dates are development data.
- Amazon-text-review (`Shi et al, 2023  <https://arxiv.org/abs/2305.16646>`_). This dataset contains user reviews on Amazon shopping website from 2014-01-04 to 2016-10-02. We focused on the most active 2500 users and each user has a sequence of product review events. The type is the category of the product: we selected the most frequently-reviewed 23 categories and grouped all the others into a special OTHER category, ending up with 24 categories in total. Each review event also has a mark which is the actual content of the review. Each of the 2500 sequences is cut into three segments: the events that happened before 2015-08-01 are training data; those after 2016-02-01 are test data; the events between these dates are dev data. Then we have 49,680 training tokens, 7,020 dev tokens, and 13,090 test tokens.


Simulating known processes
==========================

``easy_tpp.simulation`` provides numpy-only ``PoissonProcess(rates)``,
``HawkesProcess(mu, alpha, beta)``, and ``SelfCorrectingProcess(mu, alpha)``.
All parameters have K types. For Hawkes, rows of ``alpha`` are target types
and columns are source types; kernels are
``alpha[k,j] * beta[k,j] * exp(-beta[k,j] * dt)``. Thus ``alpha`` is the
branching matrix and must have spectral radius strictly below one. ``beta``
is positive and either scalar or K-by-K. Self-correcting intensities are
``exp(mu[k] * t - alpha[k] * N(t-))``, where N counts all types. Its ``mu``
and ``alpha`` are nonnegative K-vectors. All processes start with empty
history at time zero; Hawkes does not start in its stationary distribution.

.. code-block:: python

    import numpy as np
    from easy_tpp.simulation import HawkesProcess, write_splits

    process = HawkesProcess(
        mu=[0.5, 0.8], alpha=[[0.2, 0.1], [0.1, 0.3]], beta=1.5)
    sequences = process.simulate(
        t_end=100., num_sequences=1000, rng=np.random.default_rng(42))
    times, types = sequences[0]  # numpy arrays, no dummy initial event
    full_window_ll = process.loglik(times, types, t_end=100.)
    last_event_ll = process.loglik(times, types)  # t_end=None
    average_ll = process.loglik_per_event(times, types)
    records = process.to_records(sequences)  # preserves K even if types are absent
    write_splits(records, 'simulated', splits={'train': .8, 'dev': .1, 'test': .1})

Point ``train_dir``, ``valid_dir``, and ``test_dir`` at ``simulated/train.json``,
``simulated/dev.json``, and ``simulated/test.json`` with ``data_format: json``,
``source: json``, and ``num_event_types: 2``. Each file is JSON lines, one
sequence per line. Splits are consecutive without shuffling; integer counts
summing to the record count are also supported. Fraction rounding remainder
goes to the last split. Empty splits produce empty files, which should not be
passed to the loader. Empty event sequences are retained by export.
The standalone ``to_records(sequences, dim_process=None)`` can infer K from
observed marks; use the process method or explicit K to retain absent types.

``simulate(t_end, num_sequences, rng, max_events=None)`` accepts a numpy
Generator or seed. ``max_events`` returns a capped prefix: do not treat its
unobserved tail as a complete observation through the original ``t_end``.
``HawkesProcess.intensity(t, (times, types))`` evaluates the left-limit
intensity and excludes events exactly at t.

``loglik`` returns the total marked point-process log likelihood, including
the compensator from zero through ``t_end``. Omitting ``t_end`` uses the last
event time (zero for empty input), without a survival term after it.
``loglik_per_event`` divides this total by the supplied event count, without
changing its sign, and raises for empty input. This follows the per-event
averaging convention of EasyTPP's reported loglike and its last-event window.
It scores every supplied event from zero. EasyTPP model losses may instead
condition on the first event and count only subsequent scored events; match
the scored events and conditioning before comparing numerical values. In
particular, BaseModel counts nonzero event log terms, so a zero log intensity
can also affect that denominator. Exported records do not store ``t_end``;
keep it separately for full-window likelihood comparisons.
