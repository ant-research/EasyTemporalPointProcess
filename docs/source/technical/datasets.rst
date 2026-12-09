Datasets
========

We have preprocessed several widely used open-source datasets. Current JSON
versions are available from `Hugging Face <https://huggingface.co/easytpp>`_;
legacy Gatech-format pickle files remain available from `Google Drive
<https://drive.google.com/drive/folders/0BwqmV0EcoUc8UklIR1BKV25YR1U?resourcekey=0-OrlU87jyc1m-dVMmY5aC4w>`_.

.. list-table::
   :header-rows: 1
   :widths: 20 30 20 30

   * - Dataset
     - Hugging Face Hub id
     - Event types
     - Packaged preset
   * - Retweet
     - ``easytpp/retweet``
     - 3
     - yes
   * - Taxi
     - ``easytpp/taxi``
     - 10
     - yes
   * - StackOverflow
     - ``easytpp/stackoverflow``
     - 22
     - yes
   * - Taobao
     - ``easytpp/taobao``
     - 17
     - yes
   * - Amazon
     - ``easytpp/amazon``
     - 16
     - yes
   * - GDELT (LAMP)
     - ``easytpp/gdelt``
     - 20 predicates; 2279 entities
     - yes (``gdelt``)
   * - Amazon text reviews (LAMP)
     - ``easytpp/amazon_text``
     - 24
     - yes (``amazon_text``)

Event-type counts are the ``num_event_types`` values in
``easy_tpp/configs/data/<name>.yaml``; "preset" means a data preset used by
``Config.preset(model, dataset)``.

- Retweet (`Zhou, 2013 <http://proceedings.mlr.press/v28/zhou13.pdf>`_). This dataset contains time-stamped user retweet event sequences.  The events are categorized into 3 types: retweets by “small,” “medium” and “large” users. Small users have fewer than 120 followers, medium users have fewer than 1363, and the rest are large users. We work on a subset of 5200 most active users with an average sequence length of 70.
- Taxi (`Whong, 2014 <https://chriswhong.com/open-data/foil_nyc_taxi>`_). This dataset tracks the time-stamped taxi pick-up and drop-off events across the five boroughs of the New York City; each (borough, pick-up or drop-off) combination defines an event type, so there are 10 event types in total. We work on a randomly sampled subset of 2000 drivers and each driver has a sequence. We randomly sampled disjoint train, dev and test sets with 1400, 200 and 400 sequences.
- StackOverflow ( `Leskovec, 2014 <https://snap.stanford.edu/data/>`_). This dataset has two years of user awards on a question-answering website: each user received a sequence of badges and there are 22 different kinds of badges in total. We randomly sampled disjoint train, dev and test sets with 1400,400 and 400 sequences from the dataset.
- Taobao (`Xue et al, 2022 <https://arxiv.org/abs/2210.01753>`_). This dataset contains time-stamped user click behaviors on Taobao shopping pages from November 25 to December 03, 2017. Each user has a sequence of item click events with each event containing the timestamp and the category of the item. The categories of all items are first ranked by frequencies and the top 19 are kept while the rest are merged into one category, with each category corresponding to an event type. We work on a subset of 4800 most active users with an average sequence length of 150 and then end up with 20 event types. The Hub version used by the packaged preset (``easy_tpp/configs/data/taobao.yaml``) has 17 event types; use that value when training on it.
- Amazon (`Xue et al, 2022 <https://arxiv.org/abs/2210.01753>`_). This dataset includes time-stamped user product reviews behavior from January, 2008 to October, 2018. Each user has a sequence of produce review events with each event containing the timestamp and category of the reviewed product, with each category corresponding to an event type. We work on a subset of 5200 most active users with an average sequence length of 70 and then end up with 16 event types.

Two further datasets, Earthquake and Volcano, are also on the Hugging Face Hub
(`easytpp/earthquake <https://huggingface.co/datasets/easytpp/earthquake>`_
and `easytpp/volcano <https://huggingface.co/datasets/easytpp/volcano>`_).
No statistics are given here, and there is no packaged preset for them yet.

Two event datasets with text, released with LAMP (`Shi et al., NeurIPS 2023
<https://arxiv.org/abs/2305.16646>`_), are on the Hub in EasyTPP format:
`easytpp/gdelt <https://huggingface.co/datasets/easytpp/gdelt>`_ and
`easytpp/amazon_text <https://huggingface.co/datasets/easytpp/amazon_text>`_. Their
dataset cards describe the source, the conversion from LAMP's files, every field and
how to interpret it; please cite LAMP when you use them. The original files remain on
Google Drive (`GDELT
<https://drive.google.com/drive/folders/1Ms-ATMMFf6v4eesfJndyuPLGtX58fCnk>`_,
`Amazon-text-review
<https://drive.google.com/drive/folders/1-SLYyrl7ucEG7NpSIF0eSoG9zcbZagZw>`_).
See the notebook `09_lamp_datasets <https://github.com/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/09_lamp_datasets.ipynb>`__ (`Colab <https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/09_lamp_datasets.ipynb>`__).

- GDELT (`Shi et al, 2023  <https://arxiv.org/abs/2305.16646>`_). The GDELT Project monitors events all over the world, with live datasets updated every 15 minutes. We only focused on the political events that happened in G20 countries from 2022-01-01 to 2022-07-31, ending up with a corpus of 109000 time-stamped event tokens. The event type of each token has a structured name of the format subject-predicate-object. Each {predicate} is one of the twenty CAMEO codes such as {CONSULT} and {INVESTIGATE}; each {subject} or {object} is one of the 2279 political entities (individuals, groups, and states) such as {Tesla} and {Australia}. GDELT is the subject-predicate-object source used with structured marks (see :ref:`structured-marks`). We split the dataset into disjoint train, dev, and test sets based on their dates: the 83100 events that happened before 2022-07-05 are training data; the 16650 events after 2022-07-19 are test data; the 9250 events between these dates are development data. In the Hub version (``easytpp/gdelt``, 107,836 events as released) times are days since 2022-01-01 at 15-minute resolution, each split is cut into consecutive sequences of 100 events, about 90% of gaps are zero (see :ref:`simultaneous-events` for tie policies), and entity ids group related actor names (the card lists the names under each id). The ``gdelt`` preset uses the predicate as the flat event type and declares the subject and object vocabularies; add ``tie_policy: group`` with ``structured_marks`` and ``set_marks`` to model each timestamp's group of triples.
- Amazon-text-review (`Shi et al, 2023  <https://arxiv.org/abs/2305.16646>`_). This dataset contains user reviews on Amazon shopping website (from `Amazon Review Data 2018 <https://nijianmo.github.io/amazon/index.html>`_); the released file spans 2006-06-23 to 2018-06-28, mostly 2013-2016. We focused on the most active 2500 users and each user has a sequence of product review events. The type is the category of the product: we selected the most frequently-reviewed 23 categories and grouped all the others into a special OTHER category, ending up with 24 categories in total. Each review event also has a mark which is the actual content of the review. Each of the 2500 sequences is cut into three segments: the events that happened before 2015-08-01 are training data; those after 2016-02-01 are test data; the events between these dates are dev data. Then we have 49,680 training tokens, 7,020 dev tokens, and 13,090 test tokens (46,940 / 6,161 / 12,722 in the Hub version, built from the released file). Same-day reviews carry fractional within-day offsets rather than clock times, and a user's dev and test segments are stored without the earlier history; the dataset card explains both.


See the notebook `01_datasets
<https://github.com/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/01_datasets.ipynb>`__
(`Colab
<https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/01_datasets.ipynb>`__).

See :doc:`/user_manual/data_loading` for local formats, Hub source selection,
padding, and time rescaling.
