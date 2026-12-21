FIM-PP
======

FIM-PP is a foundation inference model for marked temporal point processes. It
uses training sequences as context to infer the intensity of new sequences
without fitting parameters on the new dataset. EasyTPP provides a self-contained
PyTorch re-implementation of the released OpenFIM inference architecture; the
``fim`` package and remote Python code are not required.

Zero-shot use and context
------------------------

Choose ``model_id: FIMPP``, ``stage: eval`` and
``model_config.fimpp.finetune: false`` (the default). No training is required.
The runner supplies the context automatically: before the first epoch of training,
evaluation or prediction it calls ``model.set_context`` with the training split
(never validation or test data), so ``runner.evaluate()`` works directly. Each
context and target path is shifted to start at time 0, as in pretraining.
Outside a runner, call ``model.set_context(train_dataset)`` yourself; it accepts either a
``TPPDataset``, a dictionary of sequence lists, or a list of records:

.. code-block:: python

   model.set_context([
       {'time_seqs': [0., 1., 3.], 'type_seqs': [0, 1, 0]},
       {'time_seqs': [0., 2., 4.], 'type_seqs': [1, 0, 1]},
   ])
   loss, num_events = model.loglike_loss(**batch)

Never supply validation or test sequences as context. Context and target times
must use the same units (including any data-loader rescaling). By default the
first 2000 training sequences are used, or all if fewer exist, and each is
truncated to its first ``fimpp.max_len: 100`` events. Set
``context_policy: random`` for sampling without replacement using
``context_seed``. At least two context sequences are required. Pretraining used
400--2000; results with smaller contexts need validation.

Frozen inference encodes context once on first use and caches it until context,
weights, or train/eval mode changes. Context and cache are nonpersistent buffers
that move with the model; resupply training context after checkpoint restore.
Targets are scored at their full length; lengths above 100 exceed the usual
pretraining range. Truncate the target data explicitly when reproducing the
reference first-100-event benchmark.

Weights and mark limit
----------------------

The released architecture has hidden dimension 256 and supports **at most 22
marks**, numbered from zero. Larger vocabularies raise before downloading or
loading weights. Generic ``hidden_size`` and ``num_layers`` settings do not
change the checkpoint architecture.

``fimpp.checkpoint`` accepts a local ``pytorch_model.bin`` file or a Hub repo id.
The default is ``FIM4Science/fim-pp``, pinned to revision
``9b43be14fc922bb389c873bf242fa9dd642662a5``. On first inference,
``huggingface_hub.hf_hub_download`` retrieves only ``pytorch_model.bin`` and the
state dictionary is loaded strictly. Install ``huggingface_hub`` for Hub access;
local files need no Hub import. Weights are frozen and dropout is disabled by
default, including when the outer model is switched into training mode.
For offline architecture experiments, use ``checkpoint: null`` with an ``arch``
dictionary using the released config.json structure (random weights).

Time and likelihood
-------------------

The normalization constant is the maximum inter-event gap over valid context
events, excluding each path's initial gap. It must be finite and positive.
Both absolute time and time deltas are divided by this constant. Intensities
are returned in the original input units by dividing by the same constant.
EasyTPP time rescaling is unnecessary; configure thinning's ``dtime_max`` in
the input units, for example 1.2 times the largest training gap.

The causal decoder emits positive parameters after each target event:

.. math::

   \lambda_m(t) = \mu_i^m + (\alpha_i^m-\mu_i^m)
       \exp[-\beta_i^m(t-t_i)].

The first event is a conditioning anchor. Each subsequent event is scored
with the left limit from the preceding token, and its preceding interval has
an exact closed-form compensator. ``use_mc_samples`` and likelihood integration
sample counts are ignored. Observation-window final intervals also use the
exact integral. The generic prefix intensity API returns the right limit at
zero offset; ``FIMHawkesNet.evaluate`` provides arbitrary absolute-time left
limits, matching OpenFIM's ``PiecewiseHawkesIntensity.evaluate``.

This differs deliberately from the reference closed-form loss, which pairs the
interval before event ``i`` with the parameters of token ``i`` (a token that
has already seen event ``i``). The reference Monte Carlo loss, used by the
published configuration, pairs it with token ``i - 1``, as EasyTPP does. With
the released weights on unpadded taxi test paths, the reference closed form
gives -0.951 nats per event, its Monte Carlo estimate -0.858 (10,000 points),
and the causal closed form -0.858 (times normalised as in the reference).
On unpadded inputs, EasyTPP's parameters and intensities match the reference
to about 1e-5 (see issue #251).

Optional fine-tuning
--------------------

``fimpp.finetune: true`` unfreezes all backend parameters. Context is re-encoded
with gradients on every training call, a seeded subset of at most
``finetune_context_size: 256`` paths is selected, and paths matching target
prefixes are excluded to avoid context leakage. Too few remaining paths raise.
Evaluation uses the full selected training context, cached without gradients.
Set a positive training epoch count and use EasyTPP's optimizer; no reference
auxiliary regularizer, LoRA, or partial-parameter tuning is implemented.

Reference and licence
---------------------

Paper: `FIM-PP, arXiv:2509.24762 <https://arxiv.org/abs/2509.24762>`_.
Architecture source: `OpenFIM <https://github.com/FIM4Science/OpenFIM>`_,
MIT licence, Copyright (c) 2023 Kostadin Cvejoski. The full notice is retained in
``THIRD_PARTY_NOTICES``. Model weights are distributed by
`FIM4Science/fim-pp <https://huggingface.co/FIM4Science/fim-pp>`_.

Shipped preset
--------------

.. literalinclude:: ../../../../easy_tpp/configs/model/FIMPP.yaml
   :language: yaml

API
---

:class:`easy_tpp.model.FIMPP` · :doc:`/api/models`

Notebook: `Zero-shot inference with FIM-PP <https://github.com/ant-research/EasyTemporalPointProcess/blob/main/notebooks/models/fimpp.ipynb>`__ (`Colab <https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/models/fimpp.ipynb>`__).
