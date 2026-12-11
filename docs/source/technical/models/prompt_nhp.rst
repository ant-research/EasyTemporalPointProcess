PromptNHP
=========

Summary
-------

NHP whose intensity layer reads a hidden state augmented with prompts retrieved from a learnable pool. This is an
EasyTPP reimplementation of the prompt mechanism of PromptTPP on the continuous-time LSTM of :doc:`nhp`; it is not
the authors' code, and it differs from it where noted below.

Method
------

The recurrence of :doc:`nhp` is unchanged: prompts never enter the LSTM. After event :math:`i` the hidden state
:math:`h_i=o_i\odot\tanh(c_i)` is the query of a pool of :math:`M` pairs :math:`(k_j,P_j)`, with
:math:`k_j\in\mathbb R^D`, :math:`D` the hidden size, and

.. math::

   P_j=[P_{s,j};P_{t}]\in\mathbb R^{L_p\times D},\qquad P_{s,j}\in\mathbb R^{L_p\times D_1}\ \text{learned},\qquad
   P_t=\operatorname{TE}(t_p)\ \text{repeated }L_p\text{ times},\quad D=D_1+D_2 .

:math:`\operatorname{TE}` is a sinusoidal encoding of width :math:`D_2` (``time_emb_size``) and
:math:`t_p=t_i+\bar\tau_i`, where :math:`\bar\tau_i` is the running mean of the observed inter-event times up to event
:math:`i` (causal).

The :math:`N` keys with the largest cosine similarity to :math:`h_i` are selected for each event separately. The
prompts selected after event :math:`i` are used for every query time in :math:`(t_i,t_{i+1}]`: the left limit at the
next event, the sample times of the likelihood integral, and the times of thinning, quadrature and forecasting. For a
hidden state :math:`h` at such a time (Eq. 9 of the paper, one head)

.. math::

   q=W_qh,\quad K=[\,W_kP^K;\,W_kh\,],\quad V=[\,W_vP^V;\,W_vh\,],\quad
   h^P=W_o\operatorname{softmax}\!\big(qK^\top/\sqrt D\big)V,\qquad
   \lambda_k(t)=\operatorname{ScaledSoftplus}_k([Wh^P(t)+b]_k),

where :math:`P^K` and :math:`P^V` are the first and second halves, along the prompt length, of the :math:`N`
selected prompts (:math:`N L_p/2` rows each). The loss is

.. math::

   \mathcal L=-\log\mathcal L_{\text{NHP}}(h^P)+\alpha\sum_{\text{scored events}}\sum_{k\ \text{selected}}
   \big(1-\cos(\operatorname{sg}[h_i],k)\big),

summed over the scored events like the likelihood, so its weight does not depend on the batch size. The query is
detached in the key term (keys move toward the hidden states, the encoder is not pulled toward the keys). The key term is
added in training mode only, so validation and test likelihoods are plain likelihoods and comparable with NHP.
Defaults: :math:`M=10`, :math:`N=4`, :math:`L_p=10`, :math:`\alpha=0.1`. With ``prompt.pool_size: 0`` (or
``prompt.enabled: false``) the model has no extra parameters and is exactly NHP.

``freeze_prompts()`` and ``unfreeze_prompts()`` switch ``requires_grad`` of the keys and the prompts. The streaming
helpers in ``easy_tpp.continual`` use them to refresh the pool every :math:`C` epochs (``prompt.refresh_every``,
default 2) on later tasks. ``structured_marks``, ``set_marks`` and ``tie_head`` are rejected at configuration time.

Mapping from the paper
----------------------

* Prompts act through Eq. 9 on the NHP hidden state (query :math:`h`, keys and values from the prompts and from
  :math:`h`), not as pseudo-events prepended to the LSTM input.
* Prompts do not feed back into the recurrence, which keeps the model causal and the base NHP intact.
* The query of the key loss is detached.
* Where the paper and the original code differ, EasyTPP follows the paper:

  * the code uses separate key and value prompt pools, the paper takes both from the halves of one prompt;
  * the temporal prompt of the code uses one sequence-level value computed from all gaps, including future ones;
    here :math:`t_p` uses only the gaps up to event :math:`i`;
  * the code selects prompts by a batch-wise majority vote and a mean over all positions of a sequence, which
    leaks future events; here selection is per event and uses the state after that event;
  * the code alternates prompt and model updates every batch; here the pool is refreshed every :math:`C` epochs;
  * the key loss is normalised like the likelihood (a sum over scored events) instead of by the batch.

Streams
-------

``easy_tpp.continual.make_tasks`` cuts the data by global time into equal-width windows (the paper uses 10 tasks for
Taobao and Amazon and 6 for StackOverflow) with a chronological 70/10/20 split of each task, and
``run_stream(config, tasks, mode)`` trains on the stream with ``prompt`` (PromptNHP), ``finetune`` (NHP, sequential),
``pretrained`` (first task only) or ``retrain`` (from scratch per task). It reports the test scores of every task right
after it is trained and with the final model, their averages, and the forgetting (score after the task minus score
of the final model). Each task keeps the weights of its best validation epoch, or with
``run_stream(..., selection='last')`` those of its last epoch. The latter is safer when a task's validation part is
not representative of its test part: on bursty data such as GDELT, where a short validation stretch can consist almost
entirely of same-time events, selecting on it favours models that put nearly all their intensity on very short gaps,
and PromptNHP, which can fit such sharp rates more easily than NHP, is affected most.

Tasks are time windows, so the data need a common calendar time across sequences. The Hub datasets
``easytpp/taobao``, ``easytpp/amazon`` and ``easytpp/stackoverflow`` count each sequence's time from its own first
event, so windows over them are not periods of a stream. Two streams with calendar time are on the Hub, with one
configuration per task: `easytpp/amazon_text_stream <https://huggingface.co/datasets/easytpp/amazon_text_stream>`_
(10 half-year tasks, 2013-2017) and `easytpp/gdelt_stream <https://huggingface.co/datasets/easytpp/gdelt_stream>`_
(10 windows of about three weeks in 2022).

Behaviour in a drifting stream
------------------------------

What to expect, from a synthetic stream whose generating Hawkes process changes from task to task (the dominant,
self-exciting event type rotates every task), trained in every mode:

* Every mode that keeps training forgets: after the last task, its scores on earlier tasks are well below the scores
  it had right after training on them. ``retrain`` forgets most, then ``finetune``.
* With enough data and epochs per task, ``prompt`` (PromptNHP) forgets less than ``finetune`` and ends with a
  better average over all tasks, but the reduction is modest and varies with the seed. With little data or few
  epochs (as in the notebook's Colab budget) the prompts are not trained enough and ``prompt`` can forget as much as
  ``finetune`` or more. All parameters keep training on later tasks (as in the paper's algorithm), so the shared LSTM
  and intensity layer still drift; only the retrieved prompts carry task-specific information.
* ``pretrained`` (trained on the first task only) does not forget by construction; when the regimes differ strongly
  it can have the best average over all tasks after the stream, although it fits every later task worse when that
  task arrives. Which mode is preferable depends on whether recent tasks or all tasks matter.
* Freezing the LSTM and the intensity layer after the first task (training only the prompt pool and the prompt
  attention) did not reduce forgetting consistently: the shared prompt-attention projections drift in the same way.
  It is therefore not offered as a mode.
* On bursty real data with many same-time events (for example ``easytpp/gdelt_stream``), use
  ``selection='last'``. With best-validation selection ``prompt`` tends to collapse there; with last-epoch selection
  it can do better than ``finetune`` and forget less, but its results vary much more between seeds than those of the
  other modes, so compare several seeds before relying on it.

The notebook below runs the comparison on a small stream; at its default (Colab) budget the differences between
``prompt`` and ``finetune`` are within seed noise.
See the notebook: `Learn from a stream of tasks with PromptTPP <https://github.com/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/11_streaming_prompt_tpp.ipynb>`__ (`Colab <https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/11_streaming_prompt_tpp.ipynb>`__).

Reference
---------

Xue et al., `Prompt-augmented Temporal Point Process for Streaming Event Sequence <https://arxiv.org/abs/2310.04993>`_
(PromptTPP), NeurIPS 2023.

Implementation: `easy_tpp/model/prompt_nhp.py <https://github.com/ant-research/EasyTemporalPointProcess/blob/main/easy_tpp/model/prompt_nhp.py>`_.

Shipped preset
--------------

.. literalinclude:: ../../../../easy_tpp/configs/model/PromptNHP.yaml
   :language: yaml

API
---

:class:`easy_tpp.model.PromptNHP` · :doc:`/api/models`
