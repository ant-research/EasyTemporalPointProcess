TPP-SD speculative sampling
===========================

TPP-SD uses a small draft model to propose several events autoregressively,
then verifies them with one causal target forward pass. EasyTPP implements
the algorithm in Section 4.3 and Appendices A.2/A.3 of Gong et al. [1]_.
Its output distribution equals plain autoregressive sampling from the target.

``easy_tpp.model.speculative_sample(target, draft, history, t_end,
draft_length=10, generator=None, max_events=None, max_resample_tries=10000)``
returns continuation paths ``[(times, marks), ...]`` and statistics through
``result.paths`` and ``result.stats``. Times are absolute in original units;
the input history is excluded. Histories use the raw forecast mappings or
padded query batches. ``t_end`` is a scalar absolute horizon or one horizon
per sequence. ``autoregressive_sample(model, history, t_end, generator=None,
max_events=None)`` returns the same format for plain target sampling.

Statistics contain ``drafted``, ``accepted``, ``target_forward_passes`` and
``acceptance_rate``. Drafted counts include discarded suffixes and horizon
overshoot. Accepted counts include only events whose time and mark both pass
verification before the first rejection in each block; the rate is accepted
divided by drafted (zero without proposals). Plain sampling counts each draw
as drafted and accepted. An optional ``max_events`` caps each continuation.
All randomness uses the supplied ``torch.Generator``, or a local generator
seeded with zero. Sampling temporarily uses evaluation mode and no gradients.

Acceptance and adjusted distributions
-------------------------------------

For each of ``draft_length`` proposals, the draft draws a wait from its
log-normal mixture :math:`g_D` and a mark from its categorical distribution
:math:`f_D`, retaining their probabilities. Marks are conditionally
independent of the sampled wait. A single target forward pass over history
and all proposals supplies :math:`g_T` and :math:`f_T` at the preceding
context of each proposed event.

At each position draw independent uniforms :math:`u_\tau,u_k`. Accept the
time if :math:`u_\tau < g_T(\tau)/g_D(\tau)` and the mark if
:math:`u_k < f_T(k)/f_D(k)`. Stop verification at the first position
:math:`L` where either component is rejected. Replace only rejected
components using

.. math::

   g'(\tau) = \operatorname{norm}\bigl(\max(0,g_T(\tau)-g_D(\tau))\bigr),
   \qquad
   f'(k) = \operatorname{norm}\bigl(\max(0,f_T(k)-f_D(k))\bigr).

For the time correction, Theorem 1 draws candidates from :math:`g_T` and
accepts with probability
:math:`\max(0,g_T(\tau)-g_D(\tau))/g_T(\tau)`.
Exceeding ``max_resample_tries`` raises an error. The categorical correction
normalises the positive probability differences exactly. An accepted
component at :math:`L` retains its drafted value.

Append positions 1 through :math:`L` and discard the remaining proposals.
If every proposal is accepted, append all proposals without an extra target
event. Repeat until the last appended time exceeds ``t_end``, then drop all
events after the horizon; an event exactly at the horizon is retained.

The paper's Algorithm 1 pseudocode differs from its text: it resamples both
components at :math:`L`, and its index :math:`L` is ill-defined for full
acceptance and rejection/acceptance at the last draft. This implementation
follows the text, matching the correctness derivation in Appendix A.2.

Supported models and draft training
-----------------------------------

Both models must be ``IntensityFree`` with ``model_specs.encoder`` set to
``gru`` or ``thp`` (mixed pairs are supported), without ``tie_head``. They
must share ``num_event_types``, the event-type indexing, time statistics
(``mean_log_inter_time``, ``std_log_inter_time`` and ``time_scale``), and
device. The heads are the log-normal mixture of inter-event times and the
categorical mark head.

Train a smaller draft IntensityFree on the same training data with the same
time preprocessing and event vocabulary. For the ``thp`` encoder, use fewer
``num_layers`` than the target; the ``gru`` encoder has one recurrent layer.
Keep the target's time statistics when configuring or loading the draft.

.. [1] Gong et al. *TPP-SD: Accelerating Transformer Point Process Sampling
   with Speculative Decoding*. NeurIPS 2025. `arXiv:2507.09252
   <https://arxiv.org/abs/2507.09252>`_.

Notebook: `Faster sampling with speculative decoding (TPP-SD) <https://github.com/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/12_speculative_sampling.ipynb>`__ (`Colab <https://colab.research.google.com/github/ant-research/EasyTemporalPointProcess/blob/main/notebooks/experiments/12_speculative_sampling.ipynb>`__).
