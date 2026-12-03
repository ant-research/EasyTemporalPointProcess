Likelihood integration
======================

Shared objective
----------------

Concrete models inherit likelihood, sampling, and generation utilities from
``BaseModel`` and override them when their objectives differ. The shared
``compute_loglikelihood`` follows Equation 8 of `The Neural Hawkes Process
<https://arxiv.org/abs/1612.09328>`_. For scored events after the first
observed event, the marked log-likelihood has an event term and an
integrated total-intensity term:

.. math::

   \ell = \sum_{i=1}^{n}\log\lambda_{k_i}(t_i\mid\mathcal H_{t_i})
       - \int_{t_0}^{t_n}\sum_k\lambda_k(t\mid\mathcal H_t)\,dt.

Here the first observed event is indexed by zero. Intensity at a target
event is evaluated using its preceding history. The loss minimizes the
negative of this expression. ``compute_loglikelihood`` returns event log
terms, positive integral terms, and the helper's event count.

Aligning histories and targets
------------------------------

The history at each position predicts the next event. Most model paths use
``time_seqs[:, :-1]`` and ``type_seqs[:, :-1]`` as history inputs, with
``time_delta_seqs[:, 1:]`` for the intervals being scored.

For four observed events followed by padding, :doc:`/user_manual/data_loading`
produces an alignment like this:

.. code-block:: text

   index:         0       1          2          3          4
   dtimes:        0       t_1-t_0    t_2-t_1    t_3-t_2    pad
   types:         e_0     e_1        e_2        e_3        pad
   non_pad_mask:  True    True       True       True       False

For event ``i``, its own delta advances the state to that event; delta
``i + 1`` advances from it to the next target. Slice the target mask in the
same way so padding contributes neither an event nor an integral term:

.. code-block:: python

   event_ll, non_event_ll, num_events = self.compute_loglikelihood(
       lambda_at_event=lambda_at_event,
       lambdas_loss_samples=lambda_t_sample,
       time_delta_seq=time_delta_seqs[:, 1:],
       seq_mask=batch_non_pad_mask[:, 1:],
       type_seq=type_seqs[:, 1:],
   )

Integration choices
-------------------

In :meth:`~easy_tpp.model.BaseModel.make_dtime_loss_samples`,
``use_mc_samples: true`` draws independent uniform samples in each interval.
The integral is the interval length times the sample mean of total intensity.
With ``use_mc_samples: false``, fixed, evenly spaced nodes include both
endpoints and the shared likelihood applies the trapezoidal rule.
``loss_integral_num_sample_per_step`` sets the number of nodes or draws; use
at least two nodes for the trapezoidal rule. The helper adds a numerical
epsilon to intensities before taking logs and integrating.

FullyNN uses differences of its cumulative-hazard network; IntensityFree
evaluates an inter-event-time density and a categorical mark probability.
ITHP selects its own integration method. WSMTHP trains with score matching
and uses approximate likelihood for evaluation. See the :doc:`model pages
<models/index>` for these distinctions.

Comparing evaluations
---------------------

Likelihoods are conditional on the first observed event in these model
paths; padding and unscored events must be excluded consistently. The shared
helper counts nonzero event log terms, while some models explicitly count
valid target events. Match conditioning, time units, integration settings,
and event-count conventions before comparing evaluations. The
:doc:`leaderboard_schema` describes how to aggregate test metrics over seeds.
