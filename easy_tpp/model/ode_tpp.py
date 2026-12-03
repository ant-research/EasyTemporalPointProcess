import torch
from torch import nn

from easy_tpp.model.baselayer import DNN
from easy_tpp.model.basemodel import BaseModel
from easy_tpp.utils import rk4_step_method


def flatten_parameters(model):
    p_shapes = []
    flat_parameters = []
    for p in model.parameters():
        p_shapes.append(p.size())
        flat_parameters.append(p.flatten())
    return torch.cat(flat_parameters)


class NeuralODE(nn.Module):
    def __init__(self, model, solver, num_sample_times, device):
        super().__init__()
        self.model = model
        self.solver = solver
        self.num_sample_times = num_sample_times
        self.device = device

    def forward(self, input_state, delta_time):
        """Evolve broadcastable [..., hidden_size] states by [..., 1] durations."""
        # Differentiate the solver steps directly so each example's duration
        # weights its parameter gradients before the batch is reduced.
        state = input_state
        delta_time = delta_time * (1.0 / self.num_sample_times)
        for _ in range(self.num_sample_times):
            state = self.solver(diff_func=self.model, dt=delta_time, z0=state)
        return state


class ODETPP(BaseModel):
    """Torch implementation of a TPP with Neural ODE state evolution, which is a simplified version of TPP in
    https://arxiv.org/abs/2011.04583, ICLR 2021

    code reference: https://msurtsukov.github.io/Neural-ODE/;
    https://github.com/liruilong940607/NeuralODE/blob/master/NeuralODE.py

    """

    def __init__(self, model_config):
        """Initialize the model

        Args:
            model_config (EasyTPP.ModelConfig): config of model specs.
        """
        super(ODETPP, self).__init__(model_config)

        self.layer_intensity = nn.Sequential(
            nn.Linear(self.hidden_size, self.num_event_types),
            nn.Softplus())

        self.event_model = DNN(inputs_dim=self.hidden_size,
                               hidden_size=[self.hidden_size])

        self.ode_num_sample_per_step = model_config.model_specs['ode_num_sample_per_step']

        self.solver = rk4_step_method

        self.layer_neural_ode = NeuralODE(model=self.event_model,
                                          solver=self.solver,
                                          num_sample_times=self.ode_num_sample_per_step,
                                          device=self.device)

    def forward(self, time_delta_seqs, type_seqs):
        """Call the model.

        Args:
            time_delta_seqs (tensor): [batch_size, seq_len], inter-event time seqs.
            type_seqs (tensor): [batch_size, seq_len], event type seqs.

        Returns:
            tensor: hidden states at event times.

        """
        # [batch_size, seq_len, hidden_size]
        type_seq_emb = self.layer_type_emb(type_seqs)
        time_delta_seqs_ = time_delta_seqs[..., None]

        left_limits, right_limits = [], []
        right_limit = torch.zeros_like(type_seq_emb[:, 0, :], device=self.device)
        for type_emb, dt in zip(torch.unbind(type_seq_emb, dim=-2),
                                torch.unbind(time_delta_seqs_, dim=-2)):
            left_limit = self.layer_neural_ode(right_limit, dt)
            right_limit = left_limit + type_emb

            left_limits.append(left_limit)
            right_limits.append(right_limit)

        # [batch_size, seq_len, hidden_size]
        right_limits = torch.stack(right_limits, dim=1)
        # [batch_size, seq_len-1, hidden_size]
        if len(left_limits) > 1:
            left_limits = torch.stack(left_limits[1:], dim=1)
        else:
            left_limits = right_limits.new_empty(right_limits.size(0), 0, right_limits.size(-1))

        return left_limits, right_limits

    def loglike_loss(self, batch=None, **kwargs):
        """Compute the loglike loss.

        Args:
            batch (Mapping or tuple, optional): Legacy batch input. Prefer HF-style
                keyword model inputs.
            **kwargs: HF-style keyword model inputs.

        Returns:
            list: loglike loss, num events.
        """
        time_seqs, time_delta_seqs, type_seqs, seq_non_pad_mask, attention_mask = \
            self.resolve_batch_inputs(batch, kwargs)
        batch_non_pad_mask = seq_non_pad_mask

        # compute hidden states at event time
        # left limits of [t_1, ..., t_N]
        # right limits of [t_0, ..., t_{N-1}]
        left_limits, right_limits = self.forward(time_delta_seqs, type_seqs)
        right_limits = right_limits[..., :-1, :]

        # Lambda(t) right before each event time point
        # lambda_at_event - [batch_size, num_times=max_len-1, num_event_types]
        # Score events 1..N from the left limits evolved from right limits 0..N-1.
        lambda_at_event = self.layer_intensity(left_limits)

        # interval_t_sample - [batch_size, num_times=max_len-1, num_mc_sample]
        # for every batch and every event point => do a sampling (num_mc_sampling)
        # the first dtime is zero, so we use time_delta_seq[:, 1:]
        interval_t_sample = self.make_dtime_loss_samples(time_delta_seqs[:, 1:])

        # [batch_size, num_times = max_len - 1, num_mc_sample, hidden_size]
        sample_state_ti = self.compute_states_at_sample_times(right_limits, interval_t_sample)

        # [batch_size, num_times = max_len - 1, num_mc_sample, event_num]
        lambda_t_sample = self.layer_intensity(sample_state_ti)

        event_ll, non_event_ll, num_events = self.compute_loglikelihood(lambda_at_event=lambda_at_event,
                                                                        lambdas_loss_samples=lambda_t_sample,
                                                                        time_delta_seq=time_delta_seqs[:, 1:],
                                                                        seq_mask=batch_non_pad_mask[:, 1:],
                                                                        type_seq=type_seqs[:, 1:])

        # compute loss to optimize
        loss = - (event_ll - non_event_ll).sum()
        return loss, num_events

    def compute_states_at_sample_times(self, state_ti_plus, sample_dtimes):
        """Compute the states at sampling times.

        Args:
            state_ti_plus (tensor): [batch_size, seq_len, hidden_size], states right after the events.
            sample_dtimes (tensor): [batch_size, seq_len, num_samples], delta times in sampling.

        Returns:
            tensor: hiddens states at sampling times.
        """

        # Use the same substeps as forward's event-time left limits. A single
        # full-duration RK4 step here defines a different intensity once the
        # learned dynamics are strong. Each query evolves independently from
        # its post-event state, so adding/reordering samples cannot change it.
        # [batch_size, seq_len, num_samples, hidden_size]
        return self.layer_neural_ode(state_ti_plus[..., None, :], sample_dtimes[..., None])

    def compute_intensities_at_sample_times(self, time_seqs, time_delta_seqs, type_seqs, sample_dtimes, **kwargs):
        """Compute the intensity at sampled times, not only event times.

        Args:
            time_seqs (tensor): [batch_size, seq_len], times seqs.
            time_delta_seqs (tensor): [batch_size, seq_len], time delta seqs.
            type_seqs (tensor): [batch_size, seq_len], event type seqs.
            sample_dtimes (tensor): [batch_size, seq_len, num_sample], sampled inter-event timestamps.

        Returns:
            tensor: [batch_size, num_times, num_mc_sample, num_event_types],
                    intensity at each timestamp for each event type.
        """

        compute_last_step_only = kwargs.get('compute_last_step_only', False)

        _, right_limits = self.forward(time_delta_seqs, type_seqs)

        # [batch_size, num_sample_times, num_mc_sample, hidden_size]
        sample_state_ti = self.compute_states_at_sample_times(right_limits, sample_dtimes)

        if compute_last_step_only:
            # [batch_size, 1, num_mc_sample, num_event_types]
            sampled_intensities = self.layer_intensity(sample_state_ti[:, -1:, :, :])
        else:
            # [batch_size, num_sample_times, num_mc_sample, num_event_types]
            sampled_intensities = self.layer_intensity(sample_state_ti)

        return sampled_intensities
