"""Stationary-parameter exponential Hawkes process with empty initial history."""
import numpy as np

from .base import Process, events, vector


class HawkesProcess(Process):
    """lambda_k(t) = mu_k + sum_{i:t_i<t} alpha[k,j_i] beta[k,j_i]
    exp(-beta[k,j_i] (t-t_i)). Columns are source types; rows are targets.
    alpha is the integrated kernel (branching matrix), NOT the jump height.
    Require nonnegative mu/alpha, positive beta and spectral radius(alpha)<1.
    Simulation starts empty, not in the stationary distribution.
    """

    def __init__(self, mu, alpha, beta):
        self.mu = vector(mu, 'mu')
        self.num_types = len(self.mu)
        shape = (self.num_types, self.num_types)
        self.alpha = np.array(alpha, dtype=float, copy=True)
        if (self.alpha.shape != shape or not np.all(np.isfinite(self.alpha))
                or np.any(self.alpha < 0)):
            raise ValueError('alpha must be a finite nonnegative K x K branching matrix')
        if np.max(np.abs(np.linalg.eigvals(self.alpha))) >= 1:
            raise ValueError('stationary Hawkes requires spectral radius(alpha) < 1')
        beta = np.asarray(beta, dtype=float)
        if beta.ndim != 0 and beta.shape != shape:
            raise ValueError('beta must be a scalar or K x K matrix')
        self.beta = np.broadcast_to(beta, shape).copy()
        if not np.all(np.isfinite(self.beta)) or np.any(self.beta <= 0):
            raise ValueError('beta must be finite and strictly positive')
        self.jump = self.alpha * self.beta

    def intensity(self, t, history):
        """Left-limit intensity at scalar t; history is a (times, types) pair.

        Events at t are excluded; history must not contain future events.
        """
        times, types, _ = events(*history, self.num_types, t)
        mask = times < t
        return self.mu + np.sum(self.jump[:, types[mask]] * np.exp(
            -self.beta[:, types[mask]] * (t - times[mask])), axis=1)

    def _simulate(self, end, rng, cap):
        state = np.zeros_like(self.alpha)
        times, types, t = [], [], 0.
        while cap is None or len(times) < cap:
            # All kernels decay between events: the post-jump total is a bound.
            bound = self.mu.sum() + state.sum()
            if bound == 0:
                break
            dt = rng.exponential(1 / bound)
            previous = t
            t += dt
            if t > end:
                break
            if t <= previous:
                raise FloatingPointError(
                    'event times exceed floating-point resolution; rescale mu, alpha and beta')
            state *= np.exp(-self.beta * dt)
            rates = self.mu + state.sum(axis=1)
            if rng.random() * bound < rates.sum():
                mark = rng.choice(self.num_types, p=rates / rates.sum())
                times.append(t)
                types.append(mark)
                state[:, mark] += self.jump[:, mark]
        return np.asarray(times), np.asarray(types, dtype=int)

    def loglik(self, times, types, t_end=None):
        """Exact O(n K) likelihood, including survival through t_end.

        Each source column stores its exponential sums at its most recent
        event. Query only the current target row, then update one column;
        this avoids a K x K update per event even for pair-specific beta.
        """
        times, types, end = events(times, types, self.num_types, t_end)
        # Keep excitation in log space: with zero baseline, a long gap can
        # otherwise round a positive intensity to zero before taking its log.
        with np.errstate(divide='ignore'):
            log_mu = np.log(self.mu)
            log_jump = np.log(self.alpha) + np.log(self.beta)
        log_state = np.full_like(self.alpha, -np.inf)
        last = np.zeros(self.num_types)
        value = -self.mu.sum() * end
        for t, mark in zip(times, types):
            log_rate = np.logaddexp.reduce(
                log_state[mark] - self.beta[mark] * (t - last), initial=log_mu[mark])
            if log_rate == -np.inf:
                return -float('inf')
            value += log_rate
            value -= np.sum(self.alpha[:, mark] * -np.expm1(
                -self.beta[:, mark] * (end - t)))
            log_state[:, mark] = np.logaddexp(
                log_state[:, mark] - self.beta[:, mark] * (t - last[mark]), log_jump[:, mark])
            last[mark] = t
        return float(value)
