"""Multivariate self-correcting process with a shared total event count."""
import numpy as np

from .base import Process, events, vector


class SelfCorrectingProcess(Process):
    """lambda_k(t) = exp(mu_k * t - alpha_k * N(t-)).

    mu and alpha are nonnegative K-vectors; N counts all marks. Initial
    intensities are one. Zero mu is supported by the constant-rate limit.
    """

    def __init__(self, mu, alpha):
        self.mu = vector(mu, 'mu')
        self.alpha = vector(alpha, 'alpha')
        if self.mu.shape != self.alpha.shape:
            raise ValueError('mu and alpha must have the same shape')
        self.num_types = len(self.mu)

    def _integral(self, start, end, count):
        dt = end - start
        if dt == 0:
            return 0.
        positive = self.mu > 0
        log_factors = np.full(self.num_types, np.log(dt))
        with np.errstate(over='ignore'):
            x = self.mu[positive] * dt
            # The small-x limit also handles products that underflow to zero.
            small = x < 1.e-8
            corrections = np.empty_like(x)
            corrections[small] = np.log1p(-x[small] / 2 + x[small] ** 2 / 6)
            corrections[~small] = (np.log(-np.expm1(-x[~small]))
                                   - np.log(x[~small]))
            log_factors[positive] += corrections
            # For overflowing mu * dt, log(x) must be formed separately.
            large = positive & ~np.isfinite(self.mu * dt)
            log_factors[large] = -np.log(self.mu[large])
            log_integrals = self.mu * end - self.alpha * count + log_factors
            return float(np.exp(np.logaddexp.reduce(log_integrals)))

    def _simulate(self, end, rng, cap):
        times, types, t = [], [], 0.
        positive = self.mu > 0
        while cap is None or len(times) < cap:
            lograte = self.mu * t - self.alpha * len(times)
            thresholds = rng.exponential(size=self.num_types)
            waits = np.empty(self.num_types)
            # Independent inverse compensators; their minimum is the next
            # event of the superposition. This avoids scalar root finding.
            with np.errstate(over='ignore', divide='ignore'):
                waits[positive] = np.logaddexp(
                    0., np.log(self.mu[positive]) + np.log(thresholds[positive])
                    - lograte[positive]) / self.mu[positive]
                waits[~positive] = thresholds[~positive] * np.exp(-lograte[~positive])
            mark = int(np.argmin(waits))
            previous = t
            t += waits[mark]
            if t > end:
                break
            if not np.isfinite(t) or t <= previous:
                raise FloatingPointError(
                    'event times exceed floating-point resolution; rescale mu and alpha')
            times.append(t)
            types.append(mark)
        return np.asarray(times), np.asarray(types, dtype=int)

    def loglik(self, times, types, t_end=None):
        times, types, end = events(times, types, self.num_types, t_end)
        value, start = 0., 0.
        for count, (t, mark) in enumerate(zip(times, types)):
            value += self.mu[mark] * t - self.alpha[mark] * count
            value -= self._integral(start, t, count)
            start = t
        return float(value - self._integral(start, end, len(times)))
