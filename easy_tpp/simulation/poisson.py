"""Homogeneous marked Poisson process."""
import numpy as np

from .base import Process, events, vector


class PoissonProcess(Process):
    def __init__(self, rates):
        self.rates = vector(rates, 'rates')
        self.num_types = len(self.rates)

    def _simulate(self, end, rng, cap):
        total = self.rates.sum()
        times, types, t = [], [], 0.
        while total > 0 and (cap is None or len(times) < cap):
            previous = t
            t += rng.exponential(1 / total)
            if t > end:
                break
            if t <= previous:
                raise FloatingPointError(
                    'event times exceed floating-point resolution; rescale rates')
            times.append(t)
            types.append(rng.choice(self.num_types, p=self.rates / total))
        return np.asarray(times), np.asarray(types, dtype=int)

    def loglik(self, times, types, t_end=None):
        times, types, end = events(times, types, self.num_types, t_end)
        with np.errstate(divide='ignore'):
            return float(np.log(self.rates[types]).sum() - self.rates.sum() * end)
