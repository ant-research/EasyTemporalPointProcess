"""Statistical and independent numerical checks; numpy only, fixed seeds."""
from types import SimpleNamespace

import numpy as np
import pytest

from easy_tpp.simulation import (
    HawkesProcess, PoissonProcess, SelfCorrectingProcess,
    loglik_per_event, to_records, write_splits,
)


def test_poisson_counts():
    process = PoissonProcess([.7, 1.3])
    sequences = process.simulate(3., 3000, np.random.default_rng(10))
    counts = np.array([np.bincount(marks, minlength=2) for _, marks in sequences])
    np.testing.assert_allclose(counts.mean(axis=0), [2.1, 3.9], rtol=.06)
    np.testing.assert_allclose(counts.var(axis=0), [2.1, 3.9], rtol=.12)


def test_self_correcting_large_finite_compensator():
    from decimal import Decimal, localcontext

    process = SelfCorrectingProcess([1000.], [0.])
    with localcontext() as context:
        context.prec = 50
        expected = -float((Decimal(710).exp() - 1) / 1000)
    value = process.loglik([], [], .71)
    assert np.isfinite(value)
    np.testing.assert_allclose(value, expected, rtol=1.e-12)
    assert process.loglik([], [], .72) == -np.inf


@pytest.mark.parametrize('process,parameters', [
    (PoissonProcess([1.]), 'rates'),
    (HawkesProcess([1.], [[.5]], 1.e20), 'mu, alpha and beta'),
    (SelfCorrectingProcess([0.], [0.]), 'mu and alpha'),
])
def test_simulation_rejects_non_increasing_time(process, parameters):
    # Force a positive wait smaller than the spacing of floats at the first
    # arrival. Testing the internal sampler lets all processes share this RNG.
    increments = iter([1., 1.e-20])

    def exponential(scale=None, size=None):
        value = next(increments)
        return np.full(size, value) if size is not None else value

    rng = SimpleNamespace(exponential=exponential, random=lambda: 0.,
                          choice=lambda *args, **kwargs: 0)
    with pytest.raises(FloatingPointError, match='rescale ' + parameters):
        process._simulate(2., rng, 2)


def test_hawkes_loglik_after_long_gap():
    process = HawkesProcess([1., 0.], [[0., 0.], [.5, 0.]], 1.)
    # The two source events contribute .5 * exp(-1001) and .5 * exp(-1000).
    # Both underflow in float64, but their log sum is finite.
    log_rate = np.log(.5) - 1000. + np.log1p(np.exp(-1.))
    expected = log_rate - 1002. - 2 * .5
    np.testing.assert_allclose(process.loglik([1., 2., 1002.], [0, 0, 1]), expected)
    # Without a preceding source event, type 1 really is impossible.
    assert process.loglik([1.], [1]) == -np.inf


def test_hawkes_unresolvable_kernel_timescale():
    process = HawkesProcess([1.], [[.5]], 1.e20)
    with pytest.raises(FloatingPointError, match='rescale mu, alpha and beta'):
        process.simulate(100., 1, 11, max_events=2)


def test_hawkes_mean_rate():
    process = HawkesProcess([.6, .8], [[.2, .1], [.15, .25]], [[1., 2.], [.7, 1.3]])
    times, types = process.simulate(10000., 1, np.random.default_rng(11))[0]
    # Empty-history startup is negligible after this burn-in.
    observed = np.bincount(types[times > 100.], minlength=2) / 9900.
    expected = np.linalg.solve(np.eye(2) - process.alpha, process.mu)
    np.testing.assert_allclose(observed, expected, rtol=.06)


def rescaled_intervals(process, times, types):
    """Independent compensator increments between consecutive arrivals."""
    start = 0.
    state = np.zeros((process.num_types, process.num_types))
    result = []
    for count, (t, mark) in enumerate(zip(times, types)):
        dt = t - start
        if isinstance(process, PoissonProcess):
            integral = process.rates.sum() * dt
        elif isinstance(process, HawkesProcess):
            integral = process.mu.sum() * dt + np.sum(
                state / process.beta * (1 - np.exp(-process.beta * dt)))
            state *= np.exp(-process.beta * dt)
            state[:, mark] += process.alpha[:, mark] * process.beta[:, mark]
        else:
            rates = np.exp(process.mu * start - process.alpha * count)
            factors = np.full(process.num_types, dt)
            positive = process.mu > 0
            factors[positive] = np.expm1(process.mu[positive] * dt) / process.mu[positive]
            integral = np.sum(rates * factors)
        result.append(integral)
        start = t
    return np.array(result)


@pytest.mark.parametrize('process', [
    PoissonProcess([.8, 1.2]),
    HawkesProcess([.5, .7], [[.2, .1], [.1, .25]], [[1., 2.], [.8, 1.5]]),
    SelfCorrectingProcess([.8, 1.1], [.4, .5]),
])
def test_time_rescaling(process):
    # The first 3500 arrivals have no terminal censoring or finite-window bias.
    times, types = process.simulate(1.e6, 1, np.random.default_rng(120), max_events=3500)[0]
    assert len(times) == 3500
    uniform = np.sort(-np.expm1(-rescaled_intervals(process, times, types)))
    n = len(uniform)
    ks = max(np.max(np.arange(1, n + 1) / n - uniform),
             np.max(uniform - np.arange(n) / n))
    assert ks < .05


def reference_intensity(process, t, times, types):
    """Direct history sum, independent of likelihood recurrences."""
    past = times < t
    if isinstance(process, PoissonProcess):
        return process.rates
    if isinstance(process, HawkesProcess):
        return process.mu + np.sum(
            process.alpha[:, types[past]] * process.beta[:, types[past]]
            * np.exp(-process.beta[:, types[past]] * (t - times[past])), axis=1)
    return np.exp(process.mu * t - process.alpha * np.count_nonzero(past))


@pytest.mark.parametrize('process', [
    PoissonProcess([.8, 1.2]),
    HawkesProcess([.5, .7], [[.2, .1], [.1, .25]], 1.3),
    HawkesProcess([.5, .7], [[.2, .1], [.1, .25]], [[1., 2.], [.8, 1.5]]),
    SelfCorrectingProcess([0., 1.1], [.4, .5]),
])
@pytest.mark.parametrize('end', [None, 2.7])
def test_loglik_quadrature(process, end):
    times, types = np.array([.2, .45, 1.1, 1.8]), np.array([0, 1, 1, 0])
    stop = times[-1] if end is None else end
    # Gauss-Legendre quadrature separately on each smooth interval avoids jumps.
    nodes, weights = np.polynomial.legendre.leggauss(32)
    integral = 0.
    boundaries = np.r_[0., times, stop]
    for left, right in zip(boundaries[:-1], boundaries[1:]):
        sample_times = left + (nodes + 1) * (right - left) / 2
        values = [reference_intensity(process, t, times, types).sum() for t in sample_times]
        integral += np.dot(weights, values) * (right - left) / 2
    event_term = sum(np.log(reference_intensity(process, t, times, types)[mark])
                     for t, mark in zip(times, types))
    expected = event_term - integral
    np.testing.assert_allclose(process.loglik(times, types, end), expected, rtol=1.e-6)
    np.testing.assert_allclose(process.loglik_per_event(times, types, end), expected / 4)
    np.testing.assert_allclose(loglik_per_event(process, times, types, end), expected / 4)


def test_records_roundtrip(tmp_path):
    from easy_tpp.preprocess.data_loader import TPPDataLoader

    process = PoissonProcess([1., 2., 0.])
    sequences = process.simulate(3., 12, np.random.default_rng(14))
    records = process.to_records(sequences)
    assert all(record['window_end'] == 3. for record in records)
    assert to_records(sequences, dim_process=3) == records
    assert to_records([([.2], [0])])[0]['dim_process'] == 1
    paths = write_splits(records, tmp_path, {'train': 8, 'dev': 2, 'test': 2})
    specs = SimpleNamespace(num_event_types=3)
    config = SimpleNamespace(data_specs=specs, source='json', data_format='json')
    loader = TPPDataLoader(config)
    offset = 0
    for split, count in [('train', 8), ('dev', 2), ('test', 2)]:
        data = loader.build_input(paths[split], 'json', split)
        assert len(data['time_seqs']) == count
        assert list(data['window_end']) == [3.] * count
        for row, (times, types) in enumerate(sequences[offset:offset + count]):
            np.testing.assert_allclose(data['time_seqs'][row], times)
            np.testing.assert_array_equal(data['type_seqs'][row], types)
            np.testing.assert_allclose(data['time_delta_seqs'][row], np.diff(np.r_[0., times]))
        assert all(record['dim_process'] == 3 for record in records)
        offset += count


@pytest.mark.parametrize('mu,alpha,beta', [
    ([1.], [[1.]], 1.),
    ([1.], [[1.1]], 1.),
    ([1., 1.], [[0., 2.], [.6, 0.]], 1.),
    ([1.], [[-.1]], 1.),
    ([-1.], [[.1]], 1.),
    ([1.], [[np.nan]], 1.),
    ([1.], [[.1]], 0.),
    ([1.], [[.1]], -1.),
    ([1.], [[.1]], np.inf),
    ([1., 1.], [[.1]], 1.),
    ([1., 1.], [[.1, 0.], [0., .1]], [1., 2.]),
])
def test_invalid_hawkes(mu, alpha, beta):
    with pytest.raises(ValueError):
        HawkesProcess(mu, alpha, beta)


def test_hawkes_stationarity_message():
    with pytest.raises(ValueError, match=r'spectral radius\(alpha\) < 1'):
        HawkesProcess([1.], [[1.]], 1.)


def test_boundaries_and_reproducibility(tmp_path):
    for process in (PoissonProcess([0., 0.]),
                    HawkesProcess([0., 0.], [[.2, .1], [.1, .2]], 1.),
                    SelfCorrectingProcess([0., .3], [.2, .4])):
        first = process.simulate(2., 2, np.random.default_rng(15), max_events=2)
        second = process.simulate(2., 2, np.random.default_rng(15), max_events=2)
        for a, b in zip(first, second):
            np.testing.assert_array_equal(a[0], b[0])
            np.testing.assert_array_equal(a[1], b[1])
        assert process.loglik([], []) == 0.
        assert process.simulate(0., 1, 15)[0][0].size == 0
        assert process.simulate(10., 1, 15, max_events=0)[0][0].size == 0
        with pytest.raises(ValueError):
            process.loglik([1., .5], [0, 1])
        with pytest.raises(ValueError):
            process.loglik([1.], [0], .5)
        with pytest.raises(ValueError):
            process.loglik_per_event([], [])
    process = HawkesProcess([.5], [[.2]], 2.)
    np.testing.assert_allclose(process.intensity(.5, ([.5], [0])), [.5])
    np.testing.assert_allclose(process.intensity(1., ([.5], [0])), [.5 + .4 * np.exp(-1)])
    assert PoissonProcess([0.]).loglik([1.], [0], 2.) == -np.inf
    paths = write_splits([{}, {}, {}, {}, {}], tmp_path)
    assert [len(path.read_text().splitlines()) for path in paths.values()] == [4, 0, 1]
    with pytest.raises(ValueError):
        write_splits([{}], tmp_path, {'train': 2})


def test_self_correcting_large_mu_finite_first_event():
    process = SelfCorrectingProcess([1.e308], [0.])
    # A deterministic threshold > 1 makes mu * threshold overflow.
    rng = np.random.default_rng(4)
    times, marks = process.simulate(1., 1, rng, max_events=1)[0]
    assert len(times) == 1
    assert np.isfinite(times[0])
    assert times[0] > 0.
    assert marks.tolist() == [0]
