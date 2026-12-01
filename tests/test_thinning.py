import pytest
import torch

from easy_tpp.model.thinning import EventSampler


def make_sampler(num_sample=6000, num_exp=32, patience_counter=3):
    return EventSampler(
        num_sample=num_sample, num_exp=num_exp, over_sample_rate=1,
        num_samples_boundary=16, dtime_max=5, patience_counter=patience_counter,
        device=torch.device('cpu'),
    )


def intensity_function(rate):
    def intensity(times, dtimes, types, samples, **kwargs):
        values = rate(samples)[..., None]
        return values[:, -1:] if kwargs.get('compute_last_step_only') else values
    return intensity


def draw(sampler, intensity, horizon=8):
    times = torch.zeros(1, 1)
    return sampler.draw_next_time_one_step(
        times, times.clone(), times.long(), torch.full_like(times, horizon), intensity)


@pytest.mark.parametrize('kind', ['increasing', 'constant', 'decaying'])
def test_sample_mean_matches_survival_integral(kind):
    torch.manual_seed(19)
    sampler = make_sampler()
    if kind == 'increasing':
        rate = lambda t: 0.2 + 2 * t
        cumulative_hazard = lambda t: 0.2 * t + t.square()
        horizon = 5
    elif kind == 'constant':
        rate = lambda t: torch.full_like(t, 2)
        cumulative_hazard = lambda t: 2 * t
        horizon = 8
    else:
        rate = lambda t: 0.5 + 2 * (-t).exp()
        cumulative_hazard = lambda t: 0.5 * t + 2 * (1 - (-t).exp())
        horizon = 20
    grid = torch.linspace(0, horizon, 20001, dtype=torch.float64)
    true_mean = torch.trapezoid((-cumulative_hazard(grid)).exp(), grid).item()
    if kind == 'increasing':
        assert true_mean == pytest.approx(0.79, abs=0.01)
    elif kind == 'constant':
        assert true_mean == pytest.approx(0.5, abs=1e-5)
    samples, weights = draw(sampler, intensity_function(rate), horizon)
    assert samples.mean().item() == pytest.approx(true_mean, rel=0.05)
    assert samples.unique().numel() > 0.9 * sampler.num_sample
    torch.testing.assert_close(weights.sum(-1), torch.ones(1, 1))


def test_bound_uses_future_boundary_and_last_step():
    sampler = make_sampler(num_sample=2)
    times = torch.zeros(2, 3)
    boundary = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    intensity = intensity_function(lambda t: 0.2 + 2 * t)
    for last_only in (False, True):
        bound = sampler.compute_intensity_upper_bound(
            times, times.clone(), times.long(), intensity, last_only, boundary)
        expected = 0.2 + 2 * boundary
        torch.testing.assert_close(bound, expected[:, -1:] if last_only else expected)


def test_boundary_censors_samples_instead_of_dtime_max():
    sampler = make_sampler(num_sample=4)
    samples, _ = draw(sampler, intensity_function(torch.zeros_like), horizon=0.25)
    torch.testing.assert_close(samples, torch.full((1, 1, 4), 0.25))


def test_exponential_chunks_continue_until_an_event():
    torch.manual_seed(28)
    samples, _ = draw(make_sampler(num_sample=2000, num_exp=1),
                      intensity_function(lambda t: torch.full_like(t, 2)))
    assert samples.mean().item() == pytest.approx(0.5, rel=0.05)
    assert samples.max() < 8


def test_violated_bound_retries_with_larger_rate(monkeypatch):
    torch.manual_seed(13)
    sampler = make_sampler(num_sample=4, num_exp=2)
    monkeypatch.setattr(sampler, 'compute_intensity_upper_bound',
                        lambda *args, **kwargs: torch.ones(1, 1))
    rates = []

    def proposals(rate):
        rates.append(rate.clone())
        return torch.full((1, 1, 4, 2), 0.1)

    monkeypatch.setattr(sampler, 'sample_exp_distribution', proposals)
    samples, _ = draw(sampler, intensity_function(lambda t: torch.full_like(t, 2)))
    assert len(rates) == 2
    assert rates[1].item() >= 2
    assert (samples < 1).all()


def test_violated_bound_exhausts_patience(monkeypatch):
    torch.manual_seed(13)
    sampler = make_sampler(num_sample=1, num_exp=1, patience_counter=2)
    monkeypatch.setattr(sampler, 'compute_intensity_upper_bound',
                        lambda *args, **kwargs: torch.ones(1, 1))
    attempts = []

    def proposals(rate):
        attempts.append(rate.item())
        return torch.full((1, 1, 1, 1), 0.1)

    def intensity(times, dtimes, types, samples, **kwargs):
        return torch.full((*samples.shape, 1), 2 * attempts[-1])

    monkeypatch.setattr(sampler, 'sample_exp_distribution', proposals)
    with pytest.raises(RuntimeError, match='patience_counter'):
        draw(sampler, intensity)
    assert len(attempts) == 3
