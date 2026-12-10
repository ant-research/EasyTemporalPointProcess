"""RMTPP time input (#235): absolute time (default) or inter-event time."""
import pytest
import torch

from easy_tpp.config_factory.schema import ModelConfig
from easy_tpp.model import RMTPP
from tests.test_multi_step_generation import make_padded_batch


def _model(model_config_factory, time_input):
    config = model_config_factory('RMTPP')
    if time_input is not None:
        config.rmtpp_time_input = time_input
    torch.manual_seed(0)
    return RMTPP(config).eval()


def _shifted(batch, shift):
    time_seqs, *rest = batch
    return (time_seqs + shift, *rest)


@pytest.mark.parametrize('time_input', ['dtime', 'log_dtime'])
def test_inter_event_time_input_is_shift_invariant(model_config_factory, time_input):
    model, batch = _model(model_config_factory, time_input), make_padded_batch()
    with torch.no_grad():
        loss, n = model.loglike_loss(batch)
        shifted, n_shifted = model.loglike_loss(_shifted(batch, 100.))
    assert n == n_shifted
    torch.testing.assert_close(shifted, loss)


def test_default_feeds_the_absolute_time(model_config_factory):
    model, batch = _model(model_config_factory, None), make_padded_batch()
    assert model.time_input == 'time'
    with torch.no_grad():
        loss, _ = model.loglike_loss(batch)
        shifted, _ = model.loglike_loss(_shifted(batch, 100.))
    assert not torch.allclose(loss, shifted)  # unchanged behaviour: not shift-invariant
    # same parameter names in every mode, so checkpoints load whatever the time input
    assert set(model.state_dict()) == set(_model(model_config_factory, 'dtime').state_dict())


def test_time_input_is_validated():
    assert ModelConfig().rmtpp_time_input == 'time'
    with pytest.raises(ValueError, match='rmtpp_time_input'):
        ModelConfig(rmtpp_time_input='seconds')
