from types import SimpleNamespace

import numpy as np
import torch

from easy_tpp.model import FullyNN
from easy_tpp.model_wrapper import ModelWrapper
from easy_tpp.utils import RunnerPhase
from tests.test_multi_step_generation import make_model_config, make_padded_batch


def test_generation_disables_dropout_and_gradients(monkeypatch):
    torch.manual_seed(7)
    config = make_model_config('FullyNN', {'num_mlp_layers': 2})
    config.num_layers = 2
    config.dropout_rate = 0.8
    model = FullyNN(config).train()
    wrapper = ModelWrapper(
        model, SimpleNamespace(model_id='FullyNN'), config,
        SimpleNamespace(gpu=-1, use_tfb=False),
    )
    times, dtimes, types, mask, attention = make_padded_batch()
    batch = dict(time_seqs=times, time_delta_seqs=dtimes, type_seqs=types,
                 seq_non_pad_mask=mask, attention_mask=attention)
    calls = []

    def deterministic_draw(times, dtimes, types, boundary, intensity_fn,
                           compute_last_step_only):
        assert not model.training
        assert not torch.is_grad_enabled()
        # A deterministic sampler that still depends on the dropout-using RNN.
        hidden = model(times, dtimes, types)
        calls.append(hidden.detach().clone())
        offsets = hidden[:, -1:, :1].abs() + 0.1
        assert not offsets.requires_grad
        return offsets, torch.ones_like(offsets)

    monkeypatch.setattr(model.event_sampler, 'draw_next_time_one_step', deterministic_draw)
    first = wrapper.run_batch(batch, RunnerPhase.PREDICT)
    model.train()  # Also verify generation resets a model used for training.
    second = wrapper.run_batch(batch, RunnerPhase.PREDICT)
    for first_pair, second_pair in zip(first, second):
        for first_value, second_value in zip(first_pair, second_pair):
            np.testing.assert_array_equal(first_value, second_value)
            assert first_value.shape == (2, 2)
    assert not model.training
    assert len(calls) == 8
    for before, after in zip(calls[:4], calls[4:]):
        torch.testing.assert_close(before, after)
