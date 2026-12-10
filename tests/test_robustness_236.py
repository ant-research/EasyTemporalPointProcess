"""Small robustness fixes (#236): device selection, SAHP positional encoding, IntensityFree tiny gaps,
truncation of scored records."""
import numpy as np
import pytest
import torch

from easy_tpp.model import BaseModel
from easy_tpp.model.baselayer import TimeShiftedPositionalEncoding
from easy_tpp.utils import torch_utils


def test_set_device_falls_back_to_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(torch_utils, 'is_torch_mps_available', lambda: False)
    assert torch_utils.set_device(0) == torch.device('cpu')
    assert torch_utils.set_device(-1) == torch.device('cpu')


def test_sahp_encoding_beyond_the_table_and_odd_size():
    enc = TimeShiftedPositionalEncoding(d_model=8, max_len=10)
    times, deltas = torch.zeros(1, 25), torch.zeros(1, 25)
    pe = enc(times, deltas)
    assert pe.shape == (1, 25, 8)
    position = torch.arange(25.)[:, None] * enc.div_term
    torch.testing.assert_close(pe[0, :, :4], torch.sin(position))   # zero gaps: phi = 0
    torch.testing.assert_close(pe[0, :10], enc(times[:, :10], deltas[:, :10])[0])
    with pytest.raises(ValueError, match='even hidden size'):
        TimeShiftedPositionalEncoding(d_model=7)


def test_intensity_free_scores_tiny_gaps_exactly(model_config_factory):
    config = model_config_factory('IntensityFree')
    config.tie_head = True
    torch.manual_seed(0)
    model = BaseModel.generate_model_from_config(config).eval()

    def loss(gap):
        deltas = torch.tensor([[0., 0.5, gap, 0.3]])
        batch = (deltas.cumsum(-1), deltas, torch.tensor([[0, 1, 2, 0]]), torch.ones(1, 4, dtype=torch.bool),
                 torch.zeros(1, 4, 4, dtype=torch.bool))
        with torch.no_grad():
            return model.loglike_loss(batch)[0].item()
    # gaps below the former 1e-5 clamp are no longer scored at 1e-5
    assert loss(1e-7) != pytest.approx(loss(1e-5), rel=1e-6)


def test_right_truncation_warns_when_scored_events_are_dropped(caplog):
    from easy_tpp.preprocess.event_tokenizer import EventTokenizer
    from easy_tpp.utils import TruncationStrategy
    tokenizer = EventTokenizer.__new__(EventTokenizer)
    tokenizer.model_input_names = ['time_seqs', 'time_delta_seqs', 'type_seqs']
    inputs = {'time_seqs': [[0., 1., 2., 3.]], 'time_delta_seqs': [[0., 1., 1., 1.]], 'type_seqs': [[0, 1, 0, 1]],
              'score_mask': [[False, False, True, True]], 'score_start': [1.5], 'window_end': [4.]}
    import logging
    from easy_tpp.utils import logger
    logger.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.WARNING):
            out = tokenizer._truncate(dict(inputs), TruncationStrategy.LONGEST_FIRST, 'right', max_length=3)
    finally:
        logger.removeHandler(caplog.handler)
    assert out['time_seqs'] == [[0., 1., 2.]]
    assert any('drops scored events' in r.getMessage() for r in caplog.records)

