import numpy as np
import pytest

from easy_tpp.config_factory import DataSpecConfig
from easy_tpp.preprocess.event_tokenizer import EventTokenizer


@pytest.mark.parametrize('side,types,mask', [
    ('left', [3, 0, 1], [False, True, True]),
    ('right', [0, 1, 3], [True, True, False]),
])
def test_padding_mask(side, types, mask):
    tokenizer = EventTokenizer(DataSpecConfig(num_event_types=3, pad_token_id=3, padding_side=side))
    batch = tokenizer.pad({'time_seqs': [[0., 1.], [0., 1., 2.]],
                           'time_delta_seqs': [[0., 1.], [0., 1., 1.]],
                           'type_seqs': [[0, 1], [0, 1, 2]]}, padding='longest')
    np.testing.assert_array_equal(batch['type_seqs'][0], types)
    np.testing.assert_array_equal(batch['seq_non_pad_mask'][0], mask)
    assert batch['seq_non_pad_mask'][1].all()


@pytest.mark.parametrize('side', ['left', 'right'])
def test_truncate_before_longest_padding(side):
    tokenizer = EventTokenizer(DataSpecConfig(num_event_types=3, pad_token_id=3, truncation_side=side))
    batch = tokenizer.pad({'time_seqs': [list(range(100))],
                           'time_delta_seqs': [[1.] * 100],
                           'type_seqs': [[i % 3 for i in range(100)]]},
                          truncation=True, max_length=4, padding='longest')
    for key in ['time_seqs', 'time_delta_seqs', 'type_seqs', 'seq_non_pad_mask']:
        assert batch[key].shape == (1, 4)
    assert batch['seq_non_pad_mask'].all()
    assert batch['time_seqs'][0].tolist() == (list(range(96, 100)) if side == 'left' else list(range(4)))
