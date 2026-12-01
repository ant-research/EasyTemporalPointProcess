"""Dataset, tokenizer, collator and local loader integration contracts."""
import json
import pickle
from pathlib import Path

import numpy as np
import pytest
import torch

from easy_tpp.preprocess import TPPDataLoader
from easy_tpp.preprocess.dataset import TPPDataset, EventTokenizer, get_data_loader
from easy_tpp.preprocess.data_collator import TPPDataCollator


def assert_batch(batch, lengths, consistent_times=True):
    assert set(batch) == {'time_seqs', 'time_delta_seqs', 'type_seqs',
                          'seq_non_pad_mask', 'attention_mask'}
    times, deltas, types = (batch[k] for k in ('time_seqs', 'time_delta_seqs', 'type_seqs'))
    mask, attention = batch['seq_non_pad_mask'], batch['attention_mask']
    assert times.dtype == deltas.dtype == torch.float32
    assert types.dtype == torch.int64
    assert mask.dtype == attention.dtype == torch.bool
    assert times.shape == deltas.shape == types.shape == mask.shape
    assert attention.shape == (*times.shape, times.shape[1])
    assert mask.sum(-1).tolist() == lengths
    assert torch.equal(mask, torch.arange(times.shape[1])[None, :] < torch.tensor(lengths)[:, None])
    assert (types[~mask] == 3).all()
    assert ((types[mask] >= 0) & (types[mask] < 3)).all()
    for row, length in enumerate(lengths):
        assert (times[row, 1:length] >= times[row, :length-1]).all()
        if consistent_times:
            torch.testing.assert_close(times[row, 1:length] - times[row, :length-1], deltas[row, 1:length],
                                       rtol=1e-5, atol=2e-6)
            assert deltas[row, 0] == 0
    future = torch.ones(times.shape[1], times.shape[1], dtype=torch.bool).triu(1)
    assert attention[:, future].all()
    assert attention.masked_select((~mask[:, None, :]).expand_as(attention)).all()
    for row, length in enumerate(lengths):
        # Earlier real keys must remain visible.
        assert not attention[row, :length, :length].tril(-1).any()


def test_dataset_tokenizer_collator(contract_batch, tiny_records, data_config_factory, contract_cpu):
    data = {dest: [row[src] for row in tiny_records] for dest, src in (
        ('time_seqs', 'time_since_start'), ('time_delta_seqs', 'time_since_last_event'),
        ('type_seqs', 'type_event'))}
    dataset = TPPDataset(data)
    tokenizer = EventTokenizer(data_config_factory('unused.json').data_specs)
    features = [dataset[i] for i in range(len(dataset))]
    direct = tokenizer.pad(features, return_tensors='pt')
    collated = TPPDataCollator(tokenizer)(features)
    loaded = next(iter(get_data_loader(dataset, 'torch', tokenizer, batch_size=2)))
    for batch in (contract_batch, direct, collated, loaded):
        assert_batch(batch, [6, 5])
        for key in contract_batch:
            torch.testing.assert_close(batch[key], contract_batch[key])


@pytest.mark.parametrize('source', ['fixture', 'temporary'])
def test_local_json_and_legacy_pickle(source, tmp_path, tiny_records, data_config_factory, contract_cpu, local_datasets):
    if source == 'fixture':
        path = Path(__file__).with_name('synthetic_data.json')
        records = json.loads(path.read_text())
    else:
        records = tiny_records
        path = tmp_path / 'local.json'
        path.write_text(json.dumps(records))
    legacy = [[dict(time_since_start=t, time_since_last_event=dt, type_event=k)
               for t, dt, k in zip(row['time_since_start'], row['time_since_last_event'], row['type_event'])]
              for row in records]
    pkl_path = tmp_path / 'gatech.pkl'
    with pkl_path.open('wb') as stream:
        pickle.dump(dict(dim_process=3, train=legacy, dev=legacy, test=legacy), stream)
    loaders = [TPPDataLoader(data_config_factory(p), batch_size=2) for p in (path, pkl_path)]
    for split in ('train', 'dev', 'test'):
        json_batches, pkl_batches = [list(loader.get_loader(split)) for loader in loaders]
        assert len(json_batches) == len(pkl_batches)
        for index, (json_batch, pkl_batch) in enumerate(zip(json_batches, pkl_batches)):
            lengths = [len(row['type_event']) for row in records[index*2:index*2+2]]
            assert_batch(json_batch, lengths)
            for key in json_batch:
                # JSON goes through Arrow (float64) and pickle through Python floats, so
                # float32 times may differ by one rounding step; integers must match exactly.
                exact = not json_batch[key].is_floating_point()
                torch.testing.assert_close(json_batch[key], pkl_batch[key],
                                           rtol=0 if exact else 1e-6, atol=0 if exact else 1e-7)


def test_time_rescaling_uses_training_mean(tmp_path, tiny_records, data_config_factory, contract_cpu, local_datasets):
    train = tmp_path / 'train.json'
    train.write_text(json.dumps(tiny_records))
    dev_records = json.loads(json.dumps(tiny_records))
    for row in dev_records:
        for key in ('time_since_start', 'time_since_last_event'):
            row[key] = [value * 7 for value in row[key]]
    dev = tmp_path / 'dev.json'
    dev.write_text(json.dumps(dev_records))
    config = data_config_factory(train, rescale=True)
    config.valid_dir = str(dev)
    loader = TPPDataLoader(config, batch_size=2)
    expected = np.mean([dt for row in tiny_records for dt in row['time_since_last_event'][1:]])
    for split, records in [('dev', dev_records), ('train', tiny_records), ('test', tiny_records)]:
        # Resolve validation first: the scale must still come from training.
        batch = next(iter(loader.get_loader(split)))
        assert loader.time_scale == pytest.approx(expected)
        assert_batch(batch, [6, 5])
        for row, record in enumerate(records):
            for key, source_key in [('time_seqs', 'time_since_start'), ('time_delta_seqs', 'time_since_last_event')]:
                actual = batch[key][row, :record['seq_len']]
                original = torch.tensor(record[source_key])
                torch.testing.assert_close(actual, original / expected)
                torch.testing.assert_close(actual * loader.time_scale, original)


@pytest.mark.parametrize('source', ['fixture'])
def test_fixture_time_consistency(source, data_config_factory, contract_cpu, local_datasets):
    loader = TPPDataLoader(data_config_factory(Path(__file__).with_name('synthetic_data.json')), batch_size=2)
    for batch in loader.train_loader():
        assert_batch(batch, batch['seq_non_pad_mask'].sum(-1).tolist())
