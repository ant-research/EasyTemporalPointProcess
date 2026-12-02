import os
import json
import pickle
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from easy_tpp.config_factory import DataConfig, DataSpecConfig
from easy_tpp.utils import load_json
from easy_tpp.preprocess.data_loader import TPPDataLoader
from easy_tpp.preprocess.dataset import TPPDataset, EventTokenizer, get_data_loader


class TestDataLoader(unittest.TestCase):
    def setUp(self):
        # Assuming the data is already generated and saved in 'synthetic_hf_data.json'
        self.data_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'examples', 'synthetic_data.json')
        self.batch_size = 4
        self.input_data = self._make_json_2_dict(self.data_file)
        self.dataset = TPPDataset(self.input_data)

        config = DataSpecConfig.parse_from_yaml_config({'num_event_types': 3,
                                                        'batch_size': self.batch_size,
                                                        'pad_token_id': 3})

        self.tokenizer = EventTokenizer(config)

        self.data_loader = get_data_loader(self.dataset, 'torch', self.tokenizer, batch_size=self.batch_size)

    def _make_json_2_dict(self, json_dir):
        json_data = load_json(json_dir)
        res = dict()
        res['time_seqs'] = [x['time_since_start'] for x in json_data]
        res['time_delta_seqs'] = [x['time_since_last_event'] for x in json_data]
        res['type_seqs'] = [x['type_event'] for x in json_data]
        return res

    def test_data_loading(self):
        """Test if data is loaded correctly."""
        self.assertIsNotNone(self.input_data)
        self.assertIsInstance(self.input_data, dict)
        self.assertGreater(len(self.input_data), 0)

    def test_batch_generation(self):
        """Test if batches are generated correctly."""
        self.assertGreater(len(self.data_loader), 0)
        for batch in self.data_loader:
            self.assertLessEqual(batch['time_seqs'].shape[0], self.batch_size)
            self.assertIn('time_seqs', batch)
            self.assertIn('time_delta_seqs', batch)
            self.assertIn('type_seqs', batch)

    def test_batch_content(self):
        """Test if batch content is correct."""
        for batch in self.data_loader:
            self.assertEqual(len(batch['time_seqs']), len(batch['time_delta_seqs']))
            self.assertEqual(len(batch['time_seqs']), len(batch['type_seqs']))


class TestDataSourceDetection(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name)
        self.records = [{
            'dim_process': 3,
            'time_since_start': [0.0, 2.0],
            'time_since_last_event': [0.0, 2.0],
            'type_event': [0, 1],
        }] * 2
        self.expected = {
            'time_seqs': [record['time_since_start'] for record in self.records],
            'time_delta_seqs': [record['time_since_last_event'] for record in self.records],
            'type_seqs': [record['type_event'] for record in self.records],
        }

    def make_loader(self, path, source='auto', data_format=None, **specs):
        config = DataConfig(
            str(path), str(path), str(path), data_format,
            specs=DataSpecConfig(num_event_types=3, **specs), source=source,
        )
        return TPPDataLoader(config)

    def write_json(self, path, lines=False):
        path.parent.mkdir(parents=True, exist_ok=True)
        contents = '\n'.join(json.dumps(record) for record in self.records) if lines else json.dumps(self.records)
        path.write_text(contents, encoding='utf-8')
        return path

    def test_local_json_formats(self):
        for filename, lines in (('array.json', False), ('lines.jsonl', True), ('lines.json', True)):
            with self.subTest(filename=filename):
                path = self.write_json(self.root / filename, lines=lines)
                self.assertEqual(self.make_loader(path).build_input(path, 'json', 'train'), self.expected)

    def test_local_split_directories_and_validation_aliases(self):
        self.write_json(self.root / 'train.json')
        self.write_json(self.root / 'test.jsonl', lines=True)
        loader = self.make_loader(self.root)
        for dev_name in ('dev', 'validation', 'valid'):
            with self.subTest(dev_name=dev_name):
                dev_path = self.write_json(self.root / (dev_name + '.json'))
                for split in ('train', 'dev', 'test'):
                    self.assertEqual(loader.build_input(self.root, 'json', split), self.expected)
                dev_path.unlink()

    def test_easytpp_local_path_uses_json_builder(self):
        from datasets import load_dataset

        # The relative spelling reproduced the old startswith('easytpp') bug.
        self.write_json(self.root / 'easytpp_x' / 'train.json')
        self.write_json(self.root / 'easytpp' / 'train.json')
        previous_dir = os.getcwd()
        try:
            os.chdir(self.root)
            for spelling in ('easytpp_x/train.json', './easytpp/train.json'):
                with self.subTest(path=spelling):
                    with patch('datasets.load_dataset', wraps=load_dataset) as load:
                        data = self.make_loader(spelling).build_input(spelling, 'json', 'train')
                    self.assertEqual(data, self.expected)
                    load.assert_called_once_with('json', data_files={'train': str(Path(spelling))}, split='train')
        finally:
            os.chdir(previous_dir)

    def test_hub_id_detection_and_explicit_override(self):
        columns = {key: [record[key] for record in self.records] for key in self.records[0]}
        (self.root / 'easytpp' / 'taxi').mkdir(parents=True)
        for source, dataset_id in (('auto', 'easytpp/taxi'), ('auto', 'another/dataset'),
                                   ('hub', 'easytpp/taxi')):
            with self.subTest(source=source, dataset_id=dataset_id):
                with patch('datasets.load_dataset', return_value=columns) as load:
                    loader = self.make_loader(dataset_id, source=source)
                    self.assertEqual(loader.build_input(dataset_id, 'json', 'dev'), self.expected)
                load.assert_called_once_with(dataset_id, split='validation')
        with patch('datasets.load_dataset', return_value=columns) as load:
            local_path = self.root / 'easytpp' / 'taxi'
            with self.assertRaises(FileNotFoundError):
                self.make_loader(local_path).build_input(local_path, 'json', 'train')
            load.assert_not_called()
            loader = self.make_loader(local_path, source='hub')
            self.assertEqual(loader.build_input(local_path, 'json', 'train'), self.expected)
            load.assert_called_once_with(str(local_path), split='train')

    def test_missing_path(self):
        path = self.root / 'missing.jsonl'
        with patch('datasets.load_dataset') as load:
            with self.assertRaises(FileNotFoundError) as error:
                self.make_loader(path).build_input(path, 'json', 'train')
            load.assert_not_called()
        message = str(error.exception)
        for text in (str(path), '.json', '.jsonl', '.pkl', 'directory', 'owner/name'):
            self.assertIn(text, message)

    def test_directory_error_lists_contents(self):
        self.write_json(self.root / 'unexpected.json')
        with self.assertRaises(FileNotFoundError) as error:
            self.make_loader(self.root).build_input(self.root, 'json', 'dev')
        for text in ('unexpected.json', 'dev.json', 'validation.jsonl', 'valid.pkl'):
            self.assertIn(text, str(error.exception))

    def test_explicit_jsonl_ignores_file_extension(self):
        path = self.write_json(self.root / 'events.txt', lines=True)
        self.assertEqual(self.make_loader(path, source='jsonl').build_input(path, 'json', 'train'), self.expected)

    def test_invalid_source(self):
        with self.assertRaisesRegex(ValueError, 'Unsupported data source'):
            self.make_loader('owner/name', source='invalid').build_input('owner/name', 'json', 'train')

    def test_pickle_file_and_directory(self):
        events = [dict(time_since_start=time, time_since_last_event=delta, type_event=mark)
                  for time, delta, mark in zip(self.records[0]['time_since_start'],
                                               self.records[0]['time_since_last_event'],
                                               self.records[0]['type_event'])]
        for split, filename in (('train', 'train.pkl'), ('dev', 'valid.pkl')):
            path = self.root / filename
            with path.open('wb') as stream:
                pickle.dump({'dim_process': 3, split: [events, events]}, stream)
            for source_path in (path, self.root):
                for data_format in (None, 'pkl'):
                    self.assertEqual(self.make_loader(source_path, data_format=data_format).build_input(
                        source_path, data_format, split), self.expected)

    def test_source_config_round_trip(self):
        self.assertEqual(DataConfig('a.json', 'b.json', 'c.json', 'json',
                                    specs=DataSpecConfig(num_event_types=3)).source, 'auto')
        for source in ('auto', 'hub', 'json', 'jsonl', 'pkl'):
            config = self.make_loader('owner/name', source=source).data_config
            self.assertEqual(DataConfig.parse_from_yaml_config(config.get_yaml_config()).source, source)
            self.assertEqual(config.copy().source, source)

    def test_time_scale_uses_source_detection(self):
        self.write_json(self.root / 'train.jsonl', lines=True)
        loader = self.make_loader(self.root, rescale_time=True)
        self.assertEqual(loader._resolve_time_scale(), 2.0)
        self.assertEqual(loader.build_input(self.root, 'json', 'train')['time_seqs'], [[0.0, 1.0]] * 2)


class TestTimeRescaling(unittest.TestCase):
    def test_explicit_time_scale_config(self):
        """Test time-rescaling config round-tripping and explicit scale resolution."""
        config = DataSpecConfig(num_event_types=3, rescale_time=True, time_scale=10.0)
        parsed_config = DataSpecConfig.parse_from_yaml_config(config.get_yaml_config())

        self.assertTrue(parsed_config.rescale_time)
        self.assertEqual(parsed_config.time_scale, 10.0)
        copied_config = parsed_config.copy()
        self.assertTrue(copied_config.rescale_time)
        self.assertEqual(copied_config.time_scale, 10.0)

        data_config = type('DataConfigStub', (), {'data_specs': parsed_config})()
        loader = TPPDataLoader(data_config)
        self.assertEqual(loader._resolve_time_scale(), 10.0)


if __name__ == '__main__':
    unittest.main()


def test_infer_reader_after_source_resolution(tmp_path):
    records = [{'dim_process': 2, 'time_since_start': [0., 1.],
                'time_since_last_event': [0., 1.], 'type_event': [0, 1]}]
    (tmp_path / 'train.json').write_text(json.dumps(records), encoding='utf-8')
    text_path = tmp_path / 'events.txt'
    text_path.write_text(json.dumps(records[0]) + '\n', encoding='utf-8')
    for path, source in ((tmp_path, 'auto'), (text_path, 'jsonl')):
        config = DataConfig(train_dir=str(path), source=source,
                            specs=DataSpecConfig(num_event_types=2))
        assert config.data_format is None
        data = TPPDataLoader(config).build_input(config.train_dir, config.data_format, 'train')
        assert data['time_seqs'] == [[0., 1.]]


class TestRemoteJsonSources(unittest.TestCase):
    def test_remote_json_uses_data_files(self):
        columns = {'dim_process': [2], 'time_since_start': [[0., 1.]],
                   'time_since_last_event': [[0., 1.]], 'type_event': [[0, 1]]}
        cases = [(f'{scheme}://bucket/events{suffix}', 'auto')
                 for scheme in ('http', 'https', 'hf', 's3', 'gs')
                 for suffix in ('.json', '.jsonl')]
        cases += [('https://example.org/events.txt', 'jsonl'),
                  ('remote/events.txt', 'json')]
        for url, source in cases:
            with self.subTest(url=url, source=source):
                config = DataConfig(train_dir=url, source=source,
                                    specs=DataSpecConfig(num_event_types=2))
                with patch('datasets.load_dataset', return_value=columns) as load:
                    data = TPPDataLoader(config).build_input(url, config.data_format, 'dev')
                self.assertEqual(data['time_seqs'], [[0., 1.]])
                load.assert_called_once_with('json', data_files={'validation': url}, split='validation')
