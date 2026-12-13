from collections import Counter
from pathlib import Path
import re
from urllib.parse import urlsplit

import numpy as np
from easy_tpp.preprocess.event_fields import field_names, normalize_field
from easy_tpp.preprocess.bos import bos_token_id, prepend_bos
from easy_tpp.preprocess.dataset import TPPDataset
from easy_tpp.preprocess.dataset import get_data_loader
from easy_tpp.preprocess.event_tokenizer import EventTokenizer
from easy_tpp.preprocess.structured import (SEQ_KEYS, STRUCT_FIELDS, finalize_structured, group_tie_statistics,
                                            resolve_type_alias)
from easy_tpp.preprocess.ties import apply_tie_policy, format_tie_statistics, tie_statistics
from easy_tpp.utils import load_pickle, logger, py_assert


class TPPDataLoader:
    def __init__(self, data_config, **kwargs):
        """Initialize the dataloader

        Args:
            data_config (EasyTPP.DataConfig): data config.
            backend (str): backend engine, defaults to 'torch'.
        """
        self.data_config = data_config
        self.num_event_types = data_config.data_specs.num_event_types
        self.backend = kwargs.get('backend', 'torch')
        self.kwargs = kwargs
        self.rescale_time = getattr(data_config.data_specs, 'rescale_time', False)
        self.time_scale = getattr(data_config.data_specs, 'time_scale', None)
        self.prepend_bos = getattr(data_config.data_specs, 'prepend_bos', False)
        self.event_fields = getattr(data_config.data_specs, 'event_fields', None)
        self.tie_policy = getattr(data_config, 'tie_policy', 'keep')
        self.tie_stats = {'policy': self.tie_policy, 'splits': {}}

    def _resolve_time_scale(self):
        """Resolve and cache the divisor used to normalize event times."""
        if self.time_scale is not None:
            return self.time_scale

        train_dir = self.data_config.get_data_dir('train')
        if not train_dir:
            raise ValueError(
                "Cannot automatically compute the time scale because the training data directory is unavailable. "
                "Set data_specs.time_scale explicitly."
            )

        train_data = self._load_input(train_dir, self.data_config.data_format, 'train')

        time_deltas = [delta for seq in train_data['time_delta_seqs'] for delta in seq[1:]]
        scale = np.mean(time_deltas) if time_deltas else None
        if scale is None or not np.isfinite(scale) or scale <= 0:
            logger.warning(
                "Could not compute a positive time scale from the training data; falling back to 1.0."
            )
            scale = 1.0

        self.time_scale = float(scale)
        logger.info(f'Using time scale {self.time_scale} to rescale event times.')
        return self.time_scale

    def build_input(self, source_dir, data_format, split):
        """Helper function to load and process dataset based on file format.

        Args:
            source_dir (str): Path to dataset directory.
            split (str): Dataset split, e.g., 'train', 'dev', 'test'.

        Returns:
            dict: Dictionary containing sequences of event times, types, and intervals.
        """

        data = self._load_input(source_dir, data_format, split)

        if self.rescale_time:
            time_scale = self._resolve_time_scale()
            data['time_seqs'] = [[value / time_scale for value in seq] for seq in data['time_seqs']]
            data['time_delta_seqs'] = [
                [value / time_scale for value in seq] for seq in data['time_delta_seqs']
            ]
            if 'window_end' in data:
                data['window_end'] = [
                    float('nan') if value is None else value / time_scale
                    for value in data['window_end']]
            if 'score_start' in data:
                data['score_start'] = [None if value is None else value / time_scale
                                       for value in data['score_start']]
            if 'window_start' in data:
                data['window_start'] = [None if value is None else value / time_scale
                                        for value in data['window_start']]

        if self.prepend_bos:
            # after ties and rescaling, so the time scale never depends on the BOS gap
            data = prepend_bos(data, self.data_config.data_specs)

        return data

    def _resolve_source(self, source_dir, split):
        """Resolve local files before considering a Hugging Face dataset id."""
        source = getattr(self.data_config, 'source', 'auto')
        if source not in ('auto', 'hub', 'json', 'jsonl', 'pkl'):
            raise ValueError(f"Unsupported data source: {source!r}. Expected auto, hub, json, jsonl, or pkl.")
        if source == 'hub':
            return str(source_dir), source

        uri = urlsplit(str(source_dir))
        if source in ('json', 'jsonl') and not Path(source_dir).is_dir():
            return str(source_dir), source
        if uri.scheme in ('http', 'https', 'hf', 's3', 'gs'):
            suffix = Path(uri.path).suffix.lower()
            if source == 'auto' and suffix in ('.json', '.jsonl'):
                return str(source_dir), suffix[1:]

        path = Path(source_dir)
        suffixes = ('.json', '.jsonl', '.pkl') if source == 'auto' else ('.' + source,)
        if path.is_dir():
            split_names = (split,)
            if split in ('dev', 'validation', 'valid'):
                split_names = (split,) + tuple(name for name in ('dev', 'validation', 'valid') if name != split)
            candidates = [path / (name + suffix) for name in split_names for suffix in suffixes]
            for candidate in candidates:
                if candidate.is_file():
                    return str(candidate), candidate.suffix[1:]
            found = ', '.join(sorted(entry.name for entry in path.iterdir())) or '(empty)'
            expected = ', '.join(candidate.name for candidate in candidates)
            raise FileNotFoundError(
                f"No data for split {split!r} in {str(path)!r}. Expected: {expected}. Found: {found}."
            )
        if path.is_file():
            if source != 'auto':
                return str(path), source
            if path.suffix.lower() in suffixes:
                return str(path), path.suffix.lower()[1:]
            raise ValueError(f"Unsupported local data file {str(path)!r}; expected .json, .jsonl, or .pkl.")
        if (source == 'auto' and not path.suffix
                and re.fullmatch(r'[\w-]+/[\w.-]+', str(source_dir))):
            return str(source_dir), 'hub'
        raise FileNotFoundError(
            f"Data source {str(source_dir)!r} was not found. Expected an existing .json, .jsonl, or .pkl "
            "file, a directory containing <split>.json/.jsonl/.pkl, or a Hub id 'owner/name' "
            "without a file suffix. Use source='hub' to explicitly select the Hub."
        )

    def _load_input(self, source_dir, data_format, split):
        """Load unscaled input while retaining the supported data_format values."""
        data = self._load_raw_input(source_dir, data_format, split)
        for spec in self.event_fields or ():
            key = 'field_' + spec['name']
            column = data.get(key, [None] * len(data['type_seqs']))
            data[key] = [normalize_field(values, spec, len(types), i)
                         for i, (values, types) in enumerate(zip(column, data['type_seqs']))]
        data = self._apply_ties(data, split)
        return finalize_structured(data, self.data_config.data_specs, self._mark_key(data), split)

    def _mark_key(self, data):
        """Field that provides the flat mark: 'type_event' or 'predicate'."""
        specs = self.data_config.data_specs
        if getattr(specs, 'mark_projection', 'type_event') == 'predicate' or data.get('type_from_predicate'):
            return 'predicate'
        return 'type_event'

    def _apply_ties(self, data, split):
        """Apply data_config.tie_policy to one split before tokenization and rescaling."""
        cfg = self.data_config
        if self.tie_policy == 'group' and self.event_fields:
            raise NotImplementedError("tie_policy='group' does not support declared event_fields")
        split = 'valid' if split in ('dev', 'validation', 'valid') else split
        columns = {'time_since_start': 'time_seqs', 'type_event': 'type_seqs',
                   'time_since_last_event': 'time_delta_seqs'}
        extras = [name for name in STRUCT_FIELDS + ('text',)
                  if data.get('text_seqs' if name == 'text' else SEQ_KEYS[name]) is not None]
        field_columns = {name: 'field_' + name for name in field_names(self.event_fields)}
        records = []
        for i in range(len(data['time_seqs'])):
            record = {name: list(data[col][i]) for name, col in columns.items()}
            for name in extras:
                record[name] = list(data[SEQ_KEYS[name] if name != 'text' else 'text_seqs'][i])
            for name, col in field_columns.items():
                record[name] = list(data[col][i])
            if data.get('window_end') is not None:
                record['window_end'] = data['window_end'][i]
            if data.get('score_mask') is not None:
                record['score_mask'] = list(data['score_mask'][i])
            records.append(record)
        stats = tie_statistics(records)
        mark_key = self._mark_key(data)
        if self.tie_policy == 'group':
            stats['groups'] = group_tie_statistics(records, mark_key)
        out = apply_tie_policy(
            records, self.tie_policy, getattr(cfg, 'tie_resolution', None), getattr(cfg, 'tie_epsilon', None),
            getattr(cfg, 'tie_order', 'original'), getattr(cfg, 'tie_seed', 0),
            mark_key=mark_key, event_fields=self.event_fields)
        if split not in self.tie_stats['splits']:
            self.tie_stats['splits'][split] = stats
            if stats['zero_gaps']:
                logger.warning(f"Split {split!r} has simultaneous events (tie_policy={self.tie_policy!r}): "
                               f"{format_tie_statistics(stats)}")
        if out is records:
            return data
        data = dict(data)
        for name, col in columns.items():
            data[col] = [r[name] for r in out]
        if data.get('score_mask') is not None:
            data['score_mask'] = [r['score_mask'] for r in out]
        for name, col in field_columns.items():
            data[col] = [r[name] for r in out]
        for name in extras:
            data[SEQ_KEYS[name] if name != 'text' else 'text_seqs'] = [r[name] for r in out]
        return data

    def _load_raw_input(self, source_dir, data_format, split):
        source_dir, source = self._resolve_source(source_dir, split)
        if data_format is None:
            data_format = 'pkl' if source == 'pkl' else 'json'
        if data_format == 'jsonl':
            data_format = 'json'
        if data_format not in ('json', 'pkl'):
            raise ValueError(f"Unsupported file format: {data_format}")
        if source == 'pkl':
            return self._build_input_from_pkl(source_dir, split)
        return self._build_input_from_json(source_dir, split, source=source)

    def _build_input_from_pkl(self, source_dir, split):
        """Load and process data from a pickle file.

        Args:
            source_dir (str): Path to the pickle file.
            split (str): Dataset split, e.g., 'train', 'dev', 'test'.

        Returns:
            dict: Dictionary with processed event sequences.
        """
        data = load_pickle(source_dir)
        py_assert(data["dim_process"] == self.num_event_types,
                  ValueError, "Inconsistent dim_process in different splits.")

        split_key = split
        if split in ('dev', 'validation', 'valid') and split not in data:
            split_key = next((name for name in ('dev', 'validation', 'valid') if name in data), split)
        source_data = data[split_key]
        if source_data and isinstance(source_data[0], dict):
            return self._build_record_columns(source_data)
        has_type = any('type_event' in x or 'type' in x for seq in source_data for x in seq)
        for seq_index, seq in enumerate(source_data):
            for x in seq:
                if 'type_event' in x and 'type' in x:
                    resolve_type_alias([x['type_event']], [x['type']], f'{split} sequence {seq_index}')
        result = {
            'time_seqs': [[x["time_since_start"] for x in seq] for seq in source_data],
            'time_delta_seqs': [[x["time_since_last_event"] for x in seq] for seq in source_data]
        }
        if has_type:
            result['type_seqs'] = [[x["type_event"] if 'type_event' in x else x['type'] for x in seq]
                                   for seq in source_data]
        for name, key in self._optional_columns().items():
            if any(name in x for seq in source_data for x in seq):
                result[key] = [[x[name] for x in seq] for seq in source_data]
        if any('window_start' in seq[0] for seq in source_data if seq):
            result['window_start'] = [seq[0].get('window_start') if seq else None for seq in source_data]
        for name in field_names(self.event_fields):
            result['field_' + name] = [[x.get(name) for x in seq] for seq in source_data]
        return self._ensure_type_column(result, has_type)

    def _build_record_columns(self, records):
        """Sequence-shaped pickle records use the same columns as JSON/Hub records."""
        result = {
            'time_seqs': [r['time_since_start'] for r in records],
            'time_delta_seqs': [r['time_since_last_event'] for r in records],
        }
        types = [resolve_type_alias(r.get('type_event'), r.get('type'), f'sequence {i}')
                 for i, r in enumerate(records)]
        has_type = any(value is not None for value in types)
        if has_type:
            result['type_seqs'] = types
        for name, key in self._optional_columns().items():
            if any(name in r for r in records):
                result[key] = [r.get(name) for r in records]
        for key in ('window_start', 'window_end', 'score_start', 'score_mask'):
            if any(key in r for r in records):
                result[key] = [r.get(key) for r in records]
        for name in field_names(self.event_fields):
            result['field_' + name] = [r.get(name) for r in records]
        return self._ensure_type_column(result, has_type)

    @staticmethod
    def _optional_columns():
        columns = {name: SEQ_KEYS[name] for name in STRUCT_FIELDS}
        columns['text'] = 'text_seqs'
        return columns

    @staticmethod
    def _ensure_type_column(result, has_type):
        """Without type_event/type the predicate is the flat mark (records stay valid)."""
        if not has_type:
            if 'predicate_seqs' not in result:
                raise KeyError("type_event (or its alias 'type', or 'predicate')")
            result['type_seqs'] = result['predicate_seqs']
            result['type_from_predicate'] = True
        # column order of flat data is unchanged: time, type, delta
        ordered = {key: result[key] for key in ('time_seqs', 'type_seqs', 'time_delta_seqs')}
        ordered.update({key: value for key, value in result.items() if key not in ordered})
        return ordered

    def _build_input_from_json(self, source_dir, split, source=None):
        """Load and process data from a JSON file.

        Args:
            source_dir (str): Path to the JSON file or Hugging Face dataset name.
            split (str): Dataset split, e.g., 'train', 'dev', 'test'.

        Returns:
            dict: Dictionary with processed event sequences.
        """
        if source is None:
            source_dir, source = self._resolve_source(source_dir, split)
        if source == 'pkl':
            return self._build_input_from_pkl(source_dir, split)

        from datasets import load_dataset
        split_mapped = 'validation' if split in ('dev', 'valid', 'validation') else split
        if source in ('json', 'jsonl'):
            data = load_dataset('json', data_files={split_mapped: source_dir}, split=split_mapped)
        else:
            data = load_dataset(source_dir, split=split_mapped)

        py_assert(data['dim_process'][0] == self.num_event_types,
                  ValueError, "Inconsistent dim_process in different splits.")

        columns = set(getattr(data, 'column_names', data))
        type_column = data['type_event'] if 'type_event' in columns else None
        if 'type' in columns:
            type_column = resolve_type_alias(type_column, data['type'], f'{split} data')
        has_type = type_column is not None
        if not has_type and 'predicate' not in columns:
            type_column = data['type_event']  # raise the usual missing-column error
        result = {
            'time_seqs': data['time_since_start'],
            'type_seqs': type_column,
            'time_delta_seqs': data['time_since_last_event']
        }
        for name, key in self._optional_columns().items():
            if name in columns:
                result[key] = data[name]
        if not has_type:
            result = self._ensure_type_column(result, has_type)
        if 'window_end' in getattr(data, 'column_names', data):
            result['window_end'] = data['window_end']
        if 'window_start' in getattr(data, 'column_names', data):
            result['window_start'] = data['window_start']
        for name in field_names(self.event_fields):
            result['field_' + name] = data[name] if name in columns else [None] * len(result['type_seqs'])
        for key in ('score_mask', 'score_start'):
            if key in getattr(data, 'column_names', data):
                result[key] = data[key]
        return result

    def get_loader(self, split='train', **kwargs):
        """Get the corresponding data loader.

        Args:
            split (str, optional): denote the train, valid and test set. Defaults to 'train'.
            num_event_types (int, optional): num of event types in the data. Defaults to None.

        Raises:
            NotImplementedError: the input of 'num_event_types' is inconsistent with the data.

        Returns:
            EasyTPP.DataLoader: the data loader for tpp data.
        """
        data_dir = self.data_config.get_data_dir(split)
        data = self.build_input(data_dir, self.data_config.data_format, split)

        dataset = TPPDataset(data)
        tokenizer = EventTokenizer(self.data_config.data_specs)

        # Remove 'shuffle' from kwargs if it exists to avoid conflict
        shuffle = kwargs.pop('shuffle', self.kwargs.get('shuffle', False))

        loader = get_data_loader(dataset,
                                 self.backend,
                                 tokenizer,
                                 batch_size=self.kwargs['batch_size'],
                                 shuffle=shuffle,
                                 **kwargs)

        return loader

    def get_max_event_time(self, split='train'):
        """Return the maximum absolute event time in a data split."""
        data_dir = self.data_config.get_data_dir(split)
        if data_dir is None:
            return None

        data = self.build_input(data_dir, self.data_config.data_format, split)
        if not data['time_seqs']:
            return None

        max_time = None
        for seq in data['time_seqs']:
            if not seq:
                continue
            seq_max = max(seq)
            max_time = seq_max if max_time is None else max(max_time, seq_max)

        return max_time

    def get_global_max_event_time(self):
        """Return the maximum absolute event time across all available splits."""
        max_time = None
        for split in ('train', 'dev', 'test'):
            split_max = self.get_max_event_time(split)
            if split_max is None:
                continue
            max_time = split_max if max_time is None else max(max_time, split_max)

        return max_time

    def train_loader(self, **kwargs):
        """Return the train loader

        Returns:
            EasyTPP.DataLoader: data loader for train set.
        """
        return self.get_loader('train', **kwargs)

    def valid_loader(self, **kwargs):
        """Return the valid loader

        Returns:
            EasyTPP.DataLoader: data loader for valid set.
        """
        return self.get_loader('dev', **kwargs)

    def test_loader(self, **kwargs):
        """Return the test loader

        Returns:
            EasyTPP.DataLoader: data loader for test set.
        """
        # for test set, we do not shuffle
        kwargs['shuffle'] = False
        return self.get_loader('test', **kwargs)

    def get_statistics(self, split='train'):
        """Get basic statistics about the dataset.

        Args:
            split (str): Dataset split, e.g., 'train', 'dev', 'test'. Default is 'train'.

        Returns:
            dict: Dictionary containing statistics about the dataset.
        """
        data_dir = self.data_config.get_data_dir(split)
        data = self.build_input(data_dir, self.data_config.data_format, split)

        num_sequences = len(data['time_seqs'])
        sequence_lengths = [len(seq) for seq in data['time_seqs']]
        avg_sequence_length = sum(sequence_lengths) / num_sequences
        bos = bos_token_id(self.num_event_types) if self.prepend_bos else None
        all_event_types = [event for seq in data['type_seqs'] for event in seq if event != bos]
        event_type_counts = Counter(all_event_types)

        # Calculate time_delta_seqs statistics
        all_time_deltas = [delta for seq in data['time_delta_seqs'] for delta in seq]
        mean_time_delta = np.mean(all_time_deltas) if all_time_deltas else 0
        min_time_delta = np.min(all_time_deltas) if all_time_deltas else 0
        max_time_delta = np.max(all_time_deltas) if all_time_deltas else 0

        stats = {
            "num_sequences": num_sequences,
            "avg_sequence_length": avg_sequence_length,
            "event_type_distribution": dict(event_type_counts),
            "max_sequence_length": max(sequence_lengths),
            "min_sequence_length": min(sequence_lengths),
            "mean_time_delta": mean_time_delta,
            "min_time_delta": min_time_delta,
            "max_time_delta": max_time_delta
        }

        return stats

    def plot_event_type_distribution(self, split='train'):
        """Plot the distribution of event types in the dataset.

        Args:
            split (str): Dataset split, e.g., 'train', 'dev', 'test'. Default is 'train'.
        """
        import matplotlib.pyplot as plt
        stats = self.get_statistics(split)
        event_type_distribution = stats['event_type_distribution']

        plt.figure(figsize=(8, 6))
        plt.bar(event_type_distribution.keys(), event_type_distribution.values(), color='skyblue')
        plt.xlabel('Event Types')
        plt.ylabel('Frequency')
        plt.title(f'Event Type Distribution ({split} set)')
        plt.show()

    def plot_event_delta_times_distribution(self, split='train'):
        """Plot the distribution of event delta times in the dataset.

        Args:
            split (str): Dataset split, e.g., 'train', 'dev', 'test'. Default is 'train'.
        """
        import matplotlib.pyplot as plt
        data_dir = self.data_config.get_data_dir(split)
        data = self.build_input(data_dir, self.data_config.data_format, split)

        # Flatten the time_delta_seqs to get all delta times
        all_time_deltas = [delta for seq in data['time_delta_seqs'] for delta in seq]

        plt.figure(figsize=(10, 6))
        plt.hist(all_time_deltas, bins=30, color='skyblue', edgecolor='black')
        plt.xlabel('Event Delta Times')
        plt.ylabel('Frequency')
        plt.title(f'Event Delta Times Distribution ({split} set)')
        plt.grid(axis='y', alpha=0.75)
        plt.show()

    def plot_sequence_length_distribution(self, split='train'):
        """Plot the distribution of sequence lengths in the dataset.

        Args:
            split (str): Dataset split, e.g., 'train', 'dev', 'test'. Default is 'train'.
        """
        import matplotlib.pyplot as plt
        data_dir = self.data_config.get_data_dir(split)
        data = self.build_input(data_dir, self.data_config.data_format, split)
        sequence_lengths = [len(seq) for seq in data['time_seqs']]

        plt.figure(figsize=(8, 6))
        plt.hist(sequence_lengths, bins=10, color='salmon', edgecolor='black')
        plt.xlabel('Sequence Length')
        plt.ylabel('Frequency')
        plt.title(f'Sequence Length Distribution ({split} set)')
        plt.show()
