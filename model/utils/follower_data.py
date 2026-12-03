"""Join existing MMCas graph caches to follower sidecars by explicit IDs."""
import pickle
import torch
from data_processing.follower_bins import SCHEMA_VERSION, FEATURE_NAMES, precise_id
from data_processing.joint_content import CONTENT_DIM
from .datasets import CascadeData, spatiotemporal_events_collate_fn


class FollowerCascadeData(torch.utils.data.Dataset):
    def __init__(self, args, follower_cache, global_cache, split='train',
                 observation_time='10800', seq_len=100, x_dim=40, *, joint_cache=None):
        self.base = CascadeData(args, split, observation_time, seq_len, x_dim,
                                joint_content_enabled=joint_cache is not None)
        with open(follower_cache, 'rb') as handle:
            payload = pickle.load(handle)
        if payload['schema_version'] != SCHEMA_VERSION:
            raise ValueError('Unknown follower sidecar schema')
        config = payload['config']
        if (config['observation_seconds'] != float(observation_time)
                or config['feature_names'] != list(FEATURE_NAMES)):
            raise ValueError('Follower time/features do not match this graph input')
        self.config = config
        self.source = payload['source']
        with open(global_cache, 'rb') as handle:
            _, _, split_map, _ = pickle.load(handle)
        inverse = {}
        for raw_id, metadata in split_map.items():
            key = precise_id(metadata[0])
            if key in inverse:
                raise ValueError(f'Duplicate graph cache cascade ID {key}')
            inverse[key] = (precise_id(raw_id), metadata)
        self.rows = []
        for index, cache_id in enumerate(self.base.cascade_id_data):
            key = precise_id(cache_id.item())
            if key not in inverse:
                raise ValueError(f'Graph cache ID {key} absent from global mapping')
            raw_id, metadata = inverse[key]
            if metadata[2] != split or metadata[1] != self.base.cascade_label_data[index].item():
                raise ValueError(f'Split/label mismatch for {raw_id}')
            if raw_id not in payload['records']:
                raise ValueError(f'No follower cascade {raw_id}; do not mix different datasets by row')
            row = payload['records'][raw_id]
            prefix = [seconds / float(observation_time)
                      for position, seconds in row['observed_positions_seconds'] if position < int(seq_len)]
            actual = self.base.cascade_time_data[index].reshape(-1).double()
            expected = torch.tensor(prefix, dtype=torch.float64)
            if actual.shape != expected.shape or not torch.allclose(actual, expected, atol=1e-7, rtol=1e-6):
                raise ValueError(f'Graph/sidecar observed-event time alignment mismatch for {raw_id}')
            self.rows.append(row)
        self.joint_content = None if joint_cache is None else joint_cache.align(split, self.rows)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        item = self.base[index], self.rows[index]
        return item if self.joint_content is None else (*item, self.joint_content[index])


def follower_collate_fn(items):
    if not items:
        raise ValueError('Empty follower batch')
    base = spatiotemporal_events_collate_fn([item[0] for item in items])
    names = ('cascade_local_data', 'cascade_global_data', 'mask', 'cascade_time_data',
             'cascade_user_data', 'cascade_text_data', 'cascade_image_data',
             'mask_image_data', 'cascade_label_data', 'cascade_id_data', 'cascade_pyG_data')
    rows = [item[1] for item in items]
    lengths = [len(r['fans_x']) for r in rows]
    size = max(lengths)
    x = torch.zeros(len(rows), size, len(FEATURE_NAMES), dtype=torch.float32)
    valid = torch.zeros(len(rows), size, dtype=torch.bool)
    for i, row in enumerate(rows):
        x[i, :lengths[i]] = torch.tensor(row['fans_x'], dtype=torch.float32)
        valid[i, :lengths[i]] = torch.tensor(row['fans_valid'], dtype=torch.bool)
    model_inputs = dict(zip(names, base))
    if len(items[0]) == 3:
        content = torch.zeros((*model_inputs['mask'].shape, CONTENT_DIM), dtype=torch.float32)
        for i, (_, _, vectors) in enumerate(items):
            count = items[i][0][0].shape[0]
            if vectors.shape != (count, CONTENT_DIM):
                raise ValueError('Joint content batch row differs from its observed graph events')
            content[i, :count] = torch.from_numpy(vectors.copy())
        model_inputs['cascade_content_data'] = content
    return {'model_inputs': model_inputs,
            'fans_x': x, 'fans_valid': valid,
            'fans_observed': torch.tensor([r['fans_observed'] for r in rows], dtype=torch.bool),
            'raw_cascade_ids': [r['raw_cascade_id'] for r in rows],
            'follower_rows': rows}
