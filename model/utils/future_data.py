"""⑫ attach raw integer targets separately from the existing observed batch."""
import pickle
import torch

from data_processing.future_labels import FutureLabelIndex
from .follower_data import follower_collate_fn


class FutureTargetData(torch.utils.data.Dataset):
    """Wrap an already ID-aligned FollowerCascadeData; no new data split."""
    def __init__(self, observed_dataset, target_cache, expected_config):
        self.base = observed_dataset
        with open(target_cache, 'rb') as handle:
            payload = pickle.load(handle)
        self.index = FutureLabelIndex(payload, expected_source=self.base.source,
                                      expected_config=expected_config)
        if self.index.config['observation_seconds'] != self.base.config['observation_seconds']:
            raise ValueError('Observed/future sidecar To mismatch')
        self.rows = [self.index.check_observed(row, self.base.base.cascade_label_data[i].item())
                     for i, row in enumerate(self.base.rows)]

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        return self.base[index], self.rows[index], self.index.config


def future_collate_fn(items):
    if not items:
        raise ValueError('Empty target batch')
    config = items[0][2]
    if any(item[2] != config for item in items):
        raise ValueError('Cannot mix different future time grids in one batch')
    batch = follower_collate_fn([item[0] for item in items])
    rows = [item[1] for item in items]
    if [row['raw_cascade_id'] for row in rows] != batch['raw_cascade_ids']:
        raise ValueError('Target and observed batch ID order mismatch')
    # Future labels belong to targets only, never to prediction model_inputs.
    batch['model_inputs'].pop('cascade_label_data')
    batch['targets'] = {
        key: torch.tensor([row[key] for row in rows], dtype=torch.int64)
        for key in ('future_bin_counts', 'future_increment', 'future_cumulative')}
    batch['target_config'] = config
    return batch
