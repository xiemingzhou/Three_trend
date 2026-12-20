"""⑫ attach raw integer targets separately from the existing observed batch."""
import pickle
import torch

from data_processing.future_labels import FutureLabelIndex
from .follower_data import follower_collate_fn


class FutureTargetData(torch.utils.data.Dataset):
    """Wrap an already ID-aligned FollowerCascadeData; no new data split."""
    def __init__(self, observed_dataset, target_cache, expected_config, *, centers=None, event_embeddings=None):
        self.base = observed_dataset
        with open(target_cache, 'rb') as handle:
            payload = pickle.load(handle)
        self.index = FutureLabelIndex(payload, expected_source=self.base.source,
                                      expected_config=expected_config)
        if self.index.config['observation_seconds'] != self.base.config['observation_seconds']:
            raise ValueError('Observed/future sidecar To mismatch')
        self.rows = [self.index.check_observed(row, self.base.base.cascade_label_data[i].item())
                     for i, row in enumerate(self.base.rows)]
        self.event_embeddings = event_embeddings
        self.centers = None
        if centers is not None:
            raw_ids = [row['raw_cascade_id'] for row in self.rows]
            actual = set(raw_ids)
            expected = set(centers)
            if len(actual) != len(raw_ids) or actual != expected:
                raise ValueError('Graph/retrieval split IDs differ: '
                                 f'duplicates={len(raw_ids) - len(actual)}, '
                                 f'missing={sorted(actual - expected)[:5]}, '
                                 f'extra={sorted(expected - actual)[:5]}')
            self.centers = [centers[cid] for cid in raw_ids]

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        item = self.base[index], self.rows[index], self.index.config
        if self.event_embeddings is not None:
            center = None if self.centers is None else self.centers[index]
            return (*item, center, {'event_embeddings': self.event_embeddings[index]})
        return item if self.centers is None else (*item, self.centers[index])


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
    widths = {len(item) for item in items}
    if widths == {5}:
        events = [torch.as_tensor(item[4]['event_embeddings'], dtype=torch.float32) for item in items]
        mask = batch['model_inputs']['mask']
        if any(e.ndim != 2 or len(e) != int(m.sum()) for e, m in zip(events, mask)):
            raise ValueError('TabPFN event lengths differ from graph mask')
        batch['event_embeddings'] = torch.nn.utils.rnn.pad_sequence(events, batch_first=True)
        if all(item[3] is None for item in items):
            widths = {3}
        elif all(item[3] is not None for item in items):
            widths = {4}
    if widths == {4}:
        batch['retrieval_center'] = torch.tensor([item[3] for item in items], dtype=torch.float32)
    elif widths != {3}:
        raise ValueError('Cannot mix items with and without retrieval center')
    batch['target_config'] = config
    return batch
