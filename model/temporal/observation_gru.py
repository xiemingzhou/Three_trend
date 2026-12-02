"""Read normalized times and MMCas features in the original event order."""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


class ObservationGRU(nn.Module):
    kind = 'gru'

    def __init__(self, event_dim, hidden=64):
        super().__init__()
        self.hdim = hidden
        self.gru = nn.GRU(event_dim + 2, hidden, batch_first=True)

    def forward(self, spatial_events, event_times, node_mask):
        lengths = node_mask.sum(dim=1)
        positions = torch.arange(node_mask.size(1), device=node_mask.device)
        if (lengths == 0).any() or not torch.equal(node_mask, positions < lengths[:, None]):
            raise ValueError('Observation GRU expects a root followed by a contiguous event prefix')

        times = event_times.to(spatial_events)
        valid_times = times[node_mask]
        if not torch.isfinite(valid_times).all() or (valid_times < 0).any() or (valid_times > 1).any():
            raise ValueError('Observation GRU expects normalized event times in [0, 1]')
        deltas = torch.cat((torch.zeros_like(times[:, :1]), times[:, 1:] - times[:, :-1]), dim=1)
        if (deltas[node_mask] < 0).any():
            raise ValueError('Observation GRU expects chronological events in the original prefix')
        features = torch.cat((spatial_events, times[..., None], deltas[..., None]), dim=-1)
        packed = pack_padded_sequence(features, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, last = self.gru(packed)
        return last[0]
