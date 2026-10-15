"""Graph + observed condition only; no follower or future prediction path."""
import torch
from torch import nn
from torch.nn import functional as F


class GraphObservedFusion(nn.Module):
    """Two-branch adaptation of multitrend_reference.MultiTrendHead.

    Integrals are observed intensity integrals, not event counts.
    """
    def __init__(self, graph_dim, obs_dim, intervals=1, hidden=64):
        super().__init__()
        self.intervals = intervals
        self.graph = nn.Linear(graph_dim, hidden)
        self.observed = nn.Linear(obs_dim + intervals, hidden)
        self.gate = nn.Linear(2 * hidden, 2)

    def forward(self, graph_z, h_obs, interval_integrals):
        if interval_integrals.shape != (graph_z.size(0), self.intervals):
            raise ValueError('Observed integrals must be [B,J]')
        if not torch.isfinite(interval_integrals).all() or (interval_integrals < -1e-6).any():
            raise ValueError('Observed integrals must be finite and nonnegative')
        g = F.gelu(self.graph(graph_z))
        o = F.gelu(self.observed(torch.cat(
            (h_obs, torch.log1p(interval_integrals.clamp_min(0))), dim=-1)))
        weights = self.gate(torch.cat((g, o), -1)).softmax(-1)
        condition = (torch.stack((g, o), dim=1) * weights[..., None]).sum(1)
        return {'condition': condition, 'gate_weights': weights}


class GraphObservedEncoder(nn.Module):
    """Owns the MMCas backbone and the registered two-branch fusion."""
    def __init__(self, backbone, hidden=64):
        super().__init__()
        self.backbone = backbone
        self.fusion = GraphObservedFusion(backbone.x_dim, backbone.temporal_model.hdim,
                                          intervals=1, hidden=hidden)

    def forward(self, *args, **kwargs):
        encoded = self.backbone.encode_observed(*args, **kwargs)
        return {**encoded, **self.fusion(encoded['graph_z'], encoded['h_obs'],
                                        encoded['interval_integrals'])}
