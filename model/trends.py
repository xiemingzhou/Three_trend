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


def build_upper_encoder(x_dim=40, y_dim=10, temporal_hidden=64, graph_heads=8,
                        fusion_hidden=64, temporal_backend='concat'):
    """Build the authorized upper path; defaults match existing sample config."""
    from .spatiotemporal import MMCas
    from .gnn.gcn import SuperGAT
    from .temporal import NeuralFusionODE
    from .temporal.concat_neural import NeuralPointProcess
    if temporal_backend not in ('concat', 'mmcas'):
        raise ValueError('temporal_backend must be concat or mmcas')
    temporal_cls = NeuralPointProcess if temporal_backend == 'concat' else NeuralFusionODE
    temporal = temporal_cls(cond_dim=2 * x_dim + 2 * y_dim,
                            hidden_dims=[temporal_hidden], cond=True, style='gru',
                            otreg_strength=0.1)
    backbone = MMCas(temporal, SuperGAT(x_dim, x_dim, graph_heads),
                     SuperGAT(x_dim, x_dim, graph_heads), x_dim, y_dim)
    return GraphObservedEncoder(backbone, hidden=fusion_hidden)
