"""Graph/ConCat condition encoders with optional event-bin follower branch."""
import math
import numbers
import torch
from torch import nn
from torch.nn import functional as F


def _project_observed(projection, h_obs, interval_integrals, expected_shape):
    if interval_integrals.shape != expected_shape:
        raise ValueError('Observed integrals must be [B,J]')
    if not torch.isfinite(interval_integrals).all() or (interval_integrals < -1e-6).any():
        raise ValueError('Observed integrals must be finite and nonnegative')
    return F.gelu(projection(torch.cat(
        (h_obs, torch.log1p(interval_integrals.clamp_min(0))), dim=-1)))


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

    def project_branches(self, graph_z, h_obs, interval_integrals):
        o = _project_observed(self.observed, h_obs, interval_integrals,
                              (graph_z.size(0), self.intervals))
        g = F.gelu(self.graph(graph_z))
        return g, o

    def forward(self, graph_z, h_obs, interval_integrals):
        g, o = self.project_branches(graph_z, h_obs, interval_integrals)
        weights = self.gate(torch.cat((g, o), -1)).softmax(-1)
        condition = (torch.stack((g, o), dim=1) * weights[..., None]).sum(1)
        return {'condition': condition, 'gate_weights': weights}


class ThreeTrendFusion(GraphObservedFusion):
    """Reference three-way gating; event-bin TCN replaces old snapshot TCN."""
    kind = 'three-way'

    def __init__(self, graph_dim, obs_dim, intervals=1, hidden=64):
        super().__init__(graph_dim, obs_dim, intervals, hidden)
        from .follower import FollowerTCN
        self.follower = FollowerTCN(input_dim=3, hidden=hidden)
        self.gate = nn.Linear(3 * hidden, 3)

    def forward(self, graph_z, h_obs, interval_integrals, fans_x, fans_valid, fans_observed):
        g, o = self.project_branches(graph_z, h_obs, interval_integrals)
        f = self.follower(fans_x, fans_valid, fans_observed)
        weights = self.gate(torch.cat((g, o, f), -1)).softmax(-1)
        condition = (torch.stack((g, o, f), dim=1) * weights[..., None]).sum(1)
        return {'condition': condition, 'gate_weights': weights, 'z_f': f}


class ObservedFollowerFusion(nn.Module):
    """Fuse ConCat and follower features using the no-graph-gate ablation."""
    kind = 'observed-follower'

    def __init__(self, reference):
        super().__init__()
        self.intervals = reference.intervals
        self.observed = reference.observed
        self.follower = reference.follower
        hidden = self.observed.out_features
        self.condition_hidden = hidden
        # Keep the same initial parameters for both retained branches and the
        # same RNG stream for the rest of the model as in the three-way run.
        with torch.random.fork_rng(devices=[]):
            self.gate = nn.Linear(2 * hidden, 2)
        with torch.no_grad():
            self.gate.weight.copy_(reference.gate.weight[1:, hidden:])
            self.gate.bias.copy_(reference.gate.bias[1:])

    def forward(self, graph_z, h_obs, interval_integrals, fans_x, fans_valid, fans_observed):
        # graph_z is accepted by the shared encoder interface.
        o = h_obs
        if self.observed is not None:
            o = _project_observed(self.observed, h_obs, interval_integrals,
                                  (h_obs.size(0), self.intervals))
        f = self.follower(fans_x, fans_valid, fans_observed)
        weights = self.gate(torch.cat((o, f), -1)).softmax(-1)
        condition = (torch.stack((o, f), dim=1) * weights[..., None]).sum(1)
        return {'condition': condition, 'gate_weights': weights, 'z_f': f}


class GraphObservedEncoder(nn.Module):
    """Owns the MMCas backbone and the registered two-branch fusion."""
    def __init__(self, backbone, hidden=64):
        super().__init__()
        from .temporal.concat_neural import NeuralPointProcess
        if not isinstance(backbone.temporal_model, NeuralPointProcess):
            raise TypeError('GraphObservedEncoder requires the ConCat temporal module')
        self.backbone = backbone
        self.fusion = GraphObservedFusion(backbone.x_dim, backbone.temporal_model.hdim,
                                          intervals=1, hidden=hidden)

    def forward(self, *args, **kwargs):
        encoded = self.backbone.encode_observed(*args, **kwargs)
        return {**encoded, **self.fusion(encoded['graph_z'], encoded['h_obs'],
                                        encoded['interval_integrals'])}


class ThreeTrendEncoder(GraphObservedEncoder):
    def __init__(self, backbone, hidden=64):
        super().__init__(backbone, hidden)
        self.fusion = ThreeTrendFusion(backbone.x_dim, backbone.temporal_model.hdim,
                                      intervals=1, hidden=hidden)

    def forward(self, *args, fans_x, fans_valid, fans_observed, **kwargs):
        encoded = self.backbone.encode_observed(*args, **kwargs)
        return {**encoded, **self.fusion(encoded['graph_z'], encoded['h_obs'],
                                         encoded.get('interval_integrals'), fans_x,
                                         fans_valid, fans_observed)}


def build_upper_encoder(x_dim=40, y_dim=10, temporal_hidden=64, graph_heads=8,
                        fusion_hidden=64, include_follower=False, attribute_graph_direction='bidirectional',
                        observed_otreg_strength=0.1, fusion='three-way', observation_encoder='concat'):
    """Build the graph/event upper path and choose its observation encoder."""
    from .spatiotemporal import MMCas
    from .gnn.gcn import SuperGAT
    from .temporal.concat_neural import NeuralPointProcess
    from .temporal.observation_gru import ObservationGRU
    if (isinstance(observed_otreg_strength, bool) or not isinstance(observed_otreg_strength, numbers.Real)
            or not math.isfinite(observed_otreg_strength) or observed_otreg_strength < 0):
        raise ValueError('Observed ODE regularization must be finite and nonnegative')
    if fusion not in (ThreeTrendFusion.kind, ObservedFollowerFusion.kind):
        raise ValueError('Unknown fusion type')
    if fusion == ObservedFollowerFusion.kind and not include_follower:
        raise ValueError('Observed-follower fusion requires the follower branch')
    if observation_encoder not in ('concat', ObservationGRU.kind):
        raise ValueError('Unknown observation encoder')
    if observation_encoder == ObservationGRU.kind and (
            fusion != ObservedFollowerFusion.kind or temporal_hidden != fusion_hidden or observed_otreg_strength != 0):
        raise ValueError('Observation GRU requires matching two-way dimensions and zero observed ODE regularization')
    temporal = NeuralPointProcess(cond_dim=2 * x_dim + 2 * y_dim,
                            hidden_dims=[temporal_hidden], cond=True, style='gru',
                            otreg_strength=observed_otreg_strength)
    backbone = MMCas(temporal, SuperGAT(x_dim, x_dim, graph_heads),
                     SuperGAT(x_dim, x_dim, graph_heads), x_dim, y_dim,
                     attribute_graph_direction=attribute_graph_direction)
    encoder_cls = ThreeTrendEncoder if include_follower else GraphObservedEncoder
    encoder = encoder_cls(backbone, hidden=fusion_hidden)
    if fusion == ObservedFollowerFusion.kind:
        encoder.fusion = ObservedFollowerFusion(encoder.fusion)
    if observation_encoder == ObservationGRU.kind:
        # Consume the reference initializations above, then replace their modules.
        # This keeps the shared graph, follower, gate and Future initialization paired.
        with torch.random.fork_rng(devices=[]):
            backbone.temporal_model = ObservationGRU(2 * x_dim + 2 * y_dim, temporal_hidden)
        encoder.fusion.observed = None
    return encoder
