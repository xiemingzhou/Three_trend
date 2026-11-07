"""Direct supervised ConCat readouts, without future curves or variational ODEs."""
import torch
from torch import nn

from training.observed_config import (BRANCH_READOUT, FOLLOWER_READOUTS, GATED_READOUTS,
                                      input_width, model_config)


def reject_prediction_labels(inputs):
    forbidden = {'cascade_label_data', 'target_bins', 'targets', 'future_bin_counts',
                 'future_increment', 'future_cumulative', 'seq', 'cum_seq', 'label',
                 'observed_curve', 'observed_valid', 'noise'}
    if forbidden.intersection(inputs):
        raise TypeError('Only observed event inputs are accepted; no curves or future labels')


def require_follower(fans_x, fans_valid, fans_observed):
    if any(v is None for v in (fans_x, fans_valid, fans_observed)):
        raise TypeError('Follower readout requires all three follower tensors')


class ObservedPopularityModel(nn.Module):
    def __init__(self, backbone, readout=BRANCH_READOUT):
        super().__init__()
        model_config(readout)
        if readout in GATED_READOUTS:
            raise ValueError('Use build_observed_model for the main upper encoder')
        self.readout = readout
        self.graph_summary_used = readout == 'h_obs_integral_follower_graph'
        self.gating_executed = False
        self.backbone = backbone
        # MMCas owns a scalar head; reuse its initialization for the 64-wide
        # baseline, and keep hidden widths 128/64 in all three experiments.
        self.pred = backbone.pred
        del backbone.pred
        if input_width(readout) != 64:
            self.pred.linear1 = nn.Linear(input_width(readout), 128)
        if readout in FOLLOWER_READOUTS:
            from .follower import FollowerTCN
            self.follower = FollowerTCN(input_dim=3, hidden=64)

    def predict(self, **inputs):
        return self(**inputs)

    def forward(self, *, fans_x=None, fans_valid=None, fans_observed=None, **inputs):
        reject_prediction_labels(inputs)
        if self.readout not in FOLLOWER_READOUTS and any(
                v is not None for v in (fans_x, fans_valid, fans_observed)):
            raise TypeError('Follower tensors must not enter a no-follower readout')
        encoded = self.backbone.encode_observed(**inputs, cascade_label_data=None)
        features = [encoded['h_obs']]
        if self.readout != 'h_obs':
            integral = encoded['interval_integrals']
            if (integral.shape != (features[0].shape[0], 1)
                    or not torch.isfinite(integral).all() or (integral < -1e-6).any()):
                raise ValueError('Observed integral must be finite nonnegative [B,1]')
            features.append(torch.log1p(integral.clamp_min(0)))
        if self.readout in FOLLOWER_READOUTS:
            require_follower(fans_x, fans_valid, fans_observed)
            features.append(self.follower(fans_x, fans_valid, fans_observed))
        if self.graph_summary_used:
            if encoded['graph_z'].shape != (features[0].size(0), 40):
                raise ValueError('Expected raw graph summary [B,40]')
            # Add only the existing pooled graph feature to experiment three.
            # No new branch projection, gate or second GNN execution.
            features.append(encoded['graph_z'])
        features = torch.cat(features, dim=-1)
        if features.shape[1] != input_width(self.readout) or not torch.isfinite(features).all():
            raise ValueError('Invalid observed readout features')
        popularity = self.pred(features).squeeze(-1)
        if not torch.isfinite(popularity).all() or (popularity < 0).any():
            raise FloatingPointError('Invalid popularity prediction')
        result = {'popularity': popularity, 'prediction_source': 'observed',
                  'h_obs': encoded['h_obs'], 'interval_integrals': encoded['interval_integrals']}
        if self.graph_summary_used:
            result['graph_z'] = encoded['graph_z']
        return result


class ObservedFollowerFusion(nn.Module):
    """Remove both direct uses of graph summary; retain GNN -> ConCat.

    The graph_z argument preserves ThreeTrendEncoder's calling convention;
    neither its values nor shape enter the condition or gate computation.
    Reference is a freshly initialized ThreeTrendFusion, never a checkpoint.
    """
    def __init__(self, reference):
        super().__init__()
        self.intervals = reference.intervals
        self.observed = reference.observed
        self.follower = reference.follower
        hidden = self.observed.out_features
        # Build on CPU exactly as the reference factory does. Restoring the
        # RNG also preserves the random stream used by later training dropout.
        with torch.random.fork_rng(devices=[]):
            self.gate = nn.Linear(2 * hidden, 2)
        with torch.no_grad():
            self.gate.weight.copy_(reference.gate.weight[1:, hidden:])
            self.gate.bias.copy_(reference.gate.bias[1:])

    def forward(self, graph_z, h_obs, interval_integrals, fans_x, fans_valid, fans_observed):
        if interval_integrals.shape != (h_obs.size(0), self.intervals):
            raise ValueError('Observed integrals must be [B,J]')
        if not torch.isfinite(interval_integrals).all() or (interval_integrals < -1e-6).any():
            raise ValueError('Observed integrals must be finite and nonnegative')
        o = torch.nn.functional.gelu(self.observed(torch.cat(
            (h_obs, torch.log1p(interval_integrals.clamp_min(0))), dim=-1)))
        f = self.follower(fans_x, fans_valid, fans_observed)
        weights = self.gate(torch.cat((o, f), -1)).softmax(-1)
        condition = (torch.stack((o, f), dim=1) * weights[..., None]).sum(1)
        return {'condition': condition, 'gate_weights': weights, 'z_f': f}


class MainUpperPopularityModel(nn.Module):
    """Use main's unchanged ThreeTrendEncoder; regress directly on condition c."""
    readout = 'main_upper'
    graph_summary_used = True
    gating_executed = True
    gate_branch_order = ('graph', 'observed', 'follower')
    fusion_kind = 'main_three_way_softmax'
    gate_initialization = 'fresh_main_three_way'

    def __init__(self, upper):
        super().__init__()
        self.upper = upper
        # Remove the unused legacy head from the backbone and reuse it as the
        # direct 64->128->64->1 head. No future/curve model is instantiated.
        self.pred = upper.backbone.pred
        del upper.backbone.pred

    @property
    def backbone(self):
        return self.upper.backbone

    @property
    def follower(self):
        return self.upper.fusion.follower

    @property
    def fusion(self):
        return self.upper.fusion

    def predict(self, **inputs):
        return self(**inputs)

    def forward(self, *, fans_x=None, fans_valid=None, fans_observed=None, **inputs):
        reject_prediction_labels(inputs)
        require_follower(fans_x, fans_valid, fans_observed)
        encoded = self.upper(**inputs, cascade_label_data=None, fans_x=fans_x,
                             fans_valid=fans_valid, fans_observed=fans_observed)
        condition, weights = encoded['condition'], encoded['gate_weights']
        if condition.shape != (weights.size(0), 64) or not torch.isfinite(condition).all():
            raise ValueError('Expected finite main condition [B,64]')
        if (weights.shape != (condition.size(0), len(self.gate_branch_order)) or not torch.isfinite(weights).all()
                or (weights < 0).any() or not torch.allclose(weights.sum(-1), torch.ones_like(weights[:, 0]), atol=1e-6)):
            raise ValueError('Invalid observed softmax gate')
        popularity = self.pred(condition).squeeze(-1)
        if not torch.isfinite(popularity).all() or (popularity < 0).any():
            raise FloatingPointError('Invalid popularity prediction')
        return {'popularity': popularity, 'prediction_source': 'observed',
                'h_obs': encoded['h_obs'], 'interval_integrals': encoded['interval_integrals'],
                'graph_z': encoded['graph_z'], 'condition': condition, 'gate_weights': weights}


class MainUpperNoGraphGatePopularityModel(MainUpperPopularityModel):
    """Direct observed/follower gate; both GNNs still encode ConCat inputs."""
    readout = 'main_upper_no_graph_gate'
    graph_summary_used = False
    gate_branch_order = ('observed', 'follower')
    fusion_kind = 'observed_follower_two_way_softmax'
    gate_initialization = 'fresh_main_gate_rows_1_2_columns_64_to_191_bias_1_2_rng_preserved'


def build_observed_model(readout=BRANCH_READOUT, *, attribute_graph_direction='bidirectional',
                         observed_otreg_strength=0.1):
    model_config(readout, attribute_graph_direction=attribute_graph_direction,
                 observed_otreg_strength=observed_otreg_strength)
    if readout in GATED_READOUTS:
        from .trends import build_upper_encoder
        upper = build_upper_encoder(include_follower=True,
            attribute_graph_direction=attribute_graph_direction,
            observed_otreg_strength=observed_otreg_strength)
        if readout == 'main_upper_no_graph_gate':
            upper.fusion = ObservedFollowerFusion(upper.fusion)
            return MainUpperNoGraphGatePopularityModel(upper)
        return MainUpperPopularityModel(upper)
    from .spatiotemporal import MMCas
    from .gnn.gcn import SuperGAT
    from .temporal.concat_neural import NeuralPointProcess
    temporal = NeuralPointProcess(cond_dim=100, hidden_dims=[64], cond=True, style='gru',
                                 tol=1e-6, otreg_strength=observed_otreg_strength)
    backbone = MMCas(temporal, SuperGAT(40, 40, 8), SuperGAT(40, 40, 8), 40, 10,
                     attribute_graph_direction=attribute_graph_direction)
    return ObservedPopularityModel(backbone, readout)
