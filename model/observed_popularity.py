"""Direct supervised ConCat readouts, without future curves or variational ODEs."""
import torch
from torch import nn

from training.observed_config import BRANCH_READOUT, input_width, model_config


class ObservedPopularityModel(nn.Module):
    def __init__(self, backbone, readout=BRANCH_READOUT):
        super().__init__()
        model_config(readout)
        self.readout = readout
        self.backbone = backbone
        # MMCas owns a scalar head; reuse its initialization for the 64-wide
        # baseline, and keep hidden widths 128/64 in all three experiments.
        self.pred = backbone.pred
        del backbone.pred
        if input_width(readout) != 64:
            self.pred.linear1 = nn.Linear(input_width(readout), 128)
        if readout == 'h_obs_integral_follower':
            from .follower import FollowerTCN
            self.follower = FollowerTCN(input_dim=3, hidden=64)

    def predict(self, **inputs):
        return self(**inputs)

    def forward(self, *, fans_x=None, fans_valid=None, fans_observed=None, **inputs):
        forbidden = {'cascade_label_data', 'target_bins', 'targets', 'future_bin_counts',
                     'future_increment', 'future_cumulative', 'seq', 'cum_seq', 'label',
                     'observed_curve', 'observed_valid', 'noise'}
        if forbidden.intersection(inputs):
            raise TypeError('Only observed event inputs are accepted; no curves or future labels')
        if self.readout != 'h_obs_integral_follower' and any(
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
        if self.readout == 'h_obs_integral_follower':
            if any(v is None for v in (fans_x, fans_valid, fans_observed)):
                raise TypeError('Follower readout requires all three follower tensors')
            features.append(self.follower(fans_x, fans_valid, fans_observed))
        features = torch.cat(features, dim=-1)
        if features.shape[1] != input_width(self.readout) or not torch.isfinite(features).all():
            raise ValueError('Invalid observed readout features')
        popularity = self.pred(features).squeeze(-1)
        if not torch.isfinite(popularity).all() or (popularity < 0).any():
            raise FloatingPointError('Invalid popularity prediction')
        return {'popularity': popularity, 'prediction_source': 'observed',
                'h_obs': encoded['h_obs'], 'interval_integrals': encoded['interval_integrals']}


def build_observed_model(readout=BRANCH_READOUT, *, attribute_graph_direction='bidirectional',
                         observed_otreg_strength=0.1):
    model_config(readout, attribute_graph_direction=attribute_graph_direction,
                 observed_otreg_strength=observed_otreg_strength)
    from .spatiotemporal import MMCas
    from .gnn.gcn import SuperGAT
    from .temporal.concat_neural import NeuralPointProcess
    temporal = NeuralPointProcess(cond_dim=100, hidden_dims=[64], cond=True, style='gru',
                                 tol=1e-6, otreg_strength=observed_otreg_strength)
    backbone = MMCas(temporal, SuperGAT(40, 40, 8), SuperGAT(40, 40, 8), 40, 10,
                     attribute_graph_direction=attribute_graph_direction)
    return ObservedPopularityModel(backbone, readout)
