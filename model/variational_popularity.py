"""Source-style posterior training / prior prediction with a scalar readout.

The training factory uses this head directly. Shared curve/ODE components
live in variational.py; no legacy future-bin head is constructed or inherited.
The observed readout is fused condition c instead of source endpoint states.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions import Normal, kl_divergence

from data_processing.future_labels import cumulative_time_grid
from .cumulative_ode import cumulative_log_targets, integrate_cumulative_trend
from .variational import CurveEncoder, FutureODEFunc, positive_integer, validate_curve
from .vnoip_source.mlp import MLP


class Predictor(nn.Module):
    """Original VNOIP scalar Predictor; input width is adapted to c + trend."""
    def __init__(self, dim, dim_out=1):
        super().__init__()
        self.linear1 = nn.Linear(dim, 2*dim)
        self.linear2 = nn.Linear(dim*2, dim)
        self.linear3 = nn.Linear(dim, dim_out)

    def forward(self, data):
        out1 = F.relu(self.linear1(data))
        out2 = self.linear2(out1)
        out3 = self.linear3(out2)
        out = F.softplus(out3)
        return out


class VariationalPopularityHead(nn.Module):
    """Directly own context networks, cumulative dynamics and scalar readout.

    forward/predict sample the prior once. variational_terms generates both
    paths but reads popularity from the posterior only. No weighted task loss.
    """
    def __init__(self, future_bins, future_edges, observation_fraction,
                 condition_hidden=64, latent_hidden=64, heads=2,
                 rtol=1e-5, atol=1e-7):
        super().__init__()
        for name, value in (('future_bins', future_bins), ('condition_hidden', condition_hidden),
                            ('latent_hidden', latent_hidden), ('heads', heads)):
            positive_integer(value, name)
        if not math.isfinite(observation_fraction) or not 0 < observation_fraction < 1:
            raise ValueError('Require explicit To/Tp in (0,1)')
        edges = torch.as_tensor(future_edges, dtype=torch.float64)
        if (edges.ndim != 1 or len(edges) != future_bins or not torch.isfinite(edges).all()
                or (edges <= 0).any() or (edges > 1).any()
                or (edges[1:] <= edges[:-1]).any() or edges[-1].item() != 1.):
            raise ValueError('future_edges must have K strictly increasing tau right edges ending at 1')
        if not all(math.isfinite(v) and v > 0 for v in (rtol, atol)):
            raise ValueError('ODE tolerances must be finite and positive')
        self.future_bins, self.condition_hidden, self.latent_hidden = future_bins, condition_hidden, latent_hidden
        self.observation_fraction = float(observation_fraction)
        self.rtol, self.atol = rtol, atol
        self.record_finite_decreases = False
        self.register_buffer('future_edges', edges)
        self.curve_encoder = CurveEncoder(latent_hidden, heads)
        self.prior_distribution = MLP(
            dim_in=latent_hidden + condition_hidden, dim_hidden=2 * latent_hidden,
            dim_out=2 * latent_hidden, num_hidden=2, activation=nn.ReLU())
        self.post_distribution = MLP(
            dim_in=latent_hidden + condition_hidden, dim_hidden=2 * latent_hidden,
            dim_out=2 * latent_hidden, num_hidden=2, activation=nn.ReLU())
        self.intensity_ode_func = FutureODEFunc(latent_hidden)
        num_units = future_bins + 1
        self.seq_feature = nn.Sequential(
            nn.Linear(num_units, num_units*2),
            nn.ReLU(),
            nn.Linear(num_units*2, num_units*2),
            nn.ReLU(),
            nn.Linear(num_units*2, num_units)
        )
        self.pred = Predictor(dim=condition_hidden + num_units)

    def _context(self, condition, observed_curve, observed_valid):
        if (not torch.is_tensor(condition) or condition.ndim != 2 or condition.shape[0] < 1
                or condition.shape[1] != self.condition_hidden or not torch.is_floating_point(condition)
                or not torch.isfinite(condition).all()):
            raise ValueError(f'Expected finite observed condition [B,{self.condition_hidden}]')
        validate_curve(observed_curve, observed_valid, condition)
        # Both observed and posterior curves use t/Tp; input observations use t/To.
        curve = observed_curve.clone()
        curve[..., 1] = curve[..., 1] * self.observation_fraction
        context = torch.cat((self.curve_encoder(curve, observed_valid), condition), dim=-1)
        return self._normal(self.prior_distribution(context)), curve

    def _normal(self, parameters):
        mu, raw_scale = parameters.split(self.latent_hidden, dim=-1)
        return Normal(mu, 0.1 + 0.9 * torch.sigmoid(raw_scale))

    def _sample(self, distribution, noise=None):
        if noise is None:
            return distribution.rsample()
        if (not torch.is_tensor(noise) or noise.shape != distribution.loc.shape
                or noise.dtype != distribution.loc.dtype or noise.device != distribution.loc.device
                or not torch.isfinite(noise).all()):
            raise ValueError('Single-sample noise must match Normal parameters [B,H]')
        return distribution.loc + distribution.scale * noise

    def _solve(self, z):
        return integrate_cumulative_trend(
            self.intensity_ode_func, z, future_edges=self.future_edges.tolist(),
            observation_fraction=self.observation_fraction, rtol=self.rtol, atol=self.atol,
            record_finite_decreases=self.record_finite_decreases)

    def readout(self, condition, log_trend):
        if (log_trend.shape != (condition.shape[0], self.future_bins + 1)
                or log_trend.dtype != condition.dtype or log_trend.device != condition.device
                or not torch.isfinite(log_trend).all()):
            raise ValueError('Readout trend must match condition and have shape [B,K+1]')
        popularity = self.pred(torch.cat((condition, self.seq_feature(log_trend)), -1)).squeeze(-1)
        if not torch.isfinite(popularity).all():
            raise FloatingPointError('Nonfinite popularity prediction')
        return popularity

    def forward(self, condition, observed_curve, observed_valid, *, noise=None):
        prior, _ = self._context(condition, observed_curve, observed_valid)
        path = self._solve(self._sample(prior, noise))
        return {**path, 'popularity': self.readout(condition, path['log_cumulative']),
                'prior_mu': prior.loc, 'prior_scale': prior.scale, 'prediction_source': 'prior'}

    def predict(self, condition, observed_curve, observed_valid, *, noise=None):
        return self(condition, observed_curve, observed_valid, noise=noise)

    def variational_terms(self, condition, observed_curve, observed_valid, target_bins,
                          *, observed_reposts, prior_noise=None, posterior_noise=None):
        prior, curve = self._context(condition, observed_curve, observed_valid)
        if not torch.is_tensor(target_bins) or target_bins.shape != (condition.shape[0], self.future_bins):
            raise ValueError('Future targets must have shape [B,K]')
        target_log = cumulative_log_targets(observed_reposts, target_bins, reference=condition)
        lengths = observed_valid.sum(1)
        observed_end = curve[torch.arange(len(curve), device=curve.device), lengths - 1, 0]
        if not torch.allclose(observed_end, target_log[:, 0], atol=1e-6, rtol=1e-6):
            raise ValueError('Raw observed count differs from observed curve at To')
        future_times = condition.new_tensor(cumulative_time_grid(
            self.future_edges.tolist(), self.observation_fraction)[2:]).expand_as(target_log[:, 1:])
        future_curve = torch.stack((target_log[:, 1:], future_times), -1)
        combined = condition.new_zeros(len(curve), curve.shape[1] + self.future_bins, 2)
        valid = torch.zeros(combined.shape[:2], dtype=torch.bool, device=condition.device)
        for row, length in enumerate(lengths.tolist()):
            combined[row, :length] = curve[row, :length]
            combined[row, length:length + self.future_bins] = future_curve[row]
            valid[row, :length + self.future_bins] = True
        posterior = self._normal(self.post_distribution(torch.cat((
            self.curve_encoder(combined, valid), condition), -1)))
        # Source VNOIP: draw q, draw p, solve q, then solve p.
        posterior_z = self._sample(posterior, posterior_noise)
        prior_z = self._sample(prior, prior_noise)
        posterior_path = self._solve(posterior_z)
        prior_path = self._solve(prior_z)
        p_end, q_end = prior_path['latent_trajectory'][:, -1], posterior_path['latent_trajectory'][:, -1]
        alignment = (F.kl_div(F.log_softmax(q_end + 1e-8, -1), F.softmax(p_end + 1e-8, -1), reduction='sum')
                     + F.kl_div(F.log_softmax(p_end + 1e-8, -1), F.softmax(q_end + 1e-8, -1), reduction='sum')) / (2 * len(curve))
        terms = {'gaussian_kl': kl_divergence(posterior, prior).sum() / len(curve),
                 'terminal_alignment': alignment,
                 'posterior_reconstruction': F.mse_loss(posterior_path['log_cumulative'], target_log),
                 'prior_reconstruction': F.mse_loss(prior_path['log_cumulative'], target_log)}
        return {'popularity': self.readout(condition, posterior_path['log_cumulative']),
                'prediction_source': 'posterior', 'loss_terms': terms,
                'prior_path': prior_path, 'posterior_path': posterior_path,
                'prior_mu': prior.loc, 'prior_scale': prior.scale,
                'posterior_mu': posterior.loc, 'posterior_scale': posterior.scale,
                'target_log_cumulative': target_log}


class VariationalPopularityModel(nn.Module):
    """Existing upper encoder with a posterior-trained scalar popularity head."""
    def __init__(self, encoder, future_bins, future_edges, observation_fraction,
                 latent_hidden=64, heads=2, rtol=1e-5, atol=1e-7, *, retrieval_center_enabled=False):
        super().__init__()
        self.encoder = encoder
        condition_hidden = getattr(encoder.fusion, 'condition_hidden', None)
        if condition_hidden is None:
            condition_hidden = encoder.fusion.observed.out_features
        self.head = VariationalPopularityHead(
            future_bins, future_edges, observation_fraction,
            condition_hidden, latent_hidden, heads, rtol, atol)
        self.retrieval_projection = None
        if retrieval_center_enabled:
            # Preserve the base model's RNG sequence for controlled ablations.
            with torch.random.fork_rng(devices=[]):
                self.retrieval_projection = nn.Linear(future_bins, self.head.condition_hidden)
            nn.init.zeros_(self.retrieval_projection.weight)
            nn.init.zeros_(self.retrieval_projection.bias)

    def encode_context(self, observed_inputs):
        forbidden = {'cascade_label_data', 'target_bins', 'targets', 'future_bin_counts',
                     'future_increment', 'future_cumulative', 'seq', 'cum_seq', 'label'}
        if forbidden.intersection(observed_inputs):
            raise TypeError('Future labels are not prediction/encoder inputs')
        inputs = dict(observed_inputs)
        center = inputs.pop('retrieval_center', None)
        projection = self.retrieval_projection
        if (projection is None) != (center is None):
            raise ValueError('Retrieval center input must match the model configuration')
        inputs['cascade_label_data'] = None
        inputs.setdefault('cascade_id_data', None)
        encoded = self.encoder(**inputs)
        if projection is not None:
            condition = encoded['condition']
            if (not torch.is_tensor(center) or center.shape != (len(condition), self.head.future_bins)
                    or not torch.is_floating_point(center) or not torch.isfinite(center).all()):
                raise ValueError('Expected finite floating-point retrieval center [B,K]')
            encoded['condition'] = condition + projection(center.to(condition))
        return encoded

    def forward(self, *, observed_curve, observed_valid, noise=None, **observed_inputs):
        encoded = self.encode_context(observed_inputs)
        return {**encoded, **self.head(encoded['condition'], observed_curve, observed_valid, noise=noise)}

    def predict(self, **kwargs):
        return self(**kwargs)

    def variational_terms(self, *, observed_curve, observed_valid, target_bins,
                          observed_reposts, prior_noise=None, posterior_noise=None, **observed_inputs):
        encoded = self.encode_context(observed_inputs)
        return {**encoded, **self.head.variational_terms(
            encoded['condition'], observed_curve, observed_valid, target_bins,
            observed_reposts=observed_reposts, prior_noise=prior_noise, posterior_noise=posterior_noise)}


def build_variational_popularity_model(future_bins, future_edges, prediction_seconds, observation_seconds=10800,
                                       latent_hidden=64, heads=2, rtol=1e-5, atol=1e-7,
                                       include_follower=True, retrieval_center_enabled=False, **encoder_options):
    if (not all(math.isfinite(v) for v in (observation_seconds, prediction_seconds))
            or not 0 < observation_seconds < prediction_seconds):
        raise ValueError('Require explicit prediction deadline Tp > observation deadline To > 0')
    from .trends import build_upper_encoder
    encoder = build_upper_encoder(include_follower=include_follower, **encoder_options)
    return VariationalPopularityModel(encoder, future_bins, future_edges, observation_seconds / prediction_seconds,
                                      latent_hidden, heads, rtol, atol,
                                      retrieval_center_enabled=retrieval_center_enabled)
