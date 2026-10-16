"""Step ⑨: VNOIP-derived future generator; no dataset labels or task trainer.

Future edges are explicit tau=(t-To)/(Tp-To) right edges in (0,1].
The ODE integrates r=log2(1+future cumulative count), starting at zero.
Observed curves contain (log2(1+repost count), t/To), excluding the root
from counts, including complete observed events regardless of graph truncation.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions import Normal, kl_divergence
from torchdiffeq import odeint_adjoint

from .vnoip_source.mlp import MLP
from .vnoip_source.TransformerBlock import TransformerBlock
from .prediction import summarize_bins


def positive_integer(value, name):
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f'{name} must be an explicit positive integer')


def truncated_normal_mean(mu, sigma):
    """Mean of Normal(mu,sigma) conditional on >=0, with stable tail excess.

    Source uses phi/(1-Phi+1e-6), which can return a negative mean in
    the positive-alpha tail. erfcx handles moderate alpha; a 32-level
    Laplace continued fraction computes lambda(alpha)-alpha for alpha>=8
    without subtracting two large values. No Softplus replacement of the law.
    """
    alpha = -mu / sigma
    positive = alpha.clamp(0, 8)
    excess = math.sqrt(2 / math.pi) / torch.special.erfcx(positive / math.sqrt(2)) - positive
    negative = alpha.clamp_max(0)
    negative_excess = (-negative + math.sqrt(2 / math.pi)
                       * torch.exp(-0.5 * negative.square())
                       / torch.special.erfc(negative / math.sqrt(2)))
    tail_alpha = alpha.clamp_min(8)
    tail = torch.zeros_like(alpha)
    for level in range(32, 0, -1):
        tail = level / (tail_alpha + tail)
    return sigma * torch.where(alpha >= 8, tail,
                               torch.where(alpha >= 0, excess, negative_excess))


class FutureODEFunc(nn.Module):
    """Source ODE networks retained; fix derivative shape and tail arithmetic."""
    def __init__(self, hidden_dim):
        super().__init__()
        self.dec_net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2), nn.Tanh(), nn.Linear(hidden_dim * 2, 2))
        self.hidden_net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2), nn.Tanh(), nn.Linear(hidden_dim * 2, hidden_dim))

    def forward(self, t, states):
        x, _ = states
        dy = self.dec_net(x)
        rate = truncated_normal_mean(dy[..., 0], 0.1 + 0.9 * torch.sigmoid(dy[..., 1]))
        return self.hidden_net(x), rate.unsqueeze(-1)


class MaskedCurveAttention(TransformerBlock):
    """Source attention with a valid-key mask, no causal mask or forced CUDA.

    The aggregation query summarizes the whole available curve. Parent
    multi_head_attention repeats [B,S] masks over heads; only this source
    method is overridden. The mask=None calculation remains identical.
    """
    def scaled_dot_product_attention(self, Q, K, V, mask, episilon=1e-6):
        scores = torch.einsum('bqd,bkd->bqk', Q, K) / (self.d_k ** 0.5 + episilon)
        if mask is not None:
            scores = scores.masked_fill(~mask[:, None, :], float('-inf'))
        return self.dropout(F.softmax(scores, dim=-1)).bmm(V)


class CurveEncoder(nn.Module):
    def __init__(self, hidden, heads):
        super().__init__()
        self.pop_encoder = MLP(dim_in=2, dim_hidden=hidden, dim_out=hidden,
                               num_hidden=2, activation=nn.ReLU())
        self.pop_transformer = MaskedCurveAttention(
            d_q=hidden, d_k=hidden, d_v=hidden, n_heads=heads,
            is_layer_norm=True, attn_dropout=0.1)
        self.tmp_agg_token = nn.Parameter(torch.randn(1, 1, hidden))

    def forward(self, curve, valid):
        # Clean padding before projection; NaN/large padded values cannot leak.
        curve = curve.masked_fill(~valid[..., None], 0)
        values = self.pop_encoder(curve)
        query = self.tmp_agg_token.expand(curve.shape[0], -1, -1)
        return self.pop_transformer(query, values, values, valid)[:, 0]


def validate_curve(curve, valid, condition):
    if (not torch.is_tensor(curve) or curve.ndim != 3 or curve.shape[0] != condition.shape[0]
            or curve.shape[1] < 1 or curve.shape[2] != 2):
        raise ValueError('observed_curve must be [B,S,2]')
    if (not torch.is_tensor(valid) or valid.dtype != torch.bool or valid.shape != curve.shape[:2]
            or valid.device != condition.device or curve.device != condition.device
            or curve.dtype != condition.dtype):
        raise ValueError('Curve dtype/device must match condition; observed_valid must be bool[B,S]')
    if not valid[:, 0].all() or ((~valid[:, :-1]) & valid[:, 1:]).any():
        raise ValueError('Each observed curve needs a nonempty valid prefix')
    points = curve[valid]
    if (not torch.isfinite(points).all() or (points < 0).any()
            or (points[:, 1] > 1).any()):
        raise ValueError('Valid curve values must be finite/nonnegative with t/To in [0,1]')
    if ((curve[:, 1:] - curve[:, :-1])[valid[:, 1:]] < 0).any():
        raise ValueError('Observed time and cumulative log count must be nondecreasing')
    last = curve[torch.arange(curve.shape[0], device=curve.device), valid.sum(1) - 1]
    if not torch.allclose(last[:, 1], torch.ones_like(last[:, 1]), atol=1e-6, rtol=0):
        raise ValueError('Observed curve must include the To endpoint')
    if (curve[:, 0] != 0).any():
        raise ValueError('Observed curve must start at (zero reposts, time zero)')


class VariationalFutureHead(nn.Module):
    """VNOIP variant conditioned on the existing fused observed representation.

    forward/predict use the prior only, even in train() mode. Targets enter
    exclusively through variational_terms, returning separate unweighted
    source-derived terms, not the final ⑬ task objective.
    """
    def __init__(self, future_bins, future_edges, observation_fraction,
                 condition_hidden=64, latent_hidden=64, heads=2,
                 rtol=1e-3, atol=1e-4):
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
        self.register_buffer('future_edges', edges)
        self.curve_encoder = CurveEncoder(latent_hidden, heads)
        self.condition_project = nn.Linear(condition_hidden, latent_hidden)
        self.prior_distribution = MLP(dim_in=2 * latent_hidden, dim_hidden=2 * latent_hidden,
                                     dim_out=2 * latent_hidden, num_hidden=2, activation=nn.ReLU())
        self.post_distribution = MLP(dim_in=2 * latent_hidden, dim_hidden=2 * latent_hidden,
                                    dim_out=2 * latent_hidden, num_hidden=2, activation=nn.ReLU())
        self.intensity_ode_func = FutureODEFunc(latent_hidden)

    def _context(self, condition, observed_curve, observed_valid):
        if (not torch.is_tensor(condition) or condition.ndim != 2 or condition.shape[0] < 1
                or condition.shape[1] != self.condition_hidden or not torch.is_floating_point(condition)
                or not torch.isfinite(condition).all()):
            raise ValueError(f'Expected finite observed condition [B,{self.condition_hidden}]')
        validate_curve(observed_curve, observed_valid, condition)
        # Encoding uses t/Tp for both observed and posterior target curves;
        # future ODE itself uses a separate normalized future tau coordinate.
        curve = observed_curve.clone()
        curve[..., 1] = curve[..., 1] * self.observation_fraction
        context = torch.cat((self.curve_encoder(curve, observed_valid),
                             self.condition_project(condition)), dim=-1)
        return self._normal(self.prior_distribution(context)), curve

    def _normal(self, parameters):
        mu, raw_scale = parameters.split(self.latent_hidden, dim=-1)
        return Normal(mu, 0.1 + 0.9 * torch.sigmoid(raw_scale))

    def _solve(self, distribution, noise=None):
        if noise is None:
            z = distribution.rsample()
        else:
            if (noise.shape != distribution.loc.shape or noise.dtype != distribution.loc.dtype
                    or noise.device != distribution.loc.device or not torch.isfinite(noise).all()):
                raise ValueError('noise must match Normal parameters [B,H], dtype and device')
            z = distribution.loc + distribution.scale * noise
        times = torch.cat((z.new_zeros(1), self.future_edges.to(z)))
        if (times[1:] <= times[:-1]).any():
            raise ValueError('Future edges collapse at the current model precision')
        latent, log_count = odeint_adjoint(
            self.intensity_ode_func, (z, z.new_zeros(z.shape[0], 1)), times,
            method='dopri5', atol=self.atol, rtol=self.rtol)
        log_count = log_count[..., 0].transpose(0, 1)
        differences = log_count[:, 1:] - log_count[:, :-1]
        if not torch.isfinite(log_count).all() or (differences < -1e-6).any():
            raise FloatingPointError('Future ODE trajectory is nonfinite or decreases; inspect solver tolerances')
        # Stable inverse and difference; clipping is only for <=1e-6 solver
        # roundoff in log differences, never for substantive negative growth.
        counts = torch.expm1(log_count * math.log(2))
        bins = torch.exp(log_count[:, :-1] * math.log(2)) * torch.expm1(
            differences.clamp_min(0) * math.log(2))
        if not torch.isfinite(counts).all() or not torch.isfinite(bins).all():
            raise FloatingPointError('Future count inverse transform overflow; trajectory is not usable')
        return {**summarize_bins(bins), 'log_cumulative': log_count,
                'trajectory_counts': counts, 'latent_trajectory': latent.transpose(0, 1)}

    def forward(self, condition, observed_curve, observed_valid, *, num_samples=1, noise=None):
        positive_integer(num_samples, 'num_samples')
        prior, _ = self._context(condition, observed_curve, observed_valid)
        if noise is not None and (not torch.is_tensor(noise)
                                  or noise.shape != (num_samples, *prior.loc.shape)):
            raise ValueError('Prediction noise must be [num_samples,B,H]')
        paths = [self._solve(prior, None if noise is None else noise[i]) for i in range(num_samples)]
        samples = {key: torch.stack([p[key] for p in paths]) for key in paths[0]}
        return {**summarize_bins(samples['bins'].mean(0)), 'samples_bins': samples['bins'],
                'sample_total': samples['total'],
                'sample_cumulative_increment': samples['cumulative_increment'],
                'sample_log_cumulative': samples['log_cumulative'],
                'sample_trajectory_counts': samples['trajectory_counts'],
                'sample_latent_trajectory': samples['latent_trajectory'],
                'prior_mu': prior.loc, 'prior_scale': prior.scale}

    def predict(self, condition, observed_curve, observed_valid, *, num_samples=1, noise=None):
        return self(condition, observed_curve, observed_valid, num_samples=num_samples, noise=noise)

    def variational_terms(self, condition, observed_curve, observed_valid, target_bins,
                          *, prior_noise=None, posterior_noise=None):
        prior, curve = self._context(condition, observed_curve, observed_valid)
        if (not torch.is_tensor(target_bins) or target_bins.shape != (condition.shape[0], self.future_bins)
                or target_bins.dtype != condition.dtype or target_bins.device != condition.device
                or not torch.isfinite(target_bins).all() or (target_bins < 0).any()
                or (target_bins != target_bins.round()).any()):
            raise ValueError('target_bins must be raw nonnegative integer counts float[B,K] matching condition')
        # Supervision is data: do not allow gradients into future targets.
        target_bins = target_bins.detach()
        cumulative = target_bins.cumsum(-1)
        target_log = torch.cat((condition.new_zeros(condition.shape[0], 1), torch.log2(1 + cumulative)), -1)
        n_obs = torch.expm1(curve[torch.arange(len(curve), device=curve.device),
                                 observed_valid.sum(1) - 1, 0] * math.log(2))
        future_counts_log = torch.log2(1 + n_obs[:, None] + cumulative)
        future_times = (self.observation_fraction + (1 - self.observation_fraction)
                        * self.future_edges.to(condition)).expand_as(future_counts_log)
        future_curve = torch.stack((future_counts_log, future_times), -1)
        # Pack after each actual observed endpoint, not after its padded tail.
        combined = condition.new_zeros(len(curve), curve.shape[1] + self.future_bins, 2)
        valid = torch.zeros(combined.shape[:2], dtype=torch.bool, device=condition.device)
        for row, length in enumerate(observed_valid.sum(1).tolist()):
            combined[row, :length] = curve[row, :length]
            combined[row, length:length + self.future_bins] = future_curve[row]
            valid[row, :length + self.future_bins] = True
        target_context = torch.cat((self.curve_encoder(combined, valid),
                                    self.condition_project(condition)), -1)
        posterior = self._normal(self.post_distribution(target_context))
        prior_path = self._solve(prior, prior_noise)
        posterior_path = self._solve(posterior, posterior_noise)
        p_end, q_end = prior_path['latent_trajectory'][:, -1], posterior_path['latent_trajectory'][:, -1]
        alignment = (F.kl_div(F.log_softmax(q_end + 1e-8, -1), F.softmax(p_end + 1e-8, -1), reduction='sum')
                     + F.kl_div(F.log_softmax(p_end + 1e-8, -1), F.softmax(q_end + 1e-8, -1), reduction='sum')) / (2 * len(curve))
        terms = {'gaussian_kl': kl_divergence(posterior, prior).sum() / len(curve),
                 'terminal_alignment': alignment,
                 'posterior_reconstruction': F.mse_loss(posterior_path['log_cumulative'], target_log),
                 'prior_reconstruction': F.mse_loss(prior_path['log_cumulative'], target_log)}
        return {'loss_terms': terms, 'prior_path': prior_path, 'posterior_path': posterior_path,
                'prior_mu': prior.loc, 'prior_scale': prior.scale,
                'posterior_mu': posterior.loc, 'posterior_scale': posterior.scale,
                'target_log_cumulative': target_log}


class VariationalTrendModel(nn.Module):
    def __init__(self, encoder, future_bins, future_edges, observation_fraction,
                 latent_hidden=64, heads=2, rtol=1e-3, atol=1e-4):
        super().__init__()
        self.encoder = encoder
        self.head = VariationalFutureHead(future_bins, future_edges, observation_fraction,
                                         encoder.fusion.graph.out_features, latent_hidden, heads, rtol, atol)

    def encode_context(self, observed_inputs):
        forbidden = {'target_bins', 'future_bin_counts', 'seq', 'cum_seq', 'label'}
        if forbidden.intersection(observed_inputs):
            raise TypeError('Future targets are not prediction/encoder inputs')
        inputs = dict(observed_inputs)
        inputs['cascade_label_data'] = None
        inputs.setdefault('cascade_id_data', None)
        return self.encoder(**inputs)

    def forward(self, *, observed_curve, observed_valid, num_samples=1, noise=None, **observed_inputs):
        encoded = self.encode_context(observed_inputs)
        generated = self.head(encoded['condition'], observed_curve, observed_valid,
                              num_samples=num_samples, noise=noise)
        return {**encoded, **generated}

    def predict(self, **kwargs):
        return self(**kwargs)

    def variational_terms(self, *, observed_curve, observed_valid, target_bins,
                          prior_noise=None, posterior_noise=None, **observed_inputs):
        encoded = self.encode_context(observed_inputs)
        generated = self.head.variational_terms(encoded['condition'], observed_curve, observed_valid,
                                               target_bins, prior_noise=prior_noise, posterior_noise=posterior_noise)
        return {**encoded, **generated}


def build_variational_model(future_bins, future_edges, prediction_seconds, observation_seconds=10800,
                            latent_hidden=64, heads=2, rtol=1e-3, atol=1e-4,
                            include_follower=True, **encoder_options):
    if (not all(math.isfinite(v) for v in (observation_seconds, prediction_seconds))
            or not 0 < observation_seconds < prediction_seconds):
        raise ValueError('Require explicit prediction deadline Tp > observation deadline To > 0')
    from .trends import build_upper_encoder
    encoder = build_upper_encoder(include_follower=include_follower, **encoder_options)
    return VariationalTrendModel(encoder, future_bins, future_edges, observation_seconds / prediction_seconds,
                                 latent_hidden, heads, rtol, atol)
