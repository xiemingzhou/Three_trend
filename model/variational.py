"""Shared VNOIP curve encoding and positive-rate ODE components.

The active scalar head is variational_popularity.VariationalPopularityHead.
This module contains no future-bin head, inverse count readout or sampler.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .vnoip_source.mlp import MLP
from .vnoip_source.TransformerBlock import TransformerBlock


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
