"""Reference causal TCN adapted to observed event-bin features, not snapshots."""
import torch
from torch import nn
from torch.nn import functional as F


class CausalResidualBlock(nn.Module):
    """Copied calculation from multitrend_reference.CausalResidualBlock."""
    def __init__(self, channels, dilation, kernel=3):
        super().__init__()
        self.left = (kernel - 1) * dilation
        self.conv = nn.Conv1d(channels, channels, kernel, dilation=dilation)
        self.norm = nn.LayerNorm(channels)

    def forward(self, x):
        h = self.conv(F.pad(x, (self.left, 0)))
        h = self.norm(h.transpose(1, 2)).transpose(1, 2)
        return x + F.gelu(h)


class FollowerTCN(nn.Module):
    """[B,L,3] -> [B,H]; valid is time-grid/padding, observed is sample-level.

    Real empty bins are valid, including trailing empty bins. Partial attribute
    missingness remains in the known-ratio feature; never skip such time bins.
    """
    def __init__(self, input_dim=3, hidden=64):
        super().__init__()
        self.input_dim = input_dim
        self.project = nn.Conv1d(input_dim, hidden, 1)
        self.blocks = nn.Sequential(*(CausalResidualBlock(hidden, d) for d in (1, 2, 4)))
        self.missing = nn.Parameter(torch.zeros(hidden))

    def sequence(self, x, valid):
        if (x.ndim != 3 or x.shape[-1] != self.input_dim or x.size(1) == 0
                or valid.shape != x.shape[:2]):
            raise ValueError('Expected x[B,L,input_dim] and time-grid valid[B,L]')
        if valid.dtype != torch.bool:
            raise ValueError('Time-grid mask must be bool')
        if not torch.isfinite(x).all():
            raise ValueError('Follower inputs must be finite')
        if ((~valid[:, :-1]) & valid[:, 1:]).any():
            raise ValueError('Only trailing padding is allowed; missing attributes are features')
        clean = x.masked_fill(~valid[..., None], 0)
        return self.blocks(self.project(clean.transpose(1, 2))).transpose(1, 2)

    def forward(self, x, valid, observed):
        states = self.sequence(x, valid)
        if observed.shape != (x.size(0),) or observed.dtype != torch.bool:
            raise ValueError('observed must be bool[B], true if any attribute is known')
        last = valid.sum(-1) - 1
        summary = states[torch.arange(x.size(0), device=x.device), last.clamp_min(0)]
        return torch.where(((last >= 0) & observed)[:, None], summary, self.missing[None])
