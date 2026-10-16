"""New-module reference for multimodal cascade trend research.

Not a complete MMCas reproduction. Graph/TPP encoders are supplied upstream.
Run with PyTorch installed: python multitrend_reference.py
All times and snapshot joins must be checked by the data pipeline.
"""

import torch
from torch import nn
from torch.nn import functional as F


class CausalResidualBlock(nn.Module):
    """One dilated convolution per block; left padding only."""

    def __init__(self, channels, dilation, kernel=3):
        super().__init__()
        self.left = (kernel - 1) * dilation
        self.conv = nn.Conv1d(channels, channels, kernel, dilation=dilation)
        # Normalize channels at each time; never normalize over future time.
        self.norm = nn.LayerNorm(channels)

    def forward(self, x):
        h = self.conv(F.pad(x, (self.left, 0)))
        h = self.norm(h.transpose(1, 2)).transpose(1, 2)
        return x + F.gelu(h)


class FollowerTCN(nn.Module):
    """x: [B,L,5]; valid: [B,L], true for available historical values.

    Features: log level, log change, rate, availability, snapshot age.
    Input grid must contain only information available at each grid time.
    """

    def __init__(self, input_dim=5, hidden=64):
        super().__init__()
        self.project = nn.Conv1d(input_dim, hidden, 1)
        self.blocks = nn.Sequential(
            *(CausalResidualBlock(hidden, d) for d in (1, 2, 4))
        )
        self.missing = nn.Parameter(torch.zeros(hidden))

    def sequence(self, x, valid):
        if x.ndim != 3 or valid.shape != x.shape[:2] or x.size(1) == 0:
            raise ValueError('Expected nonempty x[B,L,C], valid[B,L]')
        if not torch.isfinite(x).all():
            raise ValueError('Fill missing values and provide masks before TCN')
        valid = valid.bool()
        # Keep missingness and age channels; remove unavailable numeric levels.
        clean = torch.cat((x[..., :3] * valid[..., None], x[..., 3:]), -1)
        return self.blocks(self.project(clean.transpose(1, 2))).transpose(1, 2)

    def forward(self, x, valid):
        states = self.sequence(x, valid)
        valid = valid.bool()
        idx = torch.arange(x.size(1), device=x.device)[None].expand_as(valid)
        last = idx.masked_fill(~valid, -1).max(dim=1).values
        summary = states[torch.arange(x.size(0), device=x.device), last.clamp_min(0)]
        return torch.where((last >= 0)[:, None], summary, self.missing[None])


class MultiTrendHead(nn.Module):
    """Deterministic baseline; predict never accepts future targets.

    interval_integrals are nonnegative observed TPP integral increments,
    NOT future counts. For J=1 use Lambda(T_o)[:,None].
    """

    def __init__(self, graph_dim, obs_dim, intervals, future_bins, hidden=64):
        super().__init__()
        self.intervals = intervals
        self.graph = nn.Linear(graph_dim, hidden)
        self.observed = nn.Linear(obs_dim + intervals, hidden)
        self.follower = FollowerTCN(hidden=hidden)
        self.gate = nn.Linear(3 * hidden, 3)
        self.future = nn.Sequential(
            nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, future_bins)
        )

    def forward(self, graph_z, h_obs, interval_integrals, fans_x, fans_valid):
        if interval_integrals.shape != (graph_z.size(0), self.intervals):
            raise ValueError('Observed integrals must be [B,J]')
        if not torch.isfinite(interval_integrals).all() or (interval_integrals < -1e-6).any():
            raise ValueError('Check nonnegative observed interval integrals')
        g = F.gelu(self.graph(graph_z))
        o = F.gelu(self.observed(torch.cat(
            (h_obs, torch.log1p(interval_integrals.clamp_min(0))), dim=-1
        )))
        f = self.follower(fans_x, fans_valid)
        weights = self.gate(torch.cat((g, o, f), -1)).softmax(-1)
        condition = (torch.stack((g, o, f), dim=1) * weights[..., None]).sum(1)
        bins = F.softplus(self.future(condition))
        return {
            'bins': bins,
            'total': bins.sum(-1),
            'cumulative_increment': bins.cumsum(-1),
            'condition': condition,
            'gate_weights': weights,
        }


def losses(out, target_bins, bin_weight=1.0, loglik=None,
           event_count=None, tpp_weight=0.0):
    """Targets are raw counts. TPP likelihood must already be causal/masked."""
    target_bins = target_bins.to(out['bins'])
    if target_bins.shape != out['bins'].shape:
        raise ValueError('Target bins must match predictions [B,K]')
    if not torch.isfinite(target_bins).all() or (target_bins < 0).any():
        raise ValueError('Targets must be finite nonnegative raw counts')
    pop = F.mse_loss(torch.log2(1 + out['total']),
                     torch.log2(1 + target_bins.sum(-1)))
    bins = F.mse_loss(torch.log2(1 + out['bins']), torch.log2(1 + target_bins))
    nll = pop.new_zeros(())
    if tpp_weight != 0:
        if loglik is None or event_count is None:
            raise ValueError('TPP loss needs actual loglik and event counts')
        if loglik.shape != out['total'].shape or event_count.shape != loglik.shape:
            raise ValueError('loglik and event_count must be [B]')
        nll = (-loglik / event_count.to(loglik).clamp_min(1)).mean()
    return {'total': pop + bin_weight * bins + tpp_weight * nll,
            'pop': pop, 'bins': bins, 'tpp_nll': nll}


def concat_observed_adapter(tpp, event_times, event_z, event_mask, start=0., end=1.):
    """Adapt ConCat NeuralPointProcess.logprob, not MMCas/CasFT versions.

    Times, start, end must use the SAME scale; end is observation cutoff.
    Exclude root from stochastic event likelihood; initialize context upstream.
    Prefix-causal event_z is required when using returned loglik as TPP loss.
    This adapter returns J=1; it does not create historical interval readouts.
    """
    h, integral, loglik, pre_hiddens = tpp.logprob(
        event_times, event_z, event_mask.bool(), start, end
    )
    return {'h_obs': h, 'interval_integrals': integral[:, None],
            'loglik': loglik, 'pre_hiddens': pre_hiddens}


def smoke_test():
    torch.manual_seed(7)
    b, length, k = 3, 12, 8
    model = MultiTrendHead(graph_dim=40, obs_dim=64, intervals=4,
                           future_bins=k, hidden=32)
    fans = torch.randn(b, length, 5)
    valid = torch.ones(b, length, dtype=torch.bool)
    valid[1] = False  # Entire follower history absent.
    valid[2, 8:] = False
    fans[..., 3] = valid.float()
    out = model(torch.randn(b, 40), torch.randn(b, 64),
                torch.rand(b, 4), fans, valid)
    assert out['bins'].shape == (b, k)
    assert torch.allclose(out['total'], out['bins'].sum(-1))
    assert (out['cumulative_increment'].diff(dim=-1) >= 0).all()
    target = torch.poisson(torch.full((b, k), 3.0))
    objective = losses(out, target)['total']
    objective.backward()
    assert model.follower.project.weight.grad is not None
    assert torch.isfinite(model.follower.project.weight.grad).all()
    # Future follower samples must not influence earlier TCN states.
    model.eval()
    with torch.no_grad():
        prefix = model.follower.sequence(fans, valid)[:, :6]
        changed = fans.clone()
        changed[:, 6:] += 100
        prefix_changed = model.follower.sequence(changed, valid)[:, :6]
        assert torch.allclose(prefix, prefix_changed, atol=1e-5)
        missing_out = model.follower(fans[1:2], valid[1:2])
        assert torch.allclose(missing_out[0], model.follower.missing)
    print('Reference-module smoke test passed; no real-data model was trained.')


if __name__ == '__main__':
    smoke_test()
