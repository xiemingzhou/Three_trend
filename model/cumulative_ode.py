"""Cumulative VNOIP trajectory core, staged before the scalar readout switch.

Use the existing FutureODEFunc as ode_func; this module adds no dynamics.
Integrate log2(1+total reposts) from root time zero, retaining To..Tp only.
No sampling, predictor, bin inverse/difference, task objective or trainer here.
"""
import math
import numbers

import torch
from torchdiffeq import odeint_adjoint

from data_processing.future_labels import cumulative_time_grid


MONOTONICITY_TOLERANCE = 1e-6


class CumulativeODEError(FloatingPointError):
    """Reject an invalid solve, retaining just enough state for isolated replay."""
    def __init__(self, diagnostics, snapshot):
        self.diagnostics = diagnostics
        self.snapshot = snapshot
        super().__init__(
            'Cumulative ODE trajectory is nonfinite or decreases: '
            f'latent_nonfinite={diagnostics["latent_nonfinite"]}, '
            f'log_count_nonfinite={diagnostics["log_count_nonfinite"]}, '
            f'delta_nonfinite={diagnostics["delta_nonfinite"]}, '
            f'min_delta={diagnostics["min_finite_delta"]}, '
            f'decreasing_intervals={diagnostics["decreasing_intervals"]}; '
            'threshold=-1e-6 (unchanged)')


def trajectory_diagnostics(latent, log_count, times):
    """Bounded, JSON-safe trajectory diagnostics."""
    delta = log_count[1:] - log_count[:-1]
    finite = delta[torch.isfinite(delta)]
    finite_count = log_count[torch.isfinite(log_count)]
    decreases = delta < -MONOTONICITY_TOLERANCE
    locations = decreases.nonzero()[:8].detach().cpu().tolist()
    examples = []
    for interval, sample, channel in locations:
        examples.append({'sample_index': sample, 'interval': interval,
                         'time_left': times[interval].item(), 'time_right': times[interval + 1].item(),
                         'left': log_count[interval, sample, channel].item(),
                         'right': log_count[interval + 1, sample, channel].item()})
    # Nonfinite endpoints can occur in an otherwise negative difference too.
    for example in examples:
        for key, value in example.items():
            if isinstance(value, float) and not math.isfinite(value):
                example[key] = None
    return {'latent_nonfinite': int((~torch.isfinite(latent)).sum().item()),
            'log_count_nonfinite': int((~torch.isfinite(log_count)).sum().item()),
            'delta_nonfinite': int((~torch.isfinite(delta)).sum().item()),
            'latent_nonfinite_indices': (~torch.isfinite(latent)).nonzero()[:8].detach().cpu().tolist(),
            'log_count_nonfinite_indices': (~torch.isfinite(log_count)).nonzero()[:8].detach().cpu().tolist(),
            'finite_log_count_min': finite_count.min().item() if finite_count.numel() else None,
            'finite_log_count_max': finite_count.max().item() if finite_count.numel() else None,
            'min_finite_delta': finite.min().item() if finite.numel() else None,
            'decreasing_intervals': int(decreases.sum().item()),
            'decreasing_samples': int(decreases.any(dim=0).any(dim=-1).sum().item()),
            'monotonicity_tolerance': MONOTONICITY_TOLERANCE, 'examples': examples}


def cumulative_log_targets(observed_reposts, future_bin_counts, *, reference):
    """Detached log2 cumulative targets [B,K+1], including the observed To base.

    Prefer the raw integer sidecar counts, avoiding an inverse of the observed
    log curve to recover counts. Convert dtype/device only after accumulating.
    """
    if (not torch.is_tensor(observed_reposts) or observed_reposts.ndim != 1
            or not torch.is_tensor(future_bin_counts) or future_bin_counts.ndim != 2
            or future_bin_counts.shape[0] != observed_reposts.shape[0]
            or min(future_bin_counts.shape) < 1
            or observed_reposts.dtype != future_bin_counts.dtype
            or observed_reposts.device != future_bin_counts.device):
        raise ValueError('Need matching observed counts [B] and future bins [B,K]')
    for value in (observed_reposts, future_bin_counts):
        if (value.dtype == torch.bool or torch.is_complex(value)
                or not torch.isfinite(value).all() or (value < 0).any()
                or (torch.is_floating_point(value) and (value != value.round()).any())):
            raise ValueError('Targets must be raw nonnegative integer counts')
    if (not torch.is_tensor(reference) or reference.ndim < 1
            or reference.shape[0] != observed_reposts.shape[0]
            or not torch.is_floating_point(reference)):
        raise ValueError('Reference must supply matching batch, floating dtype and device')
    observed, bins = observed_reposts.detach(), future_bin_counts.detach()
    future = observed[:, None] + bins.cumsum(-1)
    counts = torch.cat((observed[:, None], future), -1)
    if (counts[:, 1:] < counts[:, :-1]).any():
        raise FloatingPointError('Cumulative count overflow')
    target = torch.log2(1 + counts.to(reference))
    if not torch.isfinite(target).all():
        raise FloatingPointError('Cumulative log target is nonfinite')
    return target


def integrate_cumulative_trend(ode_func, initial_latent, *, future_edges,
                               observation_fraction, rtol=1e-5, atol=1e-7, record_finite_decreases=False):
    """Shared ODE solve with a sampled latent [B,H] and root quantity zero.

    Returns log_cumulative[B,K+1] and latent_trajectory[B,K+1,H]. Both start
    at To, excluding integration time zero. Record mode also returns
    monotonicity diagnostics for a finite trajectory with decreases.
    """
    if (not torch.is_tensor(initial_latent) or initial_latent.ndim != 2
            or min(initial_latent.shape) < 1 or not torch.is_floating_point(initial_latent)
            or not torch.isfinite(initial_latent).all()):
        raise ValueError('Initial latent must be finite floating [B,H]')
    if any(isinstance(v, bool) or not isinstance(v, numbers.Real)
           or not math.isfinite(v) or v <= 0 for v in (rtol, atol)):
        raise ValueError('ODE tolerances must be finite and positive')
    times = initial_latent.new_tensor(cumulative_time_grid(future_edges, observation_fraction))
    if (times[1:] <= times[:-1]).any():
        raise ValueError('Cumulative time grid collapses at model precision')
    latent, log_count = odeint_adjoint(
        ode_func, (initial_latent, initial_latent.new_zeros(initial_latent.shape[0], 1)),
        times, method='dopri5', atol=atol, rtol=rtol)
    result = {'log_cumulative': log_count[1:, :, 0].transpose(0, 1),
              'latent_trajectory': latent[1:].transpose(0, 1)}
    delta = log_count[1:] - log_count[:-1]
    nonfinite = not (torch.isfinite(latent).all() & torch.isfinite(log_count).all() & torch.isfinite(delta).all())
    if nonfinite or (delta < -MONOTONICITY_TOLERANCE).any():
        diagnostics = trajectory_diagnostics(latent, log_count, times)
        diagnostics['initial_latent_absmax'] = initial_latent.abs().max().item()
        if record_finite_decreases and not nonfinite:
            result['monotonicity'] = diagnostics
            return result
        snapshot = {'schema': 'cumulative_ode_failure_v1',
                    'ode_class': type(ode_func).__name__,
                    'state_dict': {k: v.detach().cpu().clone() for k, v in ode_func.state_dict().items()},
                    'initial_latent': initial_latent.detach().cpu().clone(),
                    'future_edges': list(future_edges), 'observation_fraction': observation_fraction,
                    'rtol': rtol, 'atol': atol, 'dtype': str(initial_latent.dtype),
                    'device': str(initial_latent.device), 'diagnostics': diagnostics}
        raise CumulativeODEError(diagnostics, snapshot)
    return result
