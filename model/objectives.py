"""⑬ log2-count supervision plus source-derived VNOIP variational terms.

No ConCat likelihood, new total head, target broadcast or evaluation posterior.
"""
import torch
from torch.nn import functional as F
from training.config import ObjectiveWeights


def target_bins_for(targets, reference):
    """Validate exact raw target invariants before converting dtype/device."""
    bins = targets['future_bin_counts']
    total, cumulative = targets['future_increment'], targets['future_cumulative']
    if (not torch.is_tensor(bins) or bins.shape != reference.shape or bins.ndim != 2
            or not torch.is_tensor(total) or total.shape != bins.shape[:1]
            or not torch.is_tensor(cumulative) or cumulative.shape != bins.shape
            or any(v.dtype == torch.bool or torch.is_complex(v) for v in (bins, total, cumulative))):
        raise ValueError('Targets need raw counts [B,K], total[B], cumulative[B,K]; no broadcasting')
    for value in (bins, total, cumulative):
        if not torch.isfinite(value).all() or (value < 0).any():
            raise ValueError('Targets must be finite nonnegative integer counts')
        if torch.is_floating_point(value) and (value != value.round()).any():
            raise ValueError('Targets must be raw integer counts, not log-transformed values')
    if (total.device != bins.device or cumulative.device != bins.device
            or not torch.equal(total, bins.sum(-1)) or not torch.equal(cumulative, bins.cumsum(-1))):
        raise ValueError('Target total/cumulative differs from bins')
    return bins.detach().to(reference)


def prediction_terms(out, targets):
    bins, total = out['bins'], out['total']
    if (not torch.is_tensor(bins) or bins.ndim != 2 or any(s < 1 for s in bins.shape)
            or not torch.is_floating_point(bins) or not torch.is_tensor(total)
            or total.shape != bins.shape[:1] or total.device != bins.device or total.dtype != bins.dtype):
        raise ValueError('Predictions must have bins[B,K] and total[B] with matching dtype/device')
    if (not torch.isfinite(bins).all() or not torch.isfinite(total).all() or (bins < 0).any() or (total < 0).any()
            or not torch.allclose(total, bins.sum(-1), atol=1e-5, rtol=1e-5)):
        raise ValueError('Prediction total must equal finite nonnegative bin sum')
    target_bins = target_bins_for(targets, bins)
    # Same source formulas as multitrend_reference.losses. Both totals are [B],
    # unlike the legacy get_msle helper's hard-coded [B,1] label expansion.
    pop = F.mse_loss(torch.log2(1 + out['total']),
                     torch.log2(1 + target_bins.sum(-1)))
    bins = F.mse_loss(torch.log2(1 + out['bins']), torch.log2(1 + target_bins))
    return {'pop': pop, 'bins': bins}


def task_objective(route, generated, targets, weights=None):
    weights = ObjectiveWeights() if weights is None else weights
    if not isinstance(weights, ObjectiveWeights):
        raise TypeError('weights must be a validated ObjectiveWeights')
    if route == 'deterministic':
        terms = prediction_terms(generated, targets)
    elif route == 'variational':
        # Actual prediction-time path gets task supervision; no second encoder
        # call or prior resampling outside the existing variational forward.
        terms = prediction_terms(generated['prior_path'], targets)
        for name in ('gaussian_kl', 'terminal_alignment', 'posterior_reconstruction', 'prior_reconstruction'):
            value = generated['loss_terms'][name]
            if (not torch.is_tensor(value) or value.ndim != 0 or not torch.isfinite(value)
                    or value.device != terms['pop'].device or value.dtype != terms['pop'].dtype):
                raise ValueError(f'{name} must be a finite scalar matching prediction dtype/device')
            terms[name] = value
    else:
        raise ValueError('Unknown training route')
    loss = terms['pop'] + weights.bin_weight * terms['bins']
    if route == 'variational':
        for name in ('gaussian_kl', 'terminal_alignment', 'posterior_reconstruction', 'prior_reconstruction'):
            loss = loss + getattr(weights, name + '_weight') * terms[name]
    if not torch.isfinite(loss):
        raise FloatingPointError('Nonfinite task objective')
    return {'objective': loss, **terms}
