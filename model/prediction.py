"""⑪ parameter-free count-space outputs shared by ⑨ and ⑩.

Source: multitrend_reference.MultiTrendHead's sum/cumsum readout.
The cumulative sequence starts after To: K right endpoints, no observed base.
"""
import torch


def summarize_bins(bins):
    """Preserve bins and gradients; accept [B,K] or per-sample [M,B,K]."""
    if (not torch.is_tensor(bins) or bins.ndim not in (2, 3)
            or any(size < 1 for size in bins.shape) or not torch.is_floating_point(bins)):
        raise ValueError('Predicted bins must be a nonempty floating tensor [B,K] or [M,B,K]')
    if not torch.isfinite(bins).all() or (bins < 0).any():
        raise ValueError('Predicted bins must contain finite nonnegative raw-count values')
    total = bins.sum(-1)
    cumulative_increment = bins.cumsum(-1)
    if not torch.isfinite(total).all() or not torch.isfinite(cumulative_increment).all():
        raise FloatingPointError('Prediction sum/cumsum overflows the current dtype')
    return {'bins': bins, 'total': total, 'cumulative_increment': cumulative_increment}
