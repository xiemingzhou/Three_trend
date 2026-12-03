"""Scalar MSLE, optional VNOIP losses and optional ConCat NLL."""
import torch
from torch.nn import functional as F
from training.config import DETERMINISTIC_ROUTE, ObjectiveWeights


def target_bins_for(targets, reference):
    """Validate exact raw target invariants before converting dtype/device."""
    bins = targets['future_bin_counts']
    total, cumulative = targets['future_increment'], targets['future_cumulative']
    if (not torch.is_tensor(bins) or bins.shape != reference.shape or bins.ndim != 2
            or any(size < 1 for size in bins.shape)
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


def scalar_prediction_terms(out, total):
    prediction = out['popularity']
    if (not torch.is_tensor(prediction) or prediction.ndim != 1 or not len(prediction)
            or not torch.is_floating_point(prediction) or not torch.isfinite(prediction).all()
            or (prediction < 0).any()):
        raise ValueError('Popularity prediction must be finite nonnegative floating [B]')
    if (not torch.is_tensor(total) or total.shape != prediction.shape or total.dtype == torch.bool
            or torch.is_complex(total) or not torch.isfinite(total).all() or (total < 0).any()
            or (torch.is_floating_point(total) and (total != total.round()).any())):
        raise ValueError('Popularity target must be nonnegative integer counts matching [B]')
    target = total.detach().to(prediction)
    # MMCas get_msle formula, with both operands [B] instead of expanding labels.
    return {'pop': F.mse_loss(torch.log2(1 + prediction), torch.log2(1 + target))}


def prediction_terms(out, targets):
    terms = scalar_prediction_terms(out, targets['future_increment'])
    bins = targets['future_bin_counts']
    if not torch.is_tensor(bins) or bins.ndim != 2 or bins.shape[0] != len(out['popularity']):
        raise ValueError('Target batch must match popularity [B]; no broadcasting')
    target_bins_for(targets, bins)  # Check raw integer invariants before dtype conversion.
    return terms


def task_objective(route, generated, targets, weights=None):
    if weights is None:
        weights = ObjectiveWeights(kl_beta=0., mse_beta=0.) if route == DETERMINISTIC_ROUTE else ObjectiveWeights()
    if not isinstance(weights, ObjectiveWeights):
        raise TypeError('weights must be a validated ObjectiveWeights')
    if route == DETERMINISTIC_ROUTE:
        if weights.kl_beta or weights.mse_beta or generated.get('prediction_source') != 'deterministic':
            raise ValueError('Deterministic training requires a scalar prediction and disabled Future losses')
        terms = scalar_prediction_terms(generated, targets['future_increment'])
        loss = terms['pop']
    elif route == 'variational':
        if generated.get('prediction_source') != 'posterior':
            raise ValueError('Training popularity must be read from the posterior trajectory')
        terms = prediction_terms(generated, targets)
        for name in ('gaussian_kl', 'terminal_alignment', 'posterior_reconstruction', 'prior_reconstruction'):
            value = generated['loss_terms'][name]
            if (not torch.is_tensor(value) or value.ndim != 0 or not torch.isfinite(value)
                    or value.device != terms['pop'].device or value.dtype != terms['pop'].dtype):
                raise ValueError(f'{name} must be a finite scalar matching prediction dtype/device')
            terms[name] = value
        loss = (terms['pop'] + weights.mse_beta * (terms['posterior_reconstruction'] + terms['prior_reconstruction'])
                + weights.kl_beta * (terms['gaussian_kl'] + terms['terminal_alignment']))
    else:
        raise ValueError('Unknown training route')
    if weights.tpp_beta > 0:
        loglik = generated.get('unvalidated_loglik')
        mask = generated.get('node_mask')
        prediction = generated['popularity']
        if (not torch.is_tensor(loglik) or loglik.shape != prediction.shape
                or loglik.dtype != prediction.dtype or loglik.device != prediction.device
                or not torch.isfinite(loglik).all()):
            raise ValueError('TPP requires one finite ConCat log-likelihood per cascade')
        if (not torch.is_tensor(mask) or mask.ndim != 2 or mask.size(0) != len(prediction)
                or mask.dtype != torch.bool or mask.device != loglik.device):
            raise ValueError('TPP requires the ConCat boolean event mask [B,N]')
        event_count = mask.sum()
        if event_count == 0:
            raise ValueError('TPP requires at least one valid event per batch')
        # Match ConCat's batch reduction over retained events, including roots.
        tpp_nll = -loglik.sum() / event_count
        terms.update(tpp_nll=tpp_nll, tpp_event_count=event_count)
        loss = loss + weights.tpp_beta * tpp_nll
    if not torch.isfinite(loss):
        raise FloatingPointError('Nonfinite task objective')
    return {'objective': loss, **terms}
