"""Observed-only input, loss, evaluation and preflight contracts."""
import copy
import math

import torch

from model.objectives import prediction_terms
from .metrics import mmcas_metrics, scalar_prediction_metrics


def prepare_inputs(batch, model, device):
    features = {'cascade_local_data', 'cascade_global_data', 'cascade_time_data',
                'cascade_user_data', 'cascade_text_data', 'cascade_image_data'}
    forbidden = {'cascade_label_data', 'target_bins', 'targets', 'future_bin_counts',
                 'future_increment', 'future_cumulative', 'seq', 'cum_seq', 'label',
                 'observed_curve', 'observed_valid'}
    if forbidden.intersection(batch['model_inputs']):
        raise ValueError('Future labels/curve tensors must not enter observed model inputs')
    inputs = {k: v.to(device=device, dtype=torch.float32) if k in features
              else v.to(device) if torch.is_tensor(v) else copy.deepcopy(v)
              for k, v in batch['model_inputs'].items()}
    inputs.update(t0=torch.tensor([0.], device=device), t1=torch.tensor([1.], device=device))
    if model.readout == 'h_obs_integral_follower':
        inputs.update({k: batch[k].to(device) for k in ('fans_x', 'fans_valid', 'fans_observed')})
    return inputs


def gradient_summary(model):
    groups = {}
    for name, module in (('tweet_gnn', model.backbone.tweet_gnn),
                         ('cascade_gnn', model.backbone.cascade_gnn),
                         ('observed_concat', model.backbone.temporal_model),
                         ('predictor', model.pred), ('follower', getattr(model, 'follower', None))):
        if module is None:
            continue
        parameters = list(module.parameters())
        grads = [p.grad.detach() for p in parameters if p.grad is not None]
        squared = sum(float(g.double().square().sum()) for g in grads)
        groups[name] = {'norm': math.sqrt(squared),
                        'rms': math.sqrt(squared / sum(g.numel() for g in grads)) if grads else None,
                        'parameters_without_gradient': sum(p.grad is None for p in parameters),
                        'parameter_tensors': len(parameters)}
    return groups


def train_step(model, batch, optimizer, device, clip_norm=5., diagnose=False):
    optimizer.zero_grad(set_to_none=True)
    out = model(**prepare_inputs(batch, model, device))
    loss = prediction_terms(out, batch['targets'])['pop']
    loss.backward()
    for name, p in model.named_parameters():
        if p.grad is not None and not torch.isfinite(p.grad).all():
            raise FloatingPointError(f'Nonfinite gradient: {name}')
    summary = gradient_summary(model) if diagnose else None
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm, error_if_nonfinite=True)
    optimizer.step()
    return float(loss.detach()), float(norm), summary


@torch.no_grad()
def evaluate(model, batches, device):
    mode = model.training
    model.eval()
    predictions = []
    total_pop, total_mae = 0., 0.
    try:
        for batch in batches:
            out = model.predict(**prepare_inputs(batch, model, device))
            terms = prediction_terms(out, batch['targets'])  # Read labels only after predict.
            total_pop += float(terms['pop']) * len(batch['raw_cascade_ids'])
            true = batch['targets']['future_increment'].detach().to(out['popularity'])
            total_mae += float((out['popularity'] - true).abs().sum())
            predictions.extend({'raw_cascade_id': cid, 'popularity': float(out['popularity'][i]),
                                'target_popularity': int(batch['targets']['future_increment'][i])}
                               for i, cid in enumerate(batch['raw_cascade_ids']))
    finally:
        model.train(mode)
    if not predictions or len({r['raw_cascade_id'] for r in predictions}) != len(predictions):
        raise ValueError('Empty evaluation or duplicated cascade IDs')
    if hasattr(batches, 'dataset') and len(predictions) != len(batches.dataset):
        raise ValueError('Evaluation omitted or duplicated dataset rows')
    pred, true = ([r[key] for r in predictions] for key in ('popularity', 'target_popularity'))
    detailed = scalar_prediction_metrics(pred, true)
    # Preserve main's float32 batch-weighted, unrounded selection arithmetic;
    # detailed metrics additionally recompute the full split in float64.
    return {'pop': total_pop / len(predictions), 'popularity_mae': total_mae / len(predictions),
            'cascades': len(predictions), 'prediction_source': 'observed',
            'posterior_used': False, 'stochastic_sampling': False,
            'mmcas': mmcas_metrics(pred, true), 'detailed': detailed}, predictions


def preflight(model, ds, device, lr=0.001, weight_decay=1e-6, clip_norm=5.):
    """Run only on a disposable model; use existing TRAIN rows, never val/test."""
    from model.utils.future_data import future_collate_fn
    lengths = [len(times) for times in ds.base.base.cascade_time_data]
    indices = list(dict.fromkeys((min(range(len(ds)), key=lengths.__getitem__),
                                  max(range(len(ds)), key=lengths.__getitem__))))
    batch = future_collate_fn([ds[i] for i in indices])
    model.eval()
    with torch.no_grad():
        base = model.predict(**prepare_inputs(batch, model, device))['popularity']
        altered = copy.deepcopy(batch)
        # Labels and follower tensors are outside model_inputs. No-follower
        # variants must be invariant even if their sidecar values change.
        altered['targets'] = {'future_bin_counts': batch['targets']['future_bin_counts'] + 97}
        altered['targets']['future_increment'] = altered['targets']['future_bin_counts'].sum(-1)
        altered['targets']['future_cumulative'] = altered['targets']['future_bin_counts'].cumsum(-1)
        torch.testing.assert_close(base, model.predict(**prepare_inputs(altered, model, device))['popularity'],
                                   atol=0, rtol=0)
        if not hasattr(model, 'follower'):
            altered['fans_x'].fill_(99999)
            torch.testing.assert_close(base, model.predict(**prepare_inputs(altered, model, device))['popularity'],
                                       atol=0, rtol=0)
        changed = copy.deepcopy(batch)
        images, mask = changed['model_inputs']['cascade_image_data'], changed['model_inputs']['mask_image_data']
        images[~mask.bool()] = 1e6
        torch.testing.assert_close(base, model.predict(**prepare_inputs(changed, model, device))['popularity'],
                                   atol=1e-5, rtol=1e-5)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    all_gradients = []
    # Include a singleton batch as well as different-length batched cascades.
    for selected in (indices, indices[:1]):
        small = future_collate_fn([ds[i] for i in selected])
        _, _, gradients = train_step(model, small, optimizer, device, clip_norm, diagnose=True)
        all_gradients.append(gradients)
    for name in all_gradients[0]:
        if not any(step[name]['norm'] > 0 for step in all_gradients):
            raise AssertionError(f'No effective gradient in preflight group {name}')
    return {'status': 'PREFLIGHT_PASSED', 'raw_ids': batch['raw_cascade_ids'],
            'future_label_isolation': True, 'missing_image_isolation': True,
            'follower_executed': hasattr(model, 'follower'), 'future_ode_executed': False,
            'observed_integral_computed': True,
            'observed_energy_regularization_active': model.backbone.temporal_model.ode_solver.energy_regularization > 0,
            'gradients': all_gradients, 'training_model_discarded_after_check': True}
