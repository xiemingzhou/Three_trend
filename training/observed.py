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
    if hasattr(model, 'follower'):
        inputs.update({k: batch[k].to(device) for k in ('fans_x', 'fans_valid', 'fans_observed')})
    return inputs


def gradient_summary(model):
    groups = {}
    modules = [('tweet_gnn', model.backbone.tweet_gnn),
                         ('cascade_gnn', model.backbone.cascade_gnn),
                         ('observed_concat', model.backbone.temporal_model),
                         ('predictor', model.pred), ('follower', getattr(model, 'follower', None))]
    if model.gating_executed:
        modules.extend((('graph_projection', getattr(model.fusion, 'graph', None)),
                        ('observed_projection', model.fusion.observed), ('gate', model.fusion.gate)))
    for name, module in modules:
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
    if diagnose and (model.graph_summary_used or model.gating_executed):
        # This pooled tensor is not an input to ConCat. Its gradient therefore
        # diagnoses the new direct graph-summary readout path specifically.
        out['graph_z'].retain_grad()
    loss = prediction_terms(out, batch['targets'])['pop']
    loss.backward()
    if diagnose and model.gating_executed and not model.graph_summary_used:
        if out['graph_z'].grad is not None:
            raise AssertionError('Removed direct graph summary unexpectedly received a gradient')
    for name, p in model.named_parameters():
        if p.grad is not None and not torch.isfinite(p.grad).all():
            raise FloatingPointError(f'Nonfinite gradient: {name}')
    summary = gradient_summary(model) if diagnose else None
    if diagnose and model.graph_summary_used:
        feature = out['graph_z']
        grad = feature.grad
        summary['graph_summary_feature'] = {
            'kind': 'feature_gradient', 'norm': float(grad.double().norm()) if grad is not None else 0.,
            'rms': float(grad.double().square().mean().sqrt()) if grad is not None else None,
            'gradient_missing': grad is None, 'feature_elements': feature.numel()}
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm, error_if_nonfinite=True)
    optimizer.step()
    return float(loss.detach()), float(norm), summary


@torch.no_grad()
def evaluate(model, batches, device):
    mode = model.training
    model.eval()
    predictions = []
    total_pop, total_mae = 0., 0.
    gate_width = len(model.gate_branch_order) if model.gating_executed else 0
    gate_sum = torch.zeros(gate_width, dtype=torch.float64)
    gate_square_sum = torch.zeros(gate_width, dtype=torch.float64)
    gate_min = torch.full((gate_width,), float('inf'))
    gate_max = torch.full((gate_width,), -float('inf'))
    gate_count, gate_entropy = 0, 0.
    try:
        for batch in batches:
            out = model.predict(**prepare_inputs(batch, model, device))
            if model.gating_executed:
                weights = out['gate_weights'].detach().cpu().double()
                gate_sum += weights.sum(0)
                gate_square_sum += weights.square().sum(0)
                gate_min = torch.minimum(gate_min, weights.min(0).values)
                gate_max = torch.maximum(gate_max, weights.max(0).values)
                gate_entropy += float(-(weights * weights.clamp_min(1e-30).log()).sum())
                gate_count += len(weights)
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
    result = {'pop': total_pop / len(predictions), 'popularity_mae': total_mae / len(predictions),
            'cascades': len(predictions), 'prediction_source': 'observed',
            'posterior_used': False, 'stochastic_sampling': False,
            'mmcas': mmcas_metrics(pred, true), 'detailed': detailed}
    if model.gating_executed:
        mean = gate_sum / gate_count
        result['gate_summary'] = {
            'branch_order': list(model.gate_branch_order), 'cascades': gate_count,
            'mean': mean.tolist(), 'std': (gate_square_sum / gate_count - mean.square()).clamp_min(0).sqrt().tolist(),
            'min': gate_min.tolist(), 'max': gate_max.tolist(), 'mean_entropy_nats': gate_entropy / gate_count}
    return result, predictions


def assert_prediction_isolation(reference, candidate, name):
    """Allow FP32 roundoff in repeated forwards; never round predictions.

    This is a preflight-only numerical comparison. Input-label rejection in
    prepare_inputs/model.forward remains strict and independent of tolerance.
    """
    atol, rtol = 1e-6, 1e-6
    try:
        torch.testing.assert_close(reference, candidate, atol=atol, rtol=rtol)
    except AssertionError as error:
        raise AssertionError(f'{name} isolation check failed: {error}') from error
    return {'atol': atol, 'rtol': rtol,
            'max_absolute_difference': float((reference.detach().double() - candidate.detach().double()).abs().max())}


def preflight(model, ds, device, lr=0.001, weight_decay=1e-6, clip_norm=5.):
    """Run only on a disposable model; use existing TRAIN rows, never val/test."""
    from model.utils.future_data import future_collate_fn
    lengths = [len(times) for times in ds.base.base.cascade_time_data]
    indices = list(dict.fromkeys((min(range(len(ds)), key=lengths.__getitem__),
                                  max(range(len(ds)), key=lengths.__getitem__))))
    batch = future_collate_fn([ds[i] for i in indices])
    model.eval()
    with torch.no_grad():
        inputs = prepare_inputs(batch, model, device)
        base_out = model.predict(**inputs)
        base = base_out['popularity']
        if model.gating_executed:
            weights = model.predict(**prepare_inputs(batch, model, device))['gate_weights']
            torch.testing.assert_close(weights.sum(-1), torch.ones(len(weights), device=device))
        altered = copy.deepcopy(batch)
        # Labels and follower tensors are outside model_inputs. No-follower
        # variants must be invariant even if their sidecar values change.
        altered['targets'] = {'future_bin_counts': batch['targets']['future_bin_counts'] + 97}
        altered['targets']['future_increment'] = altered['targets']['future_bin_counts'].sum(-1)
        altered['targets']['future_cumulative'] = altered['targets']['future_bin_counts'].cumsum(-1)
        isolation_checks = {'future_labels': assert_prediction_isolation(
            base, model.predict(**prepare_inputs(altered, model, device))['popularity'], 'Future-label')}
        if model.gating_executed and not model.graph_summary_used:
            # Hold all actual observations/encodings fixed and change only the
            # already pooled summary: neither gate logits nor prediction may use it.
            fused = model.fusion(torch.full_like(base_out['graph_z'], 1e6),
                base_out['h_obs'], base_out['interval_integrals'],
                inputs['fans_x'], inputs['fans_valid'], inputs['fans_observed'])
            isolation_checks['unused_graph_gate_weights'] = assert_prediction_isolation(
                base_out['gate_weights'], fused['gate_weights'], 'Unused-graph-gate')
            isolation_checks['unused_graph_prediction'] = assert_prediction_isolation(
                base, model.pred(fused['condition']).squeeze(-1), 'Unused-graph-prediction')
        if not hasattr(model, 'follower'):
            altered['fans_x'].fill_(99999)
            isolation_checks['unused_follower'] = assert_prediction_isolation(
                base, model.predict(**prepare_inputs(altered, model, device))['popularity'], 'Unused-follower')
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
            'isolation_checks': isolation_checks,
            'follower_executed': hasattr(model, 'follower'), 'future_ode_executed': False,
            'graph_summary_used': model.graph_summary_used, 'gating_executed': model.gating_executed,
            'graph_summary_computed': True, 'gnn_to_concat_executed': True,
            'graph_projection_executed': model.gating_executed and model.graph_summary_used,
            'gate_branch_order': list(model.gate_branch_order) if model.gating_executed else [],
            'observed_integral_computed': True,
            'observed_energy_regularization_active': model.backbone.temporal_model.ode_solver.energy_regularization > 0,
            'gradients': all_gradients, 'training_model_discarded_after_check': True}
