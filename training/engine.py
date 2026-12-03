"""Shared real-target train/eval/checkpoint functions for ⑬."""
import copy
import hashlib
import random
from functools import partial
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader

from model.condition_popularity import ConditionPopularityModel
from model.variational_popularity import build_variational_popularity_model
from model.objectives import target_bins_for, task_objective, prediction_terms, scalar_prediction_terms
from model.utils.follower_data import FollowerCascadeData
from model.utils.future_data import FutureTargetData, future_collate_fn
from model.utils.observed_curve import collate_observed_curves
from .config import (CHECKPOINT_SCHEMA, DETERMINISTIC_ROUTE, model_config,
                     DEFAULT_FUTURE_ODE_RTOL, DEFAULT_FUTURE_ODE_ATOL, DEFAULT_ATTRIBUTE_GRAPH_DIRECTION,
                     DEFAULT_OBSERVED_OTREG_STRENGTH, DEFAULT_FUSION)
from .metrics import mmcas_metrics
from .ode_diagnostics import ODEMonotonicityStats


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)


def build_model(route, task, device, *, future_ode_rtol=DEFAULT_FUTURE_ODE_RTOL,
                future_ode_atol=DEFAULT_FUTURE_ODE_ATOL,
                attribute_graph_direction=DEFAULT_ATTRIBUTE_GRAPH_DIRECTION,
                observed_otreg_strength=DEFAULT_OBSERVED_OTREG_STRENGTH,
                fusion=None, retrieval_center_enabled=False):
    config = model_config(route, task,
        future_ode_rtol=future_ode_rtol, future_ode_atol=future_ode_atol,
        attribute_graph_direction=attribute_graph_direction,
        observed_otreg_strength=observed_otreg_strength, fusion=fusion,
        retrieval_center_enabled=retrieval_center_enabled)
    if route == DETERMINISTIC_ROUTE:
        return ConditionPopularityModel(attribute_graph_direction=config['attribute_graph_direction'],
                                        observed_otreg_strength=config['observed_otreg_strength']).to(device)
    return build_variational_popularity_model(**config).to(device)


def dataset(args, task, split, *, retrieval_centers=None):
    observed = FollowerCascadeData(SimpleNamespace(data=args.graph_data), args.follower_cache,
                                  args.global_cache, split=split,
                                  observation_time=f'{task["observation_seconds"]:g}', seq_len=args.max_seq)
    if (getattr(args, 'image_mode', None) == 'disabled'
            and any(mask.any().item() for mask in observed.base.mask_image_data)):
        raise ValueError('Disabled-image run contains active image slots in graph cache')
    centers = None if retrieval_centers is None else retrieval_centers[split]
    result = FutureTargetData(observed, args.target_cache, expected_config=task, centers=centers)
    if not len(result):
        raise ValueError(f'Empty {split} dataset')
    return result


def loader(ds, batch_size, shuffle=False, generator=None, *, route='variational'):
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=generator,
                       collate_fn=partial(future_collate_fn, scalar_only=route == DETERMINISTIC_ROUTE),
                       num_workers=0, drop_last=False)


def prepare_inputs(batch, route, device):
    if route not in ('variational', DETERMINISTIC_ROUTE):
        raise ValueError('Unknown training route')
    features = {'cascade_local_data', 'cascade_global_data', 'cascade_time_data',
                'cascade_user_data', 'cascade_text_data', 'cascade_image_data'}
    inputs = {k: v.to(device=device, dtype=torch.float32) if k in features
              else v.to(device) if torch.is_tensor(v) else copy.deepcopy(v)
              for k, v in batch['model_inputs'].items()}
    forbidden = {'cascade_label_data', 'target_bins', 'targets', 'future_bin_counts',
                 'future_increment', 'future_cumulative', 'seq', 'cum_seq', 'label'}
    if forbidden.intersection(inputs):
        raise ValueError('Future labels are not observed model inputs')
    inputs.update(t0=torch.tensor([0.], device=device), t1=torch.tensor([1.], device=device),
                  **{k: batch[k].to(device) for k in ('fans_x', 'fans_valid', 'fans_observed')})
    if route == DETERMINISTIC_ROUTE:
        if 'retrieval_center' in batch or 'retrieval_center' in inputs:
            raise ValueError('Deterministic training does not accept a retrieval center')
        return inputs
    curve, valid = collate_observed_curves(batch['follower_rows'], batch['target_config']['observation_seconds'], device=device)
    inputs.update(observed_curve=curve, observed_valid=valid)
    if 'retrieval_center' in batch:
        inputs['retrieval_center'] = batch['retrieval_center'].to(device)
    return inputs


def initialize_on_training(model, route, ds, device):
    """Initialize inherited ActNorm on observed TRAIN data, never val/test."""
    mode = model.training
    model.eval()
    batch = future_collate_fn([ds[i] for i in range(min(2, len(ds)))], scalar_only=route == DETERMINISTIC_ROUTE)
    inputs = prepare_inputs(batch, route, device)
    inputs.pop('observed_curve', None)
    inputs.pop('observed_valid', None)
    inputs.pop('retrieval_center', None)
    with torch.no_grad():
        model.encoder(**inputs, cascade_label_data=None)
    model.train(mode)


def train_forward(model, route, batch, device, weights, prior_noise=None, posterior_noise=None):
    inputs = prepare_inputs(batch, route, device)
    if route == DETERMINISTIC_ROUTE:
        generated = model(**inputs)
        return generated, task_objective(route, generated, batch['targets'], weights)
    # Preserve integer counts while preparing cumulative targets. The full
    # observed count comes from the sidecar, not the truncated graph mask.
    reference = torch.empty(len(batch['raw_cascade_ids']), batch['target_config']['future_bins'],
                            device=device, dtype=torch.int64)
    targets = target_bins_for(batch['targets'], reference)
    observed = torch.tensor([len(row['observed_positions_seconds']) - 1 for row in batch['follower_rows']],
                            device=device, dtype=targets.dtype)
    generated = model.variational_terms(**inputs, target_bins=targets, observed_reposts=observed,
                                        prior_noise=prior_noise, posterior_noise=posterior_noise)
    return generated, task_objective(route, generated, batch['targets'], weights)


def train_step(model, route, batch, optimizer, device, weights, clip_norm=5., *, ode_monotonicity=None):
    optimizer.zero_grad(set_to_none=True)
    generated, losses = train_forward(model, route, batch, device, weights)
    if ode_monotonicity is not None:
        for branch, stats in ode_monotonicity.items():
            stats.record(generated[f'{branch}_path'], batch['raw_cascade_ids'])
    losses['objective'].backward()
    for name, parameter in model.named_parameters():
        if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
            raise FloatingPointError(f'Nonfinite gradient: {name}')
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm, error_if_nonfinite=True)
    optimizer.step()
    return {name: float(value.detach()) for name, value in losses.items()}, float(norm)


def fixed_prior_noise(raw_ids, hidden, seed, device, dtype=torch.float32, *, sample_index=0):
    """ID/sample-seeded draws; index zero preserves the formal v2 baseline."""
    if isinstance(sample_index, bool) or not isinstance(sample_index, int) or sample_index < 0:
        raise ValueError('sample_index must be a nonnegative integer')
    draws = []
    for cid in raw_ids:
        key = f'{seed}:{cid}' if sample_index == 0 else f'{seed}:{cid}:sample:{sample_index}'
        digest = hashlib.sha256(key.encode('utf-8')).digest()
        generator = torch.Generator().manual_seed(int.from_bytes(digest[:8], 'big') % (2 ** 63))
        draws.append(torch.randn(hidden, generator=generator, dtype=dtype))
    return torch.stack(draws).to(device)


def evaluate(model, route, batches, device, seed, *, ode_stage=None):
    """Evaluate the configured prediction path before reading metric targets."""
    mode = model.training
    model.eval()
    totals = {'pop': 0., 'popularity_mae': 0., 'legacy_get_smape': 0.}
    count, predictions = 0, []
    deterministic = route == DETERMINISTIC_ROUTE
    monotonicity = ODEMonotonicityStats(ode_stage, 'prior') if not deterministic and ode_stage is not None else None
    try:
        with torch.no_grad():
            for batch in batches:
                inputs = prepare_inputs(batch, route, device)
                if deterministic:
                    out = model.predict(**inputs)
                    if out.get('prediction_source') != 'deterministic':
                        raise ValueError('Evaluation must use the deterministic scalar head')
                    terms = scalar_prediction_terms(out, batch['targets']['future_increment'])
                else:
                    noise = fixed_prior_noise(batch['raw_cascade_ids'], model.head.latent_hidden, seed, device,
                                              dtype=next(model.parameters()).dtype)
                    out = model.predict(**inputs, noise=noise)
                    if out.get('prediction_source') != 'prior':
                        raise ValueError('Evaluation must use the prior path')
                    if monotonicity is not None:
                        monotonicity.record(out, batch['raw_cascade_ids'])
                    terms = prediction_terms(out, batch['targets'])
                b = len(batch['raw_cascade_ids'])
                totals['pop'] += float(terms['pop']) * b
                true_total = batch['targets']['future_increment'].detach().to(out['popularity'])
                totals['popularity_mae'] += float((out['popularity'] - true_total).abs().sum())
                # train.py also reports get_smape, which differs from Metric.smape.
                true_log = torch.log2(true_total + 2)
                totals['legacy_get_smape'] += float((torch.abs(torch.log2(out['popularity'] + 2) - true_log) / true_log).sum())
                count += b
                for j, cid in enumerate(batch['raw_cascade_ids']):
                    predictions.append({'raw_cascade_id': cid, 'popularity': float(out['popularity'][j]),
                                        'target_popularity': int(batch['targets']['future_increment'][j])})
    finally:
        model.train(mode)
    if count == 0:
        raise ValueError('Cannot evaluate an empty split')
    metrics = {key: value / count for key, value in totals.items()}
    metrics.update(cascades=count, posterior_used=False, samples=0 if deterministic else 1,
                   mmcas=mmcas_metrics([p['popularity'] for p in predictions],
                                       [p['target_popularity'] for p in predictions]))
    if deterministic:
        metrics['prediction_source'] = 'deterministic'
    if monotonicity is not None:
        metrics['ode_monotonicity'] = {'prior': monotonicity.summary()}
    return metrics, predictions


def capture_rng(generator, device):
    name, keys, pos, has_gauss, cached = np.random.get_state()
    return {'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state(device) if device.type == 'cuda' else None,
            'python': random.getstate(), 'loader': generator.get_state(),
            'numpy': {'name': name, 'keys': keys.tolist(), 'pos': pos, 'has_gauss': has_gauss, 'cached': cached}}


def restore_rng(state, generator, device):
    torch.set_rng_state(state['torch'].cpu())
    if state['cuda'] is not None:
        if device.type != 'cuda':
            raise ValueError('CUDA RNG restore requires the original training device')
        torch.cuda.set_rng_state(state['cuda'].cpu(), device=device)
    random.setstate(state['python'])
    value = state['numpy']
    np.random.set_state((value['name'], np.asarray(value['keys'], dtype=np.uint32),
                         value['pos'], value['has_gauss'], value['cached']))
    generator.set_state(state['loader'].cpu())


def checkpoint_payload(model, optimizer, route, task, source, weights, generator, **metadata):
    device = next(model.parameters()).device
    backbone = getattr(model.encoder, 'backbone', model.encoder)
    graph_direction = getattr(backbone, 'attribute_graph_direction', DEFAULT_ATTRIBUTE_GRAPH_DIRECTION)
    temporal = getattr(backbone, 'temporal_model', None)
    solver = getattr(temporal, 'ode_solver', None)
    strength = getattr(solver, 'energy_regularization', DEFAULT_OBSERVED_OTREG_STRENGTH)
    fusion = getattr(model.encoder.fusion, 'kind', DEFAULT_FUSION)
    config = {'attribute_graph_direction': graph_direction, 'observed_otreg_strength': strength, 'fusion': fusion}
    if route == 'variational':
        config.update(future_ode_rtol=model.head.rtol, future_ode_atol=model.head.atol,
                      retrieval_center_enabled=model.retrieval_projection is not None)
    return {'checkpoint_schema': CHECKPOINT_SCHEMA, 'route': route,
            'model_config': model_config(route, task, **config),
            'task_config': task, 'source': source,
            'objective_weights': weights.to_dict(), 'state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(), 'device': str(device),
            'rng_state': capture_rng(generator, device), **metadata}


def load_training_checkpoint(path, device):
    saved = torch.load(path, map_location=device, weights_only=True)
    if saved.get('checkpoint_schema') != CHECKPOINT_SCHEMA:
        raise ValueError('Incompatible checkpoint schema: require scalar-popularity training v2')
    return saved
