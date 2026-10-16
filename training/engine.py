"""Shared real-target train/eval/checkpoint functions for ⑬."""
import copy
import hashlib
import random
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader

from model.future import build_deterministic_model
from model.variational import build_variational_model
from model.objectives import target_bins_for, task_objective, prediction_terms
from model.utils.follower_data import FollowerCascadeData
from model.utils.future_data import FutureTargetData, future_collate_fn
from model.utils.observed_curve import collate_observed_curves
from .config import model_config


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)


def build_model(route, task, device):
    factory = build_deterministic_model if route == 'deterministic' else build_variational_model
    return factory(**model_config(route, task)).to(device)


def dataset(args, task, split):
    observed = FollowerCascadeData(SimpleNamespace(data=args.graph_data), args.follower_cache,
                                  args.global_cache, split=split,
                                  observation_time=f'{task["observation_seconds"]:g}', seq_len=args.max_seq)
    result = FutureTargetData(observed, args.target_cache, expected_config=task)
    if not len(result):
        raise ValueError(f'Empty {split} dataset')
    return result


def loader(ds, batch_size, shuffle=False, generator=None):
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=generator,
                       collate_fn=future_collate_fn, num_workers=0, drop_last=False)


def prepare_inputs(batch, route, device):
    features = {'cascade_local_data', 'cascade_global_data', 'cascade_time_data',
                'cascade_user_data', 'cascade_text_data', 'cascade_image_data'}
    inputs = {k: v.to(device=device, dtype=torch.float32) if k in features
              else v.to(device) if torch.is_tensor(v) else copy.deepcopy(v)
              for k, v in batch['model_inputs'].items()}
    forbidden = {'cascade_label_data', 'target_bins', 'targets', 'future_bin_counts', 'future_increment', 'future_cumulative'}
    if forbidden.intersection(inputs):
        raise ValueError('Future labels are not observed model inputs')
    inputs.update(t0=torch.tensor([0.], device=device), t1=torch.tensor([1.], device=device),
                  **{k: batch[k].to(device) for k in ('fans_x', 'fans_valid', 'fans_observed')})
    if route == 'variational':
        curve, valid = collate_observed_curves(batch['follower_rows'], batch['target_config']['observation_seconds'], device=device)
        inputs.update(observed_curve=curve, observed_valid=valid)
    elif route != 'deterministic':
        raise ValueError('Unknown route')
    return inputs


def initialize_on_training(model, route, ds, device):
    """Initialize inherited ActNorm on observed TRAIN data, never val/test."""
    mode = model.training
    model.eval()
    batch = future_collate_fn([ds[i] for i in range(min(2, len(ds)))])
    inputs = prepare_inputs(batch, route, device)
    inputs.pop('observed_curve', None)
    inputs.pop('observed_valid', None)
    with torch.no_grad():
        model.encoder(**inputs, cascade_label_data=None)
    model.train(mode)


def train_forward(model, route, batch, device, weights, prior_noise=None, posterior_noise=None):
    inputs = prepare_inputs(batch, route, device)
    if route == 'deterministic':
        generated = model(**inputs)
    else:
        # Validate raw labels before the posterior sees them; convert only at
        # this boundary, since ⑫ intentionally stores exact integer targets.
        reference = torch.empty(len(batch['raw_cascade_ids']), batch['target_config']['future_bins'],
                                device=device, dtype=torch.float32)
        targets = target_bins_for(batch['targets'], reference)
        generated = model.variational_terms(**inputs, target_bins=targets,
                                            prior_noise=prior_noise, posterior_noise=posterior_noise)
    return generated, task_objective(route, generated, batch['targets'], weights)


def train_step(model, route, batch, optimizer, device, weights, clip_norm=5.):
    optimizer.zero_grad(set_to_none=True)
    generated, losses = train_forward(model, route, batch, device, weights)
    losses['objective'].backward()
    for name, parameter in model.named_parameters():
        if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
            raise FloatingPointError(f'Nonfinite gradient: {name}')
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm, error_if_nonfinite=True)
    optimizer.step()
    return {name: float(value.detach()) for name, value in losses.items()}, float(norm)


def fixed_prior_noise(raw_ids, samples, hidden, seed, device):
    """ID-seeded CPU draws: stable noise across epochs/batch partitions."""
    draws = []
    for cid in raw_ids:
        digest = hashlib.sha256(f'{seed}:{cid}'.encode('utf-8')).digest()
        generator = torch.Generator().manual_seed(int.from_bytes(digest[:8], 'big') % (2 ** 63))
        draws.append(torch.randn(samples, hidden, generator=generator))
    return torch.stack(draws, dim=1).to(device)


def evaluate(model, route, batches, device, samples, seed, weights):
    """Prior-only prediction; targets are read only by metrics AFTER predict."""
    mode = model.training
    model.eval()
    totals = {'pop': 0., 'bins': 0., 'total_mae': 0.}
    count, predictions = 0, []
    try:
        with torch.no_grad():
            for batch in batches:
                inputs = prepare_inputs(batch, route, device)
                kwargs = {}
                if route == 'variational':
                    kwargs = {'num_samples': samples,
                              'noise': fixed_prior_noise(batch['raw_cascade_ids'], samples, model.head.latent_hidden, seed, device)}
                out = model.predict(**inputs, **kwargs)
                terms = prediction_terms(out, batch['targets'])
                b = len(batch['raw_cascade_ids'])
                for key in ('pop', 'bins'):
                    totals[key] += float(terms[key]) * b
                true_total = batch['targets']['future_increment'].to(out['total'])
                totals['total_mae'] += float((out['total'] - true_total).abs().sum())
                count += b
                for j, cid in enumerate(batch['raw_cascade_ids']):
                    predictions.append({'raw_cascade_id': cid, 'bins': out['bins'][j].cpu().tolist(),
                                        'total': float(out['total'][j]),
                                        'cumulative_increment': out['cumulative_increment'][j].cpu().tolist(),
                                        'target_bins': batch['targets']['future_bin_counts'][j].tolist(),
                                        'target_total': int(batch['targets']['future_increment'][j])})
    finally:
        model.train(mode)
    if count == 0:
        raise ValueError('Cannot evaluate an empty split')
    metrics = {key: value / count for key, value in totals.items()}
    metrics.update(cascades=count, prediction_objective=metrics['pop'] + weights.bin_weight * metrics['bins'],
                   posterior_used=False, samples=samples if route == 'variational' else None)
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
    return {'checkpoint_schema': 'trend_training_v1', 'route': route,
            'model_config': model_config(route, task), 'task_config': task, 'source': source,
            'objective_weights': weights.to_dict(), 'state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(), 'device': str(device),
            'rng_state': capture_rng(generator, device), **metadata}
