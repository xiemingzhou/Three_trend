"""E1 inference comparison: reuse the unchanged upper encoder and prior context."""
import time

import torch

from .engine import fixed_prior_noise, prepare_inputs
from .metrics import scalar_prediction_metrics


STRATEGIES = ('fixed_single', 'latent_mean', 'mc_raw_mean', 'mc_log_mean')


def _validate(samples, strategies):
    if isinstance(samples, bool) or not isinstance(samples, int) or samples < 2:
        raise ValueError('Need at least two Monte Carlo samples')
    if not strategies or len(set(strategies)) != len(strategies) or set(strategies) - set(STRATEGIES):
        raise ValueError('Need distinct supported inference strategies')


def _synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


@torch.no_grad()
def predict_prior_strategies(model, inputs, raw_ids, seed, *, samples=4, strategies=STRATEGIES):
    """No targets accepted. One encoder/prior pass and sequential ODE decodes.

    MC sample zero is the original fixed single draw. The mean strategy uses
    exactly zero noise. Timings include CUDA synchronization when applicable.
    """
    _validate(samples, strategies)
    if model.training:
        raise ValueError('Inference comparison requires model.eval()')
    device = next(model.parameters()).device
    _synchronize(device)
    started = time.perf_counter()
    observed_inputs = {key: value for key, value in inputs.items()
                       if key not in ('observed_curve', 'observed_valid')}
    condition = model.encode_context(observed_inputs)['condition']
    prior, _ = model.head._context(condition, inputs['observed_curve'], inputs['observed_valid'])
    _synchronize(device)
    shared_seconds = time.perf_counter() - started

    def decode(noise):
        _synchronize(device)
        started = time.perf_counter()
        path = model.head._solve(model.head._sample(prior, noise))
        prediction = model.head.readout(condition, path['log_cumulative'])
        _synchronize(device)
        return prediction, time.perf_counter() - started

    output, decode_times = {}, {}
    mc = bool(set(strategies) & {'mc_raw_mean', 'mc_log_mean'})
    if 'fixed_single' in strategies or mc:
        noise = fixed_prior_noise(raw_ids, model.head.latent_hidden, seed, device, dtype=condition.dtype)
        first, first_seconds = decode(noise)
        if 'fixed_single' in strategies:
            output['fixed_single'], decode_times['fixed_single'] = first, first_seconds
    if 'latent_mean' in strategies:
        output['latent_mean'], decode_times['latent_mean'] = decode(torch.zeros_like(prior.loc))
    if mc:
        draws, seconds = [first], first_seconds
        for sample_index in range(1, samples):
            noise = fixed_prior_noise(raw_ids, model.head.latent_hidden, seed, device,
                                      dtype=condition.dtype, sample_index=sample_index)
            draw, elapsed = decode(noise)
            draws.append(draw)
            seconds += elapsed
        draws = torch.stack(draws)
        for name in strategies:
            if name in ('mc_raw_mean', 'mc_log_mean'):
                _synchronize(device)
                started = time.perf_counter()
                output[name] = (draws.mean(0) if name == 'mc_raw_mean' else
                                torch.expm1(torch.log1p(draws).mean(0)))
                _synchronize(device)
                decode_times[name] = seconds + time.perf_counter() - started
    return output, {name: {'shared_encoder_prior_seconds': shared_seconds,
                          'decode_seconds': decode_times[name]}
                    for name in strategies}


def evaluate_prior_strategies(model, route, batches, device, seed, *, samples=4,
                              strategies=STRATEGIES, log_every=25):
    """Read labels only after all predictions; restore mode and never update weights."""
    _validate(samples, strategies)
    mode = model.training
    records = {name: [] for name in strategies}
    timing = {name: {'shared_encoder_prior_seconds': 0., 'decode_seconds': 0.} for name in strategies}
    seen = set()
    model.eval()
    started = time.perf_counter()
    try:
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        with torch.no_grad():
            for step, batch in enumerate(batches, 1):
                ids = batch['raw_cascade_ids']
                if len(set(ids)) != len(ids) or seen.intersection(ids):
                    raise ValueError('Duplicate cascade IDs in inference evaluation')
                output, elapsed = predict_prior_strategies(model, prepare_inputs(batch, route, device), ids,
                    seed, samples=samples, strategies=strategies)
                # Future labels are never passed into predict_prior_strategies.
                targets = batch['targets']['future_increment'].detach().cpu().tolist()
                if len(targets) != len(ids):
                    raise ValueError('Prediction/target batch lengths differ')
                for name in strategies:
                    prediction = output[name].detach().cpu().tolist()
                    if len(prediction) != len(ids):
                        raise ValueError('Prediction batch length differs from cascade IDs')
                    records[name].extend({'raw_cascade_id': cid, 'popularity': pred, 'target_popularity': target}
                                         for cid, pred, target in zip(ids, prediction, targets))
                    for key, value in elapsed[name].items():
                        timing[name][key] += value
                seen.update(ids)
                if log_every and (step == 1 or step % log_every == 0):
                    print(f'E1 step={step} cascades={len(seen)} elapsed={time.perf_counter()-started:.1f}s', flush=True)
    finally:
        model.train(mode)
    if not seen:
        raise ValueError('Cannot evaluate an empty split')
    results = {}
    for name, rows in records.items():
        elapsed = timing[name]
        inference_seconds = sum(elapsed.values())
        results[name] = {'metrics': scalar_prediction_metrics(
                            [row['popularity'] for row in rows], [row['target_popularity'] for row in rows]),
                         'timing': {**elapsed, 'inference_seconds': inference_seconds,
                                    'inference_seconds_per_cascade': inference_seconds / len(rows)},
                         'predictions': rows}
    profile = {'wall_seconds': time.perf_counter() - started,
               'peak_cuda_allocated_bytes_joint_run': torch.cuda.max_memory_allocated(device)
                   if device.type == 'cuda' else None,
               'timing_scope': 'Per-strategy shared encoder/prior plus its decodes; excludes loading/metrics/JSON. '
                               'CUDA peak covers the joint comparison, not isolated strategies.'}
    return results, profile
