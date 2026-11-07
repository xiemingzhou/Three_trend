"""Read-only VNOIP chain diagnostics; no training or automatic hypothesis verdicts."""
import argparse
import hashlib
import json
import math
import pickle
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
BASE_COMMIT = 'bcd6da287159dd16e0d8ebdb2b1d0b9a65d28ddc'
EXPECTED_MSLE = 0.8581547551340871
LENGTH_BANDS = ('0-9', '10-29', '30-99', '100-299', '>=300')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def fingerprint(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return {'sha256': digest.hexdigest(), 'bytes': Path(path).stat().st_size}


def check_identity(expected, actual):
    for name, value in actual.items():
        require(expected.get(name) == value, f'Input identity mismatch: {name}')


def check_checkpoint(saved, config):
    require(saved.get('checkpoint_kind') == 'epoch_training'
            and saved.get('epoch') == saved.get('best_epoch') == 6, 'Need the selected epoch-6 best.pth')
    for key in ('commit', 'route', 'task_config', 'model_config', 'source', 'data_identity',
                'training_config', 'training_protocol', 'objective_weights'):
        require(saved.get(key) == config.get(key), f'Checkpoint/run_config mismatch: {key}')
    require(abs(saved['best_pop'] - EXPECTED_MSLE) <= 1e-12, 'Unexpected selected validation MSLE')


def check_config(config):
    require(config['commit'] == BASE_COMMIT and config['route'] == 'variational', 'Unexpected source run')
    task, train, model = (config[k] for k in ('task_config', 'training_config', 'model_config'))
    require((task['observation_seconds'], task['prediction_seconds'], task['future_bins'])
            == (10800, 86400, 7), 'Require the 3h-to-24h K=7 task')
    require((train['seed'], train['batch_size'], train['max_seq']) == (7, 64, 100),
            'Require seed7, batch64, original graph max_seq100')
    require(config['training_protocol']['name'] == 'vnoip_cosine'
            and config['image_mode'] == 'enabled' and model['include_follower']
            and model['attribute_graph_direction'] == 'bidirectional'
            and model['observed_otreg_strength'] == .1, 'Unexpected protocol or encoder configuration')


def baseline_check(torch_sum, count, float64_msle, replay_msle, stage_max, replay_close):
    actual = torch_sum / count
    difference = abs(actual - EXPECTED_MSLE)
    return {'complete_validation': count == 3696, 'cascades': count, 'expected': EXPECTED_MSLE,
            'actual': actual, 'absolute_difference': difference,
            'float64_recomputed_msle': float64_msle, 'replayed_float64_msle': replay_msle,
            'metric': 'production predict + sample-weighted torch MSLE',
            'stage_max_abs_difference': stage_max, 'same_c_replay_close': replay_close,
            'atol': 1e-5, 'passed': difference <= 1e-5 if count == 3696 else None}


def fresh_output(output, run_dir):
    output, run_dir = Path(output).resolve(), Path(run_dir).resolve()
    require(output != run_dir and run_dir not in output.parents, 'Output must be outside the input run directory')
    require(not output.exists(), 'Output already exists; choose a fresh directory')
    output.mkdir(parents=True, exist_ok=False)
    return output


def synchronized_call(device, function):
    import torch
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    value = function()
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    return value, time.perf_counter() - started


def reference_baseline(model, inputs, ids, device):
    """Use the production predict entrypoint once; replay the head on its exact c."""
    from training.engine import fixed_prior_noise
    dtype = next(model.parameters()).dtype
    noise = fixed_prior_noise(ids, model.head.latent_hidden, 7, device, dtype=dtype)
    original, original_seconds = synchronized_call(device, lambda: model.predict(**inputs, noise=noise))
    require(original['prediction_source'] == 'prior', 'Reference predict did not use prior')
    c = original['condition']
    prior, _ = model.head._context(c, inputs['observed_curve'], inputs['observed_valid'])
    def decode():
        path = model.head._solve(model.head._sample(prior, noise))
        return path, model.head.readout(c, path['log_cumulative'])
    (path, replay), decode_seconds = synchronized_call(device, decode)
    comparisons = {'popularity': (original['popularity'], replay),
                   'prior_mu': (original['prior_mu'], prior.loc),
                   'prior_scale': (original['prior_scale'], prior.scale),
                   'log_cumulative': (original['log_cumulative'], path['log_cumulative']),
                   'latent_trajectory': (original['latent_trajectory'], path['latent_trajectory'])}
    deltas = {name: (a - b).reshape(len(ids), -1).abs().max(1).values for name, (a, b) in comparisons.items()}
    return original, replay, noise, deltas, original_seconds, decode_seconds


def runtime_environment(device):
    import os
    import platform
    import torch
    from importlib.metadata import version, PackageNotFoundError
    packages = {}
    for package in ('torch', 'torch-geometric', 'torchdiffeq', 'numpy', 'scikit-learn'):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    result = {'python': platform.python_version(), 'packages': packages,
              'cuda_runtime': torch.version.cuda, 'cudnn': torch.backends.cudnn.version(),
              'float32_matmul_precision': torch.get_float32_matmul_precision(),
              'matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
              'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32,
              'cudnn_benchmark': torch.backends.cudnn.benchmark,
              'cudnn_deterministic': torch.backends.cudnn.deterministic,
              'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
              'threads': torch.get_num_threads(),
              'environment': {k: os.environ.get(k) for k in ('CUDA_VISIBLE_DEVICES', 'CUDA_DEVICE_ORDER',
                  'CUBLAS_WORKSPACE_CONFIG', 'NVIDIA_TF32_OVERRIDE', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')}}
    if device.type == 'cuda':
        result.update(gpu_name=torch.cuda.get_device_name(device), gpu_capability=list(torch.cuda.get_device_capability(device)))
    return result


def band(n):
    return LENGTH_BANDS[0 if n < 10 else 1 if n < 30 else 2 if n < 100 else 3 if n < 300 else 4]


def quantile(values, q):
    ordered = sorted(values)
    if not ordered:
        return None
    position = (len(ordered) - 1) * q
    low = int(position)
    return ordered[low] + (ordered[min(low + 1, len(ordered) - 1)] - ordered[low]) * (position - low)


def stats(values):
    values = list(values)
    require(all(math.isfinite(v) for v in values), 'Nonfinite diagnostic statistic')
    return {'n': len(values), 'mean': sum(values) / len(values) if values else None,
            'p50': quantile(values, .5), 'p90': quantile(values, .9),
            'p99': quantile(values, .99), 'min': min(values) if values else None,
            'max': max(values) if values else None}


def length_info(row, deadline=10800):
    positions = row['observed_positions_seconds']
    require(bool(positions) and tuple(positions[0]) == (0, 0.), 'Missing root in sidecar')
    require(len({p for p, _ in positions}) == len(positions), 'Duplicate sidecar event position')
    require(all(math.isfinite(t) and 0 <= t <= deadline for _, t in positions), 'Invalid observed event time')
    n = len(positions) - 1
    points = n + 1 + int(not n or max(t for _, t in positions[1:]) < deadline)
    # The graph keeps original positions <100, rather than truncating this curve.
    return n, points, any(p >= 100 for p, _ in positions)


def length_summary(rows):
    values = [length_info(row) for row in rows]
    n = len(values)
    return {'observed_reposts': stats(v[0] for v in values),
            'actual_curve_points': stats(v[1] for v in values),
            'observed_reposts_gt100': sum(v[0] > 100 for v in values),
            'observed_reposts_gt100_ratio': sum(v[0] > 100 for v in values) / n if n else None,
            'root_plus_reposts_gt100_ratio': sum(v[0] + 1 > 100 for v in values) / n if n else None,
            'actual_graph_position_cutoff_ratio': sum(v[2] for v in values) / n if n else None,
            'bands': {b: {'n': sum(band(v[0]) == b for v in values),
                          'sparse': sum(band(v[0]) == b for v in values) < 20} for b in LENGTH_BANDS}}


def permutation(ids, seed=7):
    require(len(ids) >= 2 and len(ids) == len(set(ids)), 'Need >=2 distinct batch IDs')
    # Random cycle guarantees a derangement without retry loops or global RNG use.
    digest = hashlib.sha256(('\0'.join(map(str, ids))).encode()).hexdigest()
    cycle = list(range(len(ids)))
    random.Random(f'{seed}:{digest}').shuffle(cycle)
    result = [None] * len(ids)
    for i, index in enumerate(cycle):
        result[index] = cycle[(i + 1) % len(cycle)]
    return result


def spearman(x, y):
    def ranks(values):
        order = sorted(range(len(values)), key=values.__getitem__)
        result = [0.] * len(values)
        start = 0
        while start < len(order):
            end = start + 1
            while end < len(order) and values[order[end]] == values[order[start]]:
                end += 1
            for i in order[start:end]:
                result[i] = (start + end - 1) / 2
            start = end
        return result
    if len(x) < 2:
        return None
    a, b = ranks(x), ranks(y)
    am, bm = sum(a) / len(a), sum(b) / len(b)
    denominator = math.sqrt(sum((v - am) ** 2 for v in a) * sum((v - bm) ** 2 for v in b))
    return sum((v - am) * (w - bm) for v, w in zip(a, b)) / denominator if denominator else None


def tensor_change(value, reference):
    import torch
    delta = (value - reference).reshape(len(value), -1)
    flat = reference.reshape(len(reference), -1)
    l2 = torch.linalg.vector_norm(delta, dim=1)
    return {'mean_abs': delta.abs().mean(1), 'max_abs': delta.abs().max(1).values,
            'l2': l2, 'relative_l2': l2 / torch.linalg.vector_norm(flat, dim=1).clamp_min(1e-12)}


def attention_weights(module, query, keys, valid):
    import torch
    b, q, _ = query.shape
    k = keys.shape[1]
    qh = (query @ module.W_q).view(b, q, module.n_heads, module.d_k).permute(0, 2, 1, 3)
    kh = (keys @ module.W_k).view(b, k, module.n_heads, module.d_k).permute(0, 2, 1, 3)
    scores = (qh @ kh.transpose(-1, -2)) / (module.d_k ** .5 + 1e-6)
    return torch.softmax(scores.masked_fill(~valid[:, None, None, :], float('-inf')), -1)[:, :, 0]


class CurveCapture:
    """Observe actual attention inputs and curve outputs without replacing methods."""
    def __init__(self, encoder):
        self.encoder, self.records, self.handles = encoder, [], []
        self.pending = None

    def __enter__(self):
        def pre(module, inputs):
            query, keys, _, valid = inputs
            self.pending = attention_weights(module, query, keys, valid).detach()
        def post(module, inputs, output):
            self.records.append({'embedding': output.detach(), 'valid': inputs[1].detach(),
                                 'weights': self.pending})
        self.handles.append(self.encoder.pop_transformer.register_forward_pre_hook(pre))
        self.handles.append(self.encoder.register_forward_hook(post))
        return self

    def __exit__(self, *args):
        for handle in self.handles:
            handle.remove()


class FrozenModel:
    def __init__(self, model, report, before):
        self.model, self.report, self.before = model, report, before

    def __enter__(self):
        return self

    def __exit__(self, *args):
        import torch
        unchanged = all(torch.equal(v.detach().cpu(), self.before[k]) for k, v in self.model.state_dict().items())
        no_gradients = all(p.grad is None for p in self.model.parameters())
        self.report['model_state_unchanged'] = unchanged
        self.report['parameter_gradients_absent'] = no_gradients
        require(unchanged and no_gradients, 'Diagnostic modified model state or produced gradients')


def capture_summary(capture, observed_lengths):
    import torch
    require(len(capture.records) == 2, 'Expected observed and combined curve calls')
    observed, combined = capture.records
    valid = combined['valid']
    keys = torch.arange(valid.shape[1], device=valid.device)[None]
    future = (keys >= observed_lengths[:, None]) & valid
    mass = (combined['weights'] * future[:, None]).sum(-1)
    uniform = 7 / valid.sum(1).to(mass)
    return {'future_mass_heads': mass, 'uniform_future_mass': uniform,
            'future_enrichment_heads': mass / uniform[:, None],
            'combined_vs_observed': tensor_change(combined['embedding'], observed['embedding'])}


def state(mu, scale, noise, path, pop):
    return {'mu': mu, 'scale': scale, 'z': mu + scale * noise,
            'latent': path['latent_trajectory'], 'trend': path['log_cumulative'], 'pop': pop}


def true_pair(head, c, curve, valid, bins, observed, noise):
    with CurveCapture(head.curve_encoder) as capture:
        out = head.variational_terms(c, curve, valid, bins, observed_reposts=observed,
                                     prior_noise=noise, posterior_noise=noise)
    p = state(out['prior_mu'], out['prior_scale'], noise, out['prior_path'],
              head.readout(c, out['prior_path']['log_cumulative']))
    q = state(out['posterior_mu'], out['posterior_scale'], noise, out['posterior_path'], out['popularity'])
    return p, q, out, capture


def readout_ablation(head, c, trend, order, kind):
    import torch
    features = head.seq_feature(trend)
    input_c, input_trend = c, trend
    if kind == 'trend_shuffle':
        input_trend = trend[order]
        changed_features = head.seq_feature(input_trend)
    elif kind == 'c_shuffle':
        input_c, changed_features = c[order], features
    elif kind == 'trend_zero':
        input_trend = torch.zeros_like(trend)
        changed_features = head.seq_feature(input_trend)
    elif kind == 'feature_zero':
        changed_features = torch.zeros_like(features)
        input_trend = None
    else:
        raise ValueError(kind)
    prediction = head.pred(torch.cat((input_c, changed_features), -1)).squeeze(-1)
    return prediction, input_c, input_trend, tensor_change(changed_features, features)


def variant(base, current, c, *, input_c=None, input_trend=None, feature_change=None):
    import torch
    changes = {key: tensor_change(current[key], base[key]) for key in base}
    changes['latent']['per_time_l2'] = torch.linalg.vector_norm(current['latent'] - base['latent'], dim=-1)
    result = {'changes': changes, 'popularity': current['pop'], 'log_cumulative': current['trend'],
              'mu_mean': current['mu'].mean(-1), 'mu_l2': torch.linalg.vector_norm(current['mu'], dim=-1),
              'scale_mean': current['scale'].mean(-1), 'scale_min': current['scale'].min(-1).values,
              'scale_max': current['scale'].max(-1).values}
    if input_c is not None:
        result['readout_c_change'] = tensor_change(input_c, c)
        result['readout_log_trend'] = input_trend
        result['readout_feature_change'] = feature_change
    return result


def batch_diagnostics(head, cached, device):
    import torch
    from training.engine import fixed_prior_noise
    c, curve, valid, bins, observed, noise = (cached[k].to(device) for k in
                                            ('c', 'curve', 'valid', 'bins', 'observed', 'noise'))
    ids = cached['ids']
    original_c = c.clone()
    order = torch.tensor(permutation(ids), device=device)
    p, q, out, capture = true_pair(head, c, curve, valid, bins, observed, noise)
    torch.testing.assert_close(p['pop'], cached['baseline'].to(device), atol=1e-6, rtol=1e-5)
    versions = {'p/base': variant(p, p, c), 'q/base': variant(q, q, c)}
    attention = {'base': capture_summary(capture, valid.sum(1))}
    for name, changed in (('future_shuffle', bins[order]), ('future_zero', torch.zeros_like(bins))):
        altered_p, altered_q, _, altered_capture = true_pair(head, c, curve, valid, changed, observed, noise)
        for key in p:
            torch.testing.assert_close(altered_p[key], p[key], atol=1e-6, rtol=1e-5)
        versions['q/' + name] = variant(q, altered_q, c)
        attention[name] = capture_summary(altered_capture, valid.sum(1))
        attention[name]['embedding_vs_true_combined'] = tensor_change(
            altered_capture.records[1]['embedding'], capture.records[1]['embedding'])
    mean_decode_seconds = None
    for prefix, base in (('p', p), ('q', q)):
        for name, factor in (('latent_mean', 0), ('latent_double_noise', 2)):
            def decode():
                path = head._solve(base['mu'] + base['scale'] * (factor * noise))
                return path, head.readout(c, path['log_cumulative'])
            (path, pop), elapsed = synchronized_call(device, decode)
            if prefix == 'p' and factor == 0:
                mean_decode_seconds = elapsed
            current = state(base['mu'], base['scale'], factor * noise, path, pop)
            versions[prefix + '/' + name] = variant(base, current, c)
        for name in ('trend_shuffle', 'c_shuffle', 'trend_zero', 'feature_zero'):
            pop, input_c, input_trend, feature_change = readout_ablation(head, c, base['trend'], order, name)
            versions[prefix + '/' + name] = variant(base, {**base, 'pop': pop}, c,
                input_c=input_c, input_trend=input_trend, feature_change=feature_change)
    # E1 algorithms: shared context; draw zero is the legacy fixed draw.
    prior, _ = head._context(c, curve, valid)
    draws = [p['pop']]
    mc_extra_seconds = 0.
    for sample_index in range(1, 4):
        extra = fixed_prior_noise(ids, head.latent_hidden, 7, device, dtype=c.dtype, sample_index=sample_index)
        def decode_extra():
            path = head._solve(head._sample(prior, extra))
            return head.readout(c, path['log_cumulative'])
        draw, elapsed = synchronized_call(device, decode_extra)
        draws.append(draw)
        mc_extra_seconds += elapsed
    draws = torch.stack(draws)
    strategies = {'fixed_single': p['pop'], 'latent_mean': versions['p/latent_mean']['popularity'],
                  'mc_raw_mean': draws.mean(0), 'mc_log_mean': torch.expm1(torch.log1p(draws).mean(0))}
    from torch.nn import functional as F
    from torch.distributions import Normal, kl_divergence
    pe, qe = p['latent'][:, -1], q['latent'][:, -1]
    alignment = .5 * (F.kl_div(F.log_softmax(qe + 1e-8, -1), F.softmax(pe + 1e-8, -1), reduction='none').sum(-1)
                       + F.kl_div(F.log_softmax(pe + 1e-8, -1), F.softmax(qe + 1e-8, -1), reduction='none').sum(-1))
    torch.testing.assert_close(alignment.mean(), out['loss_terms']['terminal_alignment'], atol=1e-6, rtol=1e-5)
    reconstruction = {name: (base['trend'] - out['target_log_cumulative']).square()
                      for name, base in (('p', p), ('q', q))}
    require(torch.equal(c, original_c), 'Cached condition c was mutated')
    return {'variants': versions, 'attention': attention, 'strategies': strategies,
            'target_log_cumulative': out['target_log_cumulative'], 'reconstruction': reconstruction,
            'pq_trend_change': tensor_change(q['trend'], p['trend']),
            'pq_terminal_latent_change': tensor_change(qe, pe),
            'gaussian_kl': kl_divergence(Normal(q['mu'], q['scale']), Normal(p['mu'], p['scale'])).sum(-1),
            'terminal_alignment': alignment, 'weighted_terminal_alignment': .4 * alignment,
            'future_shuffle_changed': (bins != bins[order]).any(-1),
            'future_zero_changed': (bins != 0).any(-1), 'permutation': order,
            'decode_timing': {'fixed_single': cached['baseline_decode_seconds'],
                              'latent_mean': mean_decode_seconds,
                              'mc_raw_mean': cached['baseline_decode_seconds'] + mc_extra_seconds,
                              'mc_log_mean': cached['baseline_decode_seconds'] + mc_extra_seconds}}


def cpu_tree(value):
    import torch
    if torch.is_tensor(value):
        require(bool(torch.isfinite(value).all()), 'Nonfinite diagnostic output')
        return value.detach().cpu()
    if isinstance(value, dict):
        return {k: cpu_tree(v) for k, v in value.items()}
    return value


def sample_tree(value, index):
    import torch
    if torch.is_tensor(value):
        return value[index].tolist()
    if isinstance(value, dict):
        return {k: sample_tree(v, index) for k, v in value.items()}
    return value


def flatten(value, prefix=''):
    result = {}
    if isinstance(value, dict):
        for key, child in value.items():
            result.update(flatten(child, f'{prefix}.{key}' if prefix else key))
    elif isinstance(value, list):
        for i, child in enumerate(value):
            result.update(flatten(child, f'{prefix}[{i}]'))
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        result[prefix] = value
    return result


def aggregate(rows):
    from training.metrics import scalar_prediction_metrics
    require(bool(rows), 'Empty diagnostic sample set')
    target = [r['target_popularity'] for r in rows]
    names = list(rows[0]['variants'])
    length_indices = {b: [i for i, r in enumerate(rows) if band(r['observed_reposts']) == b] for b in LENGTH_BANDS}
    performance = {}
    for name in names:
        prediction = [r['variants'][name]['popularity'] for r in rows]
        performance[name] = {'all': scalar_prediction_metrics(prediction, target), 'by_observed_length': {}}
        for b, indices in length_indices.items():
            performance[name]['by_observed_length'][b] = scalar_prediction_metrics(
                [prediction[i] for i in indices], [target[i] for i in indices]) if indices else None
        if name in ('q/future_shuffle', 'q/future_zero'):
            indices = [i for i, r in enumerate(rows) if r[name.split('/')[1] + '_changed']]
            performance[name]['actually_changed_only'] = scalar_prediction_metrics(
                [prediction[i] for i in indices], [target[i] for i in indices]) if indices else None
    def selected(r):
        return {'attention': r['attention'], 'gaussian_kl': r['gaussian_kl'],
                'terminal_alignment': r['terminal_alignment'],
                'weighted_terminal_alignment': r['weighted_terminal_alignment'],
                'pq_trend_change': r['pq_trend_change'],
                'pq_terminal_latent_change': r['pq_terminal_latent_change'],
                'changes': {k: v['changes'] for k, v in r['variants'].items() if not k.endswith('/base')},
                'readout_inputs': {k: {'c': v['readout_c_change'], 'feature': v['readout_feature_change']}
                                   for k, v in r['variants'].items() if 'readout_c_change' in v}}
    columns = [flatten(selected(r)) for r in rows]
    signals = {}
    for key in columns[0]:
        values = [r[key] for r in columns]
        signals[key] = {'all': stats(values), 'by_observed_length': {
            b: stats(values[i] for i in indices) for b, indices in length_indices.items()},
            'spearman_with_observed_reposts': spearman([r['observed_reposts'] for r in rows], values)}
        for treatment in ('future_shuffle', 'future_zero'):
            if treatment in key:
                signals[key]['actually_changed_only'] = stats(
                    values[i] for i, row in enumerate(rows) if row[treatment + '_changed'])
    per_time = {}
    for source in ('p', 'q'):
        mse = [sum(r['reconstruction'][source][i] for r in rows) / len(rows) for i in range(8)]
        total = sum(mse) / 8
        per_time[source] = {'hours': list(range(3, 25, 3)), 'mse': mse,
                            'all_points_mse': total, 'to_mse': mse[0], 'future_mse': sum(mse[1:]) / 7,
                            'to_contribution': mse[0] / 8, 'future_contribution': sum(mse[1:]) / 8,
                            'to_fraction': mse[0] / 8 / total if total else None}
    strategies = {name: scalar_prediction_metrics([r['strategies'][name] for r in rows], target)
                  for name in rows[0]['strategies']}
    for name, metrics in strategies.items():
        metrics['by_observed_length'] = {b: scalar_prediction_metrics(
            [rows[i]['strategies'][name] for i in indices], [target[i] for i in indices]) if indices else None
            for b, indices in length_indices.items()}
    def future_band(value):
        return '0' if value == 0 else '1-3' if value <= 3 else '4-7' if value <= 7 else '8-15' if value <= 15 else '>=16'
    cross = {b: {f: 0 for f in ('0', '1-3', '4-7', '8-15', '>=16')} for b in LENGTH_BANDS}
    for r in rows:
        cross[band(r['observed_reposts'])][future_band(r['target_popularity'])] += 1
    return {'performance': performance, 'sensitivity_and_attention': signals, 'per_time_reconstruction': per_time,
            'prior_strategies': strategies, 'length_future_cross_counts': cross,
            'actually_changed_future_samples': {name: sum(r[name] for r in rows)
                for name in ('future_shuffle_changed', 'future_zero_changed')}}


def full_diagnostics(args, config, sidecar, report):
    import torch
    from types import SimpleNamespace
    from data_processing.future_labels import FutureLabelIndex
    from data_processing.image_preprocessing import IMAGE_METADATA, read_image_preprocessing
    from training.engine import (build_model, dataset, loader, load_training_checkpoint,
                                 prepare_inputs, seed_all)
    from training.metrics import scalar_prediction_metrics
    from model.objectives import prediction_terms
    protected = ['model', 'training', 'data_processing', 'gen_emb.py', 'tools/train_trends.py']
    diff = subprocess.run(['git', 'diff', BASE_COMMIT, '--', *protected], cwd=ROOT,
                          capture_output=True, text=True, check=True).stdout
    require(not diff, 'Protected model/training/preprocessing differs from bcd6da2')
    saved = load_training_checkpoint(args.run_dir / 'best.pth', torch.device('cpu'))
    check_checkpoint(saved, config)
    paths = {'global': args.global_cache, 'follower': args.follower_cache, 'target': args.target_cache,
             'graph_valid': ROOT / 'data' / args.graph_data / 'valid_t10800_s100.pkl',
             'image_preprocessing': ROOT / 'data' / args.graph_data / IMAGE_METADATA}
    actual = {k: fingerprint(p) for k, p in paths.items()}
    check_identity(config['data_identity'], actual)
    report['verified_cache_files'] = {k: {'path': str(paths[k]), **v} for k, v in actual.items()}
    report['unread_graph_splits'] = ['train', 'test']
    with args.target_cache.open('rb') as handle:
        index = FutureLabelIndex(pickle.load(handle), expected_source=config['source'], expected_config=config['task_config'])
    image = read_image_preprocessing(ROOT / 'data' / args.graph_data, index.source, index.config, 100)
    require(image is not None and image['image_mode'] == 'enabled', 'Require enabled-image metadata')
    device = torch.device(args.device)
    seed_all(7)
    mc = config['model_config']
    model = build_model('variational', index.config, device, future_ode_rtol=mc['rtol'], future_ode_atol=mc['atol'],
                        attribute_graph_direction=mc['attribute_graph_direction'], observed_otreg_strength=mc['observed_otreg_strength'])
    model.load_state_dict(saved['state_dict'], strict=True)
    model.eval()
    before = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    ds = dataset(SimpleNamespace(graph_data=args.graph_data, max_seq=100, image_mode='enabled',
                   follower_cache=args.follower_cache, global_cache=args.global_cache, target_cache=args.target_cache), index.config, 'valid')
    require(len(ds) == 3696, 'Unexpected validation coverage')
    report['lengths']['full_validation'] = length_summary(ds.base.rows)
    report['device'], report['torch'] = str(device), torch.__version__
    report['runtime_environment'] = runtime_environment(device)
    report['checkpoint_loaded'] = True
    report['raw_source_verification'] = 'source metadata only; raw file was not reread'
    cached, seen, predictions, replay_predictions, targets = [], [], [], [], []
    original_torch_msle_sum = 0.
    replay_parity, stage_max = True, {}
    baseline_started = time.perf_counter()
    with torch.no_grad(), FrozenModel(model, report, before), (args.output / 'baseline_predictions.jsonl').open('w', encoding='utf-8') as baseline_file:
        for step, batch in enumerate(loader(ds, 64), 1):
            if args.max_batches and step > args.max_batches:
                break
            report['progress'] = {'stage': 'baseline', 'batch': step, 'raw_cascade_ids': batch['raw_cascade_ids']}
            inputs = prepare_inputs(batch, 'variational', device)
            ids = batch['raw_cascade_ids']
            original, replay, noise, deltas, predict_seconds, decode_seconds = reference_baseline(model, inputs, ids, device)
            c, curve, valid = original['condition'], inputs['observed_curve'], inputs['observed_valid']
            baseline = original['popularity']
            values = baseline.cpu().tolist()
            true = batch['targets']['future_increment'].tolist()
            original_torch_msle_sum += float(prediction_terms(original, batch['targets'])['pop']) * len(ids)
            replay_parity = replay_parity and bool(torch.isclose(baseline, replay, atol=1e-6, rtol=1e-5).all())
            for name, delta in deltas.items():
                stage_max[name] = max(stage_max.get(name, 0), float(delta.max()))
            for i, cid in enumerate(ids):
                baseline_file.write(json.dumps({'raw_cascade_id': cid, 'batch': step,
                    'popularity': values[i], 'replayed_popularity': float(replay[i]),
                    'target_popularity': true[i], 'stage_max_abs_difference': {k: float(v[i]) for k, v in deltas.items()}},
                    ensure_ascii=False, allow_nan=False) + '\n')
            baseline_file.flush()
            cached.append({'ids': ids, 'c': c.cpu(), 'curve': curve.cpu(), 'valid': valid.cpu(),
                           'bins': batch['targets']['future_bin_counts'].cpu(),
                           'observed': torch.tensor([length_info(row)[0] for row in batch['follower_rows']], dtype=torch.int64),
                           'noise': noise.cpu(), 'baseline': baseline.cpu(), 'targets': true,
                           'baseline_decode_seconds': decode_seconds})
            report.setdefault('timing', {})['original_predict_seconds'] = report.get('timing', {}).get('original_predict_seconds', 0) + predict_seconds
            seen.extend(ids)
            predictions.extend(values)
            replay_predictions.extend(replay.cpu().tolist())
            targets.extend(true)
            print(f'BASELINE batch={step}/58 samples={len(seen)} elapsed={time.perf_counter()-baseline_started:.1f}s', flush=True)
        require(len(seen) == len(set(seen)), 'Duplicate validation ID')
        complete = len(seen) == len(ds)
        metrics = scalar_prediction_metrics(predictions, targets)
        report['baseline_check'] = baseline_check(original_torch_msle_sum, len(seen), metrics['log2']['msle'],
            scalar_prediction_metrics(replay_predictions, targets)['log2']['msle'], stage_max, replay_parity)
        dump(args.output / 'report.json', report)
        require(not complete or report['baseline_check']['passed'], 'BASELINE_MISMATCH: stop before interpreting interventions')
        require(replay_parity, 'REFERENCE_REPLAY_MISMATCH: same-c head replay differs from production predict')
        if args.baseline_only:
            report['status'] = 'BASELINE_ONLY' if complete else 'PARTIAL_BASELINE'
            report['progress'] = {'stage': 'baseline_only_finished', 'batches': len(cached), 'cascades': len(seen)}
            return
        rows = []
        with (args.output / 'per_sample.jsonl').open('w', encoding='utf-8') as handle:
            for step, cache in enumerate(cached, 1):
                report['progress'] = {'stage': 'interventions', 'batch': step, 'raw_cascade_ids': cache['ids']}
                result = cpu_tree(batch_diagnostics(model.head, cache, device))
                for name, seconds in result['decode_timing'].items():
                    timing = report.setdefault('timing', {}).setdefault('prior_strategy_decode_seconds', {})
                    timing[name] = timing.get(name, 0) + seconds
                for i, cid in enumerate(cache['ids']):
                    row = sample_tree({k: v for k, v in result.items() if k != 'decode_timing'}, i)
                    n = int(cache['observed'][i])
                    row.update(raw_cascade_id=cid, observed_reposts=n, observed_curve_points=int(cache['valid'][i].sum()),
                               target_popularity=cache['targets'][i], target_bins=cache['bins'][i].tolist(),
                               permutation_source_id=cache['ids'][row.pop('permutation')],
                               posterior_is_future_conditioned_diagnostic=True)
                    for name, version in row['variants'].items():
                        value, truth = version['popularity'], row['target_popularity']
                        require(value >= 0, 'Negative popularity')
                        version['msle'] = (math.log2(1 + value) - math.log2(1 + truth)) ** 2
                        version['mae'] = abs(value - truth)
                        base = row['variants'][name.split('/')[0] + '/base']['popularity']
                        version['paired_msle_change'] = version['msle'] - (math.log2(1 + base) - math.log2(1 + truth)) ** 2
                        version['paired_mae_change'] = version['mae'] - abs(base - truth)
                    handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                    rows.append(row)
                print(f'DIAGNOSTIC batch={step}/{len(cached)} samples={len(rows)}', flush=True)
        require([r['raw_cascade_id'] for r in rows] == seen, 'Diagnostic coverage/order mismatch')
        require(all(torch.equal(v.cpu(), before[k]) for k, v in model.state_dict().items()), 'Model state changed')
        require(all(p.grad is None for p in model.parameters()), 'Unexpected parameter gradients')
        report['model_state_unchanged'], report['optimizer_updates'] = True, 0
        report['results'] = aggregate(rows)
        report['diagnosed_cascades'] = len(rows)
        report['status'] = 'COMPLETE' if complete else 'PARTIAL_DIAGNOSTIC'
        report['progress'] = {'stage': 'finished', 'batches': len(cached), 'cascades': len(rows)}
        report['timing']['scope'] = 'CUDA synchronized decode/readout seconds; MC strategies share four draws. Excludes loading, prior context, aggregation and JSON; do not sum reused strategy costs.'
        report.setdefault('timing', {})['baseline_and_chain_wall_seconds'] = time.perf_counter() - baseline_started


def write_summary(output, report):
    lines = ['# VNOIP链路只读诊断', '', f"状态：{report['status']}。未训练、未更新优化器。", '',
             '2.1—2.6均为“待审读”；服务器回传后给出支持／不支持／证据不足及唯一下一步建议。', '',
             'p/q使用相同ID噪声作为受控耦合；q使用未来标签，仅为诊断，不是可部署预测。',
             'c打乱仅作用于读出；trend置零与feature置零分开。所有误差对照原始标签。', '',
             '证据边界：单权重、一次固定批内排列、4次MC；稀疏长度组和非因果相关不能独立证实假设。', '']
    if 'baseline_check' in report:
        lines += ['基线校验：`' + json.dumps(report['baseline_check'], ensure_ascii=False) + '`', '']
    if 'results' in report:
        lines += ['| 先验评价策略 | 验证MSLE | raw MAE |', '|---|---:|---:|']
        for name, metrics in report['results']['prior_strategies'].items():
            lines.append(f"| {name} | {metrics['log2']['msle']:.9f} | {metrics['raw']['mae']:.6f} |")
        lines += ['', '逐时点p/q MSE、长度分层、attention与变化量见report.json；逐样本证据见per_sample.jsonl。']
    if 'error' in report:
        lines += ['', '失败信息：`' + report['error'] + '`。不能将此次输出视为完成诊断。']
    (output / 'summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--graph-data', default='twitter_A_images')
    parser.add_argument('--global-cache', type=Path, default=Path('data/twitter_A_images/global_10800.pkl'))
    parser.add_argument('--follower-cache', type=Path, default=Path('data/twitter/follower_to10800_l6_v1.pkl'))
    parser.add_argument('--target-cache', type=Path, default=Path('data/twitter_A_no_images/future_to10800_tp86400_k7_v1.pkl'))
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--phase', choices=('lengths', 'full'), default='full')
    parser.add_argument('--max-batches', type=int)
    parser.add_argument('--baseline-only', action='store_true', help='Save production predictions and replay trace; no interventions')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.max_batches is not None and (args.max_batches < 1 or args.phase != 'full'):
        parser.error('--max-batches requires positive count and phase full')
    if args.baseline_only and args.phase != 'full':
        parser.error('--baseline-only requires phase full')
    require(Path.cwd().resolve() == ROOT, 'Run from the repository root')
    args.run_dir = args.run_dir.resolve()
    args.output = fresh_output(args.output, args.run_dir)
    report = {'schema': 'vnoip_chain_diagnostics_v1', 'status': 'RUNNING', 'phase': args.phase,
              'training': False, 'optimizer_updates': 0, 'split': 'valid', 'mc_samples': 4,
              'seed': 7, 'batch_size': 64, 'max_batches': args.max_batches,
              'baseline_only': args.baseline_only,
              'hypotheses': {f'2.{i}': '待审读' for i in range(1, 7)},
              'next_recommendation': None, 'comparison_noise': 'same ID epsilon for p/q and paired interventions',
              'readout_only_c_intervention': True, 'posterior_not_deployable': True}
    try:
        config = json.loads((args.run_dir / 'run_config.json').read_text(encoding='utf-8-sig'))
        check_config(config)
        report['inputs'] = {name: {'path': str(args.run_dir / name), **fingerprint(args.run_dir / name)}
                            for name in ('best.pth', 'run_config.json')}
        report['commit'] = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
        report['source_run_commit'] = config['commit']
        report['task_config'], report['model_config'] = config['task_config'], config['model_config']
        check_identity(config['data_identity'], {'follower': fingerprint(args.follower_cache)})
        with args.follower_cache.open('rb') as handle:
            sidecar = pickle.load(handle)
        from data_processing.follower_bins import SCHEMA_VERSION
        require(sidecar['schema_version'] == SCHEMA_VERSION and sidecar['config']['observation_seconds'] == 10800,
                'Unexpected follower sidecar schema/time')
        require(all(sidecar['source'][k] == config['source'][k] for k in ('sha256', 'bytes')),
                'Follower/raw source metadata mismatch')
        report['follower_source_metadata'] = sidecar['source']
        report['lengths'] = {'all_sidecar': length_summary(sidecar['records'].values())}
        if args.phase == 'lengths':
            report['status'] = 'LENGTHS_ONLY'
            report['checkpoint_loaded'] = False
            report['verified_cache_files'] = {'follower': fingerprint(args.follower_cache)}
        else:
            full_diagnostics(args, config, sidecar, report)
    except Exception as error:
        report['status'], report['error'] = 'FAILED', f'{type(error).__name__}: {error}'
        if hasattr(error, 'diagnostics'):
            report['numerical_diagnostics'] = error.diagnostics
        dump(args.output / 'report.json', report)
        write_summary(args.output, report)
        raise
    dump(args.output / 'report.json', report)
    write_summary(args.output, report)
    print(json.dumps({'status': report['status'], 'output': str(args.output)}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
