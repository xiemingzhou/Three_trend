"""Extract frozen Twitter A p/q features; never optimize the source model."""
import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
BASE = 'bcd6da287159dd16e0d8ebdb2b1d0b9a65d28ddc'
EXPECTED_MSLE = 0.8581547551340871
CHECKPOINT_SHA = 'e22ece0cb9ab8fa35f68c7f707b09eab46370b459ee0492fbcba6c8d1e4463aa'
SHAPES = {'c': (64,), 'observed_context': (68,), 'target': (), 'observed_length': (),
          'p_readout': (), 'q_readout': ()}
for _path in ('p', 'q'):
    SHAPES.update({f'{_path}_mu': (64,), f'{_path}_scale': (64,), f'{_path}_log': (8,),
                   f'{_path}_seq': (8,), f'{_path}_h': (8, 64), f'{_path}_summary': (392,)})


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fingerprint(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return {'sha256': digest.hexdigest(), 'bytes': Path(path).stat().st_size}


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def fresh_directory(path, forbidden=()):
    path = Path(path).resolve()
    for source in forbidden:
        source = Path(source).resolve()
        require(path != source and source not in path.parents, 'Output overlaps an input directory')
    require(not path.exists(), 'Use a new output directory')
    path.mkdir(parents=True, exist_ok=False)
    return path


def feature_specs():
    specs = {'c_only': ('c',)}
    for path in ('p', 'q'):
        for kind, block in (('raw', f'{path}_log'), ('seq', f'{path}_seq'), ('latent', f'{path}_latent')):
            specs[f'{path}_{kind}_only'] = (block,)
            specs[f'c_{path}_{kind}'] = ('c', block)
    specs['pq_all'] = ('p_log', 'p_seq', 'p_latent', 'q_log', 'q_seq', 'q_latent')
    specs['c_observed'] = ('c', 'observed_context')
    dimensions = {'c': 64, 'observed_context': 68, 'p_log': 8, 'q_log': 8,
                  'p_seq': 8, 'q_seq': 8, 'p_latent': 640, 'q_latent': 640}
    return {name: {'blocks': list(blocks), 'dimension': sum(dimensions[b] for b in blocks),
                   'oracle': any(b.startswith('q_') for b in blocks),
                   'deployment_eligible': not any(b.startswith('q_') for b in blocks)}
            for name, blocks in specs.items()}


def feature_matrix(arrays, name):
    specification = feature_specs()[name]
    parts = []
    for block in specification['blocks']:
        if block.endswith('_latent'):
            prefix = block[0]
            parts.append(np.concatenate([arrays[f'{prefix}_mu'], arrays[f'{prefix}_scale'],
                                         arrays[f'{prefix}_h'].reshape(len(arrays['target']), 512)], axis=1))
        else:
            parts.append(arrays[block])
    result = np.concatenate(parts, axis=1)
    require(result.shape == (len(arrays['target']), specification['dimension']), 'Wrong feature matrix shape')
    return result


def latent_summary(mu, scale, trajectory):
    return np.concatenate([mu, scale, trajectory[:, 0], trajectory[:, -1], trajectory.mean(1),
                           trajectory[:, -1] - trajectory[:, 0], np.linalg.norm(trajectory, axis=2)], axis=1)


def size_bin(y):
    y = np.asarray(y)
    return np.select([y == 0, y <= 3, y <= 7, y <= 15, y <= 63], [0, 1, 2, 3, 4], default=5).astype(np.int64)


def validate_arrays(arrays, expected_count=None):
    ids = arrays['raw_cascade_id']
    n = len(ids)
    require(ids.ndim == 1 and ids.dtype.kind == 'U' and len(set(ids.tolist())) == n, 'IDs must be unique exact strings')
    require(n > 0 and (expected_count is None or n == expected_count), 'Wrong split coverage')
    for key, shape in SHAPES.items():
        value = arrays[key]
        require(value.shape == (n, *shape) and value.dtype.kind in 'ifu'
                and np.isfinite(value).all(), f'Invalid feature array: {key}')
    for key in ('target', 'observed_length'):
        require((arrays[key] >= 0).all() and np.equal(arrays[key], np.rint(arrays[key])).all(), f'Invalid integer {key}')
    for path in ('p', 'q'):
        require((arrays[path + '_scale'] > 0).all(), 'Nonpositive distribution scale')
        require(np.allclose(arrays[path + '_summary'], latent_summary(arrays[path + '_mu'], arrays[path + '_scale'],
                arrays[path + '_h']), atol=1e-6, rtol=1e-5), 'Latent summary mismatch')
    require((arrays['p_readout'] >= 0).all() and (arrays['q_readout'] >= 0).all(), 'Negative reference prediction')


def validate_folds(ids, target, assignment):
    require(len(ids) == len(target) == len(assignment), 'Fold coverage mismatch')
    require(set(assignment.tolist()) == set(range(5)), 'Need exactly five folds')
    groups = {}
    for group, fold in zip(ids.tolist(), assignment.tolist()):
        require(group not in groups or groups[group] == fold, 'Group crossed folds')
        groups[group] = fold
    labels = size_bin(target)
    for label in range(6):
        require(len(set(ids[labels == label].tolist())) >= 5, f'Stratum {label} has fewer than five groups')


def make_folds(ids, target):
    from sklearn.model_selection import StratifiedGroupKFold
    labels = size_bin(target)
    for label in range(6):
        require(len(set(ids[labels == label].tolist())) >= 5, f'Stratum {label} has fewer than five groups')
    assignment = np.full(len(ids), -1, dtype=np.int64)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=7)
    for fold, (train, held) in enumerate(splitter.split(np.zeros((len(ids), 1)), labels, ids)):
        require(not set(ids[train]) & set(ids[held]), 'Group overlap')
        require((assignment[held] == -1).all(), 'Repeated held-out row')
        assignment[held] = fold
    validate_folds(ids, target, assignment)
    return {'schema': 'vnoip_probe_folds_v1', 'seed': 7, 'method': 'StratifiedGroupKFold',
            'strata': ['0', '1-3', '4-7', '8-15', '16-63', '>=64'],
            'raw_cascade_id': ids.tolist(), 'fold': assignment.tolist(),
            'fold_counts': {str(f): np.bincount(labels[assignment == f], minlength=6).tolist() for f in range(5)}}


def check_source(saved, config):
    require(config['commit'] == BASE and saved['commit'] == BASE, 'Unexpected source commit')
    for key in ('route', 'model_config', 'task_config', 'source', 'data_identity', 'training_config', 'training_protocol', 'objective_weights'):
        require(saved[key] == config[key], f'Checkpoint/config mismatch: {key}')
    require(saved['checkpoint_kind'] == 'epoch_training' and saved['epoch'] == saved['best_epoch'] == 6, 'Need epoch6 best')
    require(abs(saved['best_pop'] - EXPECTED_MSLE) < 1e-12, 'Unexpected checkpoint selection value')
    task, model, training = config['task_config'], config['model_config'], config['training_config']
    require((task['observation_seconds'], task['prediction_seconds'], task['future_bins']) == (10800, 86400, 7), 'Wrong task')
    require((training['seed'], training['batch_size'], training['max_seq']) == (7, 64, 100), 'Wrong source training settings')
    require(config['image_mode'] == 'enabled' and model['include_follower']
            and model['attribute_graph_direction'] == 'bidirectional' and model['observed_otreg_strength'] == .1
            and config['training_protocol']['name'] == 'vnoip_cosine', 'Wrong model/protocol')


def array_features(model, batch, device):
    import torch
    from training.engine import prepare_inputs, fixed_prior_noise
    inputs = prepare_inputs(batch, 'variational', device)
    ids = batch['raw_cascade_ids']
    noise = fixed_prior_noise(ids, 64, 7, device, dtype=next(model.parameters()).dtype)
    # Production entrypoint encodes exactly once; its returned context is reused.
    original = model.predict(**inputs, noise=noise)
    c = original['condition']
    observed = torch.tensor([len(r['observed_positions_seconds']) - 1 for r in batch['follower_rows']],
                            dtype=torch.int64, device=device)
    bins = batch['targets']['future_bin_counts'].to(device)
    out = model.head.variational_terms(c, inputs['observed_curve'], inputs['observed_valid'], bins,
        observed_reposts=observed, prior_noise=noise, posterior_noise=noise)
    torch.testing.assert_close(out['prior_path']['log_cumulative'], original['log_cumulative'], atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(out['prior_path']['latent_trajectory'], original['latent_trajectory'], atol=1e-6, rtol=1e-5)
    def cpu(value):
        return value.detach().cpu().numpy().copy()
    observed_scalars = c.new_tensor([[int(inputs['observed_valid'][i].sum()), math.log2(1 + int(observed[i])),
        max((t for position, t in row['observed_positions_seconds'] if position != 0), default=0) / 10800]
        for i, row in enumerate(batch['follower_rows'])])
    context = torch.cat([observed_scalars, original['h_obs'], torch.log1p(original['interval_integrals'])], dim=1)
    result = {'raw_cascade_id': np.asarray(ids, dtype=str), 'c': cpu(c), 'observed_context': cpu(context),
              'target': batch['targets']['future_increment'].cpu().numpy().copy(),
              'observed_length': cpu(observed), 'p_readout': cpu(original['popularity']), 'q_readout': cpu(out['popularity'])}
    for prefix, distribution, path in (('p', 'prior', out['prior_path']), ('q', 'posterior', out['posterior_path'])):
        result[prefix + '_mu'] = cpu(out[distribution + '_mu'])
        result[prefix + '_scale'] = cpu(out[distribution + '_scale'])
        result[prefix + '_log'] = cpu(path['log_cumulative'])
        result[prefix + '_seq'] = cpu(model.head.seq_feature(path['log_cumulative']))
        result[prefix + '_h'] = cpu(path['latent_trajectory'])
        result[prefix + '_summary'] = latent_summary(result[prefix + '_mu'], result[prefix + '_scale'], result[prefix + '_h'])
    validate_arrays(result)
    from model.objectives import prediction_terms
    return result, float(prediction_terms(original, batch['targets'])['pop'])


def extract(args, report):
    import torch
    from types import SimpleNamespace
    from data_processing.future_labels import FutureLabelIndex
    from data_processing.image_preprocessing import IMAGE_METADATA, read_image_preprocessing
    from training.engine import build_model, load_training_checkpoint, dataset, loader, seed_all
    from importlib.metadata import version
    config = json.loads((args.run_dir / 'run_config.json').read_text(encoding='utf-8-sig'))
    checkpoint = args.run_dir / 'best.pth'
    source_sha = fingerprint(checkpoint)
    require(source_sha['sha256'] == CHECKPOINT_SHA, 'Unexpected best.pth SHA256')
    saved = load_training_checkpoint(checkpoint, torch.device('cpu'))
    check_source(saved, config)
    protected = ['model', 'training', 'data_processing', 'gen_emb.py', 'tools/train_trends.py']
    require(not subprocess.check_output(['git', 'diff', BASE, '--', *protected], cwd=ROOT, text=True), 'Protected source changed')
    paths = {'global': args.global_cache, 'follower': args.follower_cache, 'target': args.target_cache,
             'image_preprocessing': ROOT / 'data' / args.graph_data / IMAGE_METADATA}
    paths.update({f'graph_{s}': ROOT / 'data' / args.graph_data / f'{s}_t10800_s100.pkl' for s in ('train', 'valid')})
    actual = {k: fingerprint(v) for k, v in paths.items()}
    for key, value in actual.items():
        require(config['data_identity'][key] == value, f'Cache fingerprint mismatch: {key}')
    with args.target_cache.open('rb') as handle:
        index = FutureLabelIndex(pickle.load(handle), expected_source=config['source'], expected_config=config['task_config'])
    image = read_image_preprocessing(ROOT / 'data' / args.graph_data, index.source, index.config, 100)
    require(image and image['image_mode'] == 'enabled', 'Expected enabled images')
    seed_all(7)
    device = torch.device(args.device)
    mc = config['model_config']
    model = build_model('variational', index.config, device, future_ode_rtol=mc['rtol'], future_ode_atol=mc['atol'],
                        attribute_graph_direction=mc['attribute_graph_direction'], observed_otreg_strength=mc['observed_otreg_strength'])
    model.load_state_dict(saved['state_dict'], strict=True)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    before = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    report.update(checkpoint={'path': str(checkpoint), **source_sha}, run_config=fingerprint(args.run_dir / 'run_config.json'),
        source_commit=BASE, extractor_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        data_identity=actual, source_metadata=config['source'], task_config=index.config,
        cache_paths={k: str(v.resolve()) for k, v in paths.items()},
        raw_source_verification='metadata only; raw datasets.pkl not reread',
        test_read=False, seed=7, batch_size=64, device=str(device), torch=torch.__version__,
        test_scope='shared sidecars/global contain split metadata; no test graph/dataset/features/metrics',
        package_versions={k: version(k) for k in ('numpy', 'scikit-learn', 'torch', 'torchdiffeq', 'torch-geometric')},
        gpu_name=torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
        feature_sets=feature_specs(), array_shapes={k: list(v) for k, v in SHAPES.items()},
        column_definitions={'latent': 'mu[0:64],scale[64:128],h[128:640] time-major; times=3,6,...,24h',
            'summary': 'mu,scale,h_first,h_last,h_mean,last-first (64 each),8 point L2 norms',
            'observed_context': 'curve_points,log2(1+n_obs),last_repost_seconds/10800,h_obs64,log1p(integral)1'},
        common_epsilon='training.engine.fixed_prior_noise, seed7, sample_index0; same epsilon for p/q',
        fold_plan={'method': 'StratifiedGroupKFold', 'n_splits': 5, 'seed': 7}, files={})
    report['runtime_environment'] = {'cuda': torch.version.cuda, 'cudnn': torch.backends.cudnn.version(),
        'float32_matmul_precision': torch.get_float32_matmul_precision(),
        'matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
        'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32,
        'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(), 'threads': torch.get_num_threads(),
        'environment': {key: os.environ.get(key) for key in ('CUDA_VISIBLE_DEVICES', 'CUDA_DEVICE_ORDER',
            'CUBLAS_WORKSPACE_CONFIG', 'NVIDIA_TF32_OVERRIDE', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')}}
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    split_ids = {}
    try:
        with torch.no_grad():
            for split, expected in (('valid', 3696), ('train', 17248)):
                ds = dataset(SimpleNamespace(graph_data=args.graph_data, max_seq=100, image_mode='enabled',
                    follower_cache=args.follower_cache, global_cache=args.global_cache, target_cache=args.target_cache), index.config, split)
                require(len(ds) == expected, f'Wrong {split} dataset size')
                pieces, msle_sum, count, repeat_max = [], 0., 0, 0.
                for step, batch in enumerate(loader(ds, 64), 1):
                    if args.smoke and step > 2:
                        break
                    report['progress'] = {'split': split, 'batch': step, 'samples': count,
                                          'raw_cascade_ids': batch['raw_cascade_ids']}
                    arrays, loss = array_features(model, batch, device)
                    if step <= 2:
                        repeated, _ = array_features(model, batch, device)
                        for key in arrays:
                            if arrays[key].dtype.kind == 'U':
                                require(np.array_equal(arrays[key], repeated[key]), 'Repeated ID mismatch')
                            else:
                                np.testing.assert_allclose(arrays[key], repeated[key], atol=1e-6, rtol=1e-5)
                                repeat_max = max(repeat_max, float(np.max(np.abs(arrays[key] - repeated[key]))))
                    pieces.append(arrays)
                    count += len(arrays['target'])
                    msle_sum += loss * len(arrays['target'])
                    print(f'EXTRACT {split} batch={step} samples={count}/{expected}', flush=True)
                combined = {key: np.concatenate([piece[key] for piece in pieces]) for key in pieces[0]}
                validate_arrays(combined, None if args.smoke else expected)
                split_ids[split] = set(combined['raw_cascade_id'].tolist())
                path = args.output / f'{split}_features.npz'
                np.savez_compressed(path, **combined)
                report['files'][split] = {'name': path.name, **fingerprint(path), 'count': count, 'repeat_max_abs': repeat_max}
                if split == 'valid':
                    difference = abs(msle_sum / count - EXPECTED_MSLE)
                    report['baseline'] = {'expected': EXPECTED_MSLE, 'actual': msle_sum / count, 'atol': 1e-6,
                                          'difference': difference, 'passed': difference <= 1e-6 if not args.smoke else None}
                    require(args.smoke or difference <= 1e-6, 'BASELINE_MISMATCH')
                if split == 'train' and not args.smoke:
                    folds = make_folds(combined['raw_cascade_id'], combined['target'])
                    write_json(args.output / 'folds.json', folds)
                    report['folds'] = {'name': 'folds.json', **fingerprint(args.output / 'folds.json')}
                del ds, pieces, combined
                gc.collect()
            require(not split_ids['train'] & split_ids['valid'], 'Train/valid ID overlap')
    finally:
        report['checkpoint_sha_unchanged'] = fingerprint(checkpoint) == source_sha
        report['model_state_unchanged'] = all(torch.equal(v.detach().cpu(), before[k]) for k, v in model.state_dict().items())
        report['parameter_gradients_absent'] = all(p.grad is None and not p.requires_grad for p in model.parameters())
        require(report['checkpoint_sha_unchanged'] and report['model_state_unchanged'] and report['parameter_gradients_absent'], 'Frozen-model integrity failed')
        if device.type == 'cuda':
            report['peak_cuda_allocated_bytes'] = torch.cuda.max_memory_allocated(device)
    report['status'] = 'PARTIAL_FEATURES' if args.smoke else 'FEATURES_COMPLETE'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--graph-data', default='twitter_A_images')
    parser.add_argument('--global-cache', type=Path, default=Path('data/twitter_A_images/global_10800.pkl'))
    parser.add_argument('--follower-cache', type=Path, default=Path('data/twitter/follower_to10800_l6_v1.pkl'))
    parser.add_argument('--target-cache', type=Path, default=Path('data/twitter_A_no_images/future_to10800_tp86400_k7_v1.pkl'))
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--smoke', action='store_true', help='Two batches per split; not eligible for fitting')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    require(Path.cwd().resolve() == ROOT, 'Run from this worktree root')
    args.run_dir = args.run_dir.resolve()
    args.output = fresh_directory(args.output, (args.run_dir, ROOT / 'data'))
    report = {'schema': 'vnoip_probe_features_v1', 'status': 'RUNNING', 'main_model_training': False, 'optimizer_updates': 0}
    started = time.perf_counter()
    try:
        extract(args, report)
    except Exception as error:
        report['status'], report['error'] = 'FAILED', f'{type(error).__name__}: {error}'
        if hasattr(error, 'diagnostics'):
            report['numerical_diagnostics'] = error.diagnostics
        raise
    finally:
        report['wall_seconds'] = time.perf_counter() - started
        write_json(args.output / 'feature_manifest.json', report)
    print(json.dumps({'status': report['status'], 'output': str(args.output)}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
