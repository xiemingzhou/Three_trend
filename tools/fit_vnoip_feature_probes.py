"""CPU-only probes on immutable arrays. Never import or load the source model."""
import argparse
import itertools
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.extract_vnoip_probe_features import (BASE, CHECKPOINT_SHA, feature_matrix, feature_specs,
    fingerprint, fresh_directory, require, validate_arrays, validate_folds, write_json)
from training.metrics import scalar_prediction_metrics

ALPHAS = (.001, .01, .1, 1., 10., 100., 1000.)
MLP_GRID = tuple({'width': width, 'lr': lr} for width in (32, 64) for lr in (.001, .003))
TARGETS = ('raw', 'log1p')
BOOTSTRAPS = 1000


def scaler_fit(x):
    mean, scale = x.mean(0), x.std(0)
    constant = np.ptp(x, axis=0) == 0
    mean[constant], scale[constant] = x[0, constant], 1.
    scale[scale == 0] = 1.
    return mean, scale


def transformed_target(y, mode):
    require(mode in TARGETS, 'Unknown target mode')
    return y.astype(np.float64) if mode == 'raw' else np.log1p(y.astype(np.float64))


def inverse_target(z, mode):
    z = np.maximum(np.asarray(z, dtype=np.float64), 0)
    with np.errstate(over='ignore', invalid='ignore'):
        result = z if mode == 'raw' else np.expm1(z)
    require(np.isfinite(result).all(), 'Prediction overflow/nonfinite')
    return result


def metrics(prediction, target):
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        m = scalar_prediction_metrics(np.asarray(prediction), np.asarray(target))
    result = {'msle': m['log2']['msle'], 'mae': m['raw']['mae'], 'rmse': m['raw']['rmse'], 'r2': m['raw']['r2']}
    require(all(v is None or math.isfinite(v) for v in result.values()), 'Nonfinite probe metric')
    return result


def ridge_svd(x):
    # Called once per feature/fold; all alphas and both target transforms reuse it.
    center = x.mean(0)
    return (*np.linalg.svd(x - center, full_matrices=False), center)


def ridge_fit(x, y, alpha, decomposition=None):
    require(math.isfinite(alpha) and alpha > 0, 'Ridge alpha must be finite and positive')
    u, singular, vt, center = decomposition if decomposition is not None else ridge_svd(x)
    # Include an unpenalized intercept; x has fold-training zero mean.
    intercept = float(y.mean())
    coef = vt.T @ ((singular / (singular ** 2 + alpha)) * (u.T @ (y - intercept)))
    require(np.isfinite(coef).all(), 'Nonfinite ridge coefficient')
    return {'coef': coef, 'intercept': np.asarray(intercept - center @ coef)}


def artifact_predict(model, x, mode):
    z = (np.asarray(x, dtype=np.float64) - model['mean']) / model['scale']
    if 'coef' in model:
        output = z @ model['coef'] + model['intercept']
    else:
        z = z.astype(np.float32)
        output = np.maximum(z @ model['w1'].T + model['b1'], 0) @ model['w2'].T + model['b2']
        output = output.reshape(-1)
    return inverse_target(output, mode)


def mlp_fit(x, y, hp, *, validation=None, mode='raw', epochs=None):
    """Only this newly constructed probe has an optimizer; CPU process only."""
    import torch
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(7)
    model = torch.nn.Sequential(torch.nn.Linear(x.shape[1], hp['width']), torch.nn.ReLU(),
                                torch.nn.Linear(hp['width'], 1)).cpu()
    optimizer = torch.optim.Adam(model.parameters(), lr=hp['lr'], betas=(.9, .999), weight_decay=1e-4)
    features = torch.from_numpy(np.asarray(x, dtype=np.float32))
    labels = torch.from_numpy(np.asarray(y, dtype=np.float32))
    rng = np.random.default_rng(7)
    best, best_state, best_epoch, stale = math.inf, None, None, 0
    maximum = 100 if epochs is None else int(epochs)
    require(maximum >= 1, 'Invalid fixed epoch budget')
    if validation is not None:
        val_x = torch.from_numpy(np.asarray(validation[0], dtype=np.float32))
    for epoch in range(1, maximum + 1):
        model.train()
        order = rng.permutation(len(x))
        for start in range(0, len(x), 512):
            indices = order[start:start + 512]
            optimizer.zero_grad(set_to_none=True)
            loss = (model(features[indices]).reshape(-1) - labels[indices]).square().mean()
            require(bool(torch.isfinite(loss)), 'Nonfinite probe loss')
            loss.backward()
            require(all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters()), 'Nonfinite probe gradient')
            optimizer.step()
        model.eval()
        if validation is not None:
            with torch.no_grad():
                prediction = inverse_target(model(val_x).reshape(-1).numpy(), mode)
            score = metrics(prediction, validation[1])['msle']
            if score < best - 1e-5:
                best, best_epoch, stale = score, epoch, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
            if stale >= 10:
                break
    trained_epochs = epoch
    if validation is not None:
        require(best_state is not None, 'MLP produced no valid checkpoint')
        model.load_state_dict(best_state)
    else:
        best_epoch = maximum
    state = model.state_dict()
    artifact = {'w1': state['0.weight'].numpy().copy(), 'b1': state['0.bias'].numpy().copy(),
                'w2': state['2.weight'].numpy().copy(), 'b2': state['2.bias'].numpy().copy()}
    return artifact, {'best_epoch': best_epoch, 'trained_epochs': trained_epochs,
                      'hit_epoch_cap': validation is not None and trained_epochs == 100}


def candidate_records(kind, n):
    grid = [{'alpha': alpha} for alpha in ALPHAS] if kind == 'ridge' else [dict(v) for v in MLP_GRID]
    return [{'hyperparameters': hp, 'folds': [], 'errors': [], '_oof': np.full(n, np.nan)} for hp in grid]


def select_candidate(candidates):
    eligible = [c for c in candidates if len(c['folds']) == 5 and not c['errors'] and np.isfinite(c['_oof']).all()]
    require(bool(eligible), 'No candidate completed all five folds')
    for c in eligible:
        scores = [f['held_metrics']['msle'] for f in c['folds']]
        c['mean_msle'], c['std_msle'] = float(np.mean(scores)), float(np.std(scores, ddof=1))
    minimum = min(c['mean_msle'] for c in eligible)
    ties = [c for c in eligible if c['mean_msle'] <= minimum + 1e-8]
    return min(ties, key=lambda c: (-c['hyperparameters']['alpha'],) if 'alpha' in c['hyperparameters']
               else (c['hyperparameters']['width'], c['hyperparameters']['lr']))


def cv_feature(x, target, assignment, name, event_file):
    candidates = {mode: {kind: candidate_records(kind, len(target)) for kind in ('ridge', 'mlp')} for mode in TARGETS}
    for fold in range(5):
        fit, held = np.flatnonzero(assignment != fold), np.flatnonzero(assignment == fold)
        mean, scale = scaler_fit(x[fit])
        a, b = (x[fit] - mean) / scale, (x[held] - mean) / scale
        decomposition = ridge_svd(a)
        for mode in TARGETS:
            y = transformed_target(target[fit], mode)
            for kind, records in candidates[mode].items():
                for record in records:
                    if record['errors']:
                        continue  # Ineligible after a failed fold; failure remains in JSON.
                    started = time.perf_counter()
                    try:
                        if kind == 'ridge':
                            model = ridge_fit(a, y, record['hyperparameters']['alpha'], decomposition)
                            extra = {'best_epoch': None, 'hit_epoch_cap': False}
                        else:
                            model, extra = mlp_fit(a, y, record['hyperparameters'], validation=(b, target[held]), mode=mode)
                        model.update(mean=mean, scale=scale)
                        fit_prediction, held_prediction = artifact_predict(model, x[fit], mode), artifact_predict(model, x[held], mode)
                        record['_oof'][held] = held_prediction
                        record['folds'].append({'fold': fold, 'fit_count': len(fit), 'held_count': len(held),
                            'train_metrics': metrics(fit_prediction, target[fit]), 'held_metrics': metrics(held_prediction, target[held]),
                            'seconds': time.perf_counter() - started, **extra})
                    except Exception as error:
                        record['errors'].append({'fold': fold, 'error': f'{type(error).__name__}: {error}'})
                    event = {'feature': name, 'target': mode, 'probe': kind, 'fold': fold,
                             'hyperparameters': record['hyperparameters'], 'error': record['errors'][-1:]}
                    event_file.write(json.dumps(event, ensure_ascii=False) + '\n')
                    event_file.flush()
                    print('CV', name, mode, kind, 'fold', fold, record['hyperparameters'], 'FAILED' if record['errors'] else 'ok', flush=True)
        del decomposition, a, b
    return candidates


def metric_ci(pred, target, indices):
    error, log_error = pred - target, np.log2(1 + pred) - np.log2(1 + target)
    samples = {k: [] for k in ('msle', 'mae', 'rmse', 'r2')}
    for start in range(0, len(indices), 32):
        ix = indices[start:start + 32]
        mse = np.mean(error[ix] ** 2, axis=1)
        sums, sums2 = np.sum(target[ix], axis=1), np.sum(target[ix] ** 2, axis=1)
        variance = sums2 - sums ** 2 / ix.shape[1]
        r2 = np.full(len(ix), np.nan)
        np.divide(mse * ix.shape[1], variance, out=r2, where=variance > 0)
        r2 = np.where(variance > 0, 1 - r2, np.nan)
        for k, value in [('msle', np.mean(log_error[ix] ** 2, axis=1)), ('mae', np.mean(abs(error[ix]), axis=1)),
                         ('rmse', np.sqrt(mse)), ('r2', r2)]:
            require(np.isfinite(value).all() if k != 'r2' else np.isfinite(value[variance > 0]).all(), 'Bootstrap metric overflow')
            samples[k].extend(value.tolist())
    result = {}
    for key, values in samples.items():
        finite = np.asarray(values)[np.isfinite(values)]
        result[key] = {'ci95': np.percentile(finite, [2.5, 97.5]).tolist() if len(finite) else None,
                       'undefined_replicates': len(indices) - len(finite)}
    return result


def paired_comparison(a, b, target, indices):
    loss_a = (np.log2(1 + a) - np.log2(1 + target)) ** 2
    loss_b = (np.log2(1 + b) - np.log2(1 + target)) ** 2
    difference = loss_a - loss_b
    samples = np.concatenate([difference[ix].mean(1) for ix in np.array_split(indices, 32) if len(ix)])
    ci = np.percentile(samples, [2.5, 97.5]).tolist()
    delta = float(difference.mean())
    return {'delta_msle': delta, 'ci95': ci, 'relative_improvement': delta / float(loss_a.mean()) if loss_a.mean() else None,
            'effect_gt_0p005': delta > .005, 'positive_ci': ci[0] > 0,
            'increment_supported': delta > .005 and ci[0] > 0,
            'b_noninferior_to_a_margin_0p005': ci[0] >= -.005,
            'no_supported_gain_of_0p005': ci[1] <= .005}


def comparisons_for(predictions, target, indices):
    pairs = []
    for path in ('p', 'q'):
        for kind in ('raw', 'seq', 'latent'):
            pairs.extend([('c_only', f'c_{path}_{kind}'), ('c_only', f'{path}_{kind}_only')])
        for a, b in itertools.combinations(('raw', 'seq', 'latent'), 2):
            pairs.append((f'{path}_{a}_only', f'{path}_{b}_only'))
    pairs.extend((f'p_{kind}_only', f'q_{kind}_only') for kind in ('raw', 'seq', 'latent'))
    pairs.extend([('c_only', 'c_observed'), ('c_only', 'pq_all')])
    return {f'{a}_vs_{b}': paired_comparison(predictions[a], predictions[b], target, indices) for a, b in pairs}


def grouped_evaluation(prediction, target, observed, indices=None):
    groups = {'0': target == 0, '1-3': (target >= 1) & (target <= 3), '4-7': (target >= 4) & (target <= 7),
              '8-15': (target >= 8) & (target <= 15), '>=16': target >= 16, '>=64': target >= 64}
    result = {'all': {'n': len(target), 'metrics': metrics(prediction, target),
                      'bootstrap': metric_ci(prediction, target, indices) if indices is not None else None}, 'groups': {}}
    for number, (name, mask) in enumerate(groups.items()):
        n = int(mask.sum())
        bootstrap = np.random.default_rng(7 + number).integers(0, n, size=(BOOTSTRAPS, n), dtype=np.int32) if n and indices is not None else None
        result['groups'][name] = {'n': n, 'sparse': n < 20,
            'metrics': metrics(prediction[mask], target[mask]) if n else None,
            'bootstrap': metric_ci(prediction[mask], target[mask], bootstrap) if bootstrap is not None else None}
    bands = {'0-9': observed < 10, '10-29': (observed >= 10) & (observed < 30),
             '30-99': (observed >= 30) & (observed < 100), '100-299': (observed >= 100) & (observed < 300), '>=300': observed >= 300}
    result['by_observed_length'] = {name: {'n': int(mask.sum()), 'sparse': int(mask.sum()) < 20,
        'metrics': metrics(prediction[mask], target[mask]) if mask.any() else None} for name, mask in bands.items()}
    return result


def load_arrays(directory, record, expected):
    path = directory / record['name']
    require(fingerprint(path) == {k: record[k] for k in ('sha256', 'bytes')}, 'Feature file hash mismatch')
    with np.load(path, allow_pickle=False) as value:
        arrays = {key: value[key] for key in value.files}
    validate_arrays(arrays, expected)
    return arrays


def require_complete_selection(selection, errors):
    expected = {f'{mode}/{kind}/{name}' for mode in TARGETS for kind in ('ridge', 'mlp') for name in feature_specs()}
    require(set(selection) == expected and not errors, 'Some required probes failed; valid remains unopened')


def locked_validation(features, manifest, selection, errors, output, selection_sha):
    require_complete_selection(selection, errors)
    require(fingerprint(output / 'cv_selection.json') == selection_sha, 'Selection changed before valid')
    return load_arrays(features, manifest['files']['valid'], 3696)


def clean_candidate(record, target):
    result = {k: v for k, v in record.items() if k != '_oof'}
    if not record['errors'] and np.isfinite(record['_oof']).all():
        result['pooled_oof'] = metrics(record['_oof'], target)
        scores = [f['held_metrics']['msle'] for f in record['folds']]
        result.update(mean_msle=float(np.mean(scores)), std_msle=float(np.std(scores, ddof=1)))
    return result


def summary(output, report):
    lines = ['# 冻结VNOIP特征Probe', '', f"状态：{report['status']}。主模型未加载或训练；仅拟合独立probe。", '',
             '主口径raw，log1p为辅助。q及p+q为真实future条件下的oracle表示，不可部署。',
             '单checkpoint、单seed；bootstrap不包含训练不确定性，也未作多重比较校正。valid已参与原模型选模。',
             '结论待回传审读；不自动改变模型或挑选valid最好的目标口径／probe。', '']
    if report.get('models') and any('valid' in v for v in report['models'].values()):
        lines.extend(['| 特征 | 目标 | Probe | CV MSLE | valid MSLE | Δ vs c-only |', '|---|---|---|---:|---:|---:|'])
        for value in report['models'].values():
            if 'valid' in value:
                delta = value.get('delta_vs_c_only', {}).get('delta_msle')
                delta_text = f'{delta:.6f}' if delta is not None else '未完成'
                lines.append(f"| {value['feature']} | {value['target_mode']} | {value['probe']} | {value['cv_mean_msle']:.6f} | {value['valid']['all']['metrics']['msle']:.6f} | {delta_text} |")
    if report.get('errors'):
        lines += ['', '缺失／失败项目：', *['- ' + value for value in report['errors']]]
    lines += ['', '规则字段：comparisons按target/probe分别保存；delta=MSLE(A)-MSLE(B)，正值表示B改善。',
              'trend接近c不等于有增量；阴性结果只约束本表示和probe容量，不能直接归因ODE/CurveEncoder。']
    (output / 'probe_summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def fit_all(args, report):
    from threadpoolctl import threadpool_limits
    from importlib.metadata import version
    manifest_path = args.features / 'feature_manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    require(manifest['schema'] == 'vnoip_probe_features_v1' and manifest['status'] == 'FEATURES_COMPLETE', 'Need complete frozen features')
    require(manifest['source_commit'] == BASE and manifest['checkpoint']['sha256'] == CHECKPOINT_SHA, 'Wrong source identity')
    require(manifest['baseline']['passed'] and manifest['baseline']['difference'] <= 1e-6, 'Source baseline did not pass')
    require(all(manifest[k] for k in ('checkpoint_sha_unchanged', 'model_state_unchanged', 'parameter_gradients_absent')), 'Frozen source integrity failed')
    require(manifest['feature_sets'] == feature_specs(), 'Feature specification differs')
    report.update(feature_manifest=fingerprint(manifest_path), source_checkpoint=manifest['checkpoint'],
                  scope='single checkpoint, seed7; validation-only final comparison; no test',
                  grid={'ridge_alpha': list(ALPHAS), 'mlp': list(MLP_GRID)},
                  bootstrap={'replicates': BOOTSTRAPS, 'seed': 7, 'paired': True, 'multiple_testing_corrected': False},
                  primary_target='raw', source_main_model_loaded=False, source_optimizer_created=False)
    report['protocol'] = {'folds': 5, 'fold_seed': 7, 'probe_seed': 7, 'ridge_solver': 'centered SVD',
        'ridge_intercept': True, 'mlp_hidden_layers': 1, 'activation': 'ReLU', 'dropout': 0,
        'optimizer': 'probe-only CPU Adam', 'betas': [.9, .999], 'weight_decay': 1e-4,
        'batch_size': 512, 'max_epochs': 100, 'patience': 10, 'min_delta': 1e-5,
        'selection_metric': 'unweighted mean of five held-fold log2 MSLE',
        'refit_epoch_rule': 'median of five best epochs; no early stopping',
        'prediction_rule': 'raw=max(z,0); log1p=expm1(max(z,0))',
        'input_standardization': 'fit each fold-train; full-train for refit; constants map to zero'}
    report['package_versions'] = {k: version(k) for k in ('numpy', 'torch', 'scikit-learn', 'threadpoolctl')}
    train = load_arrays(args.features, manifest['files']['train'], 17248)
    fold_path = args.features / manifest['folds']['name']
    require(fingerprint(fold_path) == {k: manifest['folds'][k] for k in ('sha256', 'bytes')}, 'Fold file hash mismatch')
    folds = json.loads(fold_path.read_text(encoding='utf-8'))
    require(folds['seed'] == 7 and folds['method'] == 'StratifiedGroupKFold' and folds['raw_cascade_id'] == train['raw_cascade_id'].tolist(), 'Wrong fold/ID order')
    assignment = np.asarray(folds['fold'], dtype=np.int64)
    validate_folds(train['raw_cascade_id'], train['target'], assignment)
    report['folds'] = fingerprint(fold_path)
    report.update(candidates={}, models={}, errors=[], hypotheses={
        'readout_underuses_readable_signal': '待审读', 'weak_or_redundant_features': '待审读',
        'oracle_q_stronger_than_p': '待审读', 'representation_vs_probe_capacity_unclear': '待审读'}, next_recommendation=None)
    selection = {}
    (args.output / 'models').mkdir()
    with threadpool_limits(limits=4), (args.output / 'cv_events.jsonl').open('w', encoding='utf-8') as event_file:
        for name in feature_specs():
            x = feature_matrix(train, name).astype(np.float64)
            target = train['target'].astype(np.float64)
            print('FEATURE', name, x.shape, flush=True)
            try:
                candidates = cv_feature(x, target, assignment, name, event_file)
                mean, scale = scaler_fit(x)
                standardized = (x - mean) / scale
                decomposition = ridge_svd(standardized)
            except Exception as error:
                report['errors'].append(f'{name}: {type(error).__name__}: {error}')
                continue
            for mode in TARGETS:
                for kind in ('ridge', 'mlp'):
                    key = f'{mode}/{kind}/{name}'
                    report['candidates'][key] = [clean_candidate(c, target) for c in candidates[mode][kind]]
                    try:
                        chosen = select_candidate(candidates[mode][kind])
                        hp = chosen['hyperparameters']
                        y = transformed_target(target, mode)
                        epochs = int(np.median([f['best_epoch'] for f in chosen['folds']])) if kind == 'mlp' else None
                        if kind == 'ridge':
                            model = ridge_fit(standardized, y, hp['alpha'], decomposition)
                        else:
                            model, _ = mlp_fit(standardized, y, hp, mode=mode, epochs=epochs)
                        model.update(mean=mean, scale=scale)
                        path = args.output / 'models' / f'{mode}_{kind}_{name}.npz'
                        np.savez_compressed(path, **model)
                        item = {'feature': name, 'target_mode': mode, 'probe': kind, 'hyperparameters': hp,
                                'refit_epochs': epochs, 'cv_mean_msle': chosen['mean_msle'], 'cv_std_msle': chosen['std_msle'],
                                'cv_hit_epoch_cap': any(f['hit_epoch_cap'] for f in chosen['folds']),
                                'oracle': feature_specs()[name]['oracle'], 'deployment_eligible': feature_specs()[name]['deployment_eligible'],
                                'model_file': {'name': str(path.relative_to(args.output)), **fingerprint(path)}}
                        selection[key] = dict(item)
                        item['train'] = grouped_evaluation(artifact_predict(model, x, mode), target, train['observed_length'])
                        report['models'][key] = item
                    except Exception as error:
                        report['errors'].append(f'{key}: {type(error).__name__}: {error}')
            del x, standardized, decomposition
            write_json(args.output / 'probe_results.json', report)
        # Immutable decision record is written BEFORE any valid feature/label file is opened.
        write_json(args.output / 'cv_selection.json', {'seed': 7, 'folds': report['folds'], 'selected': selection,
                                                       'valid_used_for_selection': False})
        report['selection_sha'] = fingerprint(args.output / 'cv_selection.json')
        valid = locked_validation(args.features, manifest, selection, report['errors'], args.output, report['selection_sha'])
        report['valid_opened_after_selection_lock'] = True
        require(not set(train['raw_cascade_id']) & set(valid['raw_cascade_id']), 'Train/valid overlap')
        target = valid['target'].astype(np.float64)
        indices = np.random.default_rng(7).integers(0, len(target), size=(BOOTSTRAPS, len(target)), dtype=np.int32)
        predictions, comparisons = {}, {}
        for mode in TARGETS:
            comparisons[mode] = {}
            for kind in ('ridge', 'mlp'):
                family = {}
                for name in feature_specs():
                    key = f'{mode}/{kind}/{name}'
                    model_file = report['models'][key]['model_file']
                    require(fingerprint(args.output / model_file['name']) == {k: model_file[k] for k in ('sha256', 'bytes')}, 'Locked probe model changed')
                    with np.load(args.output / model_file['name'], allow_pickle=False) as saved:
                        frozen_probe = {k: saved[k] for k in saved.files}
                    prediction = artifact_predict(frozen_probe, feature_matrix(valid, name), mode)
                    predictions[key], family[name] = prediction, prediction
                    report['models'][key]['valid'] = grouped_evaluation(prediction, target, valid['observed_length'], indices)
                comparisons[mode][kind] = comparisons_for(family, target, indices)
                for name in feature_specs():
                    report['models'][f'{mode}/{kind}/{name}']['delta_vs_c_only'] = paired_comparison(
                        family['c_only'], family[name], target, indices)
        report['comparisons'] = comparisons
        reference = {'train_mean': np.full(len(target), train['target'].mean()),
                     'train_median': np.full(len(target), np.median(train['target'])),
                     'train_log_mean': np.full(len(target), np.expm1(np.log1p(train['target']).mean())),
                     'original_readout': valid['p_readout']}
        for path in ('p', 'q'):
            with np.errstate(over='ignore'):
                reference[path + '_natural_increment'] = np.maximum(np.exp2(valid[path + '_log'][:, -1].astype(float))
                    - np.exp2(valid[path + '_log'][:, 0].astype(float)), 0)
        report['references'] = {name: grouped_evaluation(value, target, valid['observed_length'], indices) for name, value in reference.items()}
        train_target = train['target'].astype(float)
        train_reference = {'train_mean': np.full(len(train_target), train_target.mean()),
                           'train_median': np.full(len(train_target), np.median(train_target)),
                           'train_log_mean': np.full(len(train_target), np.expm1(np.log1p(train_target).mean())),
                           'original_readout': train['p_readout']}
        for path in ('p', 'q'):
            train_reference[path + '_natural_increment'] = np.maximum(
                np.exp2(train[path + '_log'][:, -1].astype(float)) - np.exp2(train[path + '_log'][:, 0].astype(float)), 0)
        report['references_train'] = {name: grouped_evaluation(value, train_target, train['observed_length'])
                                      for name, value in train_reference.items()}
        with (args.output / 'valid_predictions.jsonl').open('w', encoding='utf-8') as handle:
            for i, cid in enumerate(valid['raw_cascade_id']):
                handle.write(json.dumps({'raw_cascade_id': str(cid), 'target': int(target[i]),
                    'predictions': {key: float(value[i]) for key, value in predictions.items()},
                    'references': {key: float(value[i]) for key, value in reference.items()}}, ensure_ascii=False, allow_nan=False) + '\n')
        require(fingerprint(args.output / 'cv_selection.json') == report['selection_sha'], 'Selection record changed after valid')
        report['status'], report['valid_count'] = 'COMPLETE', len(target)
        report['valid_prediction_calls_per_model'] = 1
        report['test_read'] = False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--features', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='Fresh fit directory, separate from feature cache')
    args = parser.parse_args()
    args.features = args.features.resolve()
    args.output = fresh_directory(args.output, (args.features,))
    report = {'schema': 'vnoip_feature_probes_v1', 'status': 'RUNNING', 'seed': 7, 'cpu_threads': 4}
    started = time.perf_counter()
    try:
        fit_all(args, report)
    except Exception as error:
        report['status'] = 'PARTIAL_FAILURE' if report.get('models') else 'FAILED'
        report.setdefault('errors', []).append(f'{type(error).__name__}: {error}')
        raise
    finally:
        report['wall_seconds'] = time.perf_counter() - started
        write_json(args.output / 'probe_results.json', report)
        summary(args.output, report)
    print(json.dumps({'status': report['status'], 'output': str(args.output)}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
