"""Block-level Ridge diagnostics for frozen VNOIP features; no source-model training."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import extract_vnoip_probe_features as ext
from tools import fit_vnoip_feature_probes as fit


ALPHAS = fit.ALPHAS
PATHS = ('p', 'q')
BOOTSTRAPS = 1000


def block_specs():
    result = {}
    for path in PATHS:
        blocks = {
            'mu': ('mu',), 'scale': ('scale',), 'distribution': ('mu', 'scale'),
            'h_all': ('h_all',), 'h_summary': ('h_summary',),
            **{f'h_t{i}': (f'h_t{i}',) for i in range(8)},
            'distribution_h_all': ('distribution', 'h_all'),
            'distribution_h_summary': ('distribution', 'h_summary'),
        }
        for label, pieces in blocks.items():
            name = f'{path}_{label}'
            result[name] = {'path': path, 'label': label, 'pieces': pieces}
    return result


def block_matrix(arrays, name):
    spec = block_specs()[name]
    p = spec['path']
    values = []
    for piece in spec['pieces']:
        if piece == 'distribution':
            values.extend((arrays[f'{p}_mu'], arrays[f'{p}_scale']))
        elif piece == 'h_all':
            values.append(arrays[f'{p}_h'].reshape(len(arrays['target']), 512))
        elif piece == 'h_summary':
            values.append(arrays[f'{p}_summary'][:, 128:])
        elif piece.startswith('h_t'):
            values.append(arrays[f'{p}_h'][:, int(piece[3:]), :])
        else:
            values.append(arrays[f'{p}_{piece}'])
    return np.concatenate(values, axis=1).astype(np.float64, copy=False)


def feature_names():
    return ['c_only', *[name for block in block_specs() for name in (f'{block}_only', f'c_{block}')]]


def feature_matrix(arrays, name):
    if name == 'c_only': return arrays['c'].astype(np.float64)
    if name.endswith('_only'):
        return block_matrix(arrays, name[:-5])
    block = name[2:]
    return np.concatenate((arrays['c'], block_matrix(arrays, block)), axis=1).astype(np.float64)


def bootstrap_indices(n, seed=7):
    return np.random.default_rng(seed).integers(0, n, size=(BOOTSTRAPS, n), dtype=np.int32)


def paired_delta(a, b, y, indices):
    """Return MSLE(A)-MSLE(B); positive means B improves over A."""
    la = (np.log2(1 + a) - np.log2(1 + y)) ** 2
    lb = (np.log2(1 + b) - np.log2(1 + y)) ** 2
    delta = float(np.mean(la - lb))
    samples = np.concatenate([(la[ix] - lb[ix]).mean(axis=1)
                              for ix in np.array_split(indices, 32) if len(ix)])
    ci = np.percentile(samples, [2.5, 97.5]).tolist()
    return {'delta_msle': delta, 'ci95': ci, 'positive_ci': ci[0] > 0,
            'effect_gt_0p005': delta > .005,
            'increment_supported': delta > .005 and ci[0] > 0}


def state_trigger(oof, y, assignment, indices):
    """Resource trigger uses OOF only; never reads valid results."""
    constants={}
    for mode in fit.TARGETS:
        prediction=np.empty(len(y),dtype=np.float64)
        for fold in range(5):
            tr,held=np.flatnonzero(assignment!=fold),np.flatnonzero(assignment==fold)
            center=fit.transformed_target(y[tr],mode).mean()
            prediction[held]=fit.inverse_target(np.full(len(held),center),mode)
        constants[mode]=prediction
    triggered=[]
    for mode in fit.TARGETS:
        for path in PATHS:
            for block in ('h_all','h_summary'):
                comparisons=[(f'{path}_{block}_only',None),
                    (f'c_{path}_{block}','c_only'),
                    (f'c_{path}_distribution_{block}',f'c_{path}_distribution')]
                for name,base in comparisons:
                    before=constants[mode] if base is None else oof[f'{mode}/{base}']
                    outcome=paired_delta(before,oof[f'{mode}/{name}'],y,indices)
                    if outcome['delta_msle']>.005:
                        triggered.append({'mode':mode,'path':path,'block':block,'variant':name,
                            'comparison':base or 'fold_train_constant','delta_msle':outcome['delta_msle']})
    return {'triggered':bool(triggered),'items':triggered,
        'action':'both p/q states analysis' if triggered else 'not triggered',
        'note':'资源分支规则，不构成统计显著性或失败机制判定'}


def make_fold_cache(x, assignment):
    folds = []
    for fold in range(5):
        train_idx, held_idx = np.flatnonzero(assignment != fold), np.flatnonzero(assignment == fold)
        mean, scale = fit.scaler_fit(x[train_idx])
        a, b = (x[train_idx] - mean) / scale, (x[held_idx] - mean) / scale
        folds.append((train_idx, held_idx, mean, scale, a, b, fit.ridge_svd(a)))
    return folds


def selected_ridge(x, y, assignment, mode, name, fold_cache=None):
    """Fold-local scaler/SVD; return complete candidate records and OOF."""
    records = []
    if fold_cache is None:
        fold_cache = make_fold_cache(x, assignment)
    for alpha in ALPHAS:
        oof = np.full(len(y), np.nan)
        held_metrics = []
        for fold, (train_idx, held_idx, mean, scale, a, b, decomposition) in enumerate(fold_cache):
            yy = fit.transformed_target(y[train_idx], mode)
            model = fit.ridge_fit(a, yy, alpha, decomposition)
            model.update(mean=mean, scale=scale)
            pred = fit.artifact_predict(model, x[held_idx], mode)
            oof[held_idx] = pred
            held_metrics.append({'fold': fold, 'held_metrics': fit.metrics(pred, y[held_idx])})
        records.append({'hyperparameters': {'alpha': alpha}, 'folds': held_metrics,
                        'errors': [], '_oof': oof})
    chosen = fit.select_candidate(records)
    mean, scale = fit.scaler_fit(x)
    z = (x - mean) / scale
    model = fit.ridge_fit(z, fit.transformed_target(y, mode), chosen['hyperparameters']['alpha'], fit.ridge_svd(z))
    model.update(mean=mean, scale=scale)
    return chosen, model, records


def validate_feature_lineage(feature_dir):
    manifest_path = feature_dir / 'feature_manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    ext.require(manifest.get('schema') == 'vnoip_probe_features_v1' and manifest.get('status') == 'FEATURES_COMPLETE',
                'Need complete frozen feature manifest')
    ext.require(manifest.get('source_commit') == ext.BASE and manifest.get('checkpoint', {}).get('sha256') == ext.CHECKPOINT_SHA,
                'Feature source identity mismatch')
    ext.require(manifest.get('baseline', {}).get('passed') is True and manifest['baseline']['difference'] <= 1e-6,
                'Frozen source baseline failed')
    ext.require(all(manifest.get(k) is True for k in ('checkpoint_sha_unchanged', 'model_state_unchanged', 'parameter_gradients_absent')),
                'Frozen source integrity failed')
    ext.require(manifest.get('feature_sets') == ext.feature_specs(), 'Feature specification mismatch')
    fold_record = manifest['folds']
    fold_path = feature_dir / fold_record['name']
    ext.require(ext.fingerprint(fold_path) == {k: fold_record[k] for k in ('sha256', 'bytes')}, 'Fold hash mismatch')
    folds = json.loads(fold_path.read_text(encoding='utf-8'))
    ext.require(folds.get('seed') == 7 and folds.get('method') == 'StratifiedGroupKFold', 'Unexpected fold plan')
    return manifest, folds, ext.fingerprint(manifest_path), ext.fingerprint(fold_path)


def load_split(directory, manifest, folds, split, count):
    arrays = fit.load_arrays(directory, manifest['files'][split], count)
    if split == 'train':
        ext.require(folds['raw_cascade_id'] == arrays['raw_cascade_id'].tolist(), 'Train fold/ID order mismatch')
        ext.validate_folds(arrays['raw_cascade_id'], arrays['target'], np.asarray(folds['fold'], dtype=np.int64))
    return arrays


def run_blocks(args, report):
    manifest, folds, manifest_sha, fold_sha = validate_feature_lineage(args.features)
    assignment = np.asarray(folds['fold'], dtype=np.int64)
    train = load_split(args.features, manifest, folds, 'train', 17248)
    y = train['target'].astype(np.float64)
    ids = feature_names()
    ext.require(len(ids) == 61, 'Expected 61 block feature sets')
    report.update(feature_manifest=manifest_sha, folds=fold_sha,
        source_checkpoint=manifest['checkpoint'], source_model_loaded=False,
        feature_sets={k: list(feature_matrix(train, k).shape) for k in ids},
        alpha_grid=list(ALPHAS), bootstrap={'replicates': BOOTSTRAPS, 'seed': 7, 'paired': True},
        valid_opened=False, test_read=False, models={}, errors=[])
    out_models = args.output / 'models'
    out_models.mkdir()
    oof = {}
    for name in ids:
        x = feature_matrix(train, name)
        fold_cache = make_fold_cache(x, assignment)
        for mode in fit.TARGETS:
            selected, model, records = selected_ridge(x, y, assignment, mode, name, fold_cache)
            key = f'{mode}/{name}'
            rel = f'models/{mode}_{name}.npz'
            np.savez_compressed(args.output / rel, **model)
            model_record = {'name': rel, **ext.fingerprint(args.output / rel)}
            pred_oof = selected['_oof']
            oof[key] = pred_oof
            report['models'][key] = {'feature': name, 'target_mode': mode,
                'alpha': selected['hyperparameters']['alpha'], 'cv_mean_msle': selected['mean_msle'],
                'cv_std_msle': selected['std_msle'], 'oof': fit.grouped_evaluation(pred_oof, y, train['observed_length']),
                'train_refit': fit.grouped_evaluation(fit.artifact_predict(model, x, mode), y, train['observed_length']),
                'oracle': name.startswith('q_') or '_q_' in name,
                'deployment_eligible': not (name.startswith('q_') or '_q_' in name),
                'model_file': model_record, 'candidate_cv': [{'alpha':r['hyperparameters']['alpha'],
                   'fold_msle':[f['held_metrics']['msle'] for f in r['folds']],
                   'mean_msle':r['mean_msle']} for r in records]}
            print('BLOCK', key, 'alpha', selected['hyperparameters']['alpha'], flush=True)
        del fold_cache, x
    # Commit an immutable CV decision record before opening any validation feature.
    selection = {'models': {k: {'alpha': v['alpha'], 'model_file': v['model_file']}
                            for k, v in report['models'].items()},
                 'valid_used_for_selection': False, 'folds': fold_sha}
    ext.write_json(args.output / 'cv_selection.json', selection)
    report['selection_sha'] = ext.fingerprint(args.output / 'cv_selection.json')
    report['trigger_rules'] = {'delta_definition': 'MSLE(A)-MSLE(B), positive means B improves',
       'threshold': .005, 'scope': 'raw and log1p train OOF only; resource trigger, not significance'}
    report['comparisons'] = {}
    report['comparison_pairs']={}
    boot = bootstrap_indices(len(y))
    comparison_pairs={}
    for mode in fit.TARGETS:
        def get(name): return oof[f'{mode}/{name}']
        pairs = [('c_only', 'c_p_h_all'), ('c_only', 'c_q_h_all'),
                 ('c_only', 'c_p_h_summary'), ('c_only', 'c_q_h_summary'),
                 ('c_p_distribution', 'c_p_distribution_h_all'),
                 ('c_q_distribution', 'c_q_distribution_h_all'),
                 ('c_p_distribution', 'c_p_distribution_h_summary'),
                 ('c_q_distribution', 'c_q_distribution_h_summary'),
                 ('p_h_all_only', 'q_h_all_only'), ('p_h_summary_only', 'q_h_summary_only'),
                 ('p_mu_only', 'p_scale_only'), ('q_mu_only', 'q_scale_only')]
        pairs += [(f'p_{part}_only', f'q_{part}_only') for part in
                  ('mu','scale','distribution','h_all','h_summary',*[f'h_t{i}' for i in range(8)],
                   'distribution_h_all','distribution_h_summary')]
        pairs += [('c_only',f'c_{name}') for name in block_specs()]
        pairs += [(f'c_p_{label}',f'c_q_{label}') for label in
                  ('mu','scale','distribution','h_all','h_summary',*[f'h_t{i}' for i in range(8)],
                   'distribution_h_all','distribution_h_summary')]
        pairs += [(f'p_distribution_only', f'p_distribution_h_all_only'),
                  (f'q_distribution_only', f'q_distribution_h_all_only'),
                  (f'p_distribution_only', f'p_distribution_h_summary_only'),
                  (f'q_distribution_only', f'q_distribution_h_summary_only')]
        # Compare each time point and summary against the matching full h block.
        pairs += [(f'{p}_h_all_only', f'{p}_h_t{i}_only') for p in PATHS for i in range(8)]
        pairs += [(f'{p}_h_all_only', f'{p}_h_summary_only') for p in PATHS]
        pairs=list(dict.fromkeys(pairs))
        comparison_pairs[mode]=pairs
        report['comparison_pairs'][mode]=[list(pair) for pair in pairs]
        report['comparisons'][mode] = {f'{a}_vs_{b}': paired_delta(get(a), get(b), y, boot)
                                       for a, b in pairs}
    report['states_trigger']=state_trigger(oof,y,assignment,boot)
    ext.require(ext.fingerprint(args.output / 'cv_selection.json') == report['selection_sha'], 'Selection lock changed')
    valid = load_split(args.features, manifest, folds, 'valid', 3696)
    report['valid_opened'] = True
    ext.require(not set(train['raw_cascade_id']) & set(valid['raw_cascade_id']), 'Train/valid IDs overlap')
    vy = valid['target'].astype(np.float64)
    indices = bootstrap_indices(len(vy))
    predictions = {}
    for mode in fit.TARGETS:
        family = {}
        for name in ids:
            x = feature_matrix(valid, name)
            key = f'{mode}/{name}'
            record = report['models'][key]['model_file']
            ext.require(ext.fingerprint(args.output / record['name']) == {k: record[k] for k in ('sha256','bytes')},
                        'Locked Ridge hash mismatch')
            with np.load(args.output / record['name'], allow_pickle=False) as values:
                model = {k: values[k] for k in values.files}
            pred = fit.artifact_predict(model, x, mode)
            predictions[key] = family[name] = pred
            report['models'][key]['valid'] = fit.grouped_evaluation(pred, vy, valid['observed_length'], indices)
            del x
        report.setdefault('valid_comparisons', {})[mode] = {
            f'{a}_vs_{b}': paired_delta(family[a], family[b], vy, indices)
            for a, b in comparison_pairs[mode]}
    report.update(status='COMPLETE', valid_count=len(vy), test_read=False)
    train_prediction_file=args.output/'train_predictions.npz'
    np.savez_compressed(train_prediction_file,raw_cascade_id=train['raw_cascade_id'],target=train['target'],
        **{key.replace('/','__'):value for key,value in oof.items()})
    report['train_predictions']={'name':train_prediction_file.name,**ext.fingerprint(train_prediction_file)}
    valid_prediction_file=args.output/'valid_predictions.npz'
    np.savez_compressed(valid_prediction_file,raw_cascade_id=valid['raw_cascade_id'],target=valid['target'],
        **{key.replace('/','__'):value for key,value in predictions.items()})
    report['valid_predictions']={'name':valid_prediction_file.name,**ext.fingerprint(valid_prediction_file)}
    report['column_definitions']={'mu':'64 dimensions','scale':'64 dimensions','distribution':'mu[64]+scale[64]',
        'h_all':'h at 3,6,...,24h flattened time-major [8,64]','h_summary':'h_first,h_last,h_mean,h_last_minus_first [4x64] + 8 timewise L2 norms',
        'h_t0_to_h_t7':'individual h at 3,6,...,24h, each 64 dimensions'}
    write_summary(args.output, report)


def state_draws(arrays, sample_index, device='cpu'):
    """Return epsilon from source fixed_prior_noise using cached IDs only."""
    import torch
    from training.engine import fixed_prior_noise
    result = []
    for start in range(0, len(arrays['raw_cascade_id']), 64):
        ids = arrays['raw_cascade_id'][start:start + 64].tolist()
        eps = fixed_prior_noise(ids, 64, 7, torch.device(device), dtype=torch.float32, sample_index=sample_index)
        result.append(eps.cpu().numpy())
    return np.concatenate(result)


def _state_features(head, arrays, prefix, sample_index, device='cpu', progress=None):
    """Only cached mu/scale/c enter; no graph data or encoder path."""
    import torch
    x = []
    original = {'h': [], 'log': [], 'readout': []}
    with torch.no_grad():
        for start in range(0, len(arrays['target']), 64):
            stop = min(start + 64, len(arrays['target']))
            mu = torch.from_numpy(arrays[f'{prefix}_mu'][start:stop]).to(device)
            scale = torch.from_numpy(arrays[f'{prefix}_scale'][start:stop]).to(device)
            c = torch.from_numpy(arrays['c'][start:stop]).to(device)
            if progress is not None: progress({'path':prefix,'draw':sample_index,'batch':start//64+1,
                'raw_cascade_ids':arrays['raw_cascade_id'][start:stop].tolist()})
            if sample_index == -1:
                z = mu
            else:
                eps = torch.from_numpy(state_draws({**arrays, 'raw_cascade_id': arrays['raw_cascade_id'][start:stop]}, sample_index, device)).to(device)
                z = mu + scale * eps
            path = head._solve(z)
            h, logs = path['latent_trajectory'], path['log_cumulative']
            pred = head.readout(c, logs)
            original['h'].append(h.cpu().numpy().copy()); original['log'].append(logs.cpu().numpy().copy())
            original['readout'].append(pred.cpu().numpy().copy())
            x.append((h.cpu().numpy().copy(), logs.cpu().numpy().copy(), pred.cpu().numpy().copy()))
    return {'h': np.concatenate(original['h']), 'log': np.concatenate(original['log']),
            'readout': np.concatenate(original['readout'])}


def _save_state(output, split, prefix, sample_index, value):
    path = output / f'{split}_{prefix}_state_{"det" if sample_index == -1 else sample_index}.npz'
    np.savez_compressed(path, **value)
    return {'name': path.name, **ext.fingerprint(path)}


def run_states(args, report):
    import torch
    from training.engine import build_model, load_training_checkpoint
    manifest, folds, manifest_sha, fold_sha = validate_feature_lineage(args.features)
    blocks_report=json.loads((args.blocks_dir/'diagnostic_report.json').read_text(encoding='utf-8'))
    ext.require(blocks_report.get('phase')=='blocks' and blocks_report.get('status')=='COMPLETE',
        'States phase requires completed blocks phase')
    ext.require(blocks_report.get('feature_manifest')==manifest_sha and blocks_report.get('folds')==fold_sha,
        'Blocks/features lineage mismatch')
    ext.require(blocks_report.get('states_trigger',{}).get('triggered') is True,
        'Train OOF trigger did not request states phase')
    config_path, checkpoint_path = args.run_dir / 'run_config.json', args.run_dir / 'best.pth'
    config = json.loads(config_path.read_text(encoding='utf-8-sig'))
    ext.require(ext.fingerprint(checkpoint_path)['sha256'] == ext.CHECKPOINT_SHA, 'Unexpected source checkpoint hash')
    saved = load_training_checkpoint(checkpoint_path, torch.device('cpu'))
    ext.check_source(saved, config)
    ext.require(manifest['checkpoint']['sha256'] == ext.fingerprint(checkpoint_path)['sha256'], 'Cache/checkpoint lineage mismatch')
    ext.require(manifest.get('source_commit') == ext.BASE, 'Cache source commit mismatch')
    for key, value in manifest.get('data_identity', {}).items():
        ext.require(config['data_identity'].get(key) == value, f'Cache/config identity mismatch: {key}')
    ext.require(manifest.get('run_config') == ext.fingerprint(config_path), 'Run config fingerprint mismatch')
    protected = ['model', 'training', 'data_processing', 'gen_emb.py', 'tools/train_trends.py']
    import subprocess
    ext.require(not subprocess.check_output(['git', 'diff', ext.BASE, '--', *protected], cwd=ROOT, text=True),
                'Protected source diff detected')
    train = load_split(args.features, manifest, folds, 'train', 17248)
    valid = load_split(args.features, manifest, folds, 'valid', 3696)
    device=torch.device(args.device)
    model = build_model('variational', config['task_config'], device,
        future_ode_rtol=config['model_config']['rtol'], future_ode_atol=config['model_config']['atol'],
        attribute_graph_direction=config['model_config']['attribute_graph_direction'],
        observed_otreg_strength=config['model_config']['observed_otreg_strength'])
    model.load_state_dict(saved['state_dict'], strict=True)
    model.eval()
    for p in model.parameters(): p.requires_grad_(False)
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    ckpt_before = ext.fingerprint(checkpoint_path)
    report['source_environment']={'checkpoint':{'path':str(checkpoint_path.resolve()),**ckpt_before},
        'run_config':{'path':str(config_path.resolve()),**ext.fingerprint(config_path)},
        'torch':torch.__version__,'cuda_runtime':torch.version.cuda,
        'device':str(device),'gpu_name':torch.cuda.get_device_name(device) if device.type=='cuda' else None,
        'float32_matmul_precision':torch.get_float32_matmul_precision(),
        'matmul_allow_tf32':torch.backends.cuda.matmul.allow_tf32,
        'cudnn_allow_tf32':torch.backends.cudnn.allow_tf32,'seed':7,'batch_size':64}
    epsilon0_valid_readout=None
    try:
        # Reproduce epsilon0 for both splits and paths before generating any new draw.
        for split, arrays in (('train', train), ('valid', valid)):
            for prefix in PATHS:
                def progress(value):
                    report['progress']={'split':split,**value}
                    print('STATE',report['progress'],flush=True)
                try: value = _state_features(model.head, arrays, prefix, 0, str(device), progress)
                except Exception as error:
                    report['state_error']={'split':split,'path':prefix,'draw':0,'progress':report.get('progress'),
                        'type':type(error).__name__,'message':str(error),'diagnostics':getattr(error,'diagnostics',None)}
                    raise
                for key, cached in (('h', arrays[f'{prefix}_h']), ('log', arrays[f'{prefix}_log']), ('readout', arrays[f'{prefix}_readout'])):
                    try: np.testing.assert_allclose(value[key], cached, atol=1e-6, rtol=1e-5, err_msg=f'{split} {prefix} epsilon0 {key} mismatch')
                    except AssertionError as error:
                        report['epsilon0_mismatch']={'split':split,'path':prefix,'draw':0,'feature':key,
                            'progress':report.get('progress'),'message':str(error)}
                        raise
                if split=='valid' and prefix=='p': epsilon0_valid_readout=value['readout'].copy()
                del value
        valid_ref=fit.metrics(epsilon0_valid_readout,valid['target'])['msle']
        ext.require(abs(valid_ref-ext.EXPECTED_MSLE)<=1e-6,'Recomputed epsilon0 valid readout baseline mismatch')
        # Only after train+valid epsilon0 passed do the extra draws and deterministic state run.
        for split, arrays in (('train', train), ('valid', valid)):
            for index in range(1,5):
                for prefix in PATHS:
                    def progress(value):
                        report['progress']={'split':split,**value}
                        print('STATE',report['progress'],flush=True)
                    try: value=_state_features(model.head,arrays,prefix,index,str(device),progress)
                    except Exception as error:
                        report['state_error']={'split':split,'path':prefix,'draw':index,'progress':report.get('progress'),
                            'type':type(error).__name__,'message':str(error),'diagnostics':getattr(error,'diagnostics',None)}
                        raise
                    report.setdefault('state_files',{}).setdefault(split,{}).setdefault(str(index),{})[prefix]=_save_state(args.output,split,prefix,index,value)
                    del value
            for prefix in PATHS:
                def progress_det(value):
                    report['progress']={'split':split,**value};print('STATE',report['progress'],flush=True)
                det = _state_features(model.head, arrays, prefix, -1, str(device), progress_det)
                report.setdefault('state_files', {}).setdefault(split, {}).setdefault('det', {})[prefix] = _save_state(args.output, split, prefix, -1, det)
                del det
    finally:
        report['source_integrity_at_end']={'checkpoint_sha_unchanged':ext.fingerprint(checkpoint_path)==ckpt_before,
            'model_state_unchanged':all(torch.equal(v,before[k]) for k,v in model.state_dict().items()),
            'parameter_gradients_absent':all(p.grad is None and not p.requires_grad for p in model.parameters())}
    valid_ref = fit.metrics(epsilon0_valid_readout, valid['target'])['msle']
    ext.require(abs(valid_ref - ext.EXPECTED_MSLE) <= 1e-6, 'Original valid readout baseline mismatch')
    unchanged = all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
    ext.require(unchanged and ext.fingerprint(checkpoint_path) == ckpt_before and
        all(p.grad is None and not p.requires_grad for p in model.parameters()), 'Frozen source changed')
    report.update(status='STATES_COMPLETE', source_model_loaded=True, source_model_trained=False,device=str(device),
        encoder_rerun=False, graph_data_loaded=False, test_read=False, feature_manifest=manifest_sha,
        folds=fold_sha, source_metadata=config['source'],task_config=config['task_config'],
        data_identity=manifest.get('data_identity'),
        baseline={'valid_original_readout_msle': valid_ref, 'expected': ext.EXPECTED_MSLE,
        'atol': 1e-6}, checkpoint_sha_unchanged=True, model_state_unchanged=True,
        parameter_gradients_absent=True, state_id_order={s: a['raw_cascade_id'].tolist() for s,a in [('train',train),('valid',valid)]},
        state_definitions={'det': 'z=mu', 'epsilon0..4': 'z=mu+scale*fixed_prior_noise(seed7,sample_index)',
                           'p/q epsilon shared': True},states_trigger=blocks_report['states_trigger'])


def run_stability(args, report):
    manifest, folds, manifest_sha, fold_sha = validate_feature_lineage(args.features)
    train = load_split(args.features, manifest, folds, 'train', 17248)
    (args.output/'models').mkdir(exist_ok=True)
    assignment = np.asarray(folds['fold'], dtype=np.int64)
    y = train['target'].astype(float)
    variants = []
    for p in PATHS:
        for block in ('h_all', 'h_summary'):
            for context in ('block', 'c_block', 'c_distribution_block'):
                variants.append((p, block, context))
    report.update(feature_manifest=manifest_sha, folds=fold_sha, variants={}, valid_opened=False,
                  test_read=False, alpha_grid=list(ALPHAS), states=['epsilon0','det',1,2,3,4],
                  frozen_epsilon0={})
    blocks_report_path = args.blocks_dir / 'diagnostic_report.json'
    blocks_report = json.loads(blocks_report_path.read_text(encoding='utf-8'))
    ext.require(blocks_report.get('phase') == 'blocks' and blocks_report.get('status') == 'COMPLETE',
                'Need completed blocks phase for epsilon0 reuse')
    ext.require(blocks_report.get('feature_manifest') == manifest_sha and blocks_report.get('folds') == fold_sha,
                'Blocks/features lineage mismatch')
    selection_path = args.blocks_dir / 'cv_selection.json'
    selection = json.loads(selection_path.read_text(encoding='utf-8'))
    ext.require(blocks_report.get('selection_sha') == ext.fingerprint(selection_path), 'Blocks selection lock hash mismatch')
    ext.require(selection.get('valid_used_for_selection') is False, 'Blocks selection used validation')
    states_manifest_path=args.states_dir/'diagnostic_report.json'
    states_manifest=json.loads(states_manifest_path.read_text(encoding='utf-8'))
    ext.require(states_manifest.get('phase')=='states' and states_manifest.get('status')=='STATES_COMPLETE',
        'Need completed states phase')
    ext.require(states_manifest.get('feature_manifest')==manifest_sha and states_manifest.get('folds')==fold_sha,
        'States/features lineage mismatch')
    ext.require(states_manifest.get('checkpoint_sha_unchanged') is True and
        states_manifest.get('model_state_unchanged') is True and
        states_manifest.get('parameter_gradients_absent') is True and
        states_manifest.get('source_environment',{}).get('checkpoint',{}).get('sha256')==ext.CHECKPOINT_SHA,
        'States source model integrity/identity failed')
    ext.require(abs(states_manifest.get('baseline',{}).get('valid_original_readout_msle',float('inf'))-
        ext.EXPECTED_MSLE)<=1e-6,'States epsilon0 baseline did not pass')
    ext.require(states_manifest.get('state_id_order',{}).get('train')==train['raw_cascade_id'].tolist(),
        'States train ID order mismatch')
    pending = {}
    stability_oof={}
    for p, block, context in variants:
        feature_name = (f'{p}_{block}_only' if context == 'block' else
                        f'c_{p}_{block}' if context == 'c_block' else f'c_{p}_distribution_{block}')
        frozen_models={}
        for mode in fit.TARGETS:
            base_key = f'{mode}/{feature_name}'
            base_item = blocks_report['models'][base_key]
            base_file = base_item['model_file']
            ext.require(ext.fingerprint(args.blocks_dir / base_file['name']) == {k: base_file[k] for k in ('sha256','bytes')},
                        f'epsilon0 model hash mismatch: {feature_name}/{mode}')
            with np.load(args.blocks_dir / base_file['name'], allow_pickle=False) as saved_model:
                frozen_models[mode] = {k: saved_model[k] for k in saved_model.files}
            report['frozen_epsilon0'][f'{mode}/{feature_name}'] = {'alpha': base_item['alpha'], 'model_file': base_file}
        for state in ('det', 1, 2, 3, 4):
            tag = 'det' if state == 'det' else str(state)
            state_path = args.states_dir / f'train_{p}_state_{tag}.npz'
            ext.require(state_path.exists(), f'Missing state cache {state_path.name}')
            state_record = ext.fingerprint(state_path)
            expected_state=states_manifest['state_files']['train'][tag][p]
            ext.require(state_record=={k:expected_state[k] for k in ('sha256','bytes')},
                f'Train state file hash mismatch: {state_path.name}')
            with np.load(state_path, allow_pickle=False) as data:
                h = data['h'].copy();logs=data['log'].copy();readout=data['readout'].copy()
            ext.require(h.shape==(len(train['target']),8,64) and h.dtype==np.float32 and np.isfinite(h).all(),
                f'Invalid train state trajectory: {state_path.name}')
            ext.require(logs.shape==(len(train['target']),8) and logs.dtype==np.float32 and np.isfinite(logs).all()
                and readout.shape==(len(train['target']),) and readout.dtype==np.float32 and np.isfinite(readout).all(),
                f'Invalid train state outputs: {state_path.name}')
            mu, scale = train[f'{p}_mu'], train[f'{p}_scale']
            summary = ext.latent_summary(mu, scale, h)
            train_x = _stability_matrix(train, p, block, context, h, summary, mu, scale)
            fold_cache = make_fold_cache(train_x, assignment)
            for mode in fit.TARGETS:
                key=f'{mode}/{feature_name}/{state}'
                selected, model, candidate_records = selected_ridge(train_x, y, assignment, mode, key, fold_cache)
                model_path = args.output / 'models' / f'{mode}_{feature_name}_{state}.npz'
                np.savez_compressed(model_path, **model)
                report['variants'][key] = {'alpha': selected['hyperparameters']['alpha'],
                    'cv_mean_msle': selected['mean_msle'], 'selected_fold_msle':[f['held_metrics']['msle'] for f in selected['folds']],
                    'train_oof': fit.metrics(selected['_oof'], y),
                    'candidate_cv':[{'alpha':r['hyperparameters']['alpha'],'fold_msle':[f['held_metrics']['msle'] for f in r['folds']],
                        'mean_msle':r['mean_msle']} for r in candidate_records],
                    'model_file': {'name':str(model_path.relative_to(args.output)), **ext.fingerprint(model_path)},
                    'state_file_sha256': state_record['sha256'],'oracle':p=='q','deployment_eligible':p=='p'}
                print('STABILITY',key,'alpha',selected['hyperparameters']['alpha'],flush=True)
                stability_oof[key]=selected['_oof'].copy()
                pending[key] = {'p':p, 'block':block, 'context':context, 'state':state,'mode':mode,
                                'model':model, 'frozen':frozen_models[mode], 'feature_name':feature_name}
            del fold_cache, train_x
    selection = {'feature_manifest':manifest_sha, 'folds':fold_sha,
        'selected':{k:{'target_mode':k.split('/')[0],'variant':'/'.join(k.split('/')[1:]),
            'alpha':v['alpha'], 'model_file':v['model_file']} for k,v in report['variants'].items()},
        'epsilon0_reused':{k:{'target_mode':k.split('/')[0],'feature':k.split('/',1)[1],
            'model_file':v['model_file']} for k,v in report['frozen_epsilon0'].items()},
        'valid_used_for_selection':False}
    ext.write_json(args.output/'cv_selection.json', selection)
    report['selection_sha'] = ext.fingerprint(args.output/'cv_selection.json')
    ext.require(ext.fingerprint(args.output/'cv_selection.json') == report['selection_sha'], 'Stability selection lock changed')
    for mode in fit.TARGETS:
        for base_name in ('c_only',*[f'c_{p}_distribution' for p in PATHS]):
            record=blocks_report['models'][f'{mode}/{base_name}']['model_file']
            ext.require(ext.fingerprint(args.blocks_dir/record['name'])=={k:record[k] for k in ('sha256','bytes')},
                f'Locked comparison model hash mismatch: {mode}/{base_name}')
    for p in PATHS:
        for state in ('det',1,2,3,4):
            tag='det' if state=='det' else str(state)
            for split in ('train','valid'):
                state_path=args.states_dir/f'{split}_{p}_state_{tag}.npz'
                expected=states_manifest['state_files'][split][tag][p]
                ext.require(ext.fingerprint(state_path)=={k:expected[k] for k in ('sha256','bytes')},
                    f'Locked state hash mismatch: {state_path.name}')
    # Validation features are first opened after all state-specific CV choices and hashes are locked.
    valid = load_split(args.features, manifest, folds, 'valid', 3696)
    ext.require(not set(train['raw_cascade_id']) & set(valid['raw_cascade_id']), 'Train/valid overlap')
    ext.require(states_manifest.get('state_id_order',{}).get('valid')==valid['raw_cascade_id'].tolist(),
        'States valid ID order mismatch')
    vy=valid['target'].astype(float); boot=bootstrap_indices(len(vy))
    report['valid_opened']=True
    valid_preds={}
    for key, item in pending.items():
        p, block, context, state, mode = item['p'], item['block'], item['context'], item['state'], item['mode']
        tag='det' if state == 'det' else str(state)
        state_path=args.states_dir/f'valid_{p}_state_{tag}.npz'
        ext.require(state_path.exists(), f'Missing state cache {state_path.name}')
        state_expected=states_manifest['state_files']['valid'][tag][p]
        ext.require(ext.fingerprint(state_path)=={k:state_expected[k] for k in ('sha256','bytes')},
            f'State file hash mismatch: {state_path.name}')
        with np.load(state_path, allow_pickle=False) as values:
            h=values['h'].copy(); state_readout=values['readout'].copy()
        ext.require(h.shape==(len(valid['target']),8,64) and h.dtype==np.float32 and np.isfinite(h).all(),
            f'Invalid valid state trajectory: {state_path.name}')
        with np.load(state_path,allow_pickle=False) as values: state_log=values['log']
        ext.require(state_log.shape==(len(valid['target']),8) and state_log.dtype==np.float32 and np.isfinite(state_log).all(),
            f'Invalid valid state log trajectory: {state_path.name}')
        ext.require(state_readout.shape==(len(valid['target']),) and state_readout.dtype==np.float32 and np.isfinite(state_readout).all(),
            f'Invalid valid state readout: {state_path.name}')
        mu,scale=valid[f'{p}_mu'],valid[f'{p}_scale']; summary=ext.latent_summary(mu,scale,h)
        valid_x=_stability_matrix(valid,p,block,context,h,summary,mu,scale)
        pred=fit.artifact_predict(item['model'],valid_x,mode)
        valid_preds[key]=pred.copy()
        baseline_x=_stability_matrix(valid,p,block,context,valid[f'{p}_h'],valid[f'{p}_summary'],mu,scale)
        frozen_pred=fit.artifact_predict(item['frozen'],baseline_x,mode)
        frozen_noise=fit.artifact_predict(item['frozen'],valid_x,mode)
        feature_name=item['feature_name']; frozen_key=f'{mode}/{feature_name}'
        report['frozen_epsilon0'][frozen_key]['valid_original_msle']=fit.metrics(frozen_pred,vy)['msle']
        report['frozen_epsilon0'][frozen_key]['valid_original_metrics']=fit.metrics(frozen_pred,vy)
        report['frozen_epsilon0'][frozen_key].setdefault('cross_noise',{})['0']={
            'valid_msle':fit.metrics(frozen_pred,vy)['msle'],'delta_vs_epsilon0':{'delta_msle':0.,'ci95':[0.,0.]},
            'frozen_scaler_sha256':hashlib.sha256(item['frozen']['scale'].tobytes()).hexdigest(),
            'valid_h_mean_abs_change':0.,'valid_readout_mean_abs_change':0.}
        frozen_delta=paired_delta(frozen_pred,frozen_noise,vy,boot)
        report['variants'][key].update(valid=fit.grouped_evaluation(pred,vy,valid['observed_length'],boot),
            valid_prediction_delta_vs_epsilon0=paired_delta(frozen_pred,pred,vy,boot),
            frozen_model_delta_vs_epsilon0=frozen_delta)
        report['frozen_epsilon0'].setdefault(frozen_key,{}).setdefault('cross_noise',{})[str(state)]={
            'valid_msle':fit.metrics(frozen_noise,vy)['msle'],'delta_vs_epsilon0':frozen_delta,
            'frozen_scaler_sha256':hashlib.sha256(item['frozen']['scale'].tobytes()).hexdigest(),
            'valid_h_mean_abs_change':float(np.mean(np.abs(h-valid[f'{p}_h']))),
            'valid_readout_mean_abs_change':float(np.mean(np.abs(state_readout-valid[f'{p}_readout'])))}
    np.savez_compressed(args.output/'train_oof_predictions.npz',raw_cascade_id=train['raw_cascade_id'],target=train['target'],
        **{k.replace('/','__'):v for k,v in stability_oof.items()})
    np.savez_compressed(args.output/'valid_predictions.npz',raw_cascade_id=valid['raw_cascade_id'],target=valid['target'],
        **{k.replace('/','__'):v for k,v in valid_preds.items()})
    report['prediction_files']={name:{'name':name,**ext.fingerprint(args.output/name)} for name in ('train_oof_predictions.npz','valid_predictions.npz')}
    report['five_epsilon_summary']={}
    for feature_name in report['frozen_epsilon0']:
        refit=[report['frozen_epsilon0'][feature_name]['valid_original_msle'],
            *[report['variants'][f'{feature_name}/{state}']['valid']['all']['metrics']['msle'] for state in (1,2,3,4)]]
        frozen=[report['frozen_epsilon0'][feature_name]['cross_noise'][str(state)]['valid_msle'] for state in range(5)]
        report['five_epsilon_summary'][feature_name]={'refit_epsilon0_to_4':{'mean':float(np.mean(refit)),'std':float(np.std(refit)),'min':float(np.min(refit)),'max':float(np.max(refit))},
            'frozen_epsilon0_to_4':{'mean':float(np.mean(frozen)),'std':float(np.std(frozen)),'min':float(np.min(frozen)),'max':float(np.max(frozen))},
            'det_valid_msle':report['variants'].get(f'{feature_name}/det',{}).get('valid',{}).get('all',{}).get('metrics',{}).get('msle')}
    report['conditional_increment_by_state']={}
    for mode in fit.TARGETS:
        c_record=blocks_report['models'][f'{mode}/c_only']['model_file']
        ext.require(ext.fingerprint(args.blocks_dir/c_record['name'])=={k:c_record[k] for k in ('sha256','bytes')},'c-only model hash mismatch')
        with np.load(args.blocks_dir/c_record['name'],allow_pickle=False) as v:c_frozen={k:v[k] for k in v.files}
        c_pred=fit.artifact_predict(c_frozen,valid['c'].astype(float),mode)
        for p in PATHS:
            d_record=blocks_report['models'][f'{mode}/c_{p}_distribution']['model_file']
            ext.require(ext.fingerprint(args.blocks_dir/d_record['name'])=={k:d_record[k] for k in ('sha256','bytes')},'c+distribution model hash mismatch')
            with np.load(args.blocks_dir/d_record['name'],allow_pickle=False) as v:d_frozen={k:v[k] for k in v.files}
            dx=np.concatenate((valid['c'],valid[f'{p}_mu'],valid[f'{p}_scale']),axis=1).astype(float)
            d_pred=fit.artifact_predict(d_frozen,dx,mode)
            for block in ('h_all','h_summary'):
                for state in ('det',1,2,3,4):
                    simple=f'{mode}/c_{p}_{block}/{state}'
                    combined=f'{mode}/c_{p}_distribution_{block}/{state}'
                    blockonly=f'{mode}/{p}_{block}_only/{state}'
                    if simple in valid_preds:
                        report['conditional_increment_by_state'][simple]=paired_delta(c_pred,valid_preds[simple],vy,boot)
                    if blockonly in valid_preds:
                        report['conditional_increment_by_state'][blockonly]=paired_delta(c_pred,valid_preds[blockonly],vy,boot)
                    if combined in valid_preds:
                        report['conditional_increment_by_state'][combined]=paired_delta(d_pred,valid_preds[combined],vy,boot)
    report.update(status='COMPLETE', valid_count=len(vy), test_read=False)
    write_summary(args.output,report)


def _stability_matrix(arrays, path, block, context, h, summary, mu, scale):
    blocks = []
    if context.startswith('c_'): blocks.append(arrays['c'])
    if context == 'c_distribution_block': blocks.extend((mu, scale))
    blocks.append(h.reshape(len(h),512) if block == 'h_all' else summary[:,128:])
    return np.concatenate(blocks, axis=1).astype(np.float64)


def write_summary(output, report):
    lines=['# 冻结 VNOIP block diagnostics','',
        f"状态：{report.get('status')}。该报告用于解释现象，不自动判定失败机制。",
        'delta=MSLE(A)-MSLE(B)，正值表示B改善。所有触发判断仅使用train OOF，阈值0.005是资源分支规则，不是显著性阈值。',
        'q 使用真实未来信息，是 oracle，不可部署。单checkpoint/seed，bootstrap不含训练不确定性，也未作多重比较校正。','']
    if report.get('models'):
        lines += ['| 目标 | 特征 | α | OOF MSLE | Valid MSLE |', '|---|---|---:|---:|---:|']
        for item in report['models'].values():
            valid=item.get('valid',{}).get('all',{}).get('metrics',{}).get('msle')
            lines.append(f"| {item['target_mode']} | {item['feature']} | {item['alpha']} | {item['oof']['all']['metrics']['msle']:.6f} | {valid if valid is not None else '未完成'} |")
    if report.get('states_trigger'):
        lines += ['',f"states触发：{report['states_trigger']['triggered']}（{len(report['states_trigger']['items'])}项）"]
    if report.get('variants'):
        lines += ['',f"stability variants：{len(report['variants'])}；epsilon0复用完成：{len(report.get('frozen_epsilon0',{}))}组。"]
    if report.get('error'): lines += ['', '错误：', report['error']]
    (output/'diagnostic_summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('blocks','states','stability'), required=True)
    parser.add_argument('--features', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--states-dir', type=Path)
    parser.add_argument('--blocks-dir', type=Path)
    args = parser.parse_args()
    args.features = args.features.resolve(); args.output = args.output.resolve()
    for name in ('run_dir','states_dir','blocks_dir'):
        value=getattr(args,name)
        if value is not None:setattr(args,name,value.resolve())
    forbidden = [args.features]
    for item in (args.features.parent, args.run_dir, args.states_dir, args.blocks_dir):
        if item is not None: forbidden.append(item.resolve())
    args.output = ext.fresh_directory(args.output, forbidden)
    report = {'schema':'vnoip_block_diagnostics_v1','phase':args.phase,'status':'RUNNING',
              'seed':7,'main_model_training':False,'optimizer_updates':0}
    start=time.perf_counter()
    try:
        if args.phase == 'blocks':
            from threadpoolctl import threadpool_limits
            with threadpool_limits(limits=4): run_blocks(args, report)
        elif args.phase == 'states':
            if args.run_dir is None or args.blocks_dir is None: raise ValueError('--run-dir and --blocks-dir required for states phase')
            run_states(args, report)
        else:
            if args.states_dir is None or args.blocks_dir is None: raise ValueError('--states-dir and --blocks-dir required for stability')
            from threadpoolctl import threadpool_limits
            with threadpool_limits(limits=4): run_stability(args, report)
        from importlib.metadata import version
        report['package_versions']={name:version(name) for name in ('numpy','threadpoolctl')}
        report['cpu_thread_limit']=4 if args.phase in ('blocks','stability') else None
    except Exception as error:
        report.update(status='FAILED', error=f'{type(error).__name__}: {error}')
        if hasattr(error,'diagnostics'): report['numerical_diagnostics']=error.diagnostics
        raise
    finally:
        report['wall_seconds']=time.perf_counter()-start
        ext.write_json(args.output/'diagnostic_report.json', report)
        write_summary(args.output,report)
    print(json.dumps({'status':report['status'],'output':str(args.output)},ensure_ascii=False),flush=True)


if __name__ == '__main__': main()
