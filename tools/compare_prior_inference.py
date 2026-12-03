"""E1: compare inference strategies on an existing best.pth, without training."""
import argparse
import json
import math
from pathlib import Path
import pickle
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_processing.future_labels import FutureLabelIndex, file_source, check_future_bins
from data_processing.image_preprocessing import IMAGE_METADATA, read_image_preprocessing
from data_processing.joint_content import CACHE_IDENTITY_KEY as JOINT_IDENTITY_KEY, JointContentCache
from data_processing.retrieval_center import CACHE_IDENTITY_KEY, check_checkpoint_center, load_retrieval_centers
from training.config import model_config, normalize_model_config


def check_identity(saved_identity, actual_identity):
    differences = [name for name, value in actual_identity.items() if saved_identity.get(name) != value]
    if differences:
        raise ValueError('Checkpoint/input identity differs: ' + ', '.join(differences))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True, help='Existing formal best.pth')
    parser.add_argument('--graph-data', required=True)
    parser.add_argument('--global-cache', type=Path, required=True)
    parser.add_argument('--follower-cache', type=Path, required=True)
    parser.add_argument('--target-cache', type=Path, required=True)
    parser.add_argument('--retrieval-center-cache', type=Path)
    parser.add_argument('--joint-content-cache', type=Path, help='Original verified 09 event-content cache directory')
    parser.add_argument('--future-bins', type=int, help='Check the target cache bin count when supplied')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch-size', type=int, help='Defaults to the checkpoint training batch size')
    parser.add_argument('--samples', type=int, choices=(4, 8), default=4)
    parser.add_argument('--split', choices=('valid', 'test'), default='valid')
    parser.add_argument('--strategy', choices=('all', 'fixed_single', 'latent_mean', 'mc_raw_mean', 'mc_log_mean'),
                        default='all', help='Test requires one strategy already selected on validation')
    parser.add_argument('--baseline-atol', type=float, default=1e-5)
    parser.add_argument('--log-every', type=int, default=25)
    parser.add_argument('--output', type=Path, required=True, help='Fresh comparison directory')
    args = parser.parse_args()
    if ((args.batch_size is not None and args.batch_size < 1) or args.log_every < 0
            or not math.isfinite(args.baseline_atol) or args.baseline_atol <= 0):
        parser.error('Require positive batch size/tolerance and nonnegative log interval')
    if args.split == 'test' and args.strategy == 'all':
        parser.error('Select one strategy using validation before evaluating test')
    if args.output.exists():
        parser.error('Output already exists; use a fresh directory')

    import torch
    from training.engine import build_model, dataset, loader, load_training_checkpoint, seed_all
    from training.prior_evaluation import STRATEGIES, evaluate_prior_strategies

    device = torch.device(args.device)
    # Inspect on CPU before constructing the model on the requested device.
    saved = load_training_checkpoint(args.checkpoint, torch.device('cpu'))
    if (saved.get('checkpoint_kind') != 'epoch_training' or saved['route'] != 'variational'
            or saved['epoch'] != saved['best_epoch']):
        raise ValueError('Need the validation-selected formal best.pth, not last/diagnostic weights')
    with args.target_cache.open('rb') as handle:
        index = FutureLabelIndex(pickle.load(handle))
    task = index.config
    check_future_bins(task, args.future_bins)
    if task != saved['task_config']:
        raise ValueError('Checkpoint and target time/count configurations differ')
    config = normalize_model_config(saved['model_config'])
    if config != model_config(saved['route'], task, future_ode_rtol=config['rtol'], future_ode_atol=config['atol'],
                              attribute_graph_direction=config['attribute_graph_direction'],
                              observed_otreg_strength=config['observed_otreg_strength'], fusion=config['fusion'],
                              retrieval_center_enabled=config['retrieval_center_enabled'],
                              joint_content_enabled=config['joint_content_enabled']):
        raise ValueError('Unsupported checkpoint model configuration')
    if config['joint_content_enabled'] != (args.joint_content_cache is not None):
        raise ValueError('Checkpoint joint content setting differs from --joint-content-cache')
    args.max_seq = saved['training_config']['max_seq']
    args.batch_size = args.batch_size or saved['training_config']['batch_size']
    seed = saved['training_config']['seed']
    image_record = read_image_preprocessing(Path('data') / args.graph_data, index.source, task, args.max_seq)
    args.image_mode = image_record['image_mode'] if image_record else 'unrecorded'
    actual_identity = {'raw_sha256': index.source['sha256'], 'raw_bytes': index.source['bytes'],
                       'target_config_sha256': index.payload['config_sha256']}
    paths = {'global': args.global_cache, 'follower': args.follower_cache, 'target': args.target_cache,
             'graph_' + args.split: Path('data') / args.graph_data /
                  f'{args.split}_t{task["observation_seconds"]:g}_s{args.max_seq}.pkl'}
    if image_record is not None:
        paths['image_preprocessing'] = Path('data') / args.graph_data / IMAGE_METADATA
    elif 'image_preprocessing' in saved['data_identity']:
        raise ValueError('Checkpoint image metadata is missing from the supplied cache')
    for name, path in paths.items():
        fingerprint = file_source(path)
        actual_identity[name] = {key: fingerprint[key] for key in ('sha256', 'bytes')}
    centers = None
    if args.retrieval_center_cache is not None:
        centers, actual_identity[CACHE_IDENTITY_KEY] = load_retrieval_centers(
            args.retrieval_center_cache, task, actual_identity)
    args.joint_cache = None
    if args.joint_content_cache is not None:
        args.joint_cache = JointContentCache(args.joint_content_cache, task, args.max_seq, args.image_mode, actual_identity)
        actual_identity[JOINT_IDENTITY_KEY] = args.joint_cache.identity
    check_checkpoint_center(config, saved['data_identity'], actual_identity)
    check_identity(saved['data_identity'], actual_identity)

    seed_all(seed)
    model = build_model(saved['route'], task, device, future_ode_rtol=config['rtol'], future_ode_atol=config['atol'],
                        attribute_graph_direction=config['attribute_graph_direction'],
                        observed_otreg_strength=config['observed_otreg_strength'], fusion=config['fusion'],
                        retrieval_center_enabled=config['retrieval_center_enabled'],
                        joint_content_enabled=config['joint_content_enabled'])
    model.head.record_finite_decreases = any('train_ode_monotonicity' in row for row in saved.get('history', []))
    model.load_state_dict(saved['state_dict'], strict=True)
    ds = dataset(args, task, args.split, retrieval_centers=centers)
    strategies = STRATEGIES if args.strategy == 'all' else (args.strategy,)
    if args.split == 'valid' and 'fixed_single' not in strategies:
        strategies = ('fixed_single', *strategies)
    args.output.mkdir(parents=True, exist_ok=False)
    print(json.dumps({'experiment': 'E1', 'split': args.split, 'cascades': len(ds),
                      'checkpoint_epoch': saved['epoch'], 'strategies': strategies,
                      'image_mode': args.image_mode, 'training': False}, ensure_ascii=False), flush=True)
    results, profile = evaluate_prior_strategies(model, saved['route'], loader(ds, args.batch_size), device, seed,
        samples=args.samples, strategies=strategies, log_every=args.log_every)

    baseline_check = None
    if args.split == 'valid':
        actual = results['fixed_single']['metrics']['log2']['msle']
        difference = abs(actual - saved['best_pop'])
        baseline_check = {'expected_validation_log2_msle': saved['best_pop'],
                          'actual_validation_log2_msle': actual,
                          'absolute_difference': difference, 'atol': args.baseline_atol,
                          'passed': difference <= args.baseline_atol}
    for name, result in results.items():
        predictions = result.pop('predictions')
        prediction_file = name + '_predictions.json'
        (args.output / prediction_file).write_text(
            json.dumps(predictions, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
        result['prediction_file'] = prediction_file
    try:
        revision = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True, check=False)
        commit = revision.stdout.strip() if revision.returncode == 0 else None
    except FileNotFoundError:
        commit = None
    report = {'schema': 'prior_inference_comparison_v1', 'experiment': 'E1',
              'status': 'BASELINE_MISMATCH' if baseline_check and not baseline_check['passed'] else 'COMPLETE',
              'task_training': False, 'optimizer_updates': 0,
              'posterior_used': False, 'future_labels_used_for_prediction': False,
              'training_neighbor_futures_used': config['retrieval_center_enabled'],
              'split': args.split, 'test_used_for_strategy_selection': False,
              'checkpoint': {**file_source(args.checkpoint), 'epoch': saved['epoch'], 'commit': saved.get('commit')},
              'commit': commit, 'device': str(device), 'torch': str(torch.__version__),
              'model_config': config, 'task_config': task, 'data_identity_checked': actual_identity,
              'image_mode': args.image_mode, 'seed': seed, 'batch_size': args.batch_size,
              'mc_samples': args.samples, 'sample_zero_matches_legacy_fixed_noise': True,
              'metric_bands': ['0', '1-3', '4-7', '8-15', '>=16'],
              'metric_ratios_are_percentages': False,
              'baseline_check': baseline_check, 'profile': profile, 'strategies': results,
              'strategy_selection': 'Compare validation metrics and cost; no automatic winner is chosen.'}
    if args.joint_cache is not None:
        report['joint_content_encoder'] = args.joint_cache.manifest['encoder']
    (args.output / 'report.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    summary = {name: {'log2_msle': result['metrics']['log2']['msle'],
                      'raw_mae': result['metrics']['raw']['mae'],
                      'raw_rmse': result['metrics']['raw']['rmse'],
                      'relative_total_bias': result['metrics']['raw']['relative_total_bias'],
                      'tail_ge16_mae': result['metrics']['groups']['ge16']['raw']['mae'],
                      'inference_seconds_per_cascade': result['timing']['inference_seconds_per_cascade']}
               for name, result in results.items()}
    print(json.dumps({'status': report['status'], 'report': str(args.output / 'report.json'),
                      'baseline_check': baseline_check, 'strategies': summary},
                     ensure_ascii=False, indent=2, allow_nan=False), flush=True)
    if report['status'] != 'COMPLETE':
        raise SystemExit('Baseline validation score was not reproduced; inspect inputs/device/batch settings before selection')


if __name__ == '__main__':
    main()
