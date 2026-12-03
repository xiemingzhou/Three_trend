"""⑬ independent supervised trainer; inherited train.py remains a baseline."""
import argparse
import json
import math
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from data_processing.future_labels import FutureLabelIndex, file_source, check_future_bins
from data_processing.image_preprocessing import IMAGE_METADATA, read_image_preprocessing
from data_processing.joint_content import CACHE_IDENTITY_KEY as JOINT_IDENTITY_KEY, JointContentCache
from data_processing.retrieval_center import CACHE_IDENTITY_KEY, check_checkpoint_center, load_retrieval_centers
from model.cumulative_ode import CumulativeODEError, MONOTONICITY_TOLERANCE
from training.ode_diagnostics import ODEMonotonicityStats, save_ode_failure
from training.config import (ObjectiveWeights, model_config, normalize_model_config, normalize_objective_weights,
                             DEFAULT_FUTURE_ODE_RTOL, DEFAULT_FUTURE_ODE_ATOL, DEFAULT_ATTRIBUTE_GRAPH_DIRECTION,
                             DEFAULT_OBSERVED_OTREG_STRENGTH)
from training.engine import (seed_all, build_model, dataset, loader, initialize_on_training,
                              train_step, evaluate, checkpoint_payload, restore_rng, load_training_checkpoint)


def save_checkpoint(path, payload):
    temporary = path.with_name(path.name + '.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--route', choices=('variational',), default='variational')
    parser.add_argument('--fusion', choices=('observed-follower',), default='observed-follower')
    parser.add_argument('--target-cache', type=Path, required=True)
    parser.add_argument('--retrieval-center-cache', type=Path, required=True)
    parser.add_argument('--joint-content-cache', type=Path, required=True, help='Verified 09 event-content cache directory')
    parser.add_argument('--future-bins', type=int, help='Check the target cache bin count when supplied')
    parser.add_argument('--graph-data', default='mmcas_Twitter')
    parser.add_argument('--follower-cache', type=Path, required=True)
    parser.add_argument('--global-cache', type=Path, required=True)
    parser.add_argument('--max-seq', type=int, default=100)
    parser.add_argument('--epochs', type=int, default=2, help='Total desired epochs, including resumed epochs')
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight-decay', type=float, default=1e-6)
    parser.add_argument('--clip-norm', type=float, default=5.)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--output', type=Path, help='New output directory; existing directories are refused')
    parser.add_argument('--resume', type=Path, help='Resume last.pth at epoch boundary in its original output directory')
    parser.add_argument('--skip-test', action='store_true', help='Train/val only; no final test metrics')
    parser.add_argument('--log-every', type=int, default=25, help='Training progress interval in batches; 0 disables')
    parser.add_argument('--future-ode-rtol', type=float, default=DEFAULT_FUTURE_ODE_RTOL)
    parser.add_argument('--future-ode-atol', type=float, default=DEFAULT_FUTURE_ODE_ATOL)
    parser.add_argument('--observed-otreg-strength', type=float, default=DEFAULT_OBSERVED_OTREG_STRENGTH,
                        help='Observed ConCat ODE energy regularization; legacy default 0.1, MMCas comparison 0.0001')
    parser.add_argument('--attribute-graph-direction', choices=('outward', 'bidirectional'),
                        default=DEFAULT_ATTRIBUTE_GRAPH_DIRECTION)
    for name, value in ObjectiveWeights().to_dict().items():
        parser.add_argument('--' + name.replace('_', '-'), type=float, default=value)
    args = parser.parse_args()
    if (min(args.epochs, args.batch_size, args.max_seq, args.patience) < 1 or args.log_every < 0
            or args.seed < 0 or not math.isfinite(args.lr) or args.lr <= 0
            or not math.isfinite(args.weight_decay) or args.weight_decay < 0
            or not math.isfinite(args.clip_norm) or args.clip_norm <= 0
            or not math.isfinite(args.observed_otreg_strength) or args.observed_otreg_strength < 0):
        parser.error('Require positive counts/lr/clip, nonnegative finite decay/seed/observed regularization')
    weights = ObjectiveWeights(**{name: getattr(args, name) for name in ObjectiveWeights().to_dict()})
    tpp_enabled = weights.tpp_beta > 0
    seed_all(args.seed)
    device = torch.device(args.device)
    with args.target_cache.open('rb') as handle:
        index = FutureLabelIndex(pickle.load(handle))
    task = index.config
    check_future_bins(task, args.future_bins)
    # AdamW's non-capturable step counters must remain on CPU when resuming CUDA training.
    saved = load_training_checkpoint(args.resume, 'cpu') if args.resume else None
    retrieval_enabled = args.retrieval_center_cache is not None
    joint_enabled = args.joint_content_cache is not None
    resolved_model_config = model_config(args.route, task, future_ode_rtol=args.future_ode_rtol,
                                         future_ode_atol=args.future_ode_atol,
                                         attribute_graph_direction=args.attribute_graph_direction,
                                         observed_otreg_strength=args.observed_otreg_strength, fusion=args.fusion,
                                         retrieval_center_enabled=retrieval_enabled, joint_content_enabled=joint_enabled)
    image_record = read_image_preprocessing(Path('data') / args.graph_data, index.source, task, args.max_seq)
    args.image_mode = image_record['image_mode'] if image_record else 'unrecorded'
    # Test fingerprints document input provenance without using test targets for selection.
    identity = {'raw_sha256': index.source['sha256'], 'raw_bytes': index.source['bytes'],
                'target_config_sha256': index.payload['config_sha256']}
    paths = {'target': args.target_cache, 'follower': args.follower_cache, 'global': args.global_cache}
    if image_record is not None:
        paths['image_preprocessing'] = Path('data') / args.graph_data / IMAGE_METADATA
    for split in ('train', 'valid', 'test'):
        paths['graph_' + split] = Path('data') / args.graph_data / f'{split}_t{task["observation_seconds"]:g}_s{args.max_seq}.pkl'
    for key, path in paths.items():
        source = file_source(path)
        identity[key] = {name: source[name] for name in ('sha256', 'bytes')}
    centers = None
    if retrieval_enabled:
        centers, identity[CACHE_IDENTITY_KEY] = load_retrieval_centers(args.retrieval_center_cache, task, identity)
    args.joint_cache = None
    if joint_enabled:
        args.joint_cache = JointContentCache(args.joint_content_cache, task, args.max_seq, args.image_mode, identity)
        identity[JOINT_IDENTITY_KEY] = args.joint_cache.identity
    if saved is not None:
        saved_model_config = normalize_model_config(saved['model_config'])
        check_checkpoint_center(saved_model_config, saved['data_identity'], identity)
        if saved_model_config != resolved_model_config:
            raise ValueError(
                f'Resume model config differs: saved={saved_model_config}; requested={resolved_model_config}. '
                'Changed model settings require a new run/output.')
    train_ds = dataset(args, task, 'train', retrieval_centers=centers)
    valid_ds = dataset(args, task, 'valid', retrieval_centers=centers)
    training_config = {name: getattr(args, name) for name in
                       ('batch_size', 'lr', 'weight_decay', 'clip_norm', 'patience', 'seed', 'max_seq')}
    model = build_model(args.route, task, device, future_ode_rtol=args.future_ode_rtol,
                        future_ode_atol=args.future_ode_atol,
                        attribute_graph_direction=args.attribute_graph_direction,
                        observed_otreg_strength=args.observed_otreg_strength, fusion=args.fusion,
                        retrieval_center_enabled=retrieval_enabled, joint_content_enabled=joint_enabled)
    model.head.record_finite_decreases = True
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    generator = torch.Generator().manual_seed(args.seed)
    first_epoch, best_epoch, best_pop, stale, history = 0, -1, float('inf'), 0, []
    if saved is not None:
        if (saved.get('checkpoint_kind') != 'epoch_training' or saved['route'] != args.route
                or saved['device'] != str(next(model.parameters()).device)
                or saved['task_config'] != task or saved['data_identity'] != identity
                or normalize_objective_weights(saved['objective_weights']) != weights.to_dict()
                or saved['training_config'] != training_config):
            raise ValueError('Resume route/task/data/model/objective/optimizer settings differ from checkpoint')
        output = args.resume.resolve().parent
        if args.output is not None and args.output.resolve() != output:
            raise ValueError('Resume must use its original output directory')
        if not (output / 'best.pth').is_file():
            raise ValueError('Resume requires the original best.pth alongside last.pth')
        model.load_state_dict(saved['state_dict'], strict=True)
        optimizer.load_state_dict(saved['optimizer_state_dict'])
        first_epoch = saved['epoch'] + 1
        best_epoch, best_pop, stale, history = saved['best_epoch'], saved['best_pop'], saved['stale'], saved['history']
        if args.epochs <= first_epoch:
            raise ValueError('epochs must exceed the already completed epoch count')
        restore_rng(saved['rng_state'], generator, device)
    else:
        if args.output is not None:
            args.output.mkdir(parents=True, exist_ok=False)
            output = args.output
        else:
            Path('outputs').mkdir(exist_ok=True)
            output = Path(tempfile.mkdtemp(prefix='train_' + args.route + '_', dir='outputs'))
        initialize_on_training(model, args.route, train_ds, device)
    train_batches = loader(train_ds, args.batch_size, shuffle=True, generator=generator)
    valid_batches = loader(valid_ds, args.batch_size)
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    run_info = {'route': args.route, 'task_config': task, 'source': index.source,
                'model_config': resolved_model_config,
                'model_dtype': str(next(model.parameters()).dtype),
                'data_identity': identity, 'training_config': training_config,
                'objective_weights': weights.to_dict(), 'commit': commit,
                'resume': str(args.resume) if args.resume else None, 'device': str(device),
                'torch': torch.__version__, 'tpp_enabled': tpp_enabled,
                'future_ode_monotonicity': {'finite_decrease': 'record', 'nonfinite': 'abort',
                                            'tolerance': MONOTONICITY_TOLERANCE},
                'image_mode': args.image_mode, 'image_preprocessing': image_record,
                'log_every': args.log_every,
                'popularity_target': 'reposts in (To,Tp]', 'training_prediction_source': 'posterior',
                'evaluation_prediction_source': 'prior', 'evaluation_samples': 1,
                'train_cascades': len(train_ds), 'valid_cascades': len(valid_ds)}
    if joint_enabled:
        run_info['joint_content'] = {'directory': str(args.joint_content_cache.resolve()),
                                     'dimension': args.joint_cache.manifest['dimension'],
                                     'encoder': args.joint_cache.manifest['encoder']}
    (output / ('resume_config.json' if args.resume else 'run_config.json')).write_text(
        json.dumps(run_info, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'output': str(output), **run_info}, ensure_ascii=False), flush=True)
    for epoch in range(first_epoch, args.epochs):
        started = time.perf_counter()
        model.train()
        running, seen, steps = {}, 0, 0
        tpp_nll_sum, tpp_event_count = 0., 0
        ode_monotonicity = {branch: ODEMonotonicityStats(f'train epoch={epoch}', branch)
                            for branch in ('prior', 'posterior')}
        for step, batch in enumerate(train_batches, 1):
            try:
                terms, grad_norm = train_step(model, args.route, batch, optimizer, device, weights, args.clip_norm,
                                              ode_monotonicity=ode_monotonicity)
            except CumulativeODEError as error:
                print(f'ODE_FAILURE epoch={epoch} step={step}: {error}', flush=True)
                try:
                    report_path, snapshot_path = save_ode_failure(error, output, epoch=epoch, step=step,
                        raw_cascade_ids=batch['raw_cascade_ids'])
                    print(f'ODE diagnostic: {report_path}; isolated replay: {snapshot_path}', flush=True)
                except Exception as save_error:
                    print(f'Could not persist ODE diagnostic: {save_error}', flush=True)
                raise
            b = len(batch['raw_cascade_ids'])
            if tpp_enabled:
                events = int(terms.pop('tpp_event_count'))
                tpp_nll_sum += terms.pop('tpp_nll') * events
                tpp_event_count += events
            for name, value in terms.items():
                running[name] = running.get(name, 0.) + value * b
            seen, steps = seen + b, steps + 1
            if args.log_every and (step == 1 or step % args.log_every == 0 or step == len(train_batches)):
                print(f'TRAIN epoch={epoch} step={step}/{len(train_batches)} '
                      f'samples={seen}/{len(train_ds)} elapsed={time.perf_counter()-started:.1f}s '
                      f'objective={terms["objective"]:.6g}', flush=True)
        validation, _ = evaluate(model, args.route, valid_batches, device, args.seed,
                                 ode_stage=f'validation epoch={epoch}')
        improved = validation['pop'] < best_pop
        if improved:
            best_pop, best_epoch, stale = validation['pop'], epoch, 0
        else:
            stale += 1
        train_metrics = {name: value / seen for name, value in running.items()}
        if tpp_enabled:
            train_metrics.update(tpp_nll=tpp_nll_sum / tpp_event_count, tpp_event_count=tpp_event_count)
        row = {'epoch': epoch, 'optimizer_steps': steps, 'train': train_metrics,
               'train_ode_monotonicity': {branch: stats.summary() for branch, stats in ode_monotonicity.items()},
               'validation': validation, 'best_epoch': best_epoch, 'best_validation_pop': best_pop,
               'last_preclip_gradient_norm': grad_norm, 'seconds': time.perf_counter() - started}
        history.append(row)
        with (output / 'history.jsonl').open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')
        payload = checkpoint_payload(model, optimizer, args.route, task, index.source, weights, generator,
                                      checkpoint_kind='epoch_training',
                                      epoch=epoch, best_epoch=best_epoch, best_pop=best_pop, stale=stale,
                                      history=history, data_identity=identity, training_config=training_config,
                                      commit=commit)
        if improved:
            save_checkpoint(output / 'best.pth', payload)
        save_checkpoint(output / 'last.pth', payload)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        if stale >= args.patience:
            break
    # Final test is evaluated once, only after validation has chosen a model.
    best = load_training_checkpoint(output / 'best.pth', device)
    if (best['route'] != args.route or best['data_identity'] != identity or best['task_config'] != task
            or normalize_model_config(best['model_config']) != resolved_model_config
            or normalize_objective_weights(best['objective_weights']) != weights.to_dict()
            or best['best_epoch'] != best_epoch or best['best_pop'] != best_pop):
        raise ValueError('Best checkpoint metadata differs from the validation selection')
    model.load_state_dict(best['state_dict'], strict=True)
    test_metrics = None
    if not args.skip_test:
        test_ds = dataset(args, task, 'test', retrieval_centers=centers)
        test_metrics, predictions = evaluate(model, args.route, loader(test_ds, args.batch_size), device, args.seed,
                                             ode_stage='test')
        (output / 'test_predictions.json').write_text(json.dumps(predictions, ensure_ascii=False, indent=2), encoding='utf-8')
    report = {**run_info, 'status': 'COMPLETE', 'task_training': True, 'real_target_supervision_performed': True,
              'completed_epochs': history[-1]['epoch'] + 1, 'best_epoch': best_epoch,
              'best_validation_pop': best_pop, 'test': test_metrics,
              'selection_metric': 'validation prior-only unrounded log2 popularity MSLE',
              'test_used_for_selection': False, 'sample_dataset_effectiveness_claim': False}
    (output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f'COMPLETE: {args.route} real-target training; report={output / "report.json"}', flush=True)


if __name__ == '__main__':
    main()
