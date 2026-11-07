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
from data_processing.future_labels import FutureLabelIndex, file_source
from data_processing.image_preprocessing import IMAGE_METADATA, read_image_preprocessing
from model.cumulative_ode import CumulativeODEError
from training.ode_diagnostics import save_ode_failure
from training.config import (ObjectiveWeights, model_config, normalize_model_config,
                             DEFAULT_FUTURE_ODE_RTOL, DEFAULT_FUTURE_ODE_ATOL, DEFAULT_ATTRIBUTE_GRAPH_DIRECTION,
                             DEFAULT_OBSERVED_OTREG_STRENGTH)
from training.engine import (seed_all, build_model, dataset, loader, initialize_on_training,
                              train_step, evaluate, checkpoint_payload, restore_rng, load_training_checkpoint)
from training.protocol import (PROTOCOLS, resolve_protocol, UpdateSchedule, build_optimizer,
                                validate_optimizer, restore_schedule, checkpoint_protocol)


def save_checkpoint(path, payload):
    temporary = path.with_name(path.name + '.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--route', choices=('variational',), default='variational')
    parser.add_argument('--target-cache', type=Path, required=True)
    parser.add_argument('--graph-data', default='mmcas_Twitter')
    parser.add_argument('--follower-cache', type=Path, required=True)
    parser.add_argument('--global-cache', type=Path, required=True)
    parser.add_argument('--max-seq', type=int, default=100)
    parser.add_argument('--epochs', type=int, default=2, help='Total desired epochs, including resumed epochs')
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--training-protocol', choices=PROTOCOLS, default='legacy_fixed')
    parser.add_argument('--lr', type=float, help='Protocol default: legacy 0.001; VNOIP cosine 0.002')
    parser.add_argument('--weight-decay', type=float, default=1e-6)
    parser.add_argument('--clip-norm', type=float, help='0 disables clipping; default legacy 5, VNOIP 0')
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
    try:
        protocol = resolve_protocol(args.training_protocol, lr=args.lr, clip_norm=args.clip_norm,
                                     weight_decay=args.weight_decay)
    except ValueError as error:
        parser.error(str(error))
    args.lr, args.clip_norm = protocol['lr'], protocol['clip_norm']
    if (min(args.epochs, args.batch_size, args.max_seq, args.patience) < 1 or args.log_every < 0
            or args.seed < 0 or not math.isfinite(args.lr) or args.lr <= 0
            or not math.isfinite(args.weight_decay) or args.weight_decay < 0
            or not math.isfinite(args.clip_norm) or args.clip_norm < 0
            or not math.isfinite(args.observed_otreg_strength) or args.observed_otreg_strength < 0):
        parser.error('Require positive counts/lr, nonnegative finite clip/decay/seed/observed regularization')
    weights = ObjectiveWeights(**{name: getattr(args, name) for name in ObjectiveWeights().to_dict()})
    seed_all(args.seed)
    device = torch.device(args.device)
    with args.target_cache.open('rb') as handle:
        index = FutureLabelIndex(pickle.load(handle))
    task = index.config
    resolved_model_config = model_config(args.route, task, future_ode_rtol=args.future_ode_rtol,
                                         future_ode_atol=args.future_ode_atol,
                                         attribute_graph_direction=args.attribute_graph_direction,
                                         observed_otreg_strength=args.observed_otreg_strength)
    image_record = read_image_preprocessing(Path('data') / args.graph_data, index.source, task, args.max_seq)
    args.image_mode = image_record['image_mode'] if image_record else 'unrecorded'
    train_ds, valid_ds = dataset(args, task, 'train'), dataset(args, task, 'valid')
    # Hashes are provenance only; test targets/metrics are not used for selection.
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
    training_config = {name: getattr(args, name) for name in
                       ('batch_size', 'lr', 'weight_decay', 'clip_norm', 'patience', 'seed', 'max_seq')}
    model = build_model(args.route, task, device, future_ode_rtol=args.future_ode_rtol,
                        future_ode_atol=args.future_ode_atol,
                        attribute_graph_direction=args.attribute_graph_direction,
                        observed_otreg_strength=args.observed_otreg_strength)
    optimizer = build_optimizer(model, protocol)
    steps_per_epoch = (len(train_ds) + args.batch_size - 1) // args.batch_size
    schedule = UpdateSchedule(protocol, args.epochs * steps_per_epoch
                              if protocol['name'] == 'vnoip_cosine' else None)
    generator = torch.Generator().manual_seed(args.seed)
    first_epoch, best_epoch, best_pop, stale, history = 0, -1, float('inf'), 0, []
    if args.resume:
        saved = load_training_checkpoint(args.resume, device)
        if checkpoint_protocol(saved) != protocol:
            raise ValueError('Resume training protocol differs; use its original protocol/options or a new output')
        saved_model_config = normalize_model_config(saved['model_config'])
        if saved_model_config != resolved_model_config:
            raise ValueError(
                f'Resume model config differs: saved={saved_model_config}; requested={resolved_model_config}. '
                'Changed graph direction/precision/observed regularization requires a new run/output; '
                'use the original settings to reproduce the old run exactly.')
        if (saved.get('checkpoint_kind') != 'epoch_training' or saved['route'] != args.route
                or saved['device'] != str(next(model.parameters()).device)
                or saved['task_config'] != task or saved['data_identity'] != identity
                or saved['objective_weights'] != weights.to_dict() or saved['training_config'] != training_config):
            raise ValueError('Resume route/task/data/model/optimizer settings differ from checkpoint')
        restore_schedule(saved, protocol, schedule, steps_per_epoch)
        output = args.resume.resolve().parent
        if args.output is not None and args.output.resolve() != output:
            raise ValueError('Resume must use its original output directory')
        if not (output / 'best.pth').is_file():
            raise ValueError('Resume requires the original best.pth alongside last.pth')
        model.load_state_dict(saved['state_dict'], strict=True)
        optimizer.load_state_dict(saved['optimizer_state_dict'])
        validate_optimizer(model, optimizer, protocol,
                           expected_lr=schedule.last_lr if schedule.completed_steps else protocol['lr'])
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
    if len(train_batches) != steps_per_epoch:
        raise ValueError('Training loader length differs from the frozen update budget')
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    run_info = {'route': args.route, 'task_config': task, 'source': index.source,
                'model_config': resolved_model_config,
                'model_dtype': str(next(model.parameters()).dtype),
                'data_identity': identity, 'training_config': training_config,
                'training_protocol': protocol, 'planned_epochs': args.epochs,
                'planned_optimizer_steps': args.epochs * steps_per_epoch,
                'initial_optimizer_summary': validate_optimizer(model, optimizer, protocol),
                'initial_scheduler_state': schedule.state_dict(),
                'objective_weights': weights.to_dict(), 'commit': commit,
                'resume': str(args.resume) if args.resume else None, 'device': str(device),
                'torch': torch.__version__, 'tpp_enabled': False,
                'image_mode': args.image_mode, 'image_preprocessing': image_record,
                'log_every': args.log_every,
                'popularity_target': 'reposts in (To,Tp]', 'training_prediction_source': 'posterior',
                'evaluation_prediction_source': 'prior', 'evaluation_samples': 1,
                'train_cascades': len(train_ds), 'valid_cascades': len(valid_ds)}
    (output / ('resume_config.json' if args.resume else 'run_config.json')).write_text(
        json.dumps(run_info, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'output': str(output), **run_info}, ensure_ascii=False), flush=True)
    for epoch in range(first_epoch, args.epochs):
        started = time.perf_counter()
        model.train()
        running, seen, steps = {}, 0, 0
        learning_rates = []
        for step, batch in enumerate(train_batches, 1):
            try:
                terms, grad_norm = train_step(model, args.route, batch, optimizer, device, weights,
                                              args.clip_norm, schedule=schedule)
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
            learning_rates.append(schedule.last_lr)
            for name, value in terms.items():
                running[name] = running.get(name, 0.) + value * b
            seen, steps = seen + b, steps + 1
            if args.log_every and (step == 1 or step % args.log_every == 0 or step == len(train_batches)):
                print(f'TRAIN epoch={epoch} step={step}/{len(train_batches)} '
                      f'samples={seen}/{len(train_ds)} elapsed={time.perf_counter()-started:.1f}s '
                      f'objective={terms["objective"]:.6g} global_step={schedule.completed_steps} '
                      f'lr={schedule.last_lr:.12g}', flush=True)
        validation, _ = evaluate(model, args.route, valid_batches, device, args.seed)
        improved = validation['pop'] < best_pop
        if improved:
            best_pop, best_epoch, stale = validation['pop'], epoch, 0
        else:
            stale += 1
        row = {'epoch': epoch, 'optimizer_steps': steps,
               'train': {name: value / seen for name, value in running.items()},
               'validation': validation, 'best_epoch': best_epoch, 'best_validation_pop': best_pop,
               'global_step': schedule.completed_steps,
               'learning_rate': {'first': learning_rates[0], 'last': learning_rates[-1],
                                 'min': min(learning_rates), 'max': max(learning_rates)},
               'last_preclip_gradient_norm': grad_norm, 'seconds': time.perf_counter() - started}
        history.append(row)
        with (output / 'history.jsonl').open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')
        payload = checkpoint_payload(model, optimizer, args.route, task, index.source, weights, generator,
                                      checkpoint_kind='epoch_training',
                                      epoch=epoch, best_epoch=best_epoch, best_pop=best_pop, stale=stale,
                                      history=history, data_identity=identity, training_config=training_config,
                                      training_protocol=protocol, scheduler_state=schedule.state_dict(),
                                      global_step=schedule.completed_steps,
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
            or checkpoint_protocol(best) != protocol
            or best['best_epoch'] != best_epoch or best['best_pop'] != best_pop):
        raise ValueError('Best checkpoint metadata differs from the validation selection')
    model.load_state_dict(best['state_dict'], strict=True)
    test_metrics = None
    if not args.skip_test:
        test_ds = dataset(args, task, 'test')
        test_metrics, predictions = evaluate(model, args.route, loader(test_ds, args.batch_size), device, args.seed)
        (output / 'test_predictions.json').write_text(json.dumps(predictions, ensure_ascii=False, indent=2), encoding='utf-8')
    report = {**run_info, 'status': 'COMPLETE', 'task_training': True, 'real_target_supervision_performed': True,
              'global_step': schedule.completed_steps, 'final_scheduler_state': schedule.state_dict(),
              'final_optimizer_summary': validate_optimizer(model, optimizer, protocol),
              'completed_epochs': history[-1]['epoch'] + 1, 'best_epoch': best_epoch,
              'best_validation_pop': best_pop, 'test': test_metrics,
              'selection_metric': 'validation prior-only unrounded log2 popularity MSLE',
              'test_used_for_selection': False, 'sample_dataset_effectiveness_claim': False}
    (output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f'COMPLETE: {args.route} real-target training; report={output / "report.json"}', flush=True)


if __name__ == '__main__':
    main()
