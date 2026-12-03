"""Train the two-way deterministic scalar model without retrieval or Future."""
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
from data_processing.future_labels import FutureLabelIndex, check_future_bins
from training.config import (ObjectiveWeights, model_config, normalize_model_config, normalize_objective_weights,
                             DEFAULT_ATTRIBUTE_GRAPH_DIRECTION, DEFAULT_OBSERVED_OTREG_STRENGTH,
                             DETERMINISTIC_FUSION, DETERMINISTIC_ROUTE, DETERMINISTIC_TPP_BETA)
from training.engine import (seed_all, build_model, dataset, loader, initialize_on_training,
                              train_step, evaluate, checkpoint_payload, restore_rng, load_training_checkpoint)
from training.input_identity import fingerprint_inputs


def save_checkpoint(path, payload):
    temporary = path.with_name(path.name + '.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--route', choices=(DETERMINISTIC_ROUTE, 'variational'), default=DETERMINISTIC_ROUTE,
                        help='This branch uses deterministic prediction; variational is a legacy command alias')
    parser.add_argument('--fusion', choices=(DETERMINISTIC_FUSION,), default=DETERMINISTIC_FUSION)
    parser.add_argument('--target-cache', type=Path, required=True)
    parser.add_argument('--retrieval-center-cache', type=Path)
    parser.add_argument('--future-bins', type=int, help='Check the original target cache; bins do not enter the model')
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
    parser.add_argument('--future-ode-rtol', type=float)
    parser.add_argument('--future-ode-atol', type=float)
    parser.add_argument('--observed-otreg-strength', type=float, default=DEFAULT_OBSERVED_OTREG_STRENGTH,
                        help='Observed ConCat ODE energy regularization; legacy default 0.1, MMCas comparison 0.0001')
    parser.add_argument('--attribute-graph-direction', choices=('outward', 'bidirectional'),
                        default=DEFAULT_ATTRIBUTE_GRAPH_DIRECTION)
    for name, value in ObjectiveWeights(kl_beta=0., mse_beta=0., tpp_beta=DETERMINISTIC_TPP_BETA).to_dict().items():
        parser.add_argument('--' + name.replace('_', '-'), type=float, default=value)
    args = parser.parse_args()
    args.route = DETERMINISTIC_ROUTE
    if args.retrieval_center_cache is not None:
        parser.error('The deterministic ablation does not accept --retrieval-center-cache')
    if args.future_ode_rtol is not None or args.future_ode_atol is not None or args.kl_beta or args.mse_beta:
        parser.error('Omit Future ODE tolerances and nonzero KL/reconstruction weights for this ablation')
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
    # Load on CPU to keep AdamW scalar step tensors on CPU during CUDA resume.
    saved = load_training_checkpoint(args.resume, torch.device('cpu')) if args.resume else None
    model_options = {'attribute_graph_direction': args.attribute_graph_direction,
                     'observed_otreg_strength': args.observed_otreg_strength, 'fusion': args.fusion}
    resolved_model_config = model_config(args.route, task, **model_options)
    # Test fingerprints document input provenance without using test targets for selection.
    identity, image_record = fingerprint_inputs(args, index, ('train', 'valid', 'test'))
    args.image_mode = image_record['image_mode'] if image_record else 'unrecorded'
    if saved is not None:
        saved_model_config = normalize_model_config(saved['model_config'])
        if saved_model_config != resolved_model_config:
            raise ValueError(
                f'Resume model config differs: saved={saved_model_config}; requested={resolved_model_config}. '
                'Changed model settings require a new run/output.')
    train_ds = dataset(args, task, 'train')
    valid_ds = dataset(args, task, 'valid')
    training_config = {name: getattr(args, name) for name in
                       ('batch_size', 'lr', 'weight_decay', 'clip_norm', 'patience', 'seed', 'max_seq')}
    model = build_model(args.route, task, device, **model_options)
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
    train_batches = loader(train_ds, args.batch_size, shuffle=True, generator=generator, route=args.route)
    valid_batches = loader(valid_ds, args.batch_size, route=args.route)
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    run_info = {'route': args.route, 'task_config': task, 'source': index.source,
                'model_config': resolved_model_config,
                'model_dtype': str(next(model.parameters()).dtype),
                'data_identity': identity, 'training_config': training_config,
                'objective_weights': weights.to_dict(), 'commit': commit,
                'resume': str(args.resume) if args.resume else None, 'device': str(device),
                'torch': torch.__version__, 'tpp_enabled': tpp_enabled,
                'image_mode': args.image_mode, 'image_preprocessing': image_record,
                'log_every': args.log_every,
                'popularity_target': 'reposts in (To,Tp]', 'training_prediction_source': 'deterministic',
                'evaluation_prediction_source': 'deterministic', 'evaluation_samples': 0,
                'train_cascades': len(train_ds), 'valid_cascades': len(valid_ds)}
    (output / ('resume_config.json' if args.resume else 'run_config.json')).write_text(
        json.dumps(run_info, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'output': str(output), **run_info}, ensure_ascii=False), flush=True)
    for epoch in range(first_epoch, args.epochs):
        started = time.perf_counter()
        model.train()
        running, seen, steps = {}, 0, 0
        tpp_nll_sum, tpp_event_count = 0., 0
        for step, batch in enumerate(train_batches, 1):
            terms, grad_norm = train_step(model, args.route, batch, optimizer, device, weights, args.clip_norm)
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
        validation, _ = evaluate(model, args.route, valid_batches, device, args.seed)
        improved = validation['pop'] < best_pop
        if improved:
            best_pop, best_epoch, stale = validation['pop'], epoch, 0
        else:
            stale += 1
        train_metrics = {name: value / seen for name, value in running.items()}
        if tpp_enabled:
            train_metrics.update(tpp_nll=tpp_nll_sum / tpp_event_count, tpp_event_count=tpp_event_count)
        row = {'epoch': epoch, 'optimizer_steps': steps, 'train': train_metrics,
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
    best = load_training_checkpoint(output / 'best.pth', torch.device('cpu'))
    if (best['route'] != args.route or best['data_identity'] != identity or best['task_config'] != task
            or normalize_model_config(best['model_config']) != resolved_model_config
            or normalize_objective_weights(best['objective_weights']) != weights.to_dict()
            or best['best_epoch'] != best_epoch or best['best_pop'] != best_pop):
        raise ValueError('Best checkpoint metadata differs from the validation selection')
    model.load_state_dict(best['state_dict'], strict=True)
    test_metrics = None
    if not args.skip_test:
        test_ds = dataset(args, task, 'test')
        test_metrics, predictions = evaluate(model, args.route, loader(test_ds, args.batch_size, route=args.route),
                                             device, args.seed)
        (output / 'test_predictions.json').write_text(json.dumps(predictions, ensure_ascii=False, indent=2), encoding='utf-8')
    report = {**run_info, 'status': 'COMPLETE', 'task_training': True, 'real_target_supervision_performed': True,
              'completed_epochs': history[-1]['epoch'] + 1, 'best_epoch': best_epoch,
              'best_validation_pop': best_pop, 'test': test_metrics,
              'selection_metric': 'validation deterministic unrounded log2 popularity MSLE',
              'test_used_for_selection': False, 'sample_dataset_effectiveness_claim': False}
    (output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f'COMPLETE: {args.route} real-target training; report={output / "report.json"}', flush=True)


if __name__ == '__main__':
    main()
