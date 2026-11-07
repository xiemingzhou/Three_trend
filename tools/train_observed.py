"""Branch-specific direct observed readout; never invokes the variational trainer."""
import argparse
import json
import math
from pathlib import Path
import pickle
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.observed_config import (BRANCH_READOUT, CHECKPOINT_SCHEMA, input_width,
                                      model_config, validate_checkpoint_identity)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=f'Direct observed readout: {BRANCH_READOUT}')
    parser.add_argument('--graph-data', default='twitter_A_images')
    parser.add_argument('--global-cache', type=Path, default=Path('data/twitter_A_images/global_10800.pkl'))
    parser.add_argument('--follower-cache', type=Path, default=Path('data/twitter/follower_to10800_l6_v1.pkl'))
    parser.add_argument('--target-cache', type=Path,
                        default=Path('data/twitter_A_no_images/future_to10800_tp86400_k7_v1.pkl'))
    parser.add_argument('--output', type=Path)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--check-only', action='store_true', help='TRAIN-only real-cache preflight, no full training')
    parser.add_argument('--skip-test', action='store_true',
                        default=BRANCH_READOUT == 'main_upper_no_graph_gate',
                        help='Validation only; default on the no-direct-graph-gate branch')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--max-seq', type=int, default=100)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--weight-decay', type=float, default=1e-6)
    parser.add_argument('--clip-norm', type=float, default=5.)
    parser.add_argument('--log-every', type=int, default=25)
    parser.add_argument('--attribute-graph-direction', choices=('outward', 'bidirectional'), default='bidirectional')
    parser.add_argument('--observed-otreg-strength', type=float, default=0.1)
    args = parser.parse_args(argv)
    if bool(args.output) == bool(args.resume):
        parser.error('Use exactly one of --output (new directory) or --resume (own last.pth)')
    if args.check_only and args.resume:
        parser.error('--check-only needs a new output directory')
    if (min(args.epochs, args.patience, args.batch_size, args.max_seq) < 1
            or args.seed < 0 or args.log_every < 0 or args.max_seq != 100
            or not math.isfinite(args.lr) or args.lr <= 0
            or not math.isfinite(args.weight_decay) or args.weight_decay < 0
            or not math.isfinite(args.clip_norm) or args.clip_norm <= 0):
        parser.error('Require positive finite training settings, nonnegative seed, and fixed max_seq=100')
    try:
        model_config(attribute_graph_direction=args.attribute_graph_direction,
                     observed_otreg_strength=args.observed_otreg_strength)
    except ValueError as error:
        parser.error(str(error))
    return args


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def save_checkpoint(path, payload):
    import torch
    temporary = path.with_name(path.name + '.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)


def main(argv=None):
    args = parse_args(argv)
    import torch
    from data_processing.future_labels import FutureLabelIndex, file_source, make_config
    from data_processing.image_preprocessing import IMAGE_METADATA, read_image_preprocessing
    from model.observed_popularity import build_observed_model
    from model.utils.future_data import future_collate_fn
    from training.engine import seed_all, dataset, loader, capture_rng, restore_rng
    from training.observed import prepare_inputs, train_step, evaluate, preflight

    def git(*arguments):
        return subprocess.check_output(['git', *arguments], text=True).strip()

    if git('status', '--porcelain', '--untracked-files=normal'):
        raise ValueError('Commit source changes before a recorded cache check/training run')
    commit = git('rev-parse', 'HEAD')
    device = torch.device(args.device)
    if device.type not in ('cpu', 'cuda') or (device.type == 'cuda' and not torch.cuda.is_available()):
        raise ValueError('Requested device is unavailable')
    with args.target_cache.open('rb') as handle:
        index = FutureLabelIndex(pickle.load(handle))
    task = index.config
    if (task != make_config() or index.source['bytes'] != 925310757
            or index.source['sha256'] != '7f7aaa865c47abe3ca09da0f287535bba90df09d65fa349a5f9eb721d457bd1c'):
        raise ValueError('This ablation requires the fixed Twitter A 3h/24h seven-bin task')
    image_record = read_image_preprocessing(Path('data') / args.graph_data, index.source, task, args.max_seq)
    args.image_mode = image_record['image_mode'] if image_record else 'unrecorded'
    if args.image_mode != 'enabled':
        raise ValueError('These three ablations require the existing enabled-image caches')
    train_ds = dataset(args, task, 'train')
    if len(train_ds) != 17248:
        raise ValueError('Training split differs from fixed Twitter A IDs/count')
    identity = {'raw_sha256': index.source['sha256'], 'raw_bytes': index.source['bytes'],
                'target_config_sha256': index.payload['config_sha256']}
    paths = {'target': args.target_cache, 'follower': args.follower_cache, 'global': args.global_cache,
             'image_preprocessing': Path('data') / args.graph_data / IMAGE_METADATA}
    for split in ('train', 'valid', 'test'):
        paths['graph_' + split] = Path('data') / args.graph_data / f'{split}_t10800_s100.pkl'
    for name, path in paths.items():
        source = file_source(path)
        identity[name] = {key: source[key] for key in ('sha256', 'bytes')}
    config = model_config(attribute_graph_direction=args.attribute_graph_direction,
                          observed_otreg_strength=args.observed_otreg_strength)
    settings = {key: getattr(args, key) for key in
                ('batch_size', 'lr', 'weight_decay', 'clip_norm', 'patience', 'seed', 'max_seq')}
    generator = torch.Generator().manual_seed(args.seed)
    first_epoch, best_epoch, best_pop, stale, history = 0, -1, float('inf'), 0, []

    def fresh_model():
        seed_all(args.seed)
        return build_observed_model(**config).to(device)

    def load_checkpoint(path):
        saved = torch.load(path, map_location=device, weights_only=True)
        expected = {'checkpoint_schema': CHECKPOINT_SCHEMA, 'model_config': config,
                    'task_config': task, 'data_identity': identity, 'training_config': settings,
                    'commit': commit, 'device': str(device)}
        validate_checkpoint_identity(saved, expected)
        return saved

    if args.resume:
        output = args.resume.resolve().parent
        if args.resume.name != 'last.pth' or not (output / 'best.pth').is_file():
            raise ValueError('Resume needs own last.pth and adjacent best.pth')
        saved = load_checkpoint(args.resume)
        if not (output / 'preflight.json').is_file():
            raise ValueError('Resume requires the original successful preflight')
        model = fresh_model()
        model.load_state_dict(saved['state_dict'], strict=True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        optimizer.load_state_dict(saved['optimizer_state_dict'])
        first_epoch = saved['epoch'] + 1
        best_epoch, best_pop, stale, history = saved['best_epoch'], saved['best_pop'], saved['stale'], saved['history']
        if args.epochs <= first_epoch:
            raise ValueError('epochs must exceed already completed epochs')
        restore_rng(saved['rng_state'], generator, device)
    else:
        output = args.output
        output.mkdir(parents=True, exist_ok=False)
        probe = fresh_model()
        check = preflight(probe, train_ds, device, args.lr, args.weight_decay, args.clip_norm)
        write_json(output / 'preflight.json', {**check, 'model_config': config, 'commit': commit})
        del probe
        if args.check_only:
            write_json(output / 'check_report.json', {'status': 'CHECK_PASSED_NOT_TRAINED',
                'commit': commit, 'model_config': config, 'data_identity': identity, 'training_config': settings})
            print(f'CHECK_PASSED_NOT_TRAINED: {output}', flush=True)
            return
        # Discard all preflight updates and random draws; ActNorm is initialized
        # again on TRAIN observations only in the fresh production model.
        model = fresh_model()
        model.eval()
        with torch.no_grad():
            model(**prepare_inputs(future_collate_fn([train_ds[i] for i in range(2)]), model, device))
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    valid_ds = dataset(args, task, 'valid')
    if len(valid_ds) != 3696:
        raise ValueError('Validation split differs from fixed Twitter A')
    train_batches = loader(train_ds, args.batch_size, shuffle=True, generator=generator)
    valid_batches = loader(valid_ds, args.batch_size)
    info = {'route': 'observed', 'readout': BRANCH_READOUT, 'commit': commit,
            'model_config': config, 'task_config': task, 'source': index.source,
            'data_identity': identity, 'training_config': settings,
            'device': str(device), 'torch': str(torch.__version__),
            'model_dtype': str(next(model.parameters()).dtype), 'input_width': input_width(),
            'head_hidden_widths': [128, 64], 'parameter_count': sum(p.numel() for p in model.parameters()),
            'train_cascades': len(train_ds), 'valid_cascades': len(valid_ds),
            'image_mode': args.image_mode, 'image_preprocessing': image_record,
            'objective': 'log2(1+count) MSLE only; implicit observed ODE energy regularization remains',
            'training_prediction_source': 'observed', 'evaluation_prediction_source': 'observed',
            'future_ode_executed': False, 'posterior_executed': False,
            'gating_executed': model.gating_executed, 'graph_summary_used': model.graph_summary_used,
            'graph_summary_computed': True, 'graph_summary_width': 40,
            'fusion_kind': getattr(model, 'fusion_kind', 'direct_concatenation'),
            'gate_branch_order': list(model.gate_branch_order) if model.gating_executed else [],
            'gate_initialization': getattr(model, 'gate_initialization', None),
            'graph_projection_executed': model.gating_executed and model.graph_summary_used,
            'observed_projection_executed': model.gating_executed,
            'curve_encoder_executed': False, 'prior_executed': False,
            'gnn_to_concat_executed': True,
            'follower_executed': hasattr(model, 'follower'), 'observed_integral_computed': True,
            'observed_integral_used_in_readout': BRANCH_READOUT != 'h_obs',
            'observed_ode_tolerances': {'rtol': 1e-6, 'atol': 1e-6},
            'optimizer': {'name': 'AdamW', 'betas': [0.9, 0.999], 'scheduler': None},
            'resume': str(args.resume) if args.resume else None, 'test_skipped': args.skip_test}
    write_json(output / ('resume_config.json' if args.resume else 'run_config.json'), info)
    print(json.dumps({'output': str(output), **info}, ensure_ascii=False), flush=True)
    for epoch in range(first_epoch, args.epochs):
        if stale >= args.patience:
            break
        started, total, seen, steps = time.perf_counter(), 0., 0, 0
        model.train()
        for step, batch in enumerate(train_batches, 1):
            loss, norm, diagnostic = train_step(model, batch, optimizer, device, args.clip_norm, diagnose=step == 1)
            if step == 1:
                gradients = diagnostic
            b = len(batch['raw_cascade_ids'])
            total, seen, steps = total + b * loss, seen + b, step
            if args.log_every and (step == 1 or step % args.log_every == 0 or step == len(train_batches)):
                print(f'TRAIN epoch={epoch} step={step}/{len(train_batches)} samples={seen} MSLE={loss:.6g}', flush=True)
        if seen != len(train_ds) or steps != math.ceil(len(train_ds) / args.batch_size):
            raise ValueError('Training omitted or duplicated dataset rows/batches')
        validation, _ = evaluate(model, valid_batches, device)
        improved = validation['pop'] < best_pop
        if improved:
            best_pop, best_epoch, stale = validation['pop'], epoch, 0
        else:
            stale += 1
        row = {'epoch': epoch, 'optimizer_steps': steps, 'train': {'objective': total / seen, 'pop': total / seen},
               'validation': validation, 'best_epoch': best_epoch, 'best_validation_pop': best_pop,
               'last_preclip_gradient_norm': norm, 'first_batch_preclip_gradients': gradients,
               'seconds': time.perf_counter() - started}
        history.append(row)
        with (output / 'history.jsonl').open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
        payload = {'checkpoint_schema': CHECKPOINT_SCHEMA, 'model_config': config, 'task_config': task,
                   'data_identity': identity, 'training_config': settings, 'commit': commit, 'device': str(device),
                   'state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(),
                   'rng_state': capture_rng(generator, device), 'epoch': epoch, 'best_epoch': best_epoch,
                   'best_pop': best_pop, 'stale': stale, 'history': history}
        if improved:
            save_checkpoint(output / 'best.pth', payload)
        save_checkpoint(output / 'last.pth', payload)
        print(json.dumps(row, ensure_ascii=False, allow_nan=False), flush=True)
    best = load_checkpoint(output / 'best.pth')
    if best['best_epoch'] != best_epoch or best['best_pop'] != best_pop:
        raise ValueError('Best checkpoint differs from validation selection')
    model.load_state_dict(best['state_dict'], strict=True)
    validation, predictions = evaluate(model, valid_batches, device)
    write_json(output / 'valid_predictions.json', predictions)
    test = None
    if not args.skip_test:
        test_ds = dataset(args, task, 'test')
        if len(test_ds) != 3695:
            raise ValueError('Test split differs from fixed Twitter A')
        test, predictions = evaluate(model, loader(test_ds, args.batch_size), device)
        write_json(output / 'test_predictions.json', predictions)
    report = {**info, 'status': 'COMPLETE', 'completed_epochs': len(history), 'best_epoch': best_epoch,
              'best_validation_pop': best_pop, 'validation': validation, 'test': test,
              'selection_metric': 'validation observed-only unrounded log2 popularity MSLE',
              'test_used_for_selection': False}
    write_json(output / 'report.json', report)
    print(f'COMPLETE: {output / "report.json"}', flush=True)


if __name__ == '__main__':
    main()
