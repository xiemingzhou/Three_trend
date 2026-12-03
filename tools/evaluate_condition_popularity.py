"""Evaluate the validation-selected deterministic scalar checkpoint."""
import argparse
import json
import math
from pathlib import Path
import pickle
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from data_processing.future_labels import FutureLabelIndex, check_future_bins, file_source
from training.config import DETERMINISTIC_ROUTE, model_config, normalize_model_config
from training.engine import build_model, dataset, evaluate, loader, load_training_checkpoint
from training.input_identity import fingerprint_inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--graph-data', required=True)
    parser.add_argument('--global-cache', type=Path, required=True)
    parser.add_argument('--follower-cache', type=Path, required=True)
    parser.add_argument('--target-cache', type=Path, required=True)
    parser.add_argument('--future-bins', type=int, help='Check the original target cache')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--split', choices=('valid', 'test'), default='valid')
    parser.add_argument('--validation-atol', type=float, default=1e-5)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not math.isfinite(args.validation_atol) or args.validation_atol <= 0:
        parser.error('validation-atol must be finite and positive')
    if args.output.exists():
        parser.error('Output already exists; use a fresh directory')
    saved = load_training_checkpoint(args.checkpoint, torch.device('cpu'))
    if (saved.get('checkpoint_kind') != 'epoch_training' or saved['route'] != DETERMINISTIC_ROUTE
            or saved['epoch'] != saved['best_epoch']):
        raise ValueError('Need the validation-selected deterministic best.pth')
    with args.target_cache.open('rb') as handle:
        index = FutureLabelIndex(pickle.load(handle))
    task = index.config
    check_future_bins(task, args.future_bins)
    if task != saved['task_config']:
        raise ValueError('Checkpoint and target time/count configurations differ')
    config = normalize_model_config(saved['model_config'])
    model_options = {key: config[key] for key in ('fusion', 'attribute_graph_direction', 'observed_otreg_strength')}
    if config != model_config(DETERMINISTIC_ROUTE, task, **model_options):
        raise ValueError('Unsupported deterministic checkpoint model configuration')
    training_config = saved['training_config']
    args.max_seq = training_config['max_seq']
    identity, image_record = fingerprint_inputs(args, index, (args.split,))
    expected = {key: value for key, value in saved['data_identity'].items()
                if not key.startswith('graph_') or key == 'graph_' + args.split}
    if identity != expected:
        names = sorted(key for key in identity.keys() | expected.keys() if identity.get(key) != expected.get(key))
        raise ValueError('Checkpoint/input identity differs: ' + ', '.join(names))
    args.image_mode = image_record['image_mode'] if image_record else 'unrecorded'
    device = torch.device(args.device)
    model = build_model(DETERMINISTIC_ROUTE, task, device, **model_options)
    model.load_state_dict(saved['state_dict'], strict=True)
    ds = dataset(args, task, args.split)
    batches = loader(ds, training_config['batch_size'], route=DETERMINISTIC_ROUTE)
    metrics, predictions = evaluate(model, DETERMINISTIC_ROUTE, batches, device, training_config['seed'])
    check = None
    if args.split == 'valid':
        difference = abs(metrics['pop'] - saved['best_pop'])
        check = {'expected': saved['best_pop'], 'actual': metrics['pop'], 'absolute_difference': difference,
                 'atol': args.validation_atol, 'passed': difference <= args.validation_atol}
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    report = {'status': 'BASELINE_MISMATCH' if check and not check['passed'] else 'COMPLETE',
              'route': DETERMINISTIC_ROUTE, 'task_training': False, 'split': args.split,
              'best_epoch': saved['best_epoch'], 'best_validation_pop': saved['best_pop'],
              'checkpoint': {**file_source(args.checkpoint), 'commit': saved.get('commit')},
              'commit': commit, 'device': str(device), 'image_mode': args.image_mode,
              'model_config': config, 'task_config': task, 'data_identity_checked': identity,
              'validation_check': check, args.split: metrics}
    args.output.mkdir(parents=True, exist_ok=False)
    for name, content in (('report.json', report), (f'{args.split}_predictions.json', predictions)):
        (args.output / name).write_text(json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False),
                                        encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    if report['status'] != 'COMPLETE':
        raise SystemExit('Best validation score was not reproduced; inspect checkpoint device and inputs')


if __name__ == '__main__':
    main()
