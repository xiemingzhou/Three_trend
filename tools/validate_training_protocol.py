"""TRAIN-only, two-example production-model protocol preflight; no full epoch."""
import argparse
import json
import math
from pathlib import Path
import pickle
import random
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--graph-data', default='twitter_A_images')
    parser.add_argument('--global-cache', type=Path, default=Path('data/twitter_A_images/global_10800.pkl'))
    parser.add_argument('--follower-cache', type=Path, default=Path('data/twitter/follower_to10800_l6_v1.pkl'))
    parser.add_argument('--target-cache', type=Path,
                        default=Path('data/twitter_A_no_images/future_to10800_tp86400_k7_v1.pkl'))
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.max_seq = 100
    if args.output.exists():
        parser.error('Use a fresh output directory')
    if subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True).strip():
        raise ValueError('Commit source changes before a recorded preflight')
    unchanged = subprocess.check_output(['git', 'diff', 'e7b1985', 'HEAD', '--', 'model',
        'data_processing', 'training/metrics.py', 'training/prior_evaluation.py'], cwd=ROOT, text=True)
    require(not unchanged, 'Model/loss/data/metric source differs from the agreed main baseline')
    args.output.mkdir(parents=True)
    print('[1/3] Protocol unit tests; runtime tests must execute in the server environment', flush=True)
    subprocess.run([sys.executable, '-B', '-m', 'unittest', 'discover', '-s', 'tests',
                    '-p', 'test_training_protocol.py', '-v'], cwd=ROOT, check=True)

    import numpy as np
    import torch
    from data_processing.future_labels import FutureLabelIndex, file_source, make_config
    from data_processing.image_preprocessing import read_image_preprocessing
    from model.utils.future_data import future_collate_fn
    from training.config import ObjectiveWeights
    from training.engine import (build_model, capture_rng, checkpoint_payload, dataset, initialize_on_training,
                                 load_training_checkpoint, restore_rng, seed_all, train_forward, train_step)
    from training.protocol import UpdateSchedule, build_optimizer, resolve_protocol, validate_optimizer

    with args.target_cache.open('rb') as handle:
        index = FutureLabelIndex(pickle.load(handle), expected_config=make_config())
    require(index.source['sha256'] == '7f7aaa865c47abe3ca09da0f287535bba90df09d65fa349a5f9eb721d457bd1c',
            'Preflight requires the frozen Twitter A task')
    metadata = read_image_preprocessing(ROOT / 'data' / args.graph_data, index.source, index.config, 100)
    require(metadata is not None and metadata['image_mode'] == 'enabled', 'Need COMPLETE enabled-image cache')
    args.image_mode = 'enabled'
    device, weights = torch.device(args.device), ObjectiveWeights()
    seed_all(args.seed)
    print('[2/3] Load TRAIN only; select shortest/longest observed cascades', flush=True)
    ds = dataset(args, index.config, 'train')
    require(len(ds) == 17248, 'Training split count differs from the control')
    lengths = [len(row) for row in ds.base.base.cascade_local_data]
    selected = [min(range(len(ds)), key=lengths.__getitem__), max(range(len(ds)), key=lengths.__getitem__)]
    require(lengths[selected[0]] < lengths[selected[1]], 'Need two unequal observed TRAIN sequences')
    def batch(single=False):
        return future_collate_fn([ds[i] for i in (selected[:1] if single else selected)])
    model = build_model('variational', index.config, device)
    initialize_on_training(model, 'variational', ds, device)
    protocol = resolve_protocol('vnoip_cosine')
    generator = torch.Generator().manual_seed(args.seed)
    base_rng = capture_rng(generator, device)
    noises = [torch.zeros(2, model.head.latent_hidden, device=device),
              torch.full((2, model.head.latent_hidden), .1, device=device)]
    model.eval()
    with torch.no_grad():
        build_optimizer(model, resolve_protocol())
        a, la = train_forward(model, 'variational', batch(), device, weights, *noises)
        restore_rng(base_rng, generator, device)
        build_optimizer(model, protocol)
        b, lb = train_forward(model, 'variational', batch(), device, weights, *noises)
    parity_max = float((a['popularity'] - b['popularity']).abs().max())
    torch.testing.assert_close(a['popularity'], b['popularity'], atol=2e-5, rtol=2e-5)
    for name in la:
        torch.testing.assert_close(la[name], lb[name], atol=2e-5, rtol=2e-5)
    del a, b, la, lb
    model.train()
    optimizer = build_optimizer(model, protocol)
    total_steps = math.ceil(len(ds) / 64) * 50
    require(total_steps == 13500, 'Formal cosine horizon differs')
    schedule = UpdateSchedule(protocol, total_steps)
    first, first_norm = train_step(model, 'variational', batch(), optimizer, device, weights, 0., schedule)
    print('[3/3] Save after one diagnostic update; compare uninterrupted and restored next update', flush=True)
    with tempfile.TemporaryDirectory(prefix='three_trend_protocol_') as folder:
        path = Path(folder) / 'diagnostic.pth'
        torch.save(checkpoint_payload(model, optimizer, 'variational', index.config, index.source, weights,
            generator, checkpoint_kind='real_cache_protocol_diagnostic', training_protocol=protocol,
            scheduler_state=schedule.state_dict(), global_step=schedule.completed_steps), path)
        def draw():
            order = torch.cat([row[0] for row in torch.utils.data.DataLoader(
                torch.utils.data.TensorDataset(torch.arange(9)), batch_size=3,
                shuffle=True, generator=generator)]).tolist()
            return (random.random(), np.random.rand(3).tolist(), torch.rand(3).tolist(),
                    torch.rand(3, device=device).cpu().tolist(), order)
        expected_draw = draw()
        uninterrupted, next_norm = train_step(model, 'variational', batch(True), optimizer, device, weights, 0., schedule)
        saved = load_training_checkpoint(path, device)
        clone = build_model('variational', index.config, device)
        clone.load_state_dict(saved['state_dict'], strict=True)
        clone.train()
        cloned_optimizer = build_optimizer(clone, protocol)
        cloned_optimizer.load_state_dict(saved['optimizer_state_dict'])
        restored = UpdateSchedule(protocol, total_steps)
        restored.load_state_dict(saved['scheduler_state'])
        validate_optimizer(clone, cloned_optimizer, protocol, expected_lr=restored.last_lr)
        restore_rng(saved['rng_state'], generator, device)
        require(draw() == expected_draw, 'Python/NumPy/Torch/CUDA/loader RNG restore differs')
        continued, _ = train_step(clone, 'variational', batch(True), cloned_optimizer, device, weights, 0., restored)
        require(restored.state_dict() == schedule.state_dict(), 'Restored scheduler update differs')
        for name, value in uninterrupted.items():
            require(math.isclose(continued[name], value, rel_tol=2e-5, abs_tol=2e-5), f'Resume loss differs: {name}')
        max_difference = 0.
        for name, value in model.state_dict().items():
            torch.testing.assert_close(clone.state_dict()[name], value, atol=2e-5, rtol=2e-5)
            if torch.is_floating_point(value):
                max_difference = max(max_difference, float((clone.state_dict()[name] - value).abs().max()))
        expected, actual = optimizer.state_dict(), cloned_optimizer.state_dict()
        require(expected['param_groups'] == actual['param_groups'], 'Restored optimizer groups differ')
        def device_summary(state_dict):
            result = {}
            for state in state_dict['state'].values():
                for name, value in state.items():
                    if torch.is_tensor(value):
                        result.setdefault(name, set()).add(str(value.device))
            return {name: sorted(devices) for name, devices in result.items()}
        optimizer_devices = {'uninterrupted': device_summary(expected), 'restored': device_summary(actual)}
        print('OPTIMIZER_STATE_DEVICES: ' + json.dumps(optimizer_devices), flush=True)
        for key, state in expected['state'].items():
            for name, value in state.items():
                torch.testing.assert_close(actual['state'][key][name], value, atol=2e-5, rtol=2e-5,
                    msg=lambda error, k=key, n=name: f'Optimizer state parameter={k}, field={n}\n{error}')
    fingerprints = {name: file_source(path) for name, path in {
        'target': args.target_cache, 'follower': args.follower_cache, 'global': args.global_cache,
        'graph_train': ROOT / 'data' / args.graph_data / 'train_t10800_s100.pkl'}.items()}
    report = {'status': 'PASS', 'training_protocol': protocol, 'task_config': index.config,
              'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
              'device': str(device), 'torch': torch.__version__, 'seed': args.seed,
              'main_model_loss_data_metrics_unchanged': True,
              'selected_train_raw_ids': [ds.rows[i]['raw_cascade_id'] for i in selected],
              'selected_lengths': [lengths[i] for i in selected], 'data_fingerprints': fingerprints,
              'optimizer_summary': validate_optimizer(model, optimizer, protocol),
              'planned_updates': total_steps, 'first_diagnostic_terms': first,
              'gradient_norms': [first_norm, next_norm], 'forward_parity_max_abs': parity_max,
              'resume_max_parameter_difference': max_difference, 'optimizer_schedule_rng_resume': True,
              'optimizer_state_devices': optimizer_devices, 'checkpoint_load_device': 'cpu',
              'production_model_updates': {'before_save': 1, 'continuation_per_path': 1},
              'validation_or_test_used': False, 'full_epoch_performed': False,
              'temporary_checkpoints_retained': False, 'resume_tolerance': {'atol': 2e-5, 'rtol': 2e-5}}
    (args.output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    print(f'PASS: training protocol real-cache preflight; report={args.output / "report.json"}', flush=True)


if __name__ == '__main__':
    main()
