"""Six frozen ablations: replay validation first, then evaluate test without training.

Each worker imports the ORIGINAL training commit in a separate Python process.
The coordinator and all output live outside the original training directories.
"""
import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tarfile


ROOT = Path(__file__).resolve().parents[1]
RUNS = (
    ('A1', 'h_obs', '8048c956d33582f4722888aa2becd03eb4ab329c',
     'twitter_A_h_obs_train_seed7_20261104_063507'),
    ('A2', 'h_obs_integral', 'f66a3a4c8d36703f29129d84b3030067c7cff553',
     'twitter_A_h_obs_integral_train_seed7_20261104_143523'),
    ('A3', 'h_obs_integral_follower', '5c88d9ba79f7744d38572d8106142ef306390712',
     'twitter_A_h_obs_integral_follower_train_seed7_20261105_022030'),
    ('A4', 'h_obs_integral_follower_graph', 'fa5065de4059bc7d133ffde4910c24c347052bd8',
     'twitter_A_h_obs_integral_follower_graph_train_seed7_20261105_101655'),
    ('A5', 'main_upper', 'e7f426738330c70abee005b91f7056ff06a60be1',
     'twitter_A_main_upper_train_seed7_20261105_193343'),
    ('A6', 'main_upper_no_graph_gate', '3241eb1799406e0e55068787ab42fca912ead73e',
     'twitter_A_main_upper_no_graph_gate_train_seed7_20261107_144406'),
)
FILES = ('best.pth', 'report.json', 'history.jsonl', 'valid_predictions.json')
RECIPE = dict(batch_size=64, lr=.001, weight_decay=1e-6, clip_norm=5.,
              patience=10, seed=7, max_seq=100)
RAW_SHA = '7f7aaa865c47abe3ca09da0f287535bba90df09d65fa349a5f9eb721d457bd1c'
ATOL = RTOL = 1e-6


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            h.update(block)
    return {'sha256': h.hexdigest(), 'bytes': Path(path).stat().st_size}


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT).decode('utf-8').strip()


def metadata(directory, spec):
    key, readout, commit, name = spec
    directory = Path(directory).resolve()
    report = read(directory / 'report.json')
    history = [json.loads(line) for line in (directory / 'history.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    require(report.get('status') == 'COMPLETE' and report.get('route') == 'observed', f'{key}: incomplete/non-observed run')
    require(report['commit'] == commit and report['readout'] == readout, f'{key}: wrong training commit/readout')
    require(report['training_config'] == RECIPE, f'{key}: training recipe differs')
    require(report['model_config'] == dict(readout=readout, attribute_graph_direction='bidirectional',
                                          observed_otreg_strength=.1), f'{key}: model config differs')
    require(report.get('test_skipped') is True and report.get('test') is None, f'{key}: test already recorded')
    require(not any((directory / p).exists() for p in ('test_predictions.json', 'final_test_report.json')),
            f'{key}: existing test result; inspect before proceeding')
    require([x['epoch'] for x in history] == list(range(len(history))), f'{key}: discontinuous history')
    require(all(x['optimizer_steps'] == 270 for x in history), f'{key}: update count differs')
    best = min(history, key=lambda x: x['validation']['pop'])
    require(best['epoch'] == report['best_epoch'] and best['validation']['pop'] == report['best_validation_pop'],
            f'{key}: best selection differs from unrounded validation minimum')
    require(report['data_identity']['raw_sha256'] == RAW_SHA and report['data_identity']['raw_bytes'] == 925310757,
            f'{key}: raw data identity differs')
    if (directory / 'run_config.json').is_file():
        config = read(directory / 'run_config.json')
        for field in ('commit', 'model_config', 'data_identity', 'task_config', 'training_config'):
            require(config[field] == report[field], f'{key}: config/report mismatch: {field}')
    return {'id': key, 'readout': readout, 'training_commit': commit, 'run_dir': str(directory),
            'best_epoch': report['best_epoch'], 'best_validation_pop': report['best_validation_pop'],
            'files': {p: digest(directory / p) for p in FILES}, 'data_identity': report['data_identity'],
            'task_config': report['task_config'], 'model_config': report['model_config']}


def locate(roots, overrides):
    result = {}
    explicit = {}
    for argument in overrides:
        key, sep, value = argument.partition('=')
        require(sep and key in {s[0] for s in RUNS} and key not in explicit, 'Use distinct --run-dir A1=/absolute/path')
        explicit[key] = Path(value).resolve()
    for spec in RUNS:
        key, _, _, name = spec
        candidates = {explicit[key]} if key in explicit else {
            (Path(root) / name).resolve() for root in roots if (Path(root) / name).is_dir()}
        require(len(candidates) == 1, f'{key}: expected one run directory, found {sorted(map(str, candidates))}; use --run-dir {key}=PATH')
        result[key] = metadata(candidates.pop(), spec)
    return result


def data_paths(root):
    root = Path(root).resolve() / 'data'
    return {**{f'graph_{split}': root / 'twitter_A_images' / f'{split}_t10800_s100.pkl'
               for split in ('train', 'valid', 'test')},
            'target': root / 'twitter_A_no_images/future_to10800_tp86400_k7_v1.pkl',
            'follower': root / 'twitter/follower_to10800_l6_v1.pkl',
            'global': root / 'twitter_A_images/global_10800.pkl',
            'image_preprocessing': root / 'twitter_A_images/image_preprocessing.json'}


def check_data(root, jobs):
    reference = jobs['A1']['data_identity']
    for key, job in jobs.items():
        require(job['data_identity'] == reference and job['task_config'] == jobs['A1']['task_config'],
                f'{key}: six runs do not share exactly the same data/task')
    actual = {}
    for key, path in data_paths(root).items():
        print(f'HASH {key}: {path}', flush=True)
        actual[key] = digest(path)
        require(actual[key] == reference[key], f'Data cache mismatch: {key}')
    return actual


def extract_source(commit, destination):
    """Git-export tracked source only; no checkout, fetch, symlinks or training."""
    payload = subprocess.check_output(['git', 'archive', commit], cwd=ROOT)
    destination = Path(destination).resolve()
    destination.mkdir()
    with tarfile.open(fileobj=io.BytesIO(payload), mode='r:') as archive:
        for member in archive:
            target = (destination / member.name).resolve()
            require(target.is_relative_to(destination), 'Unsafe path in source archive')
            require(member.isdir() or member.isfile(), 'Links/special files refused in source snapshot')
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(archive.extractfile(member).read())
    return hashlib.sha256(payload).hexdigest()


def check_checkpoint(saved, job, report):
    require(saved.get('checkpoint_schema') == 'observed_popularity_training_v1', 'Unexpected checkpoint schema')
    for field in ('commit', 'model_config', 'data_identity', 'task_config', 'training_config', 'device'):
        require(saved.get(field) == report[field], f'Checkpoint/report mismatch: {field}')
    require(saved['epoch'] == saved['best_epoch'] == job['best_epoch'], 'Checkpoint is not the selected best epoch')
    require(saved['best_pop'] == job['best_validation_pop'], 'Checkpoint best score mismatch')


def compare_predictions(actual, original, aggregate, historical_score):
    require(len(actual) == len(original) == 3696, 'Validation size mismatch')
    maximum = 0.
    for new, old in zip(actual, original):
        require(new['raw_cascade_id'] == old['raw_cascade_id'] and
                new['target_popularity'] == old['target_popularity'], 'Validation ID order/target mismatch')
        a, b = new['popularity'], old['popularity']
        require(math.isfinite(a) and math.isfinite(b), 'Nonfinite validation prediction')
        delta = abs(a - b)
        maximum = max(maximum, delta)
        require(delta <= ATOL + RTOL * abs(b), f'Validation prediction mismatch at {new["raw_cascade_id"]}: {delta}')
    require(abs(aggregate - historical_score) <= 1e-6, 'Validation MSLE did not reproduce')
    return {'atol': ATOL, 'rtol': RTOL, 'max_absolute_prediction_difference': maximum,
            'MSLE_absolute_difference': abs(aggregate - historical_score)}


def worker(job_file):
    job = read(job_file)
    snapshot, output = Path(job['snapshot']), Path(job['output'])
    sys.path.insert(0, str(snapshot))
    # Original CascadeData resolves data/... relative to cwd. Only cached data
    # is read there; all imports come from the absolute source snapshot.
    os.chdir(job['data_root'])
    import importlib.metadata
    from types import SimpleNamespace
    import torch
    from training.engine import seed_all, dataset, loader
    from training.observed import evaluate
    from model.observed_popularity import build_observed_model
    from data_processing.future_labels import FutureLabelIndex, make_config
    import pickle
    seed_all(7)
    device = torch.device(job['device'])
    require(device.type == 'cuda' and torch.cuda.is_available(), 'Formal evaluation requires the original CUDA runtime')
    report = read(Path(job['run_dir']) / 'report.json')
    require(report['torch'] == str(torch.__version__), 'PyTorch differs from original training')
    require(str(device) == report['device'], 'Use original logical CUDA device (set CUDA_VISIBLE_DEVICES outside Python)')
    runtime = {'device': str(device), 'gpu': torch.cuda.get_device_name(device), 'torch': str(torch.__version__),
               'gpu_uuid': str(getattr(torch.cuda.get_device_properties(device), 'uuid', 'unavailable')),
               'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'), 'python': sys.version,
               'torch_cuda': torch.version.cuda, 'cudnn': torch.backends.cudnn.version(),
               'tf32_matmul': torch.backends.cuda.matmul.allow_tf32, 'tf32_cudnn': torch.backends.cudnn.allow_tf32,
               'deterministic': torch.are_deterministic_algorithms_enabled(),
               'cudnn_benchmark': torch.backends.cudnn.benchmark, 'threads': torch.get_num_threads(),
               'versions': {name: importlib.metadata.version(name) for name in ('torch-geometric', 'torchdiffeq', 'numpy')}}
    # Training reports pinned PyTorch, but did not record every dependency.
    # Record installed versions and require exact parity with validation replay;
    # prediction-level replay supplies the numerical compatibility evidence.
    if job['phase'] == 'test':
        require(runtime == job['validation_runtime'], 'Runtime differs from validation replay')
    write(output / 'runtime.json', runtime)
    saved = torch.load(Path(job['run_dir']) / 'best.pth', map_location='cpu', weights_only=True)
    check_checkpoint(saved, job, report)
    paths = data_paths(job['data_root'])
    with paths['target'].open('rb') as handle:
        index = FutureLabelIndex(pickle.load(handle))
    require(index.config == saved['task_config'] == make_config(), 'Expected frozen 3h/24h seven-bin task')
    require(index.source['sha256'] == RAW_SHA and index.source['bytes'] == 925310757, 'Target source identity mismatch')
    model = build_observed_model(**saved['model_config']).to(device)
    model.load_state_dict(saved['state_dict'], strict=True)
    model.eval()
    before = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    require(all(p.dtype == torch.float32 for p in model.parameters()), 'Expected original float32 model')
    split = 'valid' if job['phase'] == 'validate' else 'test'
    args = SimpleNamespace(graph_data='twitter_A_images', follower_cache=paths['follower'],
                           global_cache=paths['global'], target_cache=paths['target'],
                           max_seq=100, image_mode='enabled')
    ds = dataset(args, index.config, split)
    require(len(ds) == (3696 if split == 'valid' else 3695), 'Wrong split size')
    with torch.no_grad():
        summary, predictions = evaluate(model, loader(ds, saved['training_config']['batch_size']), device)
    require(all(torch.equal(value.detach().cpu(), before[key]) for key, value in model.state_dict().items()),
            'Evaluation changed model parameters/buffers (including ActNorm)')
    require(all(p.grad is None for p in model.parameters()), 'Evaluation produced gradients')
    expected = [(row['raw_cascade_id'], row['future_increment']) for row in ds.rows]
    actual = [(row['raw_cascade_id'], row['target_popularity']) for row in predictions]
    require(actual == expected and len({x[0] for x in actual}) == len(actual), 'Prediction IDs/targets differ from frozen split')
    summary['log_mape_unrounded'] = math.fsum(
        abs(math.log2(r['popularity'] + 2) - math.log2(r['target_popularity'] + 2)) /
        math.log2(r['target_popularity'] + 2) for r in predictions) / len(predictions)
    write(output / f'{split}_predictions.json', predictions)
    comparison = None
    if split == 'valid':
        comparison = compare_predictions(predictions, read(Path(job['run_dir']) / 'valid_predictions.json'),
                                         summary['pop'], report['validation']['pop'])
    # Hashes also detect another process replacing a source artifact mid-evaluation.
    require({p: digest(Path(job['run_dir']) / p) for p in FILES} == job['files'], 'Original training artifacts changed')
    result = {'status': 'VALIDATION_MATCHED' if split == 'valid' else 'TEST_COMPLETE', 'id': job['id'],
              'training_commit': job['training_commit'], 'best_epoch': job['best_epoch'],
              'metrics': summary, 'validation_comparison': comparison, 'runtime': runtime,
              'optimizer_updates': 0, 'parameters_and_buffers_unchanged': True,
              'test_used_for_selection': False}
    write(output / 'result.json', result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


def run(args):
    require(not git('status', '--porcelain', '--untracked-files=normal'), 'Commit evaluator source before formal evaluation')
    output = args.output.resolve()
    data_root = args.data_root.resolve()
    previous = None
    if args.phase == 'validate':
        jobs = locate(args.run_root, args.run_dir)
    else:
        require(args.validation_dir is not None, 'Test requires --validation-dir from six successful replays')
        previous = read(args.validation_dir / 'report.json')
        require(previous['status'] == 'ALL_VALIDATION_MATCHED_NOT_TESTED', 'Validation gate is not complete')
        require(previous['evaluator_commit'] == git('rev-parse', 'HEAD'), 'Use the same evaluator commit')
        require(previous['evaluator_file'] == digest(Path(__file__)), 'Evaluator script changed since replay')
        require(previous['data_root'] == str(data_root) and previous['device'] == args.device,
                'Data root/device differs from replay')
        jobs = {spec[0]: metadata(previous['jobs'][spec[0]]['run_dir'], spec) for spec in RUNS}
        require(jobs == previous['jobs'], 'Frozen inputs changed after validation replay')
    require(not output.exists(), 'Choose a new output directory; existing results are preserved')
    for job in jobs.values():
        require(not output.is_relative_to(Path(job['run_dir'])), 'Evaluation output must be outside training run directories')
    require(not output.is_relative_to(data_root / 'data'), 'Evaluation output must be outside data caches')
    output.mkdir(parents=True)
    progress = {'status': 'RUNNING', 'phase': args.phase, 'evaluator_commit': git('rev-parse', 'HEAD'),
                'evaluator_file': digest(Path(__file__)), 'device': args.device,
                'data_root': str(data_root), 'jobs': jobs, 'results': {}, 'optimizer_updates': 0}
    try:
        progress['cache_files'] = check_data(data_root, jobs)
        if previous is not None:
            require(progress['cache_files'] == previous['cache_files'], 'Cache fingerprints changed since replay')
            registry = ROOT / 'outputs/observed_final_test_registry'
            registry.mkdir(parents=True, exist_ok=True)
            # Reserve all six before loading any test graph. Claims prevent an
            # accidental second test under a different output in this checkout.
            claim_paths = [registry / (jobs[s[0]]['files']['best.pth']['sha256'] + '.json') for s in RUNS]
            require(not any(p.exists() for p in claim_paths), 'A test claim already exists; inspect its output/status before retrying')
            for spec, path in zip(RUNS, claim_paths):
                with path.open('x', encoding='utf-8') as handle:
                    json.dump({'id': spec[0], 'output': str(output), 'checkpoint': jobs[spec[0]]}, handle)
        write(output / 'report.json', progress)
        for spec in RUNS:
            key = spec[0]
            directory = output / key
            directory.mkdir()
            snapshot = directory / 'original_source'
            archive_hash = extract_source(spec[2], snapshot)
            job = {**jobs[key], 'snapshot': str(snapshot), 'output': str(directory),
                   'data_root': str(data_root), 'device': args.device, 'phase': args.phase}
            if previous is not None:
                require(archive_hash == previous['results'][key]['source_archive_sha256'], 'Original source export changed')
                job['validation_runtime'] = previous['results'][key]['runtime']
            job_path = directory / 'job.json'
            write(job_path, job)
            print(f'{args.phase.upper()} {key}: original commit {spec[2]} / {job["run_dir"]}', flush=True)
            with (directory / 'worker.log').open('w', encoding='utf-8') as handle:
                subprocess.run([sys.executable, '-B', '-u', str(Path(__file__).resolve()), '--worker', str(job_path)],
                               cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT, check=True)
            result = read(directory / 'result.json')
            result['source_archive_sha256'] = archive_hash
            progress['results'][key] = result
            require(all(digest(Path(job['run_dir']) / p) == job['files'][p] for p in FILES), 'Training input changed')
            write(output / 'report.json', progress)
        if args.phase == 'test':
            reference_ids = read(output / 'A1/test_predictions.json')
            reference_ids = [(r['raw_cascade_id'], r['target_popularity']) for r in reference_ids]
            for key, *_ in RUNS:
                other = [(r['raw_cascade_id'], r['target_popularity']) for r in read(output / key / 'test_predictions.json')]
                require(other == reference_ids, f'{key}: test ID order/targets differ across ablations')
        require(check_data(data_root, jobs) == progress['cache_files'], 'Data caches changed during evaluation')
        progress['status'] = 'ALL_VALIDATION_MATCHED_NOT_TESTED' if args.phase == 'validate' else 'ALL_TESTS_COMPLETE'
        write(output / 'report.json', progress)
        rows = ['| 实验 | MSLE | log MAPE | raw MAE | raw RMSE | raw R² | best epoch |',
                '|---|---:|---:|---:|---:|---:|---:|']
        for key, *_ in RUNS:
            result = progress['results'][key]
            m = result['metrics']['detailed']
            rows.append(f'| {key} | {m["log2"]["msle"]:.9f} | {result["metrics"]["log_mape_unrounded"]:.9f} | '
                        f'{m["raw"]["mae"]:.9f} | {m["raw"]["rmse"]:.9f} | {m["raw"]["r2"]:.9f} | {result["best_epoch"]} |')
        (output / 'summary.md').write_text('# ' + progress['status'] + '\n\n' + '\n'.join(rows) + '\n', encoding='utf-8')
        print(f'{progress["status"]}: {output / "report.json"}', flush=True)
    except Exception as error:
        progress.update(status='FAILED', error=f'{type(error).__name__}: {error}')
        write(output / 'report.json', progress)
        raise


def main():
    if len(sys.argv) == 3 and sys.argv[1] == '--worker':
        worker(Path(sys.argv[2]))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('validate', 'test'), required=True)
    parser.add_argument('--run-root', type=Path, action='append', default=[], help='Parent directory of original run folders; repeatable')
    parser.add_argument('--run-dir', action='append', default=[], help='Explicit A1=/path/to/run; overrides discovery')
    parser.add_argument('--data-root', type=Path, required=True, help='Existing Three_trend project containing data/')
    parser.add_argument('--validation-dir', type=Path)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args)


if __name__ == '__main__':
    main()
