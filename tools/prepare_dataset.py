"""Dataset-specific preparation around the unchanged Three_trend train/eval path."""
import argparse
import gc
import importlib.metadata
import inspect as inspect_module
import json
import os
import pickle
import platform
import random
import socket
import subprocess
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_processing.dataset_protocol import (WEIBO_DEDUPLICATION_POLICY, audit_raw, cache_names,
    check_runtime_versions, comparison_columns, dataset_config, deduplicate_weibo_reposts, digest,
    frozen_raw_identity, frozen_splits, raw_for_setting, read_raw, require, source_matches, task_config, train_arguments,
    validate_raw_structure, verify_global, verify_graph)
from data_processing.follower_bins import prepare_records as prepare_followers
from data_processing.future_labels import (DEFAULT_FUTURE_BINS, FutureLabelIndex, file_source,
                                           prepare_records as prepare_targets)
from data_processing.image_preprocessing import read_image_preprocessing
from data_processing.image_media import CascadeImages

WEIBO_DEDUPLICATED_FILE = 'weibo_deduplicated.pkl'
HASHTAG_FUSION = 'observed-follower'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    with Path(path).open('x', encoding='utf-8') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')


def dump(path, value):
    with Path(path).open('xb') as handle:
        pickle.dump(value, handle, protocol=4)


def load(path):
    with Path(path).open('rb') as handle:
        return pickle.load(handle)


def git(*args):
    return subprocess.check_output(['git', '-C', str(ROOT), *args], text=True).strip()


def code_identity():
    require(not git('status', '--porcelain'), 'Commit source changes before a recorded server job')
    return git('rev-parse', 'HEAD')


def fingerprints(data, names):
    return {key: {k: v for k, v in file_source(data / name).items() if k != 'path'}
            for key, name in names.items()}


def graph_name(data):
    # The existing dataset loader reads ROOT/data/<graph-data>; do not change it.
    return str(data.resolve().relative_to((ROOT / 'data').resolve())).replace(os.sep, '/')


def follower_payload(raw, source, config, observation):
    result = prepare_followers(raw, observation, 6, user_schema=config['user_schema'])
    if config['user_schema'] != 'twitter':
        result['config']['user_attribute_schema'] = config['user_schema']
    result['source'] = {**source, 'attribute_time': 'not recorded; dataset-level attribute protocol'}
    return result


def weibo_source_details(record):
    return {key: record[key] for key in ('source', 'original_source', 'deduplication', 'time_origin')}


def verify_weibo_original_source(record, config):
    require(source_matches(frozen_raw_identity(config), record.get('original_source', {}))
            and record.get('deduplication', {}).get('policy') == WEIBO_DEDUPLICATION_POLICY,
            'Need the frozen original Weibo source and a keep-last deduplication report')


def checked_hashtag_gallery(photos, raw_path):
    require(photos is not None and photos.is_dir() and photos.name == 'photos',
            'Hashtag needs the downloaded photos directory')
    gallery_source = photos.resolve().parent / 'datasets.pkl'
    require(gallery_source.is_file() and gallery_source.samefile(raw_path),
            'Gallery datasets.pkl must point to the same cleaned input')
    return photos.resolve()


def inspect_hashtag(raw, source, config, photos, future_bins=DEFAULT_FUTURE_BINS):
    from PIL import Image
    settings = {}
    for observation, prediction in config['settings']:
        selected = raw_for_setting(raw, config, observation)
        audit = audit_raw(selected, source, {**config, 'settings': [[observation, prediction]]}, future_bins)
        key = f'o{observation}_p{prediction}'
        counts, paths = Counter(), set()
        for cid, events in selected[0].items():
            images = CascadeImages(photos.parent, cid, events, observation, 100, user_sequence=True)
            counts.update(images.stats)
            counts['cascades_with_matched_slots'] += images.stats['unique_image_files'] > 0
            paths.update(path for slots in images.slots.values() for path in slots if path is not None)
        sample = random.Random(7).sample(sorted(paths), min(64, len(paths)))
        decoded = 0
        for path in sample:
            try:
                with Image.open(path) as image:
                    image.convert('RGB').load()
                decoded += 1
            except (OSError, ValueError, Image.DecompressionBombError):
                continue
        require(decoded > 0, f'{key}: no decodable observed sample images')
        settings[key] = {**audit['settings'][key], 'structure': audit['structure'],
                         'split_counts': audit['split_counts'],
                         'split_identity_sha256': audit['split_identity_sha256'],
                         'images': {**counts, 'decode_sample': len(sample), 'decoded': decoded}}
        print(f'Hashtag {key}: {settings[key]["images"]}', flush=True)
    return {'status': 'PASS', 'dataset': 'hashtag', 'source': source,
            'photos': str(photos), 'split_seed': 0, 'training_seed': 7, 'settings': settings}


def inspect(args, config, commit, future_bins=DEFAULT_FUTURE_BINS):
    require(args.raw is not None, 'inspect requires --raw')
    require(not args.output.exists(), 'Output exists; choose a new inspection directory')
    raw, source = read_raw(args.raw, config)
    if args.dataset == 'weibo':
        raw, deduplication = deduplicate_weibo_reposts(raw, config['settings'])
    if args.dataset == 'hashtag':
        photos = checked_hashtag_gallery(args.photos, args.raw)
        result = inspect_hashtag(raw, source, config, photos, future_bins)
    else:
        result = audit_raw(raw, source, config, future_bins)
    result.update(commit=commit, dataset_config_sha256=digest(config), optimizer_updates=0)
    args.output.mkdir(parents=True)
    if args.dataset == 'weibo':
        cleaned_path = args.output / WEIBO_DEDUPLICATED_FILE
        dump(cleaned_path, raw)
        result.update(source=file_source(cleaned_path), original_source=source,
                      deduplication=deduplication, time_origin='stored Weibo relative seconds')
    write(args.output / 'report.json', result)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)
    print('INSPECT_COMPLETE:', args.output / 'report.json', flush=True)


def prepare(args, config, commit, task):
    require(args.raw is not None and args.audit_report is not None, 'prepare requires --raw and --audit-report')
    data = args.output_data
    graph_name(data)
    require(not data.exists(), 'Cache directory exists; preserve partial/previous outputs')
    runtime = confirmed_environment()
    audit = read(args.audit_report)
    require(audit.get('status') == 'PASS' and audit['dataset'] == args.dataset
            and audit['dataset_config_sha256'] == digest(config) and audit['commit'] == commit,
            'Inspection report is not PASS for this dataset/config/commit')
    input_path = args.raw
    source_details = {}
    if args.dataset == 'weibo':
        verify_weibo_original_source(audit, config)
        require(source_matches(file_source(args.raw), audit['original_source']),
                'Inspection/original Weibo identity differs')
        input_path = args.audit_report.parent / WEIBO_DEDUPLICATED_FILE
        source_details = weibo_source_details(audit)
    raw, source = read_raw(input_path, config,
                           expected_source=audit['source'] if args.dataset == 'weibo' else None)
    require(source_matches(source, audit['source']), 'Inspection/input identity differs')
    setting_audit, photos = audit, None
    if args.dataset == 'hashtag':
        setting_audit = audit['settings'][f'o{args.observation}_p{args.prediction}']
        photos = checked_hashtag_gallery(Path(audit['photos']), input_path)
    raw = raw_for_setting(raw, config, args.observation)
    validate_raw_structure(raw, {**config, 'settings': [[args.observation, args.prediction]]}
                           if args.dataset == 'hashtag' else config)
    splits = frozen_splits(raw[0])
    require(digest(splits) == setting_audit['split_identity_sha256'], 'Inspection split identity differs')
    names = cache_names(args.observation, args.prediction, task['future_bins'])
    child_environment = {**os.environ, 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'}
    if args.dataset in ('weibo', 'hashtag'):
        targets = prepare_targets(raw[0], source, args.observation, args.prediction, task['future_bins'])
        followers = follower_payload(raw, source, config, args.observation)
        del raw
        gc.collect()
        data.mkdir(parents=True)
        # Relative links work on both /mnt/network_data (158) and /mnt/share (151).
        (data / 'datasets.pkl').symlink_to(os.path.relpath(input_path.resolve(), data.resolve()))
        if photos is not None:
            (data / 'photos').symlink_to(os.path.relpath(photos, data.resolve()), target_is_directory=True)
        dump(data / names['target'], targets)
        dump(data / names['follower'], followers)
        subprocess.run([sys.executable, '-B', '-u', str(ROOT / 'gen_emb.py'),
            '--dataset=' + args.dataset, '--data=' + str(data) + os.sep, '--image_mode=' + config['image_mode'],
            '--observation_time=' + str(args.observation), '--prediction_time=' + str(args.prediction),
            '--max_seq=100'], cwd=ROOT, env=child_environment, check=True)
    else:
        require(args.reference_data is not None, 'Twitter requires --reference-data with frozen original caches')
        require(file_source(args.reference_data / 'datasets.pkl')['sha256'] == source['sha256'],
                'Twitter reference/raw differs')
        if [args.observation, args.prediction] == [10800, 86400]:
            # Expose old features through new relative links, without re-encoding or editing them.
            data.mkdir(parents=True)
            (data / 'datasets.pkl').symlink_to(os.path.relpath(args.raw.resolve(), data.resolve()))
            for key in ('global', 'image_preprocessing', 'graph_train', 'graph_valid', 'graph_test'):
                path = (args.reference_data / names[key]).resolve()
                require(path.is_file(), 'Missing original Twitter reference cache: ' + str(path))
                (data / names[key]).symlink_to(os.path.relpath(path, data.resolve()))
            dump(data / names['target'], prepare_targets(raw[0], source, 10800, 86400, task['future_bins']))
            dump(data / names['follower'], follower_payload(raw, source, config, 10800))
        del raw
        gc.collect()
        if [args.observation, args.prediction] != [10800, 86400]:
            subprocess.run([sys.executable, '-B', '-u', str(ROOT / 'tools/prepare_observation_setting.py'),
                '--observation', str(args.observation), '--prediction', str(args.prediction),
                '--reference-data', str(args.reference_data), '--output-data', str(data),
                '--future-bins', str(task['future_bins'])],
                cwd=ROOT, env=child_environment, check=True)
            link = data / 'datasets.pkl'
            require(link.is_symlink() and link.resolve() == args.raw.resolve(), 'Unexpected Twitter source link')
            link.unlink()
            link.symlink_to(os.path.relpath(args.raw.resolve(), data.resolve()))
            photos = data / 'photos'
            if photos.is_symlink():
                source_photos = photos.resolve()
                photos.unlink()
                photos.symlink_to(os.path.relpath(source_photos, data.resolve()), target_is_directory=True)
    write(data / 'frozen_split_ids.json', splits)
    record = {'status': 'COMPLETE', 'dataset': args.dataset, 'commit': commit,
              'dataset_config_sha256': digest(config), **source_details, 'source': source, 'task_config': task,
              'split_identity_sha256': digest(splits), 'image_mode': config['image_mode'],
              'cache_files': fingerprints(data, names), 'validation_required': True,
              'preprocessing_environment': runtime}
    if photos is not None:
        record.update(photos=str(photos), audited_images=setting_audit['images'])
    write(data / 'dataset_preparation.json', record)
    print('PREPARE_COMPLETE:', data / 'dataset_preparation.json', flush=True)


def prepared(args, config, task):
    data = args.output_data
    graph_name(data)
    record = read(data / 'dataset_preparation.json')
    require(record['status'] == 'COMPLETE' and record['dataset'] == args.dataset
            and record['dataset_config_sha256'] == digest(config) and record['task_config'] == task,
            'Preparation dataset/config/task differs')
    if args.dataset == 'weibo':
        verify_weibo_original_source(record, config)
        require(source_matches(file_source(data / 'datasets.pkl'), record['source']),
                'Prepared deduplicated Weibo source fingerprint changed')
    names = cache_names(args.observation, args.prediction, task['future_bins'])
    require(record['cache_files'] == fingerprints(data, names), 'Prepared cache fingerprints changed')
    require(digest(read(data / 'frozen_split_ids.json')) == record['split_identity_sha256'], 'Frozen IDs changed')
    metadata = read_image_preprocessing(data, record['source'], task, 100)
    require(metadata is not None and metadata['image_mode'] == config['image_mode'],
            'Wrong image mode')
    return record, names


def validate(args, config, commit, task):
    require(not args.output.exists(), 'Validation output exists')
    runtime = confirmed_environment()
    record, names = prepared(args, config, task)
    require(record['commit'] == commit, 'Preparation and validation commits differ')
    data = args.output_data
    raw, source = read_raw(data / 'datasets.pkl', config,
                           expected_source=record['source'] if args.dataset == 'weibo' else None)
    raw = raw_for_setting(raw, config, args.observation)
    validate_raw_structure(raw, {**config, 'settings': [[args.observation, args.prediction]]}
                           if args.dataset == 'hashtag' else config)
    frozen = frozen_splits(raw[0])
    require(read(data / 'frozen_split_ids.json') == frozen
            and digest(frozen) == record['split_identity_sha256'], 'Frozen split IDs changed')
    payload = load(data / names['target'])
    index = FutureLabelIndex(payload, expected_source=source, expected_config=task)
    from tools.validate_future_labels import independent_recount
    recount = independent_recount(index, raw[0])
    followers = load(data / names['follower'])
    expected_followers = follower_payload(raw, source, config, args.observation)
    require(followers['config'] == expected_followers['config']
            and followers['records'] == expected_followers['records']
            and all(followers['source'][k] == source[k] for k in ('sha256', 'bytes')),
            'Follower attributes/features/source differ from full raw recount')
    verify_global(load(data / names['global'])[2], frozen, index)
    del raw, expected_followers
    gc.collect()
    joined = {}
    for split in ('train', 'valid', 'test'):
        parts = load(data / names['graph_' + split])
        joined[split] = verify_graph(parts, split, frozen, index, followers,
                                    args.observation, config['image_mode'])
        if args.dataset == 'hashtag':
            joined[split]['active_image_slots'] = int(sum(sum(row) for cascade in parts[11] for row in cascade))
        del parts
    if args.dataset == 'hashtag':
        require(any(split['active_image_slots'] for split in joined.values()), 'Hashtag caches contain no encoded images')
    del followers
    gc.collect()
    # Import real neural dependencies only in this explicit server validation phase.
    import torch
    from training.engine import (build_model, dataset, fixed_prior_noise, initialize_on_training,
                                 loader, prepare_inputs, seed_all)
    seed_all(7)
    device = torch.device(args.device)
    require(device.type == 'cuda' and torch.cuda.is_available(), 'Server validation requires CUDA')
    ds_args = SimpleNamespace(graph_data=graph_name(data), follower_cache=data / names['follower'],
        global_cache=data / names['global'], target_cache=data / names['target'],
        max_seq=100, image_mode=config['image_mode'])
    # Exercise the original ID/label/time join for all splits, then only a small validation forward.
    for split in ('train', 'valid', 'test'):
        ds = dataset(ds_args, task, split)
        require(len(ds) == joined[split]['cascades'], 'Actual loader coverage differs')
        del ds
    fusion_options = {'fusion': HASHTAG_FUSION} if args.dataset == 'hashtag' else {}
    model = build_model('variational', task, device, **fusion_options)
    train_ds = dataset(ds_args, task, 'train')
    initialize_on_training(model, 'variational', train_ds, device)
    del train_ds
    model.eval()
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    valid_ds = dataset(ds_args, task, 'valid')
    checked = 0
    with torch.no_grad():
        for batch in loader(valid_ds, 64):
            inputs = prepare_inputs(batch, 'variational', device)
            noise = fixed_prior_noise(batch['raw_cascade_ids'], model.head.latent_hidden, 7, device)
            output = model.predict(**inputs, noise=noise)
            require(output['prediction_source'] == 'prior' and torch.isfinite(output['popularity']).all().item()
                    and (output['popularity'] >= 0).all().item(), 'Invalid prior-only forward')
            checked += 1
            if checked == 2:
                break
    require(all(torch.equal(v.detach().cpu(), state[k]) for k, v in model.state_dict().items())
            and all(p.grad is None for p in model.parameters()), 'Validation changed model state or generated gradients')
    args.output.mkdir(parents=True)
    result = {'status': 'PASS', 'dataset': args.dataset, 'commit': commit, 'task_config': task,
              'source': source, 'cache_files': record['cache_files'], 'split_identity_sha256': digest(frozen),
              'independent_recount': recount, 'all_split_graph_join': joined,
              'real_prior_forward': True, 'forward_batches': checked, 'optimizer_updates': 0,
              'parameters_and_buffers_unchanged': True, 'torch': str(torch.__version__),
              'gpu': torch.cuda.get_device_name(device), 'environment': runtime}
    if args.dataset == 'weibo':
        result.update(weibo_source_details(record))
    if fusion_options:
        result.update(fusion_options)
    write(args.output / 'report.json', result)
    print('VALIDATE_COMPLETE:', args.output / 'report.json', flush=True)


def environment():
    versions = {}
    for name in ('torch', 'torch-geometric', 'torchdiffeq', 'numpy', 'transformers', 'cogdl'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=index,name,uuid,driver_version',
                                   '--format=csv,noheader'], text=True)
    return {'hostname': socket.gethostname(), 'platform': platform.platform(), 'python': sys.version,
            'executable': sys.executable, 'versions': versions, 'gpu_inventory': gpu,
            'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES')}


def confirmed_environment():
    current = environment()
    check_runtime_versions(current['versions'])
    import torch
    parameters = inspect_module.signature(torch.optim.AdamW).parameters
    require(parameters['betas'].default == (.9, .999) and parameters['eps'].default == 1e-8,
            'AdamW defaults differ from the original fixed-LR trainer')
    current['optimizer_defaults'] = {'betas': [.9, .999], 'eps': 1e-8}
    return current


def train(args, config, commit, task):
    require(not args.output.exists(), 'Training output exists; do not overwrite or silently resume')
    require(args.validation_report is not None, 'train requires --validation-report')
    record, _ = prepared(args, config, task)
    validation = read(args.validation_report)
    require(record['commit'] == commit and validation.get('status') == 'PASS'
            and validation.get('real_prior_forward') is True and validation['commit'] == commit
            and validation['dataset'] == args.dataset and validation['task_config'] == task
            and validation['cache_files'] == record['cache_files']
            and validation['split_identity_sha256'] == record['split_identity_sha256'],
            'Need successful validation of this exact dataset, task, cache and code')
    source_details = {}
    if args.dataset == 'weibo':
        source_details = weibo_source_details(record)
        require(source_details == weibo_source_details(validation),
                'Preparation and validation Weibo sources differ')
    require(args.device == 'cuda:0', 'Map the chosen physical GPU to logical cuda:0')
    command = [sys.executable, '-B', '-u', str(ROOT / 'tools/train_trends.py'),
               *train_arguments(graph_name(args.output_data), args.output_data, args.output,
                                args.observation, args.prediction, args.device,
                                future_bins=task['future_bins'])]
    if args.dataset == 'hashtag':
        require(validation.get('fusion') == HASHTAG_FUSION, 'Hashtag validation used a different fusion')
        command.extend(['--fusion', HASHTAG_FUSION])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write(Path(str(args.output) + '.environment.json'),
          {**confirmed_environment(), **source_details, 'commit': commit, 'dataset': args.dataset, 'task_config': task,
           'cache_files': record['cache_files'], 'training_command': command,
           'validation_report': str(args.validation_report)})
    subprocess.run(command, cwd=ROOT, check=True)
    print('TRAIN_AND_TEST_COMPLETE:', args.output / 'report.json', flush=True)


def summarize(args, config, commit, task):
    require(args.run_dir is not None and not args.output.exists(), 'summarize needs --run-dir and a fresh --output')
    record, _ = prepared(args, config, task)
    run = args.run_dir
    report = read(run / 'report.json')
    require(report.get('status') == 'COMPLETE' and report.get('test') is not None
            and report['commit'] == commit and report['task_config'] == task
            and report.get('test_used_for_selection') is False, 'Training/final test is incomplete or differs')
    from training.config import (ObjectiveWeights, model_config, normalize_model_config,
                                 normalize_objective_weights)
    fusion_options = {'fusion': HASHTAG_FUSION} if args.dataset == 'hashtag' else {}
    require(normalize_model_config(report['model_config']) == model_config('variational', task, **fusion_options)
            and normalize_objective_weights(report['objective_weights']) == ObjectiveWeights().to_dict()
            and report['training_config'] == {'batch_size': 64, 'lr': .001, 'weight_decay': 1e-6,
                'clip_norm': 5., 'patience': 10, 'seed': 7, 'max_seq': 100},
            'Training did not use the confirmed Twitter 1h72h model/recipe')
    require(all(report['data_identity'][k] == v for k, v in record['cache_files'].items()),
            'Training used different cache files')
    source_details = {}
    if args.dataset == 'weibo':
        source_details = weibo_source_details(record)
        require(source_matches(report['source'], record['source']), 'Training used a different Weibo source')
    rows = read(run / 'test_predictions.json')
    frozen = read(args.output_data / 'frozen_split_ids.json')
    targets = load(args.output_data / cache_names(args.observation, args.prediction, task['future_bins'])['target'])['records']
    expected = {cid: targets[cid]['future_increment'] for cid, v in frozen.items() if v['split'] == 'test'}
    actual = {r['raw_cascade_id']: r['target_popularity'] for r in rows}
    require(len(actual) == len(rows) and actual == expected, 'Final test ID/label coverage differs')
    from training.metrics import scalar_prediction_metrics
    metrics = scalar_prediction_metrics([r['popularity'] for r in rows], [r['target_popularity'] for r in rows])
    history = [json.loads(line) for line in (run / 'history.jsonl').read_text().splitlines() if line.strip()]
    require(report['best_epoch'] == min(history, key=lambda r: r['validation']['pop'])['epoch'],
            'Best epoch differs from validation selection')
    columns = comparison_columns(report['best_validation_pop'], rows)
    args.output.mkdir(parents=True)
    write(args.output / 'comparison_metrics.json', {'status': 'COMPLETE', 'dataset': args.dataset, **source_details,
        'task_config': task, 'commit': commit, 'original_run': str(run), 'best_epoch': report['best_epoch'],
        'completed_epochs': len(history), 'optimizer_updates': sum(r['optimizer_steps'] for r in history),
        'comparison_metrics': columns, 'test': metrics, 'test_used_for_selection': False})
    values = [str(round(v, 6)) if v is not None else '未定义' for v in columns.values()]
    (args.output / 'comparison_metrics.md').write_text(
        '| 时间任务 | valid MSLE | test MSLE | test log MAPE | test raw MAE | test raw RMSE | test raw R² |\n'
        '|---|---:|---:|---:|---:|---:|---:|\n| '
        + f'{args.observation / 3600:g}h→{args.prediction / 3600:g}h | ' + ' | '.join(values) + ' |\n', encoding='utf-8')
    print('SUMMARY_COMPLETE:', args.output / 'comparison_metrics.json', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('inspect', 'prepare', 'validate', 'train', 'summarize'))
    parser.add_argument('--dataset', choices=('twitter', 'weibo', 'hashtag'), required=True)
    parser.add_argument('--observation', type=int)
    parser.add_argument('--prediction', type=int)
    parser.add_argument('--future-bins', type=int, default=DEFAULT_FUTURE_BINS)
    parser.add_argument('--raw', type=Path)
    parser.add_argument('--photos', type=Path, help='Hashtag user-directory gallery (inspect)')
    parser.add_argument('--output-data', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--audit-report', type=Path)
    parser.add_argument('--validation-report', type=Path)
    parser.add_argument('--reference-data', type=Path)
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if args.future_bins < 1:
        parser.error('--future-bins must be positive')
    config = dataset_config(args.dataset)
    commit = code_identity()
    os.chdir(ROOT)
    if args.action == 'inspect':
        require(args.output is not None, 'inspect needs --output')
        inspect(args, config, commit, args.future_bins)
        return
    require(args.output_data is not None, 'Action needs --output-data')
    task = task_config(config, args.observation, args.prediction, args.future_bins)
    if args.action != 'prepare':
        require(args.output is not None, 'Action needs --output')
    {'prepare': prepare, 'validate': validate, 'train': train, 'summarize': summarize}[args.action](
        args, config, commit, task)


if __name__ == '__main__':
    main()
