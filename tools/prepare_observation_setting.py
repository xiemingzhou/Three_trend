"""Prepare Twitter A time settings, retaining main's model and frozen split IDs.

Same observation: retain every graph feature and replace only labels. Shorter
observation: invoke the existing main preprocessor after proving seed-0 split
reproduction; verify exact reference IDs/splits again before declaring success.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import pickle
import random
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_processing.follower_bins import prepare_records as prepare_followers, precise_id
from data_processing.future_labels import (DEFAULT_FUTURE_BINS, prepare_records as prepare_targets, file_source,
                                            FutureLabelIndex, audit_global_mapping)
from data_processing.image_preprocessing import (read_image_preprocessing,
                                                 start_image_preprocessing, finish_image_preprocessing)


def mapping_identity(mapping):
    result, internal = {}, set()
    for cid, row in mapping.items():
        key = precise_id(cid)
        if len(row) != 3 or row[2] not in ('train', 'valid', 'test'):
            raise ValueError('Expected [internal ID, label, split]')
        identity = (precise_id(row[0]), row[2])
        if key in result or identity[0] in internal:
            raise ValueError('Duplicate cascade/internal ID')
        result[key] = identity
        internal.add(identity[0])
    return result


def verify_seed_zero(cascades, reference):
    ids = []
    expected = {}
    for internal, (cid, events) in enumerate(cascades.items()):
        if not events or precise_id(events[0][0]) != precise_id(cid):
            raise ValueError('Raw cascade key/root ID mismatch')
        key = precise_id(events[0][0])
        if key in expected:
            raise ValueError('Duplicate raw cascade ID')
        ids.append(key)
        expected[key] = [internal, 0]
    random.Random(0).shuffle(ids)
    for position, key in enumerate(ids):
        split = 'train' if position < .7 * len(ids) else 'valid' if position < .85 * len(ids) else 'test'
        expected[key].append(split)
    if mapping_identity(expected) != mapping_identity(reference):
        raise ValueError('Main seed-0 preprocessing would change frozen IDs/splits; refusing preparation')


def relabel_mapping(reference, index):
    return {cid: [row[0], index[cid]['future_increment'], row[2]] for cid, row in reference.items()}


def relabel_graph(parts, reference, index, split):
    if len(parts) != 12:
        raise ValueError('Expected the enabled-image twelve-part graph cache')
    inverse = {precise_id(row[0]): (precise_id(cid), row) for cid, row in reference.items()}
    expected = {precise_id(row[0]) for row in reference.values() if row[2] == split}
    ids = [precise_id(value) for value in parts[7]]
    if len(ids) != len(set(ids)) or set(ids) != expected or len(parts[8]) != len(ids):
        raise ValueError('Graph IDs differ from reference split')
    labels = []
    for position, cache_id in enumerate(ids):
        cid, old = inverse[cache_id]
        if parts[8][position] != old[1]:
            raise ValueError('Reference graph/global labels disagree')
        labels.append(index[cid]['future_increment'])
    result = list(parts)
    result[8] = labels
    return tuple(result)


def load(path):
    with path.open('rb') as handle:
        return pickle.load(handle)


def dump(path, value):
    with path.open('xb') as handle:
        pickle.dump(value, handle, protocol=4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--observation', type=int, choices=(3600, 10800), required=True)
    parser.add_argument('--prediction', type=int, default=259200)
    parser.add_argument('--future-bins', type=int, default=DEFAULT_FUTURE_BINS)
    parser.add_argument('--reference-data', type=Path, default=Path('data/twitter_A_images'))
    parser.add_argument('--output-data', type=Path, required=True)
    args = parser.parse_args()
    if args.prediction != 259200:
        parser.error('This preparation is explicitly for the new 72-hour task')
    reference, output = args.reference_data.resolve(), args.output_data.resolve()
    if output.parent != (ROOT / 'data').resolve() or 'hashtag' in str(output).lower():
        parser.error('Choose a fresh direct child of project data/ for Twitter A')
    if output.exists():
        parser.error('Output directory exists; preserve it and use a new name')
    raw_path = reference / 'datasets.pkl'
    print(f'Checking raw source fingerprint: {raw_path}', flush=True)
    source = file_source(raw_path)
    if (source['bytes'] != 925310757 or source['sha256'] !=
            '7f7aaa865c47abe3ca09da0f287535bba90df09d65fa349a5f9eb721d457bd1c'):
        raise ValueError('Reference raw file is not the frozen Twitter A version')
    old_task = {'observation_seconds': 10800, 'prediction_seconds': 86400}
    metadata = read_image_preprocessing(reference, source, old_task, 100)
    if not metadata or metadata['image_mode'] != 'enabled':
        raise ValueError('Require COMPLETE enabled-image original 3h/24h metadata')
    print('Loading reference global mapping; preserving raw/internal IDs and splits', flush=True)
    original_global = load(reference / 'global_10800.pkl')
    if not isinstance(original_global, (tuple, list)) or len(original_global) != 4:
        raise ValueError('Expected four-part reference global cache')
    reference_map = original_global[2]
    if Counter(row[2] for row in reference_map.values()) != {'train': 17248, 'valid': 3696, 'test': 3695}:
        raise ValueError('Reference split counts differ from the frozen Twitter A split')
    print('Loading full Twitter A pickle into RAM', flush=True)
    raw = load(raw_path)
    verify_seed_zero(raw[0], reference_map)
    print('Frozen split verified; building full-record 72h future labels', flush=True)
    target = prepare_targets(raw[0], source, args.observation, args.prediction, args.future_bins)
    index = FutureLabelIndex(target)
    if set(index.records) != set(mapping_identity(reference_map)):
        raise ValueError('Raw/reference cascade sets differ')
    print('Building six-bin observed follower statistics', flush=True)
    followers = prepare_followers(raw, args.observation, 6)
    followers['source'] = {**source, 'attribute_time': 'not recorded; dataset-level attribute protocol'}
    del raw
    after_24h = sum(row['max_recorded_relative_seconds'] is not None and
                   row['max_recorded_relative_seconds'] > 86400 for row in index.records.values())
    print(json.dumps({'frozen_split_verified': True, 'cascades_with_records_after_24h': after_24h,
                      'coverage': target['coverage'], 'task_config': index.config}, ensure_ascii=False), flush=True)
    if not after_24h:
        raise ValueError('No records beyond 24h: inspect raw collection coverage before a 72h experiment')
    if args.observation == 3600 and not (reference / 'photos').is_dir():
        raise ValueError('Reference photos directory is missing')
    output.mkdir()
    # Links are read-only inputs to the existing preprocessor; source files stay intact.
    (output / 'datasets.pkl').symlink_to(raw_path)
    if (reference / 'photos').is_dir():
        (output / 'photos').symlink_to(reference / 'photos', target_is_directory=True)
    manifest = {'schema': 'twitter_time_setting_v1', 'status': 'IN_PROGRESS',
                'reference_data': str(reference), 'source': source, 'task_config': index.config,
                'frozen_split_preserved': True, 'max_seq': 100, 'follower_bins': 6,
                'graph_feature_reuse': args.observation == 10800,
                'coverage': target['coverage']}
    report_path = output / 'time_setting_preparation.json'
    report_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    target_path = output / f'future_to{args.observation}_tp{args.prediction}_k{args.future_bins}_v1.pkl'
    dump(target_path, target)
    dump(output / f'follower_to{args.observation}_l6_v1.pkl', followers)
    del followers
    if args.observation == 10800:
        record = start_image_preprocessing(output, 'enabled', args.observation, args.prediction, 100)
        new_map = relabel_mapping(reference_map, index)
        dump(output / 'global_10800.pkl',
             (original_global[0], original_global[1], new_map, original_global[3]))
        for split in ('test', 'train', 'valid'):
            name = f'{split}_t10800_s100.pkl'
            print(f'Reusing observed features, updating labels: {name}', flush=True)
            parts = load(reference / name)
            rebuilt = relabel_graph(parts, reference_map, index, split)
            dump(output / name, rebuilt)
            del parts, rebuilt
        finish_image_preprocessing(output, record)
    else:
        del original_global
        print('Starting unchanged main 1h graph/text/image preprocessing', flush=True)
        subprocess.run([sys.executable, '-B', '-u', str(ROOT / 'gen_emb.py'),
                        '--data', output.as_posix() + '/', '--observation_time', str(args.observation),
                        '--prediction_time', str(args.prediction), '--max_seq', '100',
                        '--image_mode', 'enabled'], cwd=ROOT, check=True)
    actual_map = load(output / f'global_{args.observation}.pkl')[2]
    if mapping_identity(actual_map) != mapping_identity(reference_map):
        raise ValueError('Prepared IDs/splits differ from reference; do not train')
    audit = audit_global_mapping(index, actual_map)
    read_image_preprocessing(output, source, index.config, 100)
    manifest.update(status='COMPLETE', split_audit=audit)
    report_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)
    print(f'COMPLETE: preparation only, no training; report={report_path}', flush=True)


if __name__ == '__main__':
    main()
