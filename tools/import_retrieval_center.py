"""Import the prepared Twitter A 1h to 72h Top-30 centers by raw cascade ID."""
import argparse
import hashlib
import json
from pathlib import Path
import pickle
import sys
from tempfile import NamedTemporaryFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_processing.follower_bins import precise_id
from data_processing.future_labels import FutureLabelIndex, audit_global_mapping, file_source, load_global_mapping
from data_processing.retrieval_center import SCHEMA, TOP_K, validate_center_vectors


OBSERVATION = 3600
PREDICTION = 259200
SPLIT_FILES = {'train': 'train', 'valid': 'val', 'test': 'test'}


def read_pickle(path):
    content = path.read_bytes()
    fingerprint = {'sha256': hashlib.sha256(content).hexdigest(), 'bytes': len(content)}
    return pickle.loads(content), fingerprint


def bind_center_ids(split, ids, vectors, expected_ids):
    if not isinstance(ids, (list, tuple)) or any(not isinstance(cid, str) or not cid for cid in ids):
        raise ValueError(f'{split}: center query IDs must be nonempty strings')
    if len(ids) != len(vectors):
        raise ValueError(f'{split}: query ID and center row counts differ')
    actual = set(ids)
    if len(actual) != len(ids) or actual != expected_ids:
        raise ValueError(f'{split}: center query IDs differ from global mapping. '
                         f'Duplicates={len(ids) - len(actual)}, '
                         f'missing={sorted(expected_ids - actual)[:5]}, extra={sorted(actual - expected_ids)[:5]}')
    return dict(zip(ids, vectors, strict=True))


def bind_center_rows(split, observations, vectors, expected_ids, index):
    ids = [precise_id(row['cascade_id']) for row in observations]
    centers = bind_center_ids(split, ids, vectors, expected_ids)
    for cid, row in zip(ids, observations, strict=True):
        label = index[cid]
        if len(row['events']) - 1 != label['observed_reposts'] or row['label'] != label['future_increment']:
            raise ValueError(f'{split}/{cid}: observation count or future total differs from target cache')
    return centers


def import_centers(source_dir, target_cache, global_cache):
    import numpy as np

    labels, target_fingerprint = read_pickle(target_cache)
    index = FutureLabelIndex(labels)
    task = index.config
    if (task['observation_seconds'], task['prediction_seconds']) != (OBSERVATION, PREDICTION):
        raise ValueError('This importer requires the Twitter A 1h to 72h target window')
    bins = task['future_bins']
    mapping = load_global_mapping(global_cache)
    audit_global_mapping(index, mapping)
    global_fingerprint = file_source(global_cache)
    expected = {split: set() for split in SPLIT_FILES}
    for cid, row in mapping.items():
        expected[row[2]].add(precise_id(cid))

    splits, sources = {}, {}
    for split, stem in SPLIT_FILES.items():
        center_path = source_dir / f'{stem}_t{OBSERVATION}_center{bins}_top{TOP_K}_maxseq100.pkl'
        center, center_source = read_pickle(center_path)
        center_record = {'path': str(center_path), **center_source}
        if isinstance(center, dict):
            if 'cascade_ids' not in center or 'centers' not in center:
                raise ValueError(f'{split}: expected cascade_ids and centers in {center_path.name}')
            ids = center['cascade_ids']
            if isinstance(ids, np.ndarray):
                ids = ids.tolist()
            vectors = np.asarray(center['centers'])
            if vectors.ndim != 2 or vectors.shape[1] != bins or vectors.dtype.kind not in 'fiu':
                raise ValueError(f'{split}: expected a numeric center matrix [N,{bins}]')
            splits[split] = bind_center_ids(split, ids, vectors.tolist(), expected[split])
            sources[split] = {'center': center_record}
        else:
            if (not isinstance(center, np.ndarray) or center.ndim != 2 or center.shape[1] != bins
                    or not np.issubdtype(center.dtype, np.floating)):
                raise ValueError(f'{split}: expected a floating-point center matrix [N,{bins}]')
            observed_path = source_dir / f'{stem}_{OBSERVATION}.pkl'
            observations, observed_source = read_pickle(observed_path)
            splits[split] = bind_center_rows(split, observations, center.tolist(), expected[split], index)
            sources[split] = {'observations': {'path': str(observed_path), **observed_source},
                              'center': center_record}
    validate_center_vectors(splits, bins)
    identity = {'raw_sha256': index.source['sha256'], 'raw_bytes': index.source['bytes'],
                'target': target_fingerprint,
                'global': {key: global_fingerprint[key] for key in ('sha256', 'bytes')}}
    return {'schema': SCHEMA, 'dataset': 'twitter_A', 'task_config': task, 'top_k': TOP_K,
            'data_identity': identity, 'sources': sources, 'splits': splits}


def write_output(output, payload):
    output.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(mode='w', encoding='utf-8', dir=output.parent, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            json.dump(payload, stream, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
        lock = output.with_name(output.name + '.lock')
        lock.touch(exist_ok=False)
        try:
            if output.exists():
                raise FileExistsError(output)
            temporary.replace(output)
        finally:
            lock.unlink()
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir', type=Path, required=True, help='Center PKLs, with observation PKLs for bare matrices')
    parser.add_argument('--global-cache', type=Path, required=True)
    parser.add_argument('--target-cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists. Choose a fresh center cache path.')
    payload = import_centers(args.source_dir, args.target_cache, args.global_cache)
    write_output(args.output, payload)
    print(json.dumps({'output': str(args.output), 'future_bins': payload['task_config']['future_bins'],
                      'splits': {split: len(rows) for split, rows in payload['splits'].items()}}))


if __name__ == '__main__':
    main()
