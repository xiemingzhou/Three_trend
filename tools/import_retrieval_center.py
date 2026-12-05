"""Import offline Top-30 centers for the task in the target cache."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import pickle
import sys
from tempfile import NamedTemporaryFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_processing.follower_bins import precise_id
from data_processing.future_labels import FutureLabelIndex, audit_global_mapping, file_source, load_global_mapping
from data_processing.retrieval_center import SCHEMA, TOP_K, validate_center_vectors


SPLIT_FILES = {'train': 'train', 'valid': 'val', 'test': 'test'}
RETRIEVAL_MAX_SEQ = 100
NUMPY_CENTER_PICKLE_ALIASES = {
    ('numpy._core.multiarray', '_reconstruct'): 'numpy.core.multiarray',
    ('numpy._core.numeric', '_frombuffer'): 'numpy.core.numeric',
}


class CenterUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        try:
            return super().find_class(module, name)
        except ModuleNotFoundError as error:
            # NumPy 2 exports arrays under _core; NumPy 1 provides the same constructors under core.
            legacy_module = NUMPY_CENTER_PICKLE_ALIASES.get((module, name))
            if legacy_module is None or error.name not in ('numpy._core', module):
                raise
        return super().find_class(legacy_module, name)


def read_pickle(path, *, center=False):
    content = path.read_bytes()
    fingerprint = {'sha256': hashlib.sha256(content).hexdigest(), 'bytes': len(content)}
    payload = CenterUnpickler(BytesIO(content)).load() if center else pickle.loads(content)
    return payload, fingerprint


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


def exported_center_paths(source_dir, task, variant):
    retrieval_dir = source_dir if source_dir.name == 'retrieval' else source_dir / 'retrieval'
    observation = str(task['observation_seconds']).removesuffix('.0')
    prediction = str(task['prediction_seconds']).removesuffix('.0')
    prefix = f'_t{observation}_n{task["future_bins"]}_retrieval_top{TOP_K}_'
    suffix = f'_maxseq{RETRIEVAL_MAX_SEQ}_total_center.pkl'
    variants = {}
    for stem in SPLIT_FILES.values():
        start = f'{stem}{prefix}'
        for path in retrieval_dir.glob(f'{start}*{suffix}'):
            tag = path.name[len(start):-len(suffix)]
            if tag and path.is_file():
                variants.setdefault(tag, set()).add(stem)
    if variant is None:
        if not variants:
            return None, None
        if len(variants) > 1:
            raise ValueError(f'{retrieval_dir}: choose --retrieval-variant from {", ".join(sorted(variants))}')
        variant = next(iter(variants))
    if variant not in variants:
        raise FileNotFoundError(f'{retrieval_dir}: no {prefix}{variant}{suffix} center export for train/val/test')

    window = retrieval_dir.parent.name
    window_suffix = f'_o{observation}_p{prediction}'
    if not window.endswith(window_suffix):
        raise ValueError(f'{retrieval_dir}: expected a window directory ending in {window_suffix} for the target cache')
    missing = [f'{stem}{prefix}{variant}{suffix}' for stem in SPLIT_FILES.values() if stem not in variants[variant]]
    if missing:
        raise FileNotFoundError(f'{retrieval_dir}: incomplete center export, missing {", ".join(missing)}')
    return {split: retrieval_dir / f'{stem}{prefix}{variant}{suffix}'
            for split, stem in SPLIT_FILES.items()}, variant


def legacy_center_paths(source_dir, observation, bins):
    filenames = (
        f't{observation}_center_k{bins}_top{TOP_K}.pkl',
        f't{observation}_center{bins}_top{TOP_K}_maxseq100.pkl',
    )
    for suffix in filenames:
        paths = {split: source_dir / f'{stem}_{suffix}' for split, stem in SPLIT_FILES.items()}
        missing = [path.name for path in paths.values() if not path.is_file()]
        if len(missing) == len(paths):
            continue
        if missing:
            raise FileNotFoundError(f'{source_dir}: incomplete center export, missing {", ".join(missing)}')
        return paths
    return None


def import_centers(source_dir, target_cache, global_cache, retrieval_variant=None):
    labels, target_fingerprint = read_pickle(target_cache)
    index = FutureLabelIndex(labels)
    task = index.config
    observation = f'{task["observation_seconds"]:g}'
    bins = task['future_bins']
    variant = None
    paths = legacy_center_paths(source_dir, observation, bins) if retrieval_variant is None else None
    if paths is None:
        paths, variant = exported_center_paths(source_dir, task, retrieval_variant)
    if paths is None:
        raise FileNotFoundError(f'{source_dir}: no Top-{TOP_K} center export for To={observation}, K={bins}. '
                                'Expected train/val/test PKLs in the window directory or its retrieval subdirectory.')
    mapping = load_global_mapping(global_cache)
    audit_global_mapping(index, mapping)
    global_fingerprint = file_source(global_cache)
    expected = {split: set() for split in SPLIT_FILES}
    for cid, row in mapping.items():
        expected[row[2]].add(precise_id(cid))

    splits, sources = {}, {}
    for split, center_path in paths.items():
        center, center_source = read_pickle(center_path, center=True)
        sources[split] = {'center': {'path': str(center_path), **center_source}}
        if variant is not None or isinstance(center, dict):
            import numpy as np

            id_key, center_key = ('query_ids', 'center') if variant is not None else ('cascade_ids', 'centers')
            if not isinstance(center, dict) or id_key not in center or center_key not in center:
                raise ValueError(f'{center_path}: expected {id_key} and {center_key}')
            ids = center[id_key]
            if isinstance(ids, np.ndarray):
                ids = ids.tolist()
            if variant is not None:
                if not isinstance(ids, (list, tuple)):
                    raise ValueError(f'{center_path}: expected a one-dimensional sequence of query IDs')
                ids = [precise_id(cid) for cid in ids]
            vectors = np.asarray(center[center_key])
            if vectors.ndim != 2 or vectors.shape[1] != bins or vectors.dtype.kind not in 'fiu':
                raise ValueError(f'{split}: expected a numeric center matrix [N,{bins}]')
            splits[split] = bind_center_ids(split, ids, vectors.tolist(), expected[split])
        elif isinstance(center, list):
            if any(not isinstance(row, dict) or 'cascade_id' not in row or 'center' not in row for row in center):
                raise ValueError(f'{center_path}: expected rows with cascade_id and center')
            ids = [precise_id(row['cascade_id']) for row in center]
            vectors = [row['center'] for row in center]
            splits[split] = bind_center_ids(split, ids, vectors, expected[split])
        else:
            import numpy as np

            if (not isinstance(center, np.ndarray) or center.ndim != 2 or center.shape[1] != bins
                    or not np.issubdtype(center.dtype, np.floating)):
                raise ValueError(f'{split}: expected a floating-point center matrix [N,{bins}]')
            observed_path = source_dir / f'{SPLIT_FILES[split]}_{observation}.pkl'
            observations, observed_source = read_pickle(observed_path)
            splits[split] = bind_center_rows(split, observations, center.tolist(), expected[split], index)
            sources[split] = {'observations': {'path': str(observed_path), **observed_source}, **sources[split]}
    validate_center_vectors(splits, bins)
    identity = {'raw_sha256': index.source['sha256'], 'raw_bytes': index.source['bytes'],
                'target': target_fingerprint,
                'global': {key: global_fingerprint[key] for key in ('sha256', 'bytes')}}
    window = source_dir.parent if source_dir.name == 'retrieval' else source_dir
    dataset = window.name.split(f'_o{observation}_p', 1)[0].removesuffix('_images')
    payload = {'schema': SCHEMA, 'dataset': dataset, 'task_config': task, 'top_k': TOP_K,
               'data_identity': identity, 'sources': sources, 'splits': splits}
    if variant is not None:
        payload['retrieval_export'] = {'variant': variant, 'max_seq': RETRIEVAL_MAX_SEQ}
    return payload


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
    parser.add_argument('--source-dir', type=Path, required=True,
                        help='A task directory or its retrieval subdirectory')
    parser.add_argument('--retrieval-variant',
                        help='Exact variant tag in the new filename, e.g. Qwen3 or VLM2Vec; required if ambiguous')
    parser.add_argument('--global-cache', type=Path, required=True)
    parser.add_argument('--target-cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists. Choose a fresh center cache path.')
    payload = import_centers(args.source_dir, args.target_cache, args.global_cache, args.retrieval_variant)
    write_output(args.output, payload)
    print(json.dumps({'output': str(args.output), 'future_bins': payload['task_config']['future_bins'],
                      'splits': {split: len(rows) for split, rows in payload['splits'].items()}}))


if __name__ == '__main__':
    main()
