"""Validate ID-keyed results supplied by the offline retrieval pipeline."""
import hashlib
import json
import math


SCHEMA = 'offline_retrieval_center_v1'
SPLITS = ('train', 'valid', 'test')
TOP_K = 30
IDENTITY_KEYS = ('raw_sha256', 'raw_bytes', 'global', 'target')
CACHE_IDENTITY_KEY = 'retrieval_center'


def _unique_keys(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError('Duplicate key in retrieval center cache')
    return result


def validate_center_vectors(splits, bins):
    if not isinstance(splits, dict) or set(splits) != set(SPLITS):
        raise ValueError('Retrieval center requires train, valid and test splits')
    seen = set()
    for split, vectors in splits.items():
        if not isinstance(vectors, dict) or not vectors or seen.intersection(vectors):
            raise ValueError(f'Empty or overlapping retrieval center split: {split}')
        for cid, center in vectors.items():
            if (not cid or not isinstance(center, list) or len(center) != bins
                    or any(type(value) not in (float, int) or not math.isfinite(value) or value < 0
                           for value in center)):
                raise ValueError(f'Invalid retrieval center for {split}/{cid}')
        seen.update(vectors)


def load_retrieval_centers(path, task, identity):
    content = path.read_bytes()
    payload = json.loads(content, object_pairs_hook=_unique_keys)
    if not isinstance(payload, dict) or payload.get('schema') != SCHEMA:
        raise ValueError('Unsupported retrieval center cache')
    if payload.get('task_config') != task:
        raise ValueError('Retrieval center task configuration differs from target cache')
    if payload.get('data_identity') != {key: identity[key] for key in IDENTITY_KEYS}:
        raise ValueError('Retrieval center input fingerprints differ from current caches')
    if payload.get('top_k') != TOP_K:
        raise ValueError(f'Retrieval center cache must use Top-{TOP_K}')
    splits = payload.get('splits')
    validate_center_vectors(splits, task['future_bins'])
    fingerprint = {'sha256': hashlib.sha256(content).hexdigest(), 'bytes': len(content)}
    return splits, fingerprint


def check_checkpoint_center(saved_config, saved_identity, actual_identity):
    required = saved_config['retrieval_center_enabled']
    supplied = CACHE_IDENTITY_KEY in actual_identity
    if required != supplied:
        raise ValueError('Checkpoint retrieval setting differs from --retrieval-center-cache')
    if saved_identity.get(CACHE_IDENTITY_KEY) != actual_identity.get(CACHE_IDENTITY_KEY):
        raise ValueError('Checkpoint retrieval center fingerprint differs')
