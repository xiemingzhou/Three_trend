"""Fingerprint and join read-only 2048-D joint event embedding shards."""
import json
from pathlib import Path
import re

import numpy as np

from .future_labels import file_source


MODEL_ID = 'Qwen/Qwen3-VL-Embedding-2B'
CONTENT_DIM = 2048
SCHEMA = 'qwen3_vl_joint_event_content_v1'
CACHE_IDENTITY_KEY = 'joint_content'
SPLITS = ('train', 'valid', 'test')
MANIFEST = 'manifest.json'
REVISION = re.compile(r'[0-9a-f]{40}')


def fingerprint(path):
    source = file_source(path)
    return {key: source[key] for key in ('sha256', 'bytes')}


def read_json(path):
    with Path(path).open(encoding='utf-8') as handle:
        return json.load(handle)


def split_files(directory, split):
    return Path(directory) / f'{split}.json', Path(directory) / f'{split}.npy'


class JointContentCache:
    def __init__(self, directory, task, max_seq, image_mode, identity):
        directory = Path(directory)
        manifest_path = directory / MANIFEST
        manifest = read_json(manifest_path)
        if (manifest.get('schema') != SCHEMA or manifest.get('status') != 'COMPLETE'
                or manifest.get('dimension') != CONTENT_DIM or manifest.get('dtype') != 'float32'):
            raise ValueError('Unsupported/incomplete joint content cache')
        encoder = manifest['encoder']
        if (encoder['model_id'] != MODEL_ID or not REVISION.fullmatch(encoder['revision'])
                or encoder['frozen'] is not True):
            raise ValueError('Joint content cache lacks the pinned Qwen3-VL-Embedding-2B identity')
        if (manifest['task_config'] != task or manifest['max_seq'] != max_seq
                or manifest['image_mode'] != image_mode or image_mode not in ('enabled', 'disabled')):
            raise ValueError('Joint content time/sequence/image protocol differs')
        source_identity = manifest['data_identity']
        expected = {'raw_sha256', 'raw_bytes', 'target_config_sha256', 'target', 'global',
                    'image_preprocessing', *('graph_' + split for split in SPLITS)}
        if set(source_identity) != expected or any(
                source_identity[key] != identity[key] for key in expected & identity.keys()):
            raise ValueError('Joint content graph/raw/target fingerprints differ')
        if not expected - {f'graph_{split}' for split in SPLITS} <= identity.keys():
            raise ValueError('Joint content source identity is incomplete')
        if not any(f'graph_{split}' in identity for split in SPLITS):
            raise ValueError('Joint content requires an actual graph fingerprint')
        if set(manifest['splits']) != set(SPLITS):
            raise ValueError('Joint content must contain exactly train, valid and test shards')

        self.manifest = manifest
        self.identity = fingerprint(manifest_path)
        self.rows = {}
        self.vectors = {}
        self.max_seq = max_seq
        seen = set()
        for split in SPLITS:
            index_path, vector_path = split_files(directory, split)
            summary = manifest['splits'][split]
            if summary['files'] != {'index': fingerprint(index_path), 'vectors': fingerprint(vector_path)}:
                raise ValueError(f'{split}: joint content shard fingerprint differs')
            records = read_json(index_path)
            vectors = np.load(vector_path, mmap_mode='r', allow_pickle=False)
            rows, offset, missing = {}, 0, 0
            for cid, positions, absent in records:
                if (not isinstance(cid, str) or not cid or cid in seen or not positions
                        or positions[0] != 0 or positions != sorted(set(positions))
                        or any(type(pos) is not int or not 0 <= pos < max_seq for pos in positions)
                        or absent != sorted(set(absent)) or not set(absent).issubset(positions)):
                    raise ValueError(f'{split}: invalid joint content cascade ID/event positions')
                seen.add(cid)
                rows[cid] = (positions, offset)
                missing += len(absent)
                offset += len(positions)
            if (not offset or vectors.shape != (offset, CONTENT_DIM) or vectors.dtype != np.float32
                    or (len(rows), offset, missing) !=
                    (summary['cascades'], summary['events'], summary['missing_content_events'])):
                raise ValueError(f'{split}: joint content shard dimensions/counts differ')
            self.rows[split] = rows
            self.vectors[split] = vectors

    def align(self, split, follower_rows):
        expected = self.rows[split]
        actual = {row['raw_cascade_id'] for row in follower_rows}
        if len(actual) != len(follower_rows) or actual != expected.keys():
            raise ValueError(f'{split}: joint content and graph/follower cascade IDs differ')
        result = []
        for row in follower_rows:
            cid = row['raw_cascade_id']
            positions, offset = expected[cid]
            if positions != [pos for pos, _ in row['observed_positions_seconds'] if pos < self.max_seq]:
                raise ValueError(f'{split}/{cid}: joint content and graph/follower event positions differ')
            result.append(self.vectors[split][offset:offset + len(positions)])
        return result
