"""Read fingerprinted, modality-specific overlays for the original MMCas graph."""
import json
from pathlib import Path
import re

from .future_labels import file_source

SCHEMA = 'separate_event_content_features_v1'
DIM = 768
SPLITS = ('train', 'valid', 'test')
REVISION = re.compile(r'[a-f0-9]{40}')
ENCODERS = {
    'image': ('google/vit-base-patch16-224-in21k', 'last_hidden_state_cls'),
    'text': ('Qwen/Qwen3-Embedding-4B', 'last_valid_token_prefix_768_l2'),
}
BASE_KEYS = {'raw_sha256', 'raw_bytes', 'target_config_sha256', 'target', 'global',
             'image_preprocessing', *(f'graph_{split}' for split in SPLITS)}


def fingerprint(path):
    source = file_source(path)
    return {key: source[key] for key in ('sha256', 'bytes')}


def shard_paths(directory, split):
    return directory / f'{split}.json', directory / f'{split}.npy'


class ContentFeatures:
    def __init__(self, directory, kind, task, image_mode, max_seq, baseline, *, splits=SPLITS):
        import numpy as np

        directory = Path(directory)
        manifest = directory / 'manifest.json'
        with manifest.open(encoding='utf-8') as handle:
            info = json.load(handle)
        model, pooling = ENCODERS[kind]
        encoder = info['encoder']
        if (info.get('schema') != SCHEMA or info.get('status') != 'COMPLETE' or info.get('kind') != kind
                or info.get('dimension') != DIM or info.get('dtype') != 'float32'
                or encoder.get('model_id') != model or encoder.get('pooling') != pooling
                or not REVISION.fullmatch(encoder.get('revision', '')) or encoder.get('frozen') is not True):
            raise ValueError(f'Invalid {kind} feature encoder or manifest: {manifest}')
        if (info['task_config'] != task or info['max_seq'] != max_seq or info['image_mode'] != image_mode
                or (kind == 'image' and image_mode != 'enabled')):
            raise ValueError(f'{kind} overlay task, image mode or sequence cap differs')
        source = info['baseline_identity']
        required = (BASE_KEYS - {f'graph_{s}' for s in SPLITS}) | {f'graph_{s}' for s in splits}
        if set(source) != BASE_KEYS or any(source[k] != baseline.get(k) for k in required):
            raise ValueError(f'{kind} overlay has different baseline graph/raw/target fingerprints')
        if set(info['splits']) != set(SPLITS):
            raise ValueError(f'{kind} overlay needs three splits')

        self.kind = kind
        self.identity = fingerprint(manifest)
        self.encoder = encoder
        self.rows, self.vectors = {}, {}
        seen = set()
        for split in splits:
            index_path, array_path = shard_paths(directory, split)
            summary = info['splits'][split]
            if summary['files'] != {'index': fingerprint(index_path), 'vectors': fingerprint(array_path)}:
                raise ValueError(f'{kind}/{split} shard fingerprint differs')
            with index_path.open(encoding='utf-8') as handle:
                records = json.load(handle)
            vectors = np.load(array_path, mmap_mode='r', allow_pickle=False)
            rows, offset = {}, 0
            for cid, positions, slots in records:
                if (not isinstance(cid, str) or not cid or cid in seen or not positions or positions[0] != 0
                        or positions != sorted(set(positions))
                        or any(type(p) is not int or not 0 <= p < max_seq for p in positions)):
                    raise ValueError(f'{kind}/{split} has invalid cascade IDs or positions')
                if (len(slots) != len(positions) or any(not isinstance(row, list) or row != sorted(set(row))
                        or any(type(s) is not int or s < 0 for s in row) for row in slots)):
                    raise ValueError(f'{kind}/{split} has invalid image slot index')
                count = len(positions) if kind == 'text' else sum(map(len, slots))
                seen.add(cid)
                rows[cid] = (positions, slots, offset, count)
                offset += count
            if (not rows or len(rows) != summary['cascades'] or offset != summary['vectors']
                    or vectors.shape != (offset, DIM) or vectors.dtype != np.float32):
                raise ValueError(f'{kind}/{split} shard shape/count differs')
            self.rows[split] = rows
            self.vectors[split] = vectors

    def align(self, split, follower_rows, image_masks, max_seq):
        rows = self.rows[split]
        ids = [r['raw_cascade_id'] for r in follower_rows]
        if len(set(ids)) != len(ids) or set(ids) != rows.keys() or len(image_masks) != len(ids):
            raise ValueError(f'{self.kind}/{split} graph and feature cascade IDs differ')
        for row, mask in zip(follower_rows, image_masks):
            cid = row['raw_cascade_id']
            positions, slots, _, _ = rows[cid]
            original = [p for p, _ in row['observed_positions_seconds'] if p < max_seq]
            actual_slots = mask.bool().nonzero().tolist()
            expected_slots = [[event, slot] for event, values in enumerate(slots) for slot in values]
            if (positions != original or len(positions) != len(mask) or actual_slots != expected_slots
                    or not ((mask == 0) | (mask == 1)).all().item()):
                raise ValueError(f'{self.kind}/{split}/{cid} event positions or image slots differ')

    def features(self, split, cid, mask):
        import numpy as np

        _, _, start, count = self.rows[split][cid]
        sparse = self.vectors[split][start:start + count]
        if not np.isfinite(sparse).all():
            raise ValueError(f'{self.kind}/{split}/{cid} contains a nonfinite feature')
        if self.kind == 'text':
            return sparse.copy()
        dense = np.zeros((*mask.shape, DIM), dtype=np.float32)
        dense[mask.numpy().astype(bool)] = sparse
        return dense
