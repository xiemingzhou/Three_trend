"""Versioned, restartable frozen event embeddings. The reader needs no TabPFN."""
import json
from pathlib import Path
import pickle
import time

import numpy as np

from .follower_bins import boundaries, precise_id, SCHEMA_VERSION
from .future_labels import (audit_global_mapping, config_digest, file_source,
                            load_global_mapping)
from .image_preprocessing import IMAGE_METADATA
from .tabpfn_events import BINS, DROP_COLUMNS, RULE, SPLITS, VARIANT, contexts, retained

SCHEMA = 'tabpfn_oof_events_v1'
CACHE_KEY = 'tabpfn_events'
ABLATION_SCHEMA = 'tabpfn_oof_events_ablation_v1'


def add_variant_arg(parser):
    parser.add_argument('--tabpfn-variant', choices=('g3', VARIANT), default='g3',
                        help=f'Use original g3 or {VARIANT} ({RULE}) for this branch')


def requested_variant(args):
    variant = getattr(args, 'tabpfn_variant', 'g3')
    if variant not in ('g3', VARIANT):
        raise ValueError(f'Expected g3 or {VARIANT}, got {variant}')
    if variant != 'g3' and getattr(args, 'event_encoder', 'tabpfn') != 'tabpfn':
        raise ValueError(f'{variant} requires --event-encoder tabpfn')
    return variant


def fingerprint(path):
    src = file_source(path)
    return {k: src[k] for k in ('sha256', 'bytes')}


def input_paths(args, task, splits=SPLITS):
    root = Path('data') / args.graph_data
    paths = {'global': args.global_cache, 'follower': args.follower_cache}
    if (root / IMAGE_METADATA).is_file():
        paths['image_preprocessing'] = root / IMAGE_METADATA
    for split in splits:
        paths['graph_' + split] = root / f'{split}_t{task["observation_seconds"]:g}_s{args.max_seq}.pkl'
    return paths


def layout(args, index, seed, identity):
    """Reconstruct every expected key from source sidecars, independently of the cache."""
    variant = requested_variant(args)
    task = index.config
    mapping = load_global_mapping(args.global_cache)
    audit_global_mapping(index, mapping)
    with args.follower_cache.open('rb') as f:
        followers = pickle.load(f)
    observation = task['observation_seconds']
    if (followers['schema_version'] != SCHEMA_VERSION or followers['config']['bins'] != BINS
            or followers['config']['boundaries_seconds'] != boundaries(observation, BINS)
            or followers['config']['observation_seconds'] != observation
            or any(followers['source'][k] != index.source[k] for k in ('sha256', 'bytes'))):
        raise ValueError('Require matching six-bin follower sidecar')
    rows = {s: {} for s in SPLITS}
    labels = {}
    for raw_id, (_, total, split) in mapping.items():
        cid = precise_id(raw_id)
        row = followers['records'][cid]
        index.check_observed(row, total)
        rows[split][cid] = row
        if split == 'train':
            labels[cid] = int(total)
    groups, sampling = contexts(rows, task, args.max_seq, seed)
    # Deliberately independent of K, future curves and retrieval centers.
    specification = {
        'schema': SCHEMA, 'observation': observation, 'prediction': task['prediction_seconds'],
        'max_seq': args.max_seq, 'raw_sha256': index.source['sha256'], 'raw_bytes': index.source['bytes'],
        'files': {k: identity[k] for k in input_paths(args, task)},
        'train_totals_sha256': config_digest(labels), 'sampling': sampling}
    # Leave legacy inputs byte-for-byte compatible with existing G3 runs.
    if variant == VARIANT:
        specification.update(schema=ABLATION_SCHEMA, variant=variant, rule=RULE)
        specification['audit'] = {'drop_columns': list(DROP_COLUMNS),
                                  'policy_sha256': config_digest([RULE, DROP_COLUMNS])}
    return specification, groups, labels


def _publish(path, payload):
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(payload, sort_keys=True, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def _read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _read_shard(folder, group, record, run_id, dim):
    path = folder / (group.name + '.npz')
    if (not path.is_file() or record['run_id'] != run_id or record['file'] != fingerprint(path)
            or record['n_history'] != len(group.references)
            or record['references'] != config_digest(group.references)):
        raise ValueError(f'{group.name}: cache fingerprint mismatch')
    with np.load(path, allow_pickle=False) as archive:
        ids, positions, x = archive['ids'], archive['positions'], archive['x']
        if (ids.ndim != 1 or positions.shape != ids.shape or positions.dtype.kind not in 'iu'
                or list(zip(ids.tolist(), positions.tolist())) != group.queries):
            raise ValueError(f'{group.name}: event key/order mismatch')
        if (x.ndim != 2 or len(x) != len(group.queries) or x.shape[1] <= 1
                or x.dtype != np.float32 or list(x.shape) != record['shape']
                or (dim is not None and x.shape[1] != dim) or not np.isfinite(x).all()):
            raise ValueError(f'{group.name}: invalid embeddings')
        return x


def write_cache(folder, spec, groups, extract):
    """A partial directory has no manifest. Reuse only verified per-group receipts."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / 'manifest.json'
    if manifest.exists():
        raise FileExistsError('Cache already published. Choose a fresh output directory.')
    run_id = config_digest(spec)
    marker = folder / 'pending.json'
    if marker.exists():
        if _read(marker)['run_id'] != run_id:
            raise ValueError('Different input, weights or preprocessing in partial cache')
    elif any(folder.iterdir()):
        raise FileExistsError('Expected an empty or resumable cache directory')
    else:
        _publish(marker, {'run_id': run_id})
    records, dim = {}, None
    for group in groups:
        key = group.name
        path = folder / (key + '.npz')
        receipt = folder / (key + '.json')
        if receipt.exists() and path.exists():
            record = _read(receipt)
            x = _read_shard(folder, group, record, run_id, dim)
        else:
            started = time.perf_counter()
            x = np.asarray(extract(group), dtype=np.float32)
            tmp = path.with_suffix('.npz.tmp')
            with tmp.open('wb') as f:
                np.savez(f, ids=np.asarray([cid for cid, _ in group.queries]),
                         positions=np.asarray([p for _, p in group.queries]), x=x)
            tmp.replace(path)
            record = {'file': fingerprint(path), 'run_id': run_id, 'shape': list(x.shape),
                      'references': config_digest(group.references), 'n_history': len(group.references),
                      'seconds': time.perf_counter() - started}
            x = _read_shard(folder, group, record, run_id, dim)
            _publish(receipt, record)
        dim = x.shape[1]
        records[key] = record
    _publish(manifest, {'spec': spec, 'run_id': run_id, 'shards': records, 'dim': dim})
    return dim


class EventCache:
    def __init__(self, folder, expected, groups):
        path = Path(folder) / 'manifest.json'
        if not path.is_file():
            raise ValueError('Incomplete TabPFN cache: no manifest.json')
        manifest = _read(path)
        spec = manifest['spec']
        inputs = spec['inputs']
        for key in ('variant', 'rule', 'observation', 'prediction'):
            default = 'g3' if key == 'variant' else None
            if inputs.get(key, default) != expected.get(key, default):
                raise ValueError(f'TabPFN {key}: expected {expected.get(key, default)}, '
                                 f'got {inputs.get(key, default)}')
        run_id = config_digest(spec)
        if (run_id != manifest['run_id'] or config_digest(spec['inputs']) != config_digest(expected)
                or set(manifest['shards']) != {group.name for group in groups}):
            raise ValueError('TabPFN cache input or shard inventory mismatch')
        self.dim = manifest['dim']
        if type(self.dim) is not int or self.dim <= 1:
            raise ValueError('Invalid TabPFN dimension')
        self.identity = {**fingerprint(path), 'run_id': run_id, 'dim': self.dim}
        if expected.get('variant') == VARIANT:
            columns = spec['features']['columns']
            if not columns or set(columns).intersection(DROP_COLUMNS) or len(set(columns)) != len(columns):
                raise ValueError('Invalid A1 feature columns')
            self.identity.update(variant=VARIANT, rule=RULE)
        self.observation = expected['observation']
        self.max_seq = expected['max_seq']
        # Shards are grouped by stage. Scatter them once into cascade order,
        # then hand datasets views instead of duplicating the entire cache.
        self.rows = {}
        for split in SPLITS:
            selected = [g for g in groups if g.split == split]
            keys = sorted(key for g in selected for key in g.queries)
            offsets = {key: i for i, key in enumerate(keys)}
            if len(offsets) != len(keys):
                raise ValueError(f'Duplicate TabPFN query for {split}')
            matrix = np.empty((len(keys), self.dim), dtype=np.float32)
            for group in selected:
                values = _read_shard(path.parent, group, manifest['shards'][group.name], run_id, self.dim)
                matrix[[offsets[key] for key in group.queries]] = values
            self.rows[split] = (matrix, offsets)

    def for_split(self, split, rows):
        matrix, offsets = self.rows[split]
        result, seen = [], set()
        for row in rows:
            cid = row['raw_cascade_id']
            keys = [(cid, p) for p, _, _ in retained(row, self.observation, self.max_seq)]
            start = offsets.get(keys[0])
            if (cid in seen or start is None
                    or any(offsets.get(key) != start + i for i, key in enumerate(keys))):
                raise ValueError(f'TabPFN duplicate or misaligned events in {split}/{cid}')
            seen.add(cid)
            result.append(matrix[start:start + len(keys)])
        if sum(map(len, result)) != len(matrix):
            raise ValueError(f'Extra TabPFN events for {split}')
        return result


def add_event_args(parser):
    add_variant_arg(parser)
    parser.add_argument('--event-encoder', choices=('supergat', 'tabpfn'), default='supergat')
    parser.add_argument('--tabpfn-cache', type=Path, help='Directory with a completed manifest.json')


def load_events(args, index, identity, seed, saved=None):
    requested_variant(args)
    if (args.event_encoder == 'tabpfn') != (args.tabpfn_cache is not None):
        raise ValueError('Provide --tabpfn-cache exactly for --event-encoder tabpfn')
    events = None
    if args.tabpfn_cache is not None:
        expected, groups, _ = layout(args, index, seed, identity)
        events = EventCache(args.tabpfn_cache, expected, groups)
        identity[CACHE_KEY] = events.identity
    if saved is not None:
        if (saved['model_config'].get('event_encoder', 'supergat') != args.event_encoder
                or saved['model_config'].get('tabpfn_dim') != (events.dim if events else None)
                or saved['data_identity'].get(CACHE_KEY) != identity.get(CACHE_KEY)):
            raise ValueError('Checkpoint encoder or TabPFN cache differs: '
                             f"expected {saved['data_identity'].get(CACHE_KEY)}, got {identity.get(CACHE_KEY)}")
    return events
