"""Observed event features and out-of-fold, stage-matched TabPFN contexts."""
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass
import random

import numpy as np

from .follower_bins import boundaries
from .future_labels import config_digest

SPLITS = ('train', 'valid', 'test')
BINS, FOLDS = 6, 5
HISTORY_LIMIT = 10_000
VARIANT = 'a2'
RULE = 'any-retained-stage-v1'


def retained(row, observation, max_seq):
    """Return original positions, seconds and zero-based right-closed bins."""
    edges = boundaries(observation, BINS)
    events = row['observed_positions_seconds']
    counts = [0] * BINS
    result = []
    previous = -1
    for position, seconds in events:
        if (position <= previous or not np.isfinite(seconds) or not 0 <= seconds <= observation):
            raise ValueError('Invalid observed position or time')
        previous = position
        stage = bisect_left(edges, seconds)
        counts[stage] += 1
        if position < max_seq:
            result.append((position, seconds, stage))
    if not result or result[0][:2] != (0, 0) or counts != row['event_counts']:
        raise ValueError('Root or six follower bin counts disagree')
    return result


@dataclass
class Group:
    split: str
    fold: int  # -1 makes every training cascade eligible
    stage: int
    queries: list
    references: list

    @property
    def name(self):
        return f'{self.split}_f{self.fold}_b{self.stage}'


def any_stage_references(refs, candidates, window, stage):
    # Re-select only the event position. The G3 eligibility, cap and ID order are final.
    selected = []
    crossed = possible = 0
    for cid, _ in refs:
        choices = candidates[cid]
        rng = random.Random(config_digest([RULE, *window, cid, stage]))
        pos, actual = rng.choice(choices)
        selected.append((cid, pos))
        crossed += actual != stage
        possible += any(s != stage for _, s in choices)
    count = len(refs)
    audit = {'original_sha256': config_digest(refs), 'effective_sha256': config_digest(selected),
             'changed_rate': sum(a != b for a, b in zip(refs, selected)) / max(1, count),
             'cross_bin_rate': crossed / max(1, count), 'can_cross_rate': possible / max(1, count)}
    return selected, audit


def contexts(rows, task, max_seq, seed, *, variant='g3'):
    """Pick one event per cascade/bin, exclude the query fold, then cap history."""
    if set(rows) != set(SPLITS) or not all(rows.values()) or not 1 <= max_seq <= 100:
        raise ValueError('Expected three nonempty splits and at most 100 events')
    # A hash of the raw file would let edits to future/test events alter folds and sampling.
    dataset_id = config_digest(sorted(rows['train']))
    window = [seed, dataset_id, task['observation_seconds'], task['prediction_seconds']]
    train_ids = sorted(rows['train'], key=lambda cid: config_digest([*window, 'fold', cid]))
    folds = {cid: i % FOLDS for i, cid in enumerate(train_ids)}
    queries, representatives = defaultdict(list), defaultdict(list)
    if variant not in ('g3', VARIANT):
        raise ValueError(f'Unsupported variant {variant}')
    candidates, audits = defaultdict(list), {}
    seen = set()
    counts = {}
    for split in SPLITS:
        full, kept = [0] * BINS, [0] * BINS
        for cid, row in sorted(rows[split].items()):
            if cid in seen or row['raw_cascade_id'] != cid:
                raise ValueError(f'Duplicate or misaligned cascade ID {cid}')
            seen.add(cid)
            by_stage = defaultdict(list)
            for pos, _, stage in retained(row, task['observation_seconds'], max_seq):
                key = (cid, pos)
                by_stage[stage].append(key)
                if split == 'train' and variant == VARIANT:
                    candidates[cid].append((pos, stage))
                queries[split, folds.get(cid, -1), stage].append(key)
                kept[stage] += 1
            full = [a + b for a, b in zip(full, row['event_counts'])]
            if split == 'train':
                for stage, keys in by_stage.items():
                    rng = random.Random(config_digest([*window, cid, stage]))
                    representatives[stage].append(rng.choice(keys))
        counts[split] = {'full': full, 'retained': kept}
    groups, histories = [], {}
    for (split, fold, stage), keys in sorted(queries.items()):
        refs = [k for k in representatives[stage] if folds[k[0]] != fold]
        eligible = len(refs)
        if eligible > HISTORY_LIMIT:
            # Candidates are in canonical ID order. Keep this order after sampling.
            # Validation and test share fold -1 and therefore the same history.
            rng = random.Random(config_digest([*window, 'history', fold, stage]))
            refs = sorted(rng.sample(refs, HISTORY_LIMIT))
        group = Group(split, fold, stage, keys, refs)
        if variant == VARIANT:
            refs, audits[group.name] = any_stage_references(refs, candidates, window, stage)
            group.references = refs
        histories[group.name] = {'eligible': eligible, 'selected': len(refs),
                                 'sha256': config_digest(refs)}
        groups.append(group)
    extra = {'audit': audits} if variant == VARIANT else {}
    return groups, {**extra, 'folds': folds, 'training_ids_sha256': dataset_id,
                    'history_limit': HISTORY_LIMIT, 'histories': histories,
                    'representatives': [representatives[i] for i in range(BINS)],
                    'counts': counts, 'seed': seed, 'fold_count': FOLDS, 'bins': BINS}


def prefix_structure(seconds, users, edge_index):
    """Use the cached parent -> child relation. Never look at later children."""
    n = len(seconds)
    edges = np.asarray(edge_index)
    if (not n or len(users) != n or edges.ndim != 2 or edges.shape[0] != 2
            or edges.dtype.kind not in 'iu' or np.any(np.diff(seconds) < 0)):
        raise ValueError('Expected ordered events and integer edges [2,E]')
    parent = {}
    for src, dst in edges.T:
        if src == dst == 0 and n == 1:
            continue
        if not 0 <= src < dst < n or dst in parent:
            raise ValueError(f'Invalid or repeated parent edge {src}->{dst}')
        parent[dst] = src
    if len(parent) != n - 1:
        raise ValueError('Missing parent in the observed graph')
    levels, children, seen = Counter(), Counter(), set()
    depth, width, features = [0] * n, 0, []
    for i, user in enumerate(users):
        lag = degree = np.nan
        if i:
            p = parent[i]
            depth[i] = depth[p] + 1
            lag = seconds[i] - seconds[p]
            children[p] += 1
            degree = children[p]
        levels[depth[i]] += 1
        width = max(width, levels[depth[i]])
        seen.add(user)
        features.append([depth[i], lag, int(i == 0), degree, width, len(seen) / (i + 1)])
    return np.asarray(features, dtype=np.float32)


def content(item):
    text, images, mask = (np.asarray(item[i]) for i in (5, 6, 9))
    if (text.shape != (len(text), 768) or images.shape != (*mask.shape, 512)
            or mask.ndim != 2 or len(mask) != len(text) or not np.isin(mask, [0, 1]).all()):
        raise ValueError('Invalid mBERT, CLIP or image mask shape')
    counts = mask.sum(axis=1)
    pooled = np.where(mask[..., None].astype(bool), images, 0).sum(axis=1) / np.maximum(counts[:, None], 1)
    if not np.isfinite(text).all() or not np.isfinite(pooled).all():
        raise ValueError('Nonfinite valid content')
    return text, pooled, counts


def _pca(chunks, limit):
    # Bounded memory: accumulate the training covariance in float64.
    n, first, second = 0, 0., 0.
    for block in chunks:
        if not len(block):
            continue
        x = np.asarray(block, dtype=np.float64)
        n += len(x)
        first += x.sum(0)
        second += x.T @ x
    if n < 2:
        return {'n': n, 'rank': 0, 'components': [], 'variance_ratio': []}
    mean = first / n
    values, vectors = np.linalg.eigh(second - np.outer(first, mean))
    rank = min(n - 1, int((values > max(1.e-10, values[-1] * 1.e-12)).sum()))
    indices = np.arange(len(values) - 1, len(values) - 1 - min(limit, rank), -1)
    return {'n': n, 'rank': rank, 'mean': mean.tolist(), 'components': vectors[:, indices].T.tolist(),
            'variance_ratio': (values[indices] / max(values.clip(min=0).sum(), 1.e-30)).tolist()}


def fit_content(train_graph):
    def chunks(image):
        for start in range(0, len(train_graph), 128):
            batch = []
            for i in range(start, min(start + 128, len(train_graph))):
                text, pooled, counts = content(train_graph[i])
                batch.append(pooled[counts > 0] if image else text)
            yield np.concatenate(batch)
    return {'text': _pca(chunks(False), 8), 'image': _pca(chunks(True), 24)}


def event_table(graph, rows, observation, max_seq, pca):
    """Return compact float32 rows in graph order and explicit original event keys."""
    columns = ['log_count1', 'log_count2', 'user_type', 'relative_time', 'event_index',
               'depth', 'parent_lag_seconds', 'is_root', 'parent_degree', 'width', 'unique_user_ratio']
    columns += [f'{name}_{j}' for name in ('local', 'global') for j in range(40)]
    if pca['image']['n']:
        columns += ['image_count', 'image_available']
    transforms = {}
    for name in ('text', 'image'):
        params = pca[name]
        if params['components']:
            transforms[name] = (np.asarray(params['mean']), np.asarray(params['components']).T)
            columns += [f'{name}_pc{j}' for j in range(len(params['components']))]
    keys, matrices = [], []
    for i, row in enumerate(rows):
        item = graph[i]
        events = retained(row, observation, max_seq)
        n = len(events)
        local, glob, users = (np.asarray(item[j]) for j in (0, 1, 4))
        if local.shape != (n, 40) or glob.shape != (n, 40) or users.shape != (n, 4):
            raise ValueError('Graph and event lengths or feature dimensions differ')
        seconds = np.array([e[1] for e in events])
        structure = prefix_structure(seconds, users[:, 0], item[2].edge_index)
        text, pooled, counts = content(item)
        numeric = np.where(users[:, 1:3] >= 0, users[:, 1:3], np.nan)
        parts = [np.log1p(numeric), users[:, 3], seconds / observation, np.arange(1, n + 1),
                 structure, local, glob]
        if pca['image']['n']:
            parts.extend([counts, counts > 0])
        for name, (mean, vectors) in transforms.items():
            x = ((text if name == 'text' else pooled) - mean) @ vectors
            if name == 'image':
                x[counts == 0] = np.nan
            parts.append(x)
        matrices.append(np.column_stack(parts).astype(np.float32))
        keys.extend((row['raw_cascade_id'], e[0]) for e in events)
    table = np.concatenate(matrices)
    if len(set(keys)) != len(keys) or table.shape != (len(keys), len(columns)) or np.isinf(table).any():
        raise ValueError('Invalid event table')
    return columns, dict(zip(keys, table)), np.isnan(table).mean(axis=0).tolist()
