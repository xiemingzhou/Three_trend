"""Dataset preparation invariants; no model imports, optimization or new labels."""
import hashlib
import json
import math
import numbers
import pickle
import random
from collections import Counter
from pathlib import Path

from training.config import DETERMINISTIC_FUSION, DETERMINISTIC_ROUTE, DETERMINISTIC_TPP_BETA
from .follower_bins import precise_id, prepare_records as prepare_followers, signed_decimal_id
from .future_labels import DEFAULT_FUTURE_BINS, file_source, make_config, prepare_records as prepare_targets

ROOT = Path(__file__).resolve().parents[1]
WEIBO_DEDUPLICATION_POLICY = 'keep_last_position_v1'
RUNTIME_VERSIONS = {'torch': '2.7.1+cu128', 'torch-geometric': '2.7.0',
                    'torchdiffeq': '0.2.3', 'numpy': '1.26.4'}
TRAIN_OPTIONS = {
    'route': DETERMINISTIC_ROUTE, 'max-seq': 100, 'epochs': 50, 'patience': 10,
    'batch-size': 64, 'lr': 0.001, 'weight-decay': 1e-6, 'clip-norm': 5,
    'attribute-graph-direction': 'bidirectional', 'observed-otreg-strength': 0.1,
    'tpp-beta': DETERMINISTIC_TPP_BETA, 'seed': 7, 'log-every': 25, 'fusion': DETERMINISTIC_FUSION,
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode('utf-8')).hexdigest()


def check_runtime_versions(versions):
    differences = {key: {'expected': value, 'actual': versions.get(key)}
                   for key, value in RUNTIME_VERSIONS.items() if versions.get(key) != value}
    require(not differences, 'Use the confirmed shared xmz_concat runtime: ' + str(differences))


def dataset_config(name):
    require(name in ('twitter', 'weibo', 'hashtag'), 'Unsupported dataset')
    return json.loads((ROOT / 'configs/datasets' / (name + '.json')).read_text(encoding='utf-8'))


def matches_dataset(name, selected, path):
    """Explicit selection wins; empty selection preserves legacy path detection."""
    require(selected in ('', 'twitter', 'weibo', 'hashtag'), 'Unsupported explicit dataset')
    return name == selected if selected else name in str(path)


def graph_user_key(uid, selected, path):
    """Keep Weibo profile URLs as keys for graph-row lookup."""
    if matches_dataset('weibo', selected, path):
        key = precise_id(uid)
        require(bool(key), 'Empty Weibo user ID')
        return key
    return int(uid)  # Preserve the original Twitter graph-key convention.


def task_config(config, observation, prediction, future_bins=DEFAULT_FUTURE_BINS):
    require([observation, prediction] in config['settings'], 'Unsupported dataset time setting')
    return make_config(observation, prediction, future_bins)


def frozen_raw_identity(config):
    return {'sha256': config['raw_sha256'], 'bytes': config['raw_bytes']}


def source_matches(actual, expected):
    return all(actual[key] == expected.get(key) for key in ('sha256', 'bytes'))


def read_raw(path, config, *, expected_source=None):
    source = file_source(path)
    expected = frozen_raw_identity(config) if expected_source is None else expected_source
    require(source_matches(source, expected), 'Raw dataset SHA256/size differs from the expected source')
    with Path(path).open('rb') as handle:
        raw = pickle.load(handle)
    require(isinstance(raw, (list, tuple)) and len(raw) == 3
            and all(isinstance(v, dict) for v in raw), 'Expected three raw dictionaries')
    require(len(raw[0]) == config['cascades'], 'Unexpected raw cascade count')
    return raw, source


def deduplicate_weibo_reposts(raw, settings):
    """Keep the last occurrence of each repost ID in each cascade, in input order."""
    cascades, types, users = raw
    result = {}
    removed_by_setting = {f'o{observation}_p{prediction}': {'observed_reposts': 0, 'future_reposts': 0}
                          for observation, prediction in settings}
    affected_cascades = duplicate_id_groups = removed_reposts = 0
    for cid, events in cascades.items():
        require(isinstance(events, (list, tuple)) and bool(events)
                and isinstance(events[0], (list, tuple)) and len(events[0]) == 6,
                f'{cid}: invalid root event')
        root_id = precise_id(events[0][0])
        last_position, duplicate_ids = {}, set()
        for position, event in enumerate(events[1:], 1):
            require(isinstance(event, (list, tuple)) and len(event) == 8,
                    f'{cid}: invalid repost at {position}')
            eid = precise_id(event[2])
            require(eid != root_id, f'{cid}: repost at position {position} has root event ID {root_id}')
            if eid in last_position:
                duplicate_ids.add(eid)
            last_position[eid] = position
        if not duplicate_ids:
            result[cid] = events
            continue
        affected_cascades += 1
        duplicate_id_groups += len(duplicate_ids)
        kept = [events[0]]
        for position, event in enumerate(events[1:], 1):
            if position == last_position[precise_id(event[2])]:
                kept.append(event)
                continue
            removed_reposts += 1
            seconds = event[4]
            require(isinstance(seconds, numbers.Real) and not isinstance(seconds, bool)
                    and math.isfinite(seconds) and seconds >= 0,
                    f'{cid}: invalid relative time on removed repost at position {position}')
            for observation, prediction in settings:
                counts = removed_by_setting[f'o{observation}_p{prediction}']
                if seconds <= observation:
                    counts['observed_reposts'] += 1
                elif seconds <= prediction:
                    counts['future_reposts'] += 1
        result[cid] = kept
    return (result, types, users), {
        'policy': WEIBO_DEDUPLICATION_POLICY,
        'affected_cascades': affected_cascades,
        'duplicate_id_groups': duplicate_id_groups,
        'removed_reposts': removed_reposts,
        'removed_by_setting': removed_by_setting,
    }


def frozen_splits(cascades):
    """Exactly the original gen_emb seed-0 insertion-order split, including rounding."""
    ids = [precise_id(cid) for cid in cascades]
    require(bool(ids) and len(ids) == len(set(ids)), 'Empty/colliding canonical cascade IDs')
    internal = {cid: i for i, cid in enumerate(ids)}
    random.Random(0).shuffle(ids)
    return {cid: {'internal_id': internal[cid],
                  'split': 'train' if i < .7 * len(ids) else 'valid' if i < .85 * len(ids) else 'test'}
            for i, cid in enumerate(ids)}


def hashtag_eligible(events, observation):
    return sum(event[4] <= observation for event in events[1:]) >= 9


def raw_for_setting(raw, config, observation):
    if config['dataset'] != 'hashtag':
        return raw
    cascades, types, users = raw
    cascades = {cid: events for cid, events in cascades.items() if hashtag_eligible(events, observation)}
    require(len(cascades) == config['eligible_cascades'][str(observation)],
            'Hashtag eligible cascade count differs from the audited source')
    return cascades, types, users


def validate_raw_structure(raw, config):
    cascades, types, users = raw
    frozen_splits(cascades)
    maximum_observation = max(pair[0] for pair in config['settings'])
    maximum_time = 0.
    checked_users = set()
    canonical_users = {}
    events_total = 0
    for cid, events in cascades.items():
        require(isinstance(events, (list, tuple)) and bool(events)
                and isinstance(events[0], (list, tuple)) and len(events[0]) == 6,
                f'{cid}: invalid root event')
        require(precise_id(events[0][0]) == precise_id(cid), f'{cid}: root/key mismatch')
        seen, observed_seen, previous = {precise_id(cid)}, {precise_id(cid)}, -1.
        for position, event in enumerate(events):
            if position:
                require(isinstance(event, (list, tuple)) and len(event) == 8,
                        f'{cid}: invalid repost at {position}')
                eid, parent = precise_id(event[2]), precise_id(event[0])
                require(eid not in seen, f'{cid}: duplicate event ID at {position}')
                require(not isinstance(event[4], bool) and isinstance(event[4], numbers.Real),
                        f'{cid}: relative time must be numeric seconds')
                seconds = float(event[4])
                require(math.isfinite(seconds) and seconds >= 0, f'{cid}: invalid relative time at {position}')
                if seconds <= maximum_observation:
                    require(seconds >= previous, f'{cid}: unordered observed time; not sorting silently')
                    require(position >= 100 or parent in observed_seen,
                            f'{cid}: retained graph parent must precede event {position}')
                    previous = seconds
                    observed_seen.add(eid)
                maximum_time = max(maximum_time, seconds)
                seen.add(eid)
                uid, text = event[3], event[5]
            else:
                seconds, uid, text = 0., event[1], event[3]
            events_total += 1
            if seconds > maximum_observation:
                continue  # Never look up future users to construct observed features.
            precise = precise_id(uid)
            if config['user_schema'] == 'weibo':
                require(bool(precise), f'{cid}: empty Weibo user ID')
                require(precise not in canonical_users or canonical_users[precise] == uid,
                        f'{cid}: colliding canonical Weibo user IDs')
                canonical_users[precise] = uid
            elif config['dataset'] == 'hashtag':
                require(signed_decimal_id(precise) and str(int(precise)) == precise,
                        f'{cid}: expected a canonical signed decimal user ID')
                require(precise not in canonical_users or canonical_users[precise] == uid,
                        f'{cid}: colliding canonical Hashtag user IDs')
                canonical_users[precise] = uid
            else:
                require(precise.isdecimal(), f'{cid}: existing Twitter graph encoder requires numeric user IDs')
            if position >= 100:
                continue  # Attributes/text beyond the retained graph are handled by follower missing rules.
            require(isinstance(text, str), f'{cid}: observed text is not a string')
            require(uid in users and uid in types, f'{cid}: observed user missing from graph attribute tables')
            require(isinstance(types[uid], numbers.Integral) and not isinstance(types[uid], bool)
                    and types[uid] >= 0, f'{cid}: invalid observed user type')
            if uid in checked_users:
                continue
            record = users[uid]
            if config['user_schema'] == 'twitter':
                require(isinstance(record, (list, tuple)) and len(record) == 2,
                        f'{cid}: wrong Twitter user schema')
                record = record[0]
            require(isinstance(record, (list, tuple)) and len(record) == 3,
                    f'{cid}: wrong {config["user_schema"]} user schema')
            # These values also enter the unchanged graph encoder, not only the follower sidecar.
            require(all(isinstance(v, numbers.Real) and not isinstance(v, bool) and math.isfinite(v)
                        for v in record[1:]), f'{cid}: graph user attributes must be finite numeric values')
            checked_users.add(uid)
    return {'cascades': len(cascades), 'events_including_roots': events_total,
            'observed_user_records_checked': len(checked_users),
            'non_numeric_observed_user_ids': sum(not key.isdecimal() for key in canonical_users),
            'maximum_recorded_relative_seconds': maximum_time}


def audit_raw(raw, source, config, future_bins=DEFAULT_FUTURE_BINS):
    structure = validate_raw_structure(raw, config)
    splits = frozen_splits(raw[0])
    settings = {}
    for observation, prediction in config['settings']:
        targets = prepare_targets(raw[0], source, observation, prediction, future_bins)
        followers = prepare_followers(raw, observation, 6, user_schema=config['user_schema'])
        settings[f'o{observation}_p{prediction}'] = {
            'task_config': targets['config'], 'target_summary': targets['summary'],
            'follower_summary': followers['summary'],
            'max_seq': 100, 'image_mode': config['image_mode'],
        }
    return {'status': 'PASS', 'dataset': config['dataset'], 'source': source,
            'structure': structure, 'split_seed': 0, 'training_seed': 7,
            'split_counts': dict(Counter(v['split'] for v in splits.values())),
            'split_identity_sha256': digest(splits), 'settings': settings,
            'collection_coverage': 'Only supplied records are known; complete collection through Tp is not inferred'}


def cache_names(observation, prediction, future_bins=DEFAULT_FUTURE_BINS):
    return {'global': f'global_{observation}.pkl',
            'follower': f'follower_to{observation}_l6_v1.pkl',
            'target': f'future_to{observation}_tp{prediction}_k{future_bins}_v1.pkl',
            'image_preprocessing': 'image_preprocessing.json',
            **{'graph_' + s: f'{s}_t{observation}_s100.pkl' for s in ('train', 'valid', 'test')}}


def verify_global(mapping, splits, targets):
    canonical = {precise_id(cid): row for cid, row in mapping.items()}
    require(len(canonical) == len(mapping) and set(canonical) == set(splits), 'Global cascade IDs differ')
    for cid, expected in splits.items():
        row = canonical[cid]
        require(len(row) == 3 and row[0] == expected['internal_id'] and row[2] == expected['split']
                and row[1] == targets[cid]['future_increment'], f'{cid}: global ID/split/label mismatch')


def _values(value):
    if hasattr(value, 'tolist'):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return [x for item in value for x in _values(item)]
    return [value]


def verify_graph(parts, split, frozen, index, followers, observation, image_mode):
    require(len(parts) == 12, 'Expected twelve-part graph cache')
    expected = {v['internal_id']: cid for cid, v in frozen.items() if v['split'] == split}
    ids = parts[7]
    require(len(ids) == len(set(ids)) and set(ids) == set(expected), f'{split}: graph ID coverage differs')
    require(all(len(parts[k]) == len(ids) for k in (*range(9), 11)), 'Graph cache row counts differ')
    for i, internal in enumerate(ids):
        cid = expected[internal]
        require(parts[8][i] == index[cid]['future_increment'], f'{cid}: graph target mismatch')
        row = followers['records'][cid]
        require(sum(row['event_counts']) - 1 == index[cid]['observed_reposts'], f'{cid}: observed count mismatch')
        expected_times = [seconds / observation for pos, seconds in row['observed_positions_seconds'] if pos < 100]
        actual_times = _values(parts[3][i])
        require(len(actual_times) == len(expected_times) and all(
            math.isclose(a, b, abs_tol=1e-7, rel_tol=1e-6) for a, b in zip(actual_times, expected_times)),
            f'{cid}: observed graph/follower prefix mismatch')
        require(all(len(parts[k][i]) == len(expected_times) for k in (0, 1, 4, 5, 6, 11)),
                f'{cid}: modality/event lengths differ')
        if image_mode == 'disabled':
            require(all(v == 0 for v in _values(parts[11][i])), f'{cid}: disabled cache contains active image slots')
    return {'cascades': len(ids), 'id_label_time_alignment': True, 'image_mode': image_mode}


def train_arguments(graph_data, data_dir, output, observation, prediction, device='cuda:0', *,
                    future_bins=DEFAULT_FUTURE_BINS):
    names = cache_names(observation, prediction, future_bins)
    args = ['--graph-data', graph_data, '--global-cache', str(data_dir / names['global']),
            '--follower-cache', str(data_dir / names['follower']),
            '--target-cache', str(data_dir / names['target']), '--output', str(output), '--device', device, '--future-bins', str(future_bins)]
    for key, value in TRAIN_OPTIONS.items():
        args.extend(['--' + key, str(value)])
    return args


def comparison_columns(valid_msle, rows):
    require(bool(rows), 'Empty test predictions')
    prediction = [r['popularity'] for r in rows]
    target = [r['target_popularity'] for r in rows]
    require(all(isinstance(v, numbers.Real) and math.isfinite(v) and v >= 0 for v in prediction + target)
            and all(int(v) == v for v in target), 'Invalid prediction/count')
    n = len(rows)
    squared = math.fsum((a - b) ** 2 for a, b in zip(prediction, target))
    mean = math.fsum(target) / n
    variance = math.fsum((v - mean) ** 2 for v in target)
    return {'valid_msle': valid_msle,
            'test_msle': math.fsum((math.log2(a + 1) - math.log2(b + 1)) ** 2
                                   for a, b in zip(prediction, target)) / n,
            'test_log_mape': math.fsum(abs(math.log2(a + 2) - math.log2(b + 2)) / math.log2(b + 2)
                                      for a, b in zip(prediction, target)) / n,
            'test_raw_mae': math.fsum(abs(a - b) for a, b in zip(prediction, target)) / n,
            'test_raw_rmse': math.sqrt(squared / n),
            'test_raw_r2': 1 - squared / variance if variance else None}
