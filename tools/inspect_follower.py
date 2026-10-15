"""Read-only structural survey of the supplied local pickle, one file per run.

This discovers candidates; it does not infer field semantics or align history.
"""
import argparse
import gc
import itertools
import json
import pickle
from pathlib import Path


def id_text(value):
    # Float IDs may already have lost precision: do not silently normalize them.
    if isinstance(value, (str, int)) and not isinstance(value, bool):
        return str(value)
    if type(value).__module__.startswith('numpy') and type(value).__name__.startswith(('int', 'uint')):
        return str(value)
    return None


def reference_info(path):
    with path.open('rb') as handle:
        raw = pickle.load(handle)
    if not isinstance(raw, (tuple, list)) or len(raw) != 3 or not isinstance(raw[0], dict):
        raise ValueError('Reference must be original MMCas (cascades, user_types, user_info) pickle')
    roots = set()
    examples = []
    for cascade_id, events in raw[0].items():
        if not isinstance(events, (list, tuple)) or not events or len(events[0]) != 6:
            raise ValueError(f'Unexpected MMCas root schema at {cascade_id}')
        root = events[0]
        user = id_text(root[1])
        if user is None:
            raise ValueError('Reference root user ID is not a precise integer/string')
        roots.add(user)
        if len(examples) < 3:
            examples.append({'cascade_id': str(cascade_id), 'root_user_id': user,
                             'publish_time_raw': str(root[2])})
    result = {'path': str(path), 'cascades': len(raw[0]),
              'unique_root_users': len(roots), 'examples': examples}
    del raw
    gc.collect()
    return roots, result


def survey(obj, root_users, max_depth=4, samples=2, max_nodes=70, key_limit=10000):
    nodes = []
    def walk(value, location, depth):
        if len(nodes) >= max_nodes:
            return
        row = {'path': location, 'type': f'{type(value).__module__}.{type(value).__name__}'}
        nodes.append(row)
        if hasattr(value, 'shape'):
            row['shape'] = list(value.shape)
            row['dtype'] = str(getattr(value, 'dtype', 'unknown'))
            if hasattr(value, 'columns'):
                row['columns_first_30'] = [str(c) for c in value.columns[:30]]
            # Do not expand arrays/dataframes or convert all their contents.
            return
        if isinstance(value, dict):
            row['length'] = len(value)
            keys = list(itertools.islice(value.keys(), key_limit))
            row['keys_first_12'] = [str(k)[:100] for k in keys[:12]]
            row['key_scan_count'] = len(keys)
            row['key_scan_complete'] = len(keys) == len(value)
            hits = {id_text(k) for k in keys} & root_users
            row['root_user_key_candidates'] = {'matched_unique_ids': len(hits),
                                                'examples': sorted(hits)[:5]}
            if depth < max_depth:
                for key in itertools.islice(value, samples):
                    walk(value[key], f'{location}[{str(key)[:60]!r}]', depth + 1)
        elif isinstance(value, (list, tuple)):
            row['length'] = len(value)
            if depth < max_depth:
                for i, item in enumerate(itertools.islice(value, samples)):
                    walk(item, f'{location}[{i}]', depth + 1)
        elif isinstance(value, (str, int, float, bool)) or value is None:
            row['sample_raw'] = str(value)[:120]
        else:
            row['note'] = 'Opaque object; no automatic semantic interpretation'
    walk(obj, '$', 0)
    return {'nodes': nodes, 'limits': {'depth': max_depth, 'samples_per_container': samples,
                                      'max_nodes': max_nodes, 'max_keys_per_map': key_limit},
            'interpretation': 'Sampled structure only. Key intersections are candidates, not confirmed user matches or dataset coverage. Tuple positions, array channels, time units/timezones and available_time require producer metadata.'}


def detailed_parts(data, root_users):
    if not isinstance(data, (tuple, list)) or len(data) != 3:
        raise ValueError('--details expects a three-part container; field semantics remain unconfirmed')
    parts = []
    for index, value in enumerate(data):
        entry = {'part': index, 'structure': survey(value, set(), max_depth=3,
                                                   samples=3, max_nodes=55, key_limit=12)}
        if isinstance(value, dict) and index in (1, 2):
            hits = []
            examples = []
            for uid in sorted(root_users):
                candidates = [uid]
                if uid.isdecimal() and str(int(uid)) == uid:
                    candidates.append(int(uid))
                found = [key for key in candidates if key in value]
                if found:
                    hits.append(uid)
                    if len(examples) < 3:
                        examples.append({'root_user_id': uid,
                                         'matching_key_types': [type(k).__name__ for k in found],
                                         'value': survey(value[found[0]], set(), max_depth=3,
                                                         samples=6, max_nodes=35, key_limit=12)})
            entry['exact_reference_root_key_lookup'] = {
                'checked_unique_authors': len(root_users), 'matched_unique_authors': len(hits),
                'matched_author_examples': hits[:8], 'matched_value_examples': examples,
                'note': 'All reference authors checked by exact string/integer keys; identity namespace and field meanings still need confirmation'}
        if index == 0 and isinstance(value, dict):
            candidate_roots = set()
            valid = invalid = 0
            examples = []
            for key, events in value.items():
                if (not isinstance(events, (list, tuple)) or not events
                        or not isinstance(events[0], (list, tuple)) or len(events[0]) != 6
                        or id_text(events[0][0]) != id_text(key)
                        or id_text(events[0][1]) is None):
                    invalid += 1
                    continue
                valid += 1
                candidate_roots.add(id_text(events[0][1]))
                if len(examples) < 3:
                    examples.append({'cascade_key_raw': str(key),
                                     'candidate_root_user_raw': str(events[0][1]),
                                     'candidate_publish_time_raw': str(events[0][2]),
                                     'root_position_5': survey(events[0][5], set(),
                                                               max_depth=2, max_nodes=15)})
            entry['candidate_mmcas_root_schema'] = {
                'valid_cascades': valid, 'invalid_cascades': invalid,
                'unique_candidate_root_authors': len(candidate_roots),
                'reference_author_overlap': len(candidate_roots & root_users),
                'examples': examples, 'note': 'MMCas-like positional interpretation is a hypothesis, not producer-verified schema'}
        parts.append(entry)
    return parts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--file', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True,
                        help='Original MMCas raw datasets.pkl, not train feature cache')
    parser.add_argument('--details', action='store_true',
                        help='Inspect all three parts independently and look up all reference author IDs')
    args = parser.parse_args()
    roots, reference = reference_info(args.reference)
    print(f'Loading {args.file} ({args.file.stat().st_size} bytes); pickle loads the whole file into RAM', flush=True)
    with args.file.open('rb') as handle:
        data = pickle.load(handle)
    report = {'file': str(args.file), 'bytes': args.file.stat().st_size,
              'reference': reference, **survey(data, roots)}
    if args.details:
        report['detailed_parts'] = detailed_parts(data, roots)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
