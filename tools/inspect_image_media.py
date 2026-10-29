"""Read-only Twitter media audit; write one JSON, never build feature caches."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import pickle
import random
import time


def identifier(value):
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ValueError('IDs must be original strings/integers')
    value = str(value)
    if not value.isdecimal():
        raise ValueError('Expected decimal Twitter ID')
    return value


def media_urls(value):
    if not isinstance(value, (list, tuple)) or not all(isinstance(v, str) for v in value):
        raise ValueError('Expected a list/tuple of media URL strings')
    return tuple(value)


def events_for(cid, events, observation, max_seq):
    if not events or len(events[0]) != 6 or identifier(events[0][0]) != cid:
        raise ValueError(f'{cid}: expected matching six-field root')
    rows, seen = [], set()
    for position, event in enumerate(events):
        if position == 0:
            tid, uid, seconds, urls = event[0], event[1], 0., event[4]
        else:
            if len(event) != 8:
                raise ValueError(f'{cid}: expected eight-field repost at {position}')
            tid, uid, seconds, urls = event[2], event[3], float(event[4]), event[6]
        tid, uid = identifier(tid), identifier(uid)
        if not math.isfinite(seconds) or seconds < 0 or tid in seen:
            raise ValueError(f'{cid}: invalid time or duplicate event ID {tid}')
        seen.add(tid)
        rows.append({'tid': tid, 'uid': uid, 'seconds': seconds, 'urls': media_urls(urls),
                     'graph': seconds <= observation and position < max_seq})
    return rows


def compare_urls(urls, root_urls):
    if not urls:
        return 'empty_media'
    if urls == root_urls:
        return 'exact_root_url_list'
    if not root_urls:
        return 'root_has_no_declared_media'
    if set(urls) == set(root_urls):
        return 'same_root_url_set_different_order_or_repetition'
    if set(urls).intersection(root_urls):
        return 'partial_root_url_overlap'
    return 'no_exact_root_url_overlap'


def inspect(args):
    started = time.perf_counter()
    photos = args.photos.resolve()
    counts, issues = Counter(), []
    def issue(kind, path, error):
        counts[kind] += 1
        if len(issues) < 10:
            issues.append({'kind': kind, 'path': str(path), 'error': str(error)})
    print('Hashing/loading the whole raw pickle; user tables are then released', flush=True)
    digest = hashlib.sha256()
    with args.raw.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
        handle.seek(0)
        cascades, user_types, user_info = pickle.load(handle)
    del user_types, user_info
    if not isinstance(cascades, dict) or not photos.is_dir():
        raise ValueError('Need Twitter cascade dictionary and an existing photos directory')
    keys = {identifier(k): k for k in cascades}
    if len(keys) != len(cascades):
        raise ValueError('Duplicate normalized cascade ID')
    top_dirs = {p.name for p in photos.iterdir() if p.is_dir()}
    matched = sorted(set(keys).intersection(top_dirs))
    candidates = matched.copy()
    random.Random(args.seed).shuffle(candidates)
    example = '1398165408331427843'
    if example in candidates:
        candidates.remove(example)
        candidates.insert(0, example)
    sampled = set(candidates[:args.hash_cascades])
    url_counts = {scope: Counter() for scope in ('all_reposts', 'observed_reposts', 'graph_reposts')}
    hash_counts, hash_examples, file_hashes = Counter(), [], {}
    checked_numbering = set()
    try:
        from PIL import Image
    except ImportError:
        Image = None
    decode_count = 0

    def file_hash(path):
        nonlocal decode_count
        if path in file_hashes:
            return file_hashes[path]
        if len(file_hashes) >= args.hash_files:
            return None
        # Cache failed reads too; every distinct attempted path consumes budget.
        file_hashes[path] = None
        try:
            h = hashlib.sha256()
            with path.open('rb') as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b''):
                    h.update(block)
            file_hashes[path] = h.hexdigest()
        except OSError as error:
            issue('hash_read_errors', path, error)
            return None
        if Image is not None and decode_count < args.verify_images:
            decode_count += 1
            try:
                with Image.open(path) as image:
                    image.load()
                hash_counts['decode_ok'] += 1
            except Exception as error:
                issue('decode_errors', path, error)
        return file_hashes[path]

    for number, cid in enumerate(sorted(keys), 1):
        rows = events_for(cid, cascades[keys[cid]], args.observation, args.max_seq)
        root = rows[0]
        by_user = defaultdict(list)
        for row in rows:
            by_user[row['uid']].append(row)
        counts['cascades'] += 1
        counts['roots_with_declared_media'] += bool(root['urls'])
        counts['graph_media_cascades'] += any(r['graph'] and r['urls'] for r in rows)
        for row in rows[1:]:
            category = compare_urls(row['urls'], root['urls'])
            for scope, include in (('all_reposts', True),
                                   ('observed_reposts', row['seconds'] <= args.observation),
                                   ('graph_reposts', row['graph'])):
                if include:
                    url_counts[scope]['events'] += 1
                    url_counts[scope][category] += 1
        try:
            folders = ({p.name: p for p in (photos / cid).iterdir() if p.is_dir()}
                       if cid in top_dirs else {})
        except OSError as error:
            issue('directory_read_errors', photos / cid, error)
            folders = None  # Unknown, not an empty/missing directory.
        files_cache = {}
        def files_for(uid):
            if uid not in files_cache:
                try:
                    files_cache[uid] = (None if folders is None else
                                       sorted(p for p in folders[uid].iterdir() if p.is_file())
                                       if uid in folders else [])
                except OSError as error:
                    issue('directory_read_errors', photos / cid / uid, error)
                    files_cache[uid] = None
            return files_cache[uid]
        for uid in (folders or {}):
            group = by_user.get(uid, [])
            counts['photo_user_directories'] += 1
            counts['photo_user_directories_absent_from_raw_events'] += not bool(group)
            counts['photo_user_directories_with_multiple_events'] += len(group) > 1
            counts['photo_user_directories_with_distinct_media_lists'] += len({r['urls'] for r in group}) > 1
            counts['photo_user_directories_only_future'] += bool(group) and all(r['seconds'] > args.observation for r in group)
            counts['photo_user_directories_crossing_cutoff'] += (any(r['seconds'] <= args.observation for r in group)
                                                                and any(r['seconds'] > args.observation for r in group))
        for row in rows:
            if not row['graph'] or not row['urls']:
                continue
            counts['graph_events_declaring_media'] += 1
            files = files_for(row['uid'])
            if files is None:
                counts['graph_media_events_directory_unreadable'] += 1
            elif not files:
                counts['graph_media_events_without_files'] += 1
            else:
                counts['graph_media_events_with_files'] += 1
                if len(by_user[row['uid']]) != 1:
                    counts['graph_media_events_with_multi_event_user'] += 1
                else:
                    counts['graph_media_events_file_count_matches_url_count'] += len(files) == len(row['urls'])
                key = (cid, row['uid'])
                if key not in checked_numbering:
                    checked_numbering.add(key)
                    indices = [int(p.stem) for p in files if p.stem.isdecimal()]
                    valid = len(indices) == len(files) and sorted(indices) == list(range(len(files)))
                    counts['graph_media_directories_numbering_checked'] += 1
                    counts['graph_media_directories_zero_based_contiguous'] += valid
        if cid in sampled:
            root_files = files_for(root['uid'])
            valid_reference = (bool(root['urls']) and len(by_user[root['uid']]) == 1
                               and bool(root_files) and len(root_files) == len(root['urls']))
            reference_hashes = [file_hash(p) for p in root_files] if valid_reference else []
            complete_reference = bool(reference_hashes) and all(h is not None for h in reference_hashes)
            if not complete_reference:
                hash_counts['cascades_without_complete_unique_root_reference'] += 1
            else:
                hash_counts['cascades_with_complete_unique_root_reference'] += 1
                for uid in sorted(folders or {}):
                    if uid == root['uid'] or uid not in by_user:
                        continue
                    for path in files_for(uid) or []:
                        h = file_hash(path)
                        if h is None:
                            continue
                        group = by_user[uid]
                        relation = 'byte_identical_to_root_file' if h in reference_hashes else 'different_bytes_from_root_files'
                        scope = ('only_future' if all(r['seconds'] > args.observation for r in group)
                                 else 'only_observed' if all(r['seconds'] <= args.observation for r in group) else 'mixed_times')
                        hash_counts[relation] += 1
                        hash_counts[scope + '/' + relation] += 1
                        if len(hash_examples) < 10:
                            hash_examples.append({'path': str(path.relative_to(photos)), 'relation': relation,
                                                  'event_count_for_user': len(group), 'time_scope': scope,
                                                  'all_event_url_lists_equal_root': all(r['urls'] == root['urls'] for r in group)})
        if number % 250 == 0:
            print(f'Checked {number}/{len(keys)} cascades; {time.perf_counter()-started:.1f}s', flush=True)
    required = counts['graph_events_declaring_media']
    return {'status': 'AUDIT_FINISHED', 'task_training': False, 'input_files_modified': False,
            'source': {'path': str(args.raw.resolve()), 'bytes': args.raw.stat().st_size, 'sha256': digest.hexdigest()},
            'photos': str(photos),
            'config': {'observation_seconds': args.observation, 'max_seq': args.max_seq,
                       'hash_cascades': args.hash_cascades, 'hash_files': args.hash_files,
                       'verify_images': args.verify_images, 'seed': args.seed},
            'directory_id_intersection': {'raw_cascades': len(keys), 'photo_cascade_directories': len(top_dirs),
                                          'matching_cascade_directories': len(matched)},
            'url_comparison': {k: dict(v) for k, v in url_counts.items()}, 'coverage_and_ambiguity': dict(counts),
            'graph_media_event_nonempty_directory_ratio': counts['graph_media_events_with_files']/required if required else None,
            'hash_sample': {'selected_cascade_ids': candidates[:args.hash_cascades],
                            'distinct_file_paths_attempted': len(file_hashes), 'counters': dict(hash_counts),
                            'decoder_available': Image is not None, 'decode_attempts': decode_count,
                            'examples': hash_examples},
            'issues_first_10': issues, 'seconds': time.perf_counter()-started,
            'limits': ['URL comparison uses exact stored strings; different URL/file bytes do not prove newly uploaded content.',
                       'URL and eligible observation-directory statistics cover all raw cascades; file hashes/decoding are budgeted samples.',
                       'Numbering/count agreement does not establish URL-to-index order; a downloader manifest is still needed.',
                       'Only a unique root event with matching file count is used as a root-folder byte reference; content attribution is not certified.',
                       'This is an audit, not acceptance of the dataset, preprocessing, image availability protocol, or model performance.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--photos', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--observation', type=float, default=10800.)
    parser.add_argument('--max-seq', type=int, default=100)
    parser.add_argument('--hash-cascades', type=int, default=20)
    parser.add_argument('--hash-files', type=int, default=200)
    parser.add_argument('--verify-images', type=int, default=20)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    if (not math.isfinite(args.observation) or args.observation <= 0 or args.max_seq < 1
            or min(args.hash_cascades, args.hash_files, args.verify_images, args.seed) < 0):
        parser.error('Require positive time/max-seq and nonnegative sampling budgets/seed')
    output = args.output.resolve()
    if output.exists() or output == args.raw.resolve() or args.photos.resolve() in output.parents:
        parser.error('Choose a new output JSON outside the input photos directory')
    result = inspect(args)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), flush=True)
    print(f'AUDIT_FINISHED: {output}; no training or input changes', flush=True)


if __name__ == '__main__':
    main()
