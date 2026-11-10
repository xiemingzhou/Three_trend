"""Prepare a small ID-keyed follower sidecar from existing Twitter raw data."""
import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_processing.follower_bins import prepare_records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--observation', type=float, default=10800)
    parser.add_argument('--bins', type=int, default=6)
    parser.add_argument('--user-schema', choices=('twitter', 'weibo'), default='twitter')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output exists; choose a new path to preserve previous results')
    print(f'Loading {args.raw}; whole pickle enters RAM', flush=True)
    digest = hashlib.sha256()
    with args.raw.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
        handle.seek(0)
        raw = pickle.load(handle)
    result = prepare_records(raw, args.observation, args.bins, user_schema=args.user_schema)
    if args.user_schema != 'twitter':
        result['config']['user_attribute_schema'] = args.user_schema
    result['source'] = {'path': str(args.raw), 'sha256': digest.hexdigest(),
                        'bytes': args.raw.stat().st_size,
                        'attribute_time': 'not recorded; dataset-level attribute protocol'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('xb') as handle:
        pickle.dump(result, handle, protocol=4)
    print(json.dumps({'output': str(args.output), 'source': result['source'],
                      'config': result['config'], 'summary': result['summary']},
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
