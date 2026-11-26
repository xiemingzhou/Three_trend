"""Build ⑫ labels without touching existing graph caches or model code."""
import argparse
import json
from pathlib import Path
import pickle
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_processing.future_labels import (DEFAULT_FUTURE_BINS, prepare_records, file_source, load_cascades,
                                            FutureLabelIndex, audit_global_mapping, load_global_mapping)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--observation', type=float, default=10800)
    parser.add_argument('--prediction', type=float, default=86400)
    parser.add_argument('--future-bins', type=int, default=DEFAULT_FUTURE_BINS)
    parser.add_argument('--global-cache', type=Path, help='Optional same-source legacy mapping/total audit before writing')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output exists; choose a new path instead of overwriting previous results')
    print(f'Loading {args.raw}; whole pickle enters RAM; user attributes are not used', flush=True)
    source = file_source(args.raw)
    cascades = load_cascades(args.raw)
    payload = prepare_records(cascades, source, args.observation, args.prediction, args.future_bins)
    index = FutureLabelIndex(payload)
    audit = None
    if args.global_cache:
        audit = audit_global_mapping(index, load_global_mapping(args.global_cache))
        payload['legacy_audit'] = {**audit, 'global_source': file_source(args.global_cache)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('xb') as handle:
        pickle.dump(payload, handle, protocol=4)
    print(json.dumps({'output': str(args.output), 'source': source, 'config': payload['config'],
                      'config_sha256': payload['config_sha256'], 'summary': payload['summary'],
                      'coverage': payload['coverage'], 'legacy_audit': audit}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
