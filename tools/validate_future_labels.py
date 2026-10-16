"""⑫ independent full-raw recount, optional all-split graph/follower join.

No model forward, optimizer, ⑪ prediction outputs or ⑬ task loss.
"""
import argparse
import json
import math
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_processing.follower_bins import precise_id
from data_processing.future_labels import (FutureLabelIndex, file_source, load_cascades,
                                            make_config, audit_global_mapping, load_global_mapping)


def independent_recount(index, cascades):
    keys = [precise_id(cid) for cid in cascades]
    if len(set(keys)) != len(keys) or set(keys) != set(index.records):
        raise ValueError('Raw/sidecar cascade ID sets differ')
    edges = index.config['boundaries_seconds']
    for cid, events in cascades.items():
        row = index[cid]
        if (not isinstance(events, (list, tuple)) or not events or len(events[0]) != 6
                or precise_id(events[0][0]) != precise_id(cid)):
            raise ValueError(f'{cid}: invalid raw root during independent recount')
        seen, times = {precise_id(cid)}, []
        for event in events[1:]:
            if not isinstance(event, (list, tuple)) or len(event) != 8:
                raise ValueError(f'{cid}: invalid raw repost schema during independent recount')
            eid = precise_id(event[2])
            if eid in seen:
                raise ValueError(f'{cid}: duplicate raw event during independent recount')
            seen.add(eid)
            try:
                seconds = float(event[4])
            except (ValueError, TypeError, OverflowError) as error:
                raise ValueError(f'{cid}: invalid raw time during independent recount') from error
            if isinstance(event[4], bool) or not math.isfinite(seconds) or seconds < 0:
                raise ValueError(f'{cid}: invalid raw time during independent recount')
            times.append(seconds)
        # Independent interval predicates instead of production bisect/binning.
        expected = [sum(left < t <= right for t in times) for left, right in zip(edges, edges[1:])]
        total = sum(edges[0] < t <= edges[-1] for t in times)
        observed = sum(t <= edges[0] for t in times)
        after = sum(t > edges[-1] for t in times)
        if (row['future_bin_counts'] != expected or row['future_increment'] != total
                or row['observed_reposts'] != observed or row['reposts_after_prediction'] != after
                or row['root_user_id'] != precise_id(events[0][1])
                or row['max_recorded_relative_seconds'] != (max(times) if times else None)):
            raise ValueError(f'{cid}: independent full-record recount failed')
        cumulative = [sum(expected[:k]) for k in range(1, len(expected) + 1)]
        if row['future_cumulative'] != cumulative or sum(expected) != total:
            raise ValueError(f'{cid}: independent sum/cumulative check failed')
    return {'checked_cascades': len(keys), 'all_records_recounted': True,
            'root_excluded': True, 'graph_truncation_used': False}


def graph_join(args, index, split_map):
    import torch
    from model.utils.follower_data import FollowerCascadeData
    from model.utils.future_data import FutureTargetData, future_collate_fn
    reports = {}
    for split in ('train', 'valid', 'test'):
        observed = FollowerCascadeData(SimpleNamespace(data=args.graph_data), args.follower_cache,
                                      args.global_cache, split=split,
                                      observation_time=f'{args.observation:g}', seq_len=args.max_seq)
        targets = FutureTargetData(observed, args.cache, expected_config=index.config)
        expected_ids = {precise_id(cid) for cid, value in split_map.items() if value[2] == split}
        actual_ids = [row['raw_cascade_id'] for row in targets.rows]
        if len(set(actual_ids)) != len(actual_ids) or set(actual_ids) != expected_ids:
            raise ValueError(f'{split}: graph cache/global mapping cascade set mismatch')
        # Read every target row in actual graph order, not only a neural sample.
        for offset in range(0, len(targets), 8):
            items = [targets[i] for i in range(offset, min(offset + 8, len(targets)))]
            batch = future_collate_fn(items)
            labels = batch['targets']
            b, k = len(items), index.config['future_bins']
            assert labels['future_bin_counts'].shape == (b, k)
            assert labels['future_increment'].shape == (b,)
            assert labels['future_cumulative'].shape == (b, k)
            assert all(v.dtype == torch.int64 for v in labels.values())
            assert torch.equal(labels['future_bin_counts'].sum(-1), labels['future_increment'])
            assert torch.equal(labels['future_bin_counts'].cumsum(-1), labels['future_cumulative'])
            forbidden = {'cascade_label_data', 'target_bins', 'future_bin_counts', 'future_increment',
                         'future_cumulative', 'targets', 'seq', 'cum_seq', 'label'}
            assert not forbidden.intersection(batch['model_inputs'])
            for j, cid in enumerate(batch['raw_cascade_ids']):
                assert labels['future_bin_counts'][j].tolist() == index[cid]['future_bin_counts']
        reports[split] = {'joined_cascades': len(targets), 'all_rows_checked': True,
                          'future_reposts': sum(row['future_increment'] for row in targets.rows),
                          'examples': actual_ids[:2]}
    return {'graph_data': args.graph_data, 'splits': reports,
            'joined_cascades': sum(value['joined_cascades'] for value in reports.values()),
            'targets_separate_from_model_inputs': True, 'model_forward_performed': False}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--observation', type=float, default=10800)
    parser.add_argument('--prediction', type=float, default=86400)
    parser.add_argument('--future-bins', type=int, default=6)
    parser.add_argument('--global-cache', type=Path)
    parser.add_argument('--graph-data')
    parser.add_argument('--follower-cache', type=Path)
    parser.add_argument('--max-seq', type=int, default=100)
    args = parser.parse_args()
    if args.max_seq < 1:
        parser.error('max-seq must be positive')
    if bool(args.graph_data) != bool(args.follower_cache) or (args.graph_data and not args.global_cache):
        parser.error('Graph integration requires graph-data, follower-cache and global-cache together')
    print(f'Loading {args.raw}; whole raw pickle enters RAM; no task training', flush=True)
    with args.cache.open('rb') as handle:
        payload = pickle.load(handle)
    source = file_source(args.raw)
    index = FutureLabelIndex(payload, expected_source=source,
                              expected_config=make_config(args.observation, args.prediction, args.future_bins))
    cascades = load_cascades(args.raw)
    recount = independent_recount(index, cascades)
    del cascades
    legacy = integration = None
    if args.global_cache:
        split_map = load_global_mapping(args.global_cache)
        legacy = {**audit_global_mapping(index, split_map), 'global_source': file_source(args.global_cache)}
        if args.graph_data:
            integration = graph_join(args, index, split_map)
    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    report = {'status': 'PASS', 'step': '12', 'commit': commit, 'source': index.source,
              'config': index.config, 'config_sha256': payload['config_sha256'], 'summary': payload['summary'],
              'independent_recount': recount, 'legacy_audit': legacy, 'graph_integration': integration,
              'coverage': payload['coverage'], 'real_future_labels': True, 'task_training': False,
              'prediction_total_or_cumulative_implemented': False}
    Path('outputs').mkdir(exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix='future_labels_validation_', dir='outputs'))
    (run_dir / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f'PASS: step 12 real future labels; graph integration={integration is not None}; report={run_dir / "report.json"}; no training')


if __name__ == '__main__':
    main()
