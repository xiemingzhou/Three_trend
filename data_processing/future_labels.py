"""⑫ raw-count future targets; no model inputs, graph rebuild or task loss.

Twitter root: six fields, repost: eight fields with relative seconds at [4].
Each distinct repost event contributes once, including repeated users.
Only supplied records are counted; collection completeness is not inferred.
"""
import bisect
import hashlib
import itertools
import json
import math
import numbers
import pickle
from pathlib import Path

from .follower_bins import precise_id

SCHEMA_VERSION = 'future_event_bins_v1'


DEFAULT_FUTURE_BINS = 7


def check_future_bins(config, expected):
    if expected is not None and (expected < 1 or expected != config['future_bins']):
        raise ValueError(f"Requested future bins {expected} differ from target cache K={config['future_bins']}")


def make_config(observation_seconds=10800, prediction_seconds=86400, future_bins=DEFAULT_FUTURE_BINS):
    if (isinstance(observation_seconds, bool) or isinstance(prediction_seconds, bool)
            or not isinstance(observation_seconds, numbers.Real)
            or not isinstance(prediction_seconds, numbers.Real)
            or not math.isfinite(observation_seconds) or not math.isfinite(prediction_seconds)
            or not 0 < observation_seconds < prediction_seconds
            or not isinstance(future_bins, int) or isinstance(future_bins, bool) or future_bins < 1):
        raise ValueError('Require finite Tp>To>0 and positive integer K')
    start, stop = float(observation_seconds), float(prediction_seconds)
    edges = [start + (stop - start) * i / future_bins for i in range(future_bins + 1)]
    edges[-1] = stop
    if any(a >= b for a, b in zip(edges, edges[1:])):
        raise ValueError('Time edges collapse at float64 precision')
    return {'observation_seconds': start, 'prediction_seconds': stop,
            'future_bins': future_bins, 'binning': 'equal_width',
            'boundaries_seconds': edges,
            'tau_edges': [i / future_bins for i in range(1, future_bins + 1)],
            'boundary_rule': '(left,right]; internal boundary belongs to earlier bin',
            'root_counted': False, 'repeat_user_policy': 'per_event',
            'duplicate_event_policy': 'error', 'full_event_records': True,
            'target_scale': 'raw integer count'}


def config_digest(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode('utf-8')).hexdigest()


def cumulative_time_grid(future_edges, observation_fraction):
    """Source VNOIP solve times in t/Tp: zero, To/Tp, future right edges.

    Sidecars retain tau=(t-To)/(Tp-To) edges; convert them explicitly here.
    The initial zero is integration-only, not a trend readout/target point.
    """
    if (isinstance(observation_fraction, bool)
            or not isinstance(observation_fraction, numbers.Real)
            or not math.isfinite(observation_fraction) or not 0 < observation_fraction < 1):
        raise ValueError('Require finite To/Tp in (0,1)')
    edges = list(future_edges)
    if (not edges or any(isinstance(v, bool) or not isinstance(v, numbers.Real)
                         or not math.isfinite(v) or not 0 < v <= 1 for v in edges)
            or edges[-1] != 1 or any(a >= b for a, b in zip(edges, edges[1:]))):
        raise ValueError('Future tau edges must increase strictly from >0 to 1')
    fraction = float(observation_fraction)
    times = [0., fraction] + [fraction + (1 - fraction) * float(v) for v in edges]
    times[-1] = 1.
    if any(a >= b for a, b in zip(times, times[1:])):
        raise ValueError('Cumulative time grid collapses at float64 precision')
    return times


def file_source(path):
    path = Path(path)
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return {'path': str(path), 'sha256': digest.hexdigest(), 'bytes': path.stat().st_size}


def load_cascades(path):
    """Pickle necessarily loads all tables; discard unused attribute tables."""
    with Path(path).open('rb') as handle:
        raw = pickle.load(handle)
    if not isinstance(raw, (list, tuple)) or len(raw) != 3 or not isinstance(raw[0], dict):
        raise ValueError('Expected Twitter (cascades, user_types, user_info)')
    return raw[0]


def event_times(cascade_id, events):
    """Validate event identity/time, without accessing any user attributes."""
    cid = precise_id(cascade_id)
    if not isinstance(events, (list, tuple)) or not events or len(events[0]) != 6:
        raise ValueError(f'{cid}: expected six-field root')
    if precise_id(events[0][0]) != cid:
        raise ValueError(f'{cid}: root tweet ID differs from cascade key')
    seen, times = {cid}, []
    for position, event in enumerate(events[1:], 1):
        if not isinstance(event, (list, tuple)) or len(event) != 8:
            raise ValueError(f'{cid}: expected eight-field repost at {position}')
        eid = precise_id(event[2])
        if eid in seen:
            raise ValueError(f'{cid}: duplicate event ID {eid}; repeated users are allowed')
        seen.add(eid)
        try:
            seconds = float(event[4])
        except (ValueError, TypeError, OverflowError) as error:
            raise ValueError(f'{cid}: invalid relative seconds at {position}') from error
        if isinstance(event[4], bool) or not math.isfinite(seconds) or seconds < 0:
            raise ValueError(f'{cid}: invalid relative seconds at {position}')
        times.append(seconds)
    return times


def aggregate_cascade(cascade_id, events, config):
    times = event_times(cascade_id, events)
    start, stop = config['observation_seconds'], config['prediction_seconds']
    counts = [0] * config['future_bins']
    observed = after = 0
    for seconds in times:
        if seconds <= start:
            observed += 1
        elif seconds > stop:
            after += 1
        else:
            counts[bisect.bisect_left(config['boundaries_seconds'][1:], seconds)] += 1
    return {'raw_cascade_id': precise_id(cascade_id), 'root_user_id': precise_id(events[0][1]),
            'future_bin_counts': counts, 'future_increment': sum(counts),
            'future_cumulative': list(itertools.accumulate(counts)),
            'observed_reposts': observed, 'reposts_after_prediction': after,
            'max_recorded_relative_seconds': max(times) if times else None}


def summarize(records, bins):
    rows = list(records.values())
    return {'cascades': len(rows),
            'observed_reposts': sum(r['observed_reposts'] for r in rows),
            'future_reposts': sum(r['future_increment'] for r in rows),
            'future_reposts_per_bin': [sum(r['future_bin_counts'][k] for r in rows) for k in range(bins)],
            'reposts_after_prediction': sum(r['reposts_after_prediction'] for r in rows),
            'zero_future_cascades': sum(r['future_increment'] == 0 for r in rows)}


def prepare_records(cascades, source, observation_seconds=10800, prediction_seconds=86400, future_bins=DEFAULT_FUTURE_BINS):
    if not isinstance(cascades, dict) or not cascades:
        raise ValueError('Need a nonempty cascade dictionary')
    config = make_config(observation_seconds, prediction_seconds, future_bins)
    records = {}
    for cid, events in cascades.items():
        key = precise_id(cid)
        if key in records:
            raise ValueError(f'Canonical cascade ID collision: {key}')
        records[key] = aggregate_cascade(cid, events, config)
    return {'schema_version': SCHEMA_VERSION, 'config': config,
            'config_sha256': config_digest(config), 'source': dict(source), 'records': records,
            'coverage': 'counts over supplied records; collection completeness through Tp not recorded',
            'summary': summarize(records, future_bins)}


def nonnegative_integer(value):
    return isinstance(value, numbers.Integral) and not isinstance(value, bool) and value >= 0


class FutureLabelIndex:
    """Validated raw-ID index shared by pure-data audits and torch adapters."""
    def __init__(self, payload, expected_source=None, expected_config=None):
        if payload.get('schema_version') != SCHEMA_VERSION:
            raise ValueError('Unknown future-label schema')
        config = payload['config']
        canonical = make_config(config['observation_seconds'], config['prediction_seconds'], config['future_bins'])
        if config != canonical or payload['config_sha256'] != config_digest(canonical):
            raise ValueError('Future label configuration/hash mismatch')
        if expected_config is not None and config != expected_config:
            raise ValueError('Future-label time configuration does not match the requested task')
        source = payload['source']
        sha = source.get('sha256', '')
        if (not isinstance(sha, str) or len(sha) != 64 or any(c not in '0123456789abcdef' for c in sha)
                or not nonnegative_integer(source.get('bytes')) or source['bytes'] < 1):
            raise ValueError('Future sidecar needs a raw file SHA256 and positive byte count')
        if expected_source is not None and any(source[k] != expected_source[k] for k in ('sha256', 'bytes')):
            raise ValueError('Future labels and observed data come from different raw files; do not join by row')
        records = payload['records']
        if not isinstance(records, dict) or not records:
            raise ValueError('Future sidecar has no records')
        for cid, row in records.items():
            if not isinstance(cid, str) or row['raw_cascade_id'] != cid or not isinstance(row['root_user_id'], str):
                raise ValueError('Future label IDs must be precise strings matching their record key')
            counts = row['future_bin_counts']
            if (not isinstance(counts, list) or len(counts) != config['future_bins']
                    or not all(nonnegative_integer(v) for v in counts)
                    or not nonnegative_integer(row['future_increment'])
                    or row['future_increment'] != sum(counts)
                    or row['future_cumulative'] != list(itertools.accumulate(counts))
                    or not all(nonnegative_integer(v) for v in row['future_cumulative'])
                    or not nonnegative_integer(row['observed_reposts'])
                    or not nonnegative_integer(row['reposts_after_prediction'])):
                raise ValueError(f'{cid}: malformed counts, sum or cumulative targets')
            maximum = row['max_recorded_relative_seconds']
            if maximum is not None and (isinstance(maximum, bool) or not isinstance(maximum, numbers.Real)
                                        or not math.isfinite(maximum) or maximum < 0):
                raise ValueError(f'{cid}: invalid maximum recorded time')
        if payload['summary'] != summarize(records, config['future_bins']):
            raise ValueError('Future-label summary differs from its records')
        self.payload, self.config, self.source, self.records = payload, config, source, records

    def __getitem__(self, raw_cascade_id):
        key = precise_id(raw_cascade_id)
        if key not in self.records:
            raise ValueError(f'Missing future label for cascade {key}; no row-based fallback')
        return self.records[key]

    def check_observed(self, follower_row, legacy_total):
        row = self[follower_row['raw_cascade_id']]
        if (row['root_user_id'] != follower_row['root_user_id']
                or row['observed_reposts'] != sum(follower_row['event_counts']) - 1):
            raise ValueError(f"{row['raw_cascade_id']}: observed root/count alignment mismatch")
        if legacy_total != row['future_increment']:
            raise ValueError(f"{row['raw_cascade_id']}: rebuilt total {row['future_increment']} differs from legacy {legacy_total}; inspect Tp/source")
        return row


def audit_global_mapping(index, split_map):
    """Check every global-mapped raw ID, split, cache ID and historical total."""
    if not isinstance(split_map, dict) or not split_map:
        raise ValueError('Global mapping must be a nonempty raw-ID dictionary')
    splits = {s: 0 for s in ('train', 'valid', 'test')}
    seen_raw, seen_internal = set(), set()
    for cid, metadata in split_map.items():
        key = precise_id(cid)
        if not isinstance(metadata, (list, tuple)) or len(metadata) != 3:
            raise ValueError(f'{key}: expected [cache ID, total, split]')
        internal = precise_id(metadata[0])
        if key in seen_raw or internal in seen_internal:
            raise ValueError('Duplicate canonical raw/global cache ID')
        seen_raw.add(key)
        seen_internal.add(internal)
        if metadata[2] not in splits or not nonnegative_integer(metadata[1]):
            raise ValueError(f'{key}: invalid split/legacy total')
        row = index[key]
        if row['future_increment'] != metadata[1]:
            raise ValueError(f'{key}: future total mismatch (rebuilt={row["future_increment"]}, legacy={metadata[1]}); inspect Tp/source')
        splits[metadata[2]] += 1
    return {'mapped_cascades': len(split_map), 'splits': splits,
            'legacy_totals_equal': True, 'sidecar_records_outside_mapping': len(index.records) - len(split_map)}


def load_global_mapping(path):
    with Path(path).open('rb') as handle:
        value = pickle.load(handle)
    if not isinstance(value, (tuple, list)) or len(value) != 4:
        raise ValueError('Expected original four-part global cache')
    return value[2]
