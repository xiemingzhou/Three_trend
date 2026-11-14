"""Observed event-user follower sums, including root and repeated users."""
import bisect
import math
import numbers

SCHEMA_VERSION = 'event_follower_bins_v1'
FEATURE_NAMES = ('log1p_known_follower_sum', 'log1p_event_count', 'known_attribute_ratio')


def precise_id(value):
    if isinstance(value, str):
        return value
    if isinstance(value, numbers.Integral) and not isinstance(value, bool):
        return str(value)
    raise ValueError(f'ID must be a string/integer, got {type(value).__name__}')


def boundaries(observation_seconds=10800, bins=6):
    if (not math.isfinite(observation_seconds) or observation_seconds <= 0
            or not isinstance(bins, int) or isinstance(bins, bool) or bins < 1):
        raise ValueError('Require finite positive observation and positive integer bins')
    return [observation_seconds * i / bins for i in range(1, bins + 1)]


def signed_decimal_id(value):
    digits = value.removeprefix('-')
    return digits.isascii() and digits.isdecimal()


def follower_value(user_info, uid, user_schema='twitter'):
    """Read an explicitly selected raw layout; retain the same missing rules."""
    if user_schema not in ('twitter', 'weibo'):
        raise ValueError('Unknown user attribute schema')
    uid = precise_id(uid)
    record = user_info.get(uid)
    if record is None and (uid.isdecimal() or signed_decimal_id(uid)) and str(int(uid)) == uid:
        record = user_info.get(int(uid))
    if record is None:
        return None, 'missing_user'
    if user_schema == 'twitter':
        if (not isinstance(record, (tuple, list)) or len(record) != 2
                or not isinstance(record[0], (tuple, list)) or len(record[0]) != 3):
            raise ValueError(f'Unexpected Twitter user attribute schema for {uid}')
        attributes = record[0]
    else:
        if not isinstance(record, (tuple, list)) or len(record) != 3:
            raise ValueError(f'Unexpected Weibo user attribute schema for {uid}')
        attributes = record
    value = attributes[1]
    if (isinstance(value, bool) or not isinstance(value, numbers.Real)
            or not math.isfinite(value) or value < 0 or int(value) != value):
        return None, 'invalid_count'
    return int(value), None


def aggregate_cascade(cascade_id, events, user_info, observation_seconds=10800, bins=6,
                      *, user_schema='twitter'):
    if user_schema not in ('twitter', 'weibo'):
        raise ValueError('Unknown user attribute schema')
    edges = boundaries(observation_seconds, bins)
    if not events or len(events[0]) != 6:
        raise ValueError('Expected six-field root event')
    root = events[0]
    if precise_id(root[0]) != precise_id(cascade_id):
        raise ValueError('Cascade key does not equal root tweet ID')
    sums, counts, known = [0] * bins, [0] * bins, [0] * bins
    missing = invalid = 0
    observed_positions = []
    # Keep raw positions for matching original max_seq graph truncation; they
    # never truncate the full observed follower sequence.
    for position, event in enumerate(events):
        if position == 0:
            seconds, uid = 0., root[1]
        else:
            if len(event) != 8:
                raise ValueError(f'Expected eight-field repost at position {position}')
            seconds = float(event[4])
            if not math.isfinite(seconds) or seconds < 0:
                raise ValueError(f'Invalid relative event time at position {position}')
            if seconds > observation_seconds:
                # Do not look up future event users or their attributes.
                continue
            uid = event[3]
        index = bisect.bisect_left(edges, seconds)
        counts[index] += 1
        observed_positions.append((position, seconds))
        value, reason = follower_value(user_info, uid, user_schema)
        if reason == 'missing_user':
            missing += 1
        elif reason == 'invalid_count':
            invalid += 1
        else:
            sums[index] += value
            known[index] += 1
    features = [[math.log1p(s), math.log1p(n), k / n if n else 1.]
                for s, n, k in zip(sums, counts, known)]
    return {'raw_cascade_id': precise_id(cascade_id), 'root_user_id': precise_id(root[1]),
            'fans_x': features, 'fans_valid': [True] * bins,
            'fans_observed': sum(known) > 0, 'known_follower_sums': sums,
            'event_counts': counts, 'known_counts': known,
            'bin_complete': [k == n for k, n in zip(known, counts)],
            'missing_user_events': missing, 'invalid_count_events': invalid,
            'observed_positions_seconds': observed_positions}


def prepare_records(raw, observation_seconds=10800, bins=6, *, user_schema='twitter'):
    if user_schema not in ('twitter', 'weibo'):
        raise ValueError('Unknown user attribute schema')
    if not isinstance(raw, (tuple, list)) or len(raw) != 3:
        raise ValueError('Expected Twitter (cascades, user_types, user_info)')
    cascades, _, users = raw
    if not isinstance(cascades, dict) or not isinstance(users, dict):
        raise ValueError('Expected cascade/user dictionaries')
    records = {}
    for cid, events in cascades.items():
        key = precise_id(cid)
        if key in records:
            raise ValueError(f'Canonical cascade ID collision: {key}')
        records[key] = aggregate_cascade(cid, events, users, observation_seconds, bins,
                                         user_schema=user_schema)
    total = sum(sum(r['event_counts']) for r in records.values())
    known = sum(sum(r['known_counts']) for r in records.values())
    return {'schema_version': SCHEMA_VERSION,
            'config': {'observation_seconds': observation_seconds, 'bins': bins,
                       'boundaries_seconds': boundaries(observation_seconds, bins),
                       'boundary_rule': 'first [0,a1]; subsequent (a_prev,a]',
                       'root_included': True, 'repeat_policy': 'per_event',
                       'feature_names': list(FEATURE_NAMES), 'full_observed_events': True},
            'records': records,
            'summary': {'cascades': len(records), 'observed_events_including_roots': total,
                        'known_attribute_events': known,
                        'known_event_ratio': known / total if total else None,
                        'missing_user_events': sum(r['missing_user_events'] for r in records.values()),
                        'invalid_count_events': sum(r['invalid_count_events'] for r in records.values()),
                        'all_missing_cascades': sum(not r['fans_observed'] for r in records.values())}}
