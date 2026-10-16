"""Independent hand-counted preprocessing checks; no torch dependency."""
import copy
import unittest
from data_processing.follower_bins import aggregate_cascade, prepare_records


def root(uid='r', cid='c'):
    return [cid, uid, '1655269174.0', '', [], []]


def event(uid, seconds, eid='e'):
    return ['c', 'r', eid, uid, seconds, '', [], []]


def user(followers):
    return [(False, followers, 1), 0]


class FollowerBinTests(unittest.TestCase):
    def test_actual_user_supplied_example(self):
        times = [68, 209, 3884, 6097, 6551, 6827, 8456]
        values = [853, 100, 122, 231, 207, 50, 654]
        users = {'r': user(694040), **{str(i): user(v) for i, v in enumerate(values)}}
        events = [root()] + [event(str(i), t, str(i)) for i, t in enumerate(times)]
        result = aggregate_cascade('c', events, users)
        self.assertEqual(result['known_follower_sums'], [694993, 0, 122, 488, 654, 0])
        self.assertEqual(sum(result['known_follower_sums']), 696257)
        self.assertEqual(result['event_counts'], [3, 0, 1, 3, 1, 0])

    def test_boundaries_root_repeats_and_future(self):
        events = [root(), event('a', 0, 'e0'), event('a', 1800, 'e1'), event('a', 1801, 'e2'),
                  event('a', 10800, 'e3'), event('bad', 10801, 'future')]
        result = aggregate_cascade('c', events, {'r': user(10), 'a': user(5), 'bad': 'bad'})
        self.assertEqual(result['known_follower_sums'], [20, 5, 0, 0, 0, 5])
        self.assertEqual(result['event_counts'], [3, 1, 0, 0, 0, 1])

    def test_zero_missing_and_empty_are_distinct(self):
        r = aggregate_cascade('c', [root(), event('zero', 1801), event('unknown', 3601)],
                              {'zero': user(0)}, observation_seconds=10800)
        self.assertEqual(r['known_follower_sums'], [0] * 6)
        self.assertEqual(r['known_counts'], [0, 1, 0, 0, 0, 0])
        self.assertEqual([row[2] for row in r['fans_x']], [0, 1, 0, 1, 1, 1])
        self.assertEqual(r['bin_complete'], [False, True, False, True, True, True])
        self.assertTrue(all(r['fans_valid']))
        self.assertTrue(r['fans_observed'])

    def test_invalid_attribute_counts_are_reported(self):
        for value in (-1, float('nan'), float('inf'), 1.5, True):
            r = aggregate_cascade('c', [root()], {'r': user(value)})
            self.assertEqual(r['invalid_count_events'], 1)
            self.assertFalse(r['fans_observed'])

    def test_malformed_user_schema_fails(self):
        with self.assertRaises(ValueError):
            aggregate_cascade('c', [root()], {'r': (1, 2, 3)})

    def test_future_inputs_do_not_change_observed_result(self):
        original = [root(), event('a', 500), event('future', 20000)]
        changed = copy.deepcopy(original)
        changed[-1] = event('other', 30000)
        self.assertEqual(aggregate_cascade('c', original, {'r': user(1), 'a': user(2)}),
                         aggregate_cascade('c', changed, {'r': user(1), 'a': user(2)}))

    def test_full_observation_is_not_graph_max_seq(self):
        events = [root()] + [event('a', i, str(i)) for i in range(1, 121)]
        r = aggregate_cascade('c', events, {'r': user(10), 'a': user(1)})
        self.assertEqual(r['known_follower_sums'][0], 130)
        graph_prefix = [t for position, t in r['observed_positions_seconds'] if position < 100]
        self.assertEqual(len(graph_prefix), 100)
        self.assertEqual(sum(r['event_counts']), 121)

    def test_canonical_id_collision_fails(self):
        with self.assertRaises(ValueError):
            prepare_records(({1: [root(cid=1)], '1': [root(cid='1')]}, {}, {'r': user(1)}))

    def test_integer_user_keys(self):
        r = aggregate_cascade('c', [root(uid='42')], {42: user(3)})
        self.assertEqual(r['known_follower_sums'][0], 3)

    def test_all_missing_and_bad_times(self):
        r = aggregate_cascade('c', [root()], {})
        self.assertFalse(r['fans_observed'])
        for t in (-1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                aggregate_cascade('c', [root(), event('a', t)], {})


if __name__ == '__main__':
    unittest.main()
