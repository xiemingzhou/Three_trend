"""Critical label-window, identity and supervision checks without torch."""
import copy
import unittest

from data_processing.future_labels import (aggregate_cascade, prepare_records, make_config,
                                            FutureLabelIndex, audit_global_mapping, check_future_bins)
from tools.validate_future_labels import independent_recount


SOURCE = {'path': 'raw.pkl', 'sha256': 'a' * 64, 'bytes': 100}


def events(times, cid='c', uid='same_user'):
    return [[cid, 'root_author', '1234567890', '', [], []]] + [
        [cid, 'root_author', f'e{i}', uid, t, '', [], []] for i, t in enumerate(times)]


def payload(times, **kwargs):
    return prepare_records({'c': events(times)}, SOURCE, **kwargs)


class FutureLabelTests(unittest.TestCase):
    def test_confirmed_time_grid(self):
        config = make_config()
        self.assertEqual(config['future_bins'], 7)
        self.assertEqual(config['boundaries_seconds'], [10800, 21600, 32400, 43200, 54000, 64800, 75600, 86400])
        self.assertEqual(config['tau_edges'], [i / 7 for i in range(1, 8)])

    def test_sixteen_bins_preserve_total_and_validate_requested_k(self):
        times = [3600, 3601, 19575, 19576, 259200, 259201]
        original = payload(times, observation_seconds=3600, prediction_seconds=259200)
        changed = payload(times, observation_seconds=3600, prediction_seconds=259200, future_bins=16)
        index = FutureLabelIndex(changed)
        self.assertEqual(index['c']['future_increment'], original['records']['c']['future_increment'])
        self.assertEqual(index['c']['future_bin_counts'], [2, 1] + [0] * 13 + [1])
        for expected in (None, 16):
            check_future_bins(index.config, expected)
        for invalid in (0, 7):
            with self.assertRaisesRegex(ValueError, 'target cache K=16'):
                check_future_bins(index.config, invalid)

    def test_every_boundary_and_adjacent_times(self):
        times = [0, 10799, 10800, 10800.001, 21600, 21600.001, 32400, 32400.001,
                 43200, 43200.001, 54000, 54000.001, 64800, 64800.001,
                 75600, 75600.001, 86400, 86400.001]
        row = payload(times)['records']['c']
        self.assertEqual(row['future_bin_counts'], [2] * 7)
        self.assertEqual(row['future_increment'], 14)
        self.assertEqual(row['future_cumulative'], [2, 4, 6, 8, 10, 12, 14])
        self.assertEqual(row['observed_reposts'], 3)
        self.assertEqual(row['reposts_after_prediction'], 1)

    def test_root_only_and_empty_future(self):
        for times in ([], [0, 100, 10800, 90000]):
            result = payload(times)
            row = FutureLabelIndex(result)['c']
            self.assertEqual(row['future_bin_counts'], [0] * 7)
            self.assertEqual(row['future_cumulative'], [0] * 7)
            self.assertEqual(result['summary']['zero_future_cascades'], 1)

    def test_unordered_events_and_repeated_user(self):
        row = payload([86400, 21600, 10801, 21600, 30000])['records']['c']
        self.assertEqual(row['future_bin_counts'], [3, 1, 0, 0, 0, 0, 1])

    def test_explicit_historical_grid_preserves_total_but_cannot_match_new_task(self):
        times = [10800, 10801, 21600, 21601, 23400, 32400, 86400, 86401]
        current = payload(times)
        historical = payload(times, future_bins=6)
        self.assertEqual(current['records']['c']['future_bin_counts'], [2, 3, 0, 0, 0, 0, 1])
        self.assertEqual(historical['records']['c']['future_bin_counts'], [4, 1, 0, 0, 0, 1])
        for key, expected in (('future_increment', 6), ('observed_reposts', 1),
                              ('reposts_after_prediction', 1)):
            self.assertEqual(current['records']['c'][key], expected)
            self.assertEqual(historical['records']['c'][key], expected)
        self.assertNotEqual(current['config_sha256'], historical['config_sha256'])
        FutureLabelIndex(historical, expected_config=make_config(future_bins=6))
        with self.assertRaisesRegex(ValueError, 'time configuration'):
            FutureLabelIndex(historical, expected_config=make_config())

    def test_independent_hand_counted_example(self):
        row = aggregate_cascade('c', events([12, 15, 17, 19, 20, 21, 22, 23, 30]), make_config(10, 30, 4))
        self.assertEqual(row['future_bin_counts'], [2, 3, 3, 1])
        self.assertEqual(row['future_increment'], 9)
        self.assertEqual(row['future_cumulative'], [2, 5, 8, 9])

    def test_full_records_beyond_graph_truncation(self):
        row = payload([1] * 120 + [20000] * 125)['records']['c']
        self.assertEqual(row['observed_reposts'], 120)
        self.assertEqual(row['future_bin_counts'], [125, 0, 0, 0, 0, 0, 0])

    def test_future_attributes_and_user_ids_do_not_affect_counts(self):
        original = events([10801, 40000])
        changed = copy.deepcopy(original)
        changed[1][3], changed[1][5], changed[1][6] = 'other_user', object(), object()
        self.assertEqual(aggregate_cascade('c', original, make_config()),
                         aggregate_cascade('c', changed, make_config()))

    def test_observed_or_after_tp_events_do_not_change_future_counts(self):
        one = payload([12000, 25000])['records']['c']
        two = payload([0, 10800, 12000, 25000, 90000, 100000])['records']['c']
        for key in ('future_bin_counts', 'future_increment', 'future_cumulative'):
            self.assertEqual(one[key], two[key])

    def test_duplicate_event_is_error_but_repeated_user_is_valid(self):
        duplicate = events([12000, 13000])
        duplicate[2][2] = duplicate[1][2]
        with self.assertRaisesRegex(ValueError, 'duplicate event'):
            aggregate_cascade('c', duplicate, make_config())
        self.assertEqual(payload([12000, 13000])['records']['c']['future_increment'], 2)

    def test_invalid_time_and_schema(self):
        index = FutureLabelIndex(payload([12000]))
        for t in (-1, float('nan'), float('inf'), True, None, 'bad'):
            with self.assertRaises(ValueError):
                payload([t])
            with self.assertRaises(ValueError):
                independent_recount(index, {'c': events([t])})
        for raw in ([], [['wrong', 'u', '', '', [], []]], events([12000]) + [['bad']]):
            with self.assertRaises(ValueError):
                aggregate_cascade('c', raw, make_config())
            with self.assertRaises(ValueError):
                independent_recount(index, {'c': raw})

    def test_invalid_config(self):
        for to, tp, k in ((0, 24, 6), (3, 3, 6), (24, 3, 6), (3, float('nan'), 6),
                          (True, 24, 6), (3, 24, 0), (3, 24, True), (3, 24, 1.5)):
            with self.assertRaises(ValueError):
                make_config(to, tp, k)

    def test_exact_large_ids_and_collision(self):
        cid = 1537057226770481152
        result = prepare_records({cid: events([12000], cid=str(cid))}, SOURCE)
        self.assertEqual(FutureLabelIndex(result)[str(cid)]['future_increment'], 1)
        with self.assertRaises(ValueError):
            prepare_records({1: events([], cid=1), '1': events([], cid='1')}, SOURCE)

    def test_source_and_task_mismatch_fail(self):
        result = payload([12000])
        index = FutureLabelIndex(result, expected_source={**SOURCE, 'path': 'different/server/path.pkl'},
                                 expected_config=make_config())
        self.assertEqual(index['c']['future_increment'], 1)
        with self.assertRaises(ValueError):
            FutureLabelIndex(result, expected_source={**SOURCE, 'sha256': 'b' * 64})
        with self.assertRaises(ValueError):
            FutureLabelIndex(result, expected_config=make_config(future_bins=3))

    def test_corrupt_count_cumulative_summary_and_config_fail(self):
        result = payload([12000])
        for mutate in (lambda p: p['records']['c']['future_bin_counts'].__setitem__(0, -1),
                       lambda p: p['records']['c']['future_bin_counts'].__setitem__(0, True),
                       lambda p: p['records']['c'].__setitem__('future_increment', 2),
                       lambda p: p['records']['c']['future_cumulative'].__setitem__(0, 9),
                       lambda p: p['summary'].__setitem__('future_reposts', 2),
                       lambda p: p['config'].__setitem__('prediction_seconds', 90000),
                       lambda p: p.__setitem__('config_sha256', 'x' * 64)):
            changed = copy.deepcopy(result)
            mutate(changed)
            with self.assertRaises(ValueError):
                FutureLabelIndex(changed)

    def test_global_mapping_and_legacy_total(self):
        index = FutureLabelIndex(payload([12000, 25000]))
        result = audit_global_mapping(index, {'c': [42, 2, 'train']})
        self.assertEqual(result['splits'], {'train': 1, 'valid': 0, 'test': 0})
        for mapping in ({'c': [42, 3, 'train']}, {'missing': [43, 0, 'valid']},
                        {'c': [42, 2, 'bad']}, {'c': [42, 2]}, {'c': [42, True, 'train']}):
            with self.assertRaises(ValueError):
                audit_global_mapping(index, mapping)

    def test_global_cache_duplicate_id(self):
        result = prepare_records({'a': events([], cid='a'), 'b': events([], cid='b')}, SOURCE)
        with self.assertRaises(ValueError):
            audit_global_mapping(FutureLabelIndex(result), {'a': [42, 0, 'train'], 'b': [42, 0, 'test']})

    def test_observed_alignment_and_missing_id(self):
        index = FutureLabelIndex(payload([0, 10800, 12000]))
        follower = {'raw_cascade_id': 'c', 'root_user_id': 'root_author', 'event_counts': [3, 0, 0, 0, 0, 0]}
        self.assertEqual(index.check_observed(follower, 1)['observed_reposts'], 2)
        with self.assertRaises(ValueError):
            index.check_observed({**follower, 'event_counts': [1] * 6}, 1)
        with self.assertRaises(ValueError):
            index.check_observed(follower, 2)
        with self.assertRaises(ValueError):
            index['missing']


if __name__ == '__main__':
    unittest.main()
