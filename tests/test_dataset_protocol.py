"""Hand-counted dataset invariants and a fake-encoder preparation round trip."""
import copy
import hashlib
import json
import math
import pickle
import shutil
import tempfile
import unittest
from argparse import Namespace
from collections import Counter
from pathlib import Path
from unittest import mock

from data_processing.dataset_protocol import (RUNTIME_VERSIONS, TRAIN_OPTIONS, audit_raw, cache_names, check_runtime_versions,
    comparison_columns, dataset_config, deduplicate_weibo_reposts, digest, frozen_splits, graph_user_key, matches_dataset, read_raw,
    raw_for_setting, task_config, train_arguments, validate_raw_structure, verify_global, verify_graph)
from data_processing.follower_bins import (follower_value, aggregate_cascade,
                                           prepare_records as prepare_followers)
from data_processing.future_labels import FutureLabelIndex, file_source, prepare_records as prepare_targets
from data_processing.image_preprocessing import start_image_preprocessing, finish_image_preprocessing
from tools import prepare_dataset as worker

SOURCE = {'path': 'raw.pkl', 'sha256': 'a' * 64, 'bytes': 100}


def raw_fixture(count=7, times=(0, 300, 1800, 1801, 3600, 3601, 86400, 86401), schema='weibo'):
    cascades = {}
    for i in range(count):
        cid = str(1000 + i)
        cascades[cid] = [[cid, '1', 'root timestamp', 'root text', [], []]] + [
            [cid, '1', f'{cid}r{j}', '2', t, 'repost text', [], []] for j, t in enumerate(times)]
    users = {'1': [False, 10, 1], '2': [True, 5, 2]}
    if schema == 'twitter':
        users = {k: [tuple(v), i] for i, (k, v) in enumerate(users.items())}
    return cascades, {'1': 0, '2': 1}, users


def graph_fixture(raw, frozen, index, followers, split, observation):
    selected = [(cid, row) for cid, row in frozen.items() if row['split'] == split]
    parts = [[] for _ in range(9)] + [1, 2, []]
    for cid, row in selected:
        times = [t / observation for pos, t in followers['records'][cid]['observed_positions_seconds'] if pos < 100]
        n = len(times)
        for k in (0, 1, 4, 5, 6):
            parts[k].append([[0.] for _ in range(n)])
        parts[2].append(None)
        parts[3].append(times)
        parts[7].append(row['internal_id'])
        parts[8].append(index[cid]['future_increment'])
        parts[11].append([[0] for _ in range(n)])
    return tuple(parts)


class DatasetProtocolTests(unittest.TestCase):
    def test_hashtag_selects_observed_participants_before_splitting(self):
        first, types, users = raw_fixture(count=1, times=tuple(range(8)) + (86400, 2419200, 2419201),
                                          schema='twitter')
        later, _, _ = raw_fixture(count=2, times=tuple(range(8)) + (259200,), schema='twitter')
        cascades = {**first, '1001': later['1001']}
        cascades['1000'][0][1] = -1
        users[-1] = users['1']
        types[-1] = types['1']
        config = {**dataset_config('hashtag'), 'eligible_cascades': {'86400': 1, '259200': 2}}
        raw = (cascades, types, users)
        day, _, _ = raw_for_setting(raw, config, 86400)
        three_days, _, _ = raw_for_setting(raw, config, 259200)
        self.assertEqual(list(day), ['1000'])
        self.assertEqual(list(three_days), ['1000', '1001'])
        validate_raw_structure(raw, config)
        self.assertEqual(follower_value(users, -1), (10, None))
        target = prepare_targets(day, SOURCE, 86400, 2419200, 7)['records']['1000']
        self.assertEqual(target['future_increment'], 1)

    def test_weibo_graph_keys_preserve_anonymous_ids_and_twitter_stays_numeric(self):
        self.assertEqual(graph_user_key('uid_A9', 'weibo', 'data/cache'), 'uid_A9')
        self.assertEqual(graph_user_key('001', 'weibo', 'data/cache'), '001')
        self.assertEqual(graph_user_key('001', 'twitter', 'data/cache'), 1)
        self.assertEqual(graph_user_key('uid_A9', '', 'data/weibo/'), 'uid_A9')
        with self.assertRaises(ValueError):
            graph_user_key(1.5, 'weibo', 'data/cache')

    def test_anonymous_weibo_users_and_cascades_keep_raw_identity_and_counts(self):
        raw = raw_fixture()
        uid_map = {'1': 'user_A9', '2': 'user_bQ2'}
        cascades = {}
        for i, (cid, events) in enumerate(raw[0].items()):
            new_cid = 'QiGSk9B9G' if i == 0 else cid
            events = copy.deepcopy(events)
            events[0][0], events[0][1] = new_cid, uid_map['1']
            for event in events[1:]:
                event[0], event[1], event[3] = new_cid, uid_map['1'], uid_map['2']
            cascades[new_cid] = events
        anonymous = (cascades, {uid_map[k]: v for k, v in raw[1].items()},
                     {uid_map[k]: v for k, v in raw[2].items()})
        report = audit_raw(anonymous, SOURCE, dataset_config('weibo'))
        self.assertEqual(report['structure']['non_numeric_observed_user_ids'], 2)
        original = prepare_targets(raw[0], SOURCE, 1800, 86400)
        actual = prepare_targets(anonymous[0], SOURCE, 1800, 86400)
        self.assertEqual(actual['records']['QiGSk9B9G']['future_increment'],
                         original['records']['1000']['future_increment'])
        self.assertEqual(actual['records']['QiGSk9B9G']['root_user_id'], 'user_A9')
        follower = prepare_followers(anonymous, 1800, user_schema='weibo')
        self.assertEqual(follower['records']['QiGSk9B9G']['known_follower_sums'], [20, 0, 0, 0, 0, 5])
        self.assertIn('QiGSk9B9G', frozen_splits(anonymous[0]))

    def test_wrong_mmcas_runtime_is_rejected_without_changing_packages(self):
        check_runtime_versions(dict(RUNTIME_VERSIONS))
        with self.assertRaisesRegex(ValueError, 'torch-geometric'):
            check_runtime_versions({**RUNTIME_VERSIONS, 'torch-geometric': '2.3.1'})

    def test_frozen_production_versions_and_supported_tasks(self):
        weibo = dataset_config('weibo')
        self.assertEqual(weibo['cascades'], 5603)
        self.assertEqual(weibo['raw_bytes'], 398496883)
        self.assertEqual(weibo['raw_sha256'], '40b583fb1caed2ff0861f45208f25622bcaaf127cd9f49c2c5817b81e2832bbf')
        for observation in (1800, 3600):
            task = task_config(weibo, observation, 86400)
            self.assertEqual(task['boundaries_seconds'][0], observation)
            self.assertEqual(task['boundaries_seconds'][-1], 86400)
            self.assertEqual(task['future_bins'], 7)
        with self.assertRaisesRegex(ValueError, 'Unsupported dataset time'):
            task_config(weibo, 3600, 259200)
        self.assertEqual(len(dataset_config('twitter')['settings']), 3)

    def test_explicit_layout_and_all_old_path_defaults(self):
        self.assertTrue(matches_dataset('weibo', '', 'data/weibo/'))
        self.assertTrue(matches_dataset('hashtag', '', 'data/hashtag/'))
        self.assertFalse(matches_dataset('weibo', '', 'data/Twitter/'))
        self.assertTrue(matches_dataset('weibo', 'weibo', 'data/cache/'))
        self.assertFalse(matches_dataset('weibo', 'twitter', 'a_weibo_parent/twitter/'))
        with self.assertRaises(ValueError):
            matches_dataset('weibo', 'automatic', 'data')

    def test_seed_zero_known_assignment_and_5603_rounding(self):
        splits = frozen_splits({str(i): None for i in range(10)})
        self.assertEqual({k for k, v in splits.items() if v['split'] == 'train'}, {'7', '8', '1', '5', '3', '4', '2'})
        self.assertEqual({k for k, v in splits.items() if v['split'] == 'valid'}, {'0', '9'})
        self.assertEqual({k for k, v in splits.items() if v['split'] == 'test'}, {'6'})
        counts = Counter(v['split'] for v in frozen_splits({str(i): None for i in range(5603)}).values())
        self.assertEqual(dict(counts), {'train': 3923, 'valid': 840, 'test': 840})
        with self.assertRaisesRegex(ValueError, 'colliding'):
            frozen_splits({1: None, '1': None})

    def test_weibo_matches_default_twitter_follower_features(self):
        weibo, twitter = raw_fixture(), raw_fixture(schema='twitter')
        for observation in (1800, 3600, 10800):
            a = prepare_followers(weibo, observation, 6, user_schema='weibo')
            b = prepare_followers(twitter, observation, 6)
            self.assertEqual(a, b)
        row = aggregate_cascade('1000', weibo[0]['1000'], weibo[2], 1800, 6, user_schema='weibo')
        self.assertEqual(row['known_follower_sums'], [20, 0, 0, 0, 0, 5])
        self.assertEqual(sum(row['event_counts']), 4)
        self.assertEqual(row['observed_positions_seconds'][-1], (3, 1800.))

    def test_weibo_missing_invalid_zero_and_wrong_layout(self):
        self.assertEqual(follower_value({}, '1', 'weibo'), (None, 'missing_user'))
        self.assertEqual(follower_value({'1': [False, 0, 2]}, '1', 'weibo'), (0, None))
        for v in (-1, True, 1.5, float('nan'), float('inf')):
            self.assertEqual(follower_value({'1': [False, v, 2]}, '1', 'weibo'), (None, 'invalid_count'))
        with self.assertRaisesRegex(ValueError, 'Weibo'):
            follower_value({'1': [(False, 1, 2), 0]}, '1', 'weibo')
        with self.assertRaisesRegex(ValueError, 'Twitter'):
            follower_value({'1': [False, 1, 2]}, '1')
        with self.assertRaisesRegex(ValueError, 'Unknown'):
            prepare_followers(raw_fixture(), user_schema='guess')

    def test_future_users_cannot_affect_observed_attribute_checks(self):
        raw = raw_fixture()
        changed = copy.deepcopy(raw)
        for events in changed[0].values():
            for event in events[1:]:
                if event[4] > 3600:
                    event[3], event[5] = 'unknown_future_user', None
        config = dataset_config('weibo')
        self.assertEqual(validate_raw_structure(raw, config), validate_raw_structure(changed, config))
        self.assertEqual(audit_raw(raw, SOURCE, config), audit_raw(changed, SOURCE, config))

    def test_audit_keeps_zero_targets_and_identical_window_splits(self):
        config = dataset_config('weibo')
        raw = raw_fixture(times=(300, 1800, 1801, 3600, 3601, 86400, 86401))
        audit = audit_raw(raw, SOURCE, config)
        self.assertEqual(audit['status'], 'PASS')
        self.assertEqual(audit['settings']['o1800_p86400']['target_summary']['future_reposts'], 4 * 7)
        self.assertEqual(audit['settings']['o3600_p86400']['target_summary']['future_reposts'], 2 * 7)
        empty = audit_raw(raw_fixture(times=()), SOURCE, config)
        self.assertEqual(empty['settings']['o1800_p86400']['target_summary']['zero_future_cascades'], 7)
        self.assertEqual(audit['split_identity_sha256'], empty['split_identity_sha256'])

    def test_every_time_boundary_including_cutoff(self):
        for observation in (1800, 3600):
            task = task_config(dataset_config('weibo'), observation, 86400)
            times = sorted([observation] + [v for edge in task['boundaries_seconds'][1:] for v in (edge, edge + .001)])
            raw = raw_fixture(count=1, times=times)
            row = prepare_targets(raw[0], SOURCE, observation, 86400)['records']['1000']
            self.assertEqual(row['future_bin_counts'], [1] + [2] * 6)
            self.assertEqual(row['future_increment'], 13)
            self.assertEqual(row['observed_reposts'], 1)
            self.assertEqual(row['reposts_after_prediction'], 1)

    def test_full_counts_survive_graph_100_event_truncation(self):
        raw = raw_fixture(times=tuple(range(120)) + (2000, 86400))
        targets = prepare_targets(raw[0], SOURCE, 1800, 86400)
        followers = prepare_followers(raw, 1800, user_schema='weibo')
        self.assertEqual(targets['records']['1000']['observed_reposts'], 120)
        self.assertEqual(targets['records']['1000']['future_increment'], 2)
        self.assertEqual(sum(followers['records']['1000']['event_counts']), 121)
        self.assertEqual(len([p for p, _ in followers['records']['1000']['observed_positions_seconds'] if p < 100]), 100)

    def test_missing_attributes_beyond_graph_prefix_use_existing_follower_mask(self):
        raw = raw_fixture(times=tuple(range(120)))
        for events in raw[0].values():
            for event in events[100:]:
                event[3] = '999'
                event[5] = None
        report = audit_raw(raw, SOURCE, dataset_config('weibo'))
        self.assertEqual(report['settings']['o1800_p86400']['follower_summary']['missing_user_events'], 21 * 7)

    def test_twitter_audit_keeps_both_prediction_horizons(self):
        report = audit_raw(raw_fixture(schema='twitter'), SOURCE, dataset_config('twitter'))
        self.assertEqual(set(report['settings']), {'o10800_p86400', 'o3600_p259200', 'o10800_p259200'})

    def test_weibo_keeps_last_position_for_equal_and_different_timestamps(self):
        settings = dataset_config('weibo')['settings']
        for duplicate_times in ((4740, 4740, 4740), (4740, 3600, 1800)):
            with self.subTest(duplicate_times=duplicate_times):
                raw = raw_fixture(count=2, times=(10,) * 48 + duplicate_times + (6000,))
                events = raw[0]['1000']
                for position in (49, 50):
                    events[position][2] = events[51][2]
                raw[0]['1001'][1][2] = events[51][2]  # Same ID in a different cascade.
                before = copy.deepcopy(raw)
                cleaned, stats = deduplicate_weibo_reposts(raw, settings)
                self.assertEqual(cleaned[0]['1000'], events[:49] + events[51:])
                self.assertIs(cleaned[0]['1000'][49], events[51])
                self.assertEqual(cleaned[0]['1001'], raw[0]['1001'])
                self.assertEqual(frozen_splits(cleaned[0]), frozen_splits(raw[0]))
                self.assertEqual(raw, before)
                self.assertEqual(stats['affected_cascades'], 1)
                self.assertEqual(stats['duplicate_id_groups'], 1)
                self.assertEqual(stats['removed_reposts'], 2)
                self.assertEqual(stats['removed_by_setting']['o1800_p86400'],
                                 {'observed_reposts': 0, 'future_reposts': 2})
                self.assertEqual(stats['removed_by_setting']['o3600_p86400'],
                                 {'observed_reposts': int(duplicate_times[1] == 3600),
                                  'future_reposts': 2 - int(duplicate_times[1] == 3600)})

    def test_weibo_dedup_rejects_collision_with_root(self):
        raw = raw_fixture(count=1)
        raw[0]['1000'][2][2] = '1000'
        with self.assertRaisesRegex(ValueError, '1000: repost at position 2 has root event ID'):
            deduplicate_weibo_reposts(raw, dataset_config('weibo')['settings'])

    def test_twitter_inspect_keeps_original_source_and_rejects_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            raw = raw_fixture(schema='twitter')
            raw_path = folder / 'original.pkl'
            raw_path.write_bytes(pickle.dumps(raw, protocol=4))
            source = file_source(raw_path)
            config = {**dataset_config('twitter'), 'raw_sha256': source['sha256'],
                      'raw_bytes': source['bytes'], 'cascades': len(raw[0])}
            args = Namespace(dataset='twitter', raw=raw_path, output=folder / 'audit')
            worker.inspect(args, config, 'fixed')
            self.assertEqual(worker.read(args.output / 'report.json')['source'], source)
            self.assertFalse((args.output / worker.WEIBO_DEDUPLICATED_FILE).exists())
            raw[0]['1000'][2][2] = raw[0]['1000'][1][2]
            raw_path.write_bytes(pickle.dumps(raw, protocol=4))
            source = file_source(raw_path)
            config.update(raw_sha256=source['sha256'], raw_bytes=source['bytes'])
            args.output = folder / 'duplicate_audit'
            with self.assertRaisesRegex(ValueError, 'duplicate event ID'):
                worker.inspect(args, config, 'fixed')
            self.assertFalse(args.output.exists())

    def test_invalid_records_are_rejected_without_sorting_or_dropping(self):
        config = dataset_config('weibo')
        mutations = [lambda e: e.__setitem__(2, copy.deepcopy(e[1])),
                     lambda e: e[2].__setitem__(4, -1),
                     lambda e: e[2].__setitem__(4, float('nan')),
                     lambda e: e[2].__setitem__(4, '300'),
                     lambda e: e[2].__setitem__(0, 'missing_parent'),
                     lambda e: e[0].__setitem__(0, 'wrong_root'),
                     lambda e: e[1].__setitem__(5, None),
                     lambda e: e[1].__setitem__(3, 'missing_observed_user')]
        for mutate in mutations:
            raw = raw_fixture()
            mutate(raw[0]['1000'])
            with self.assertRaises(ValueError):
                validate_raw_structure(raw, config)
        with self.assertRaisesRegex(ValueError, 'unordered'):
            validate_raw_structure(raw_fixture(times=(300, 100)), config)

    def test_wrong_source_rejected_before_unpickling(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'raw.pkl'
            p.write_bytes(b'not-a-pickle')
            with mock.patch('data_processing.dataset_protocol.pickle.load') as unpickle:
                with self.assertRaisesRegex(ValueError, 'SHA256/size'):
                    read_raw(p, dataset_config('weibo'))
                unpickle.assert_not_called()

    def test_graph_global_labels_prefixes_and_image_masks(self):
        raw = raw_fixture()
        frozen = frozen_splits(raw[0])
        index = FutureLabelIndex(prepare_targets(raw[0], SOURCE, 1800, 86400))
        followers = prepare_followers(raw, 1800, user_schema='weibo')
        mapping = {cid: [v['internal_id'], index[cid]['future_increment'], v['split']] for cid, v in frozen.items()}
        verify_global(mapping, frozen, index)
        bad = copy.deepcopy(mapping)
        bad['1000'][2] = 'test'
        with self.assertRaises(ValueError):
            verify_global(bad, frozen, index)
        parts = graph_fixture(raw, frozen, index, followers, 'train', 1800)
        verify_graph(parts, 'train', frozen, index, followers, 1800, 'disabled')
        for field, mutate in [(7, lambda x: x.append(x[0])), (8, lambda x: x.__setitem__(0, 999)),
                              (3, lambda x: x[0].__setitem__(0, .5)),
                              (11, lambda x: x[0][0].__setitem__(0, 1))]:
            bad = copy.deepcopy(parts)
            mutate(bad[field])
            with self.assertRaises(ValueError):
                verify_graph(bad, 'train', frozen, index, followers, 1800, 'disabled')

    def test_training_command_preserves_the_confirmed_fixed_recipe(self):
        for observation in (1800, 3600):
            args = train_arguments('weibo', Path('/cache'), Path('/new-run'), observation, 86400)
            parsed = dict(zip(args[::2], args[1::2]))
            for key, value in TRAIN_OPTIONS.items():
                self.assertEqual(parsed['--' + key], str(value))
            self.assertEqual(parsed['--batch-size'], '64')
            self.assertEqual(parsed['--epochs'], '50')
            self.assertEqual(parsed['--observed-otreg-strength'], '0.1')
            self.assertNotIn('--skip-test', args)
            self.assertNotIn('--training-protocol', args)

    def test_comparison_metrics_known_values_and_undefined_r2(self):
        rows = [{'popularity': 1., 'target_popularity': t} for t in (0, 3)]
        m = comparison_columns(.123, rows)
        self.assertEqual(m['valid_msle'], .123)
        self.assertEqual(m['test_msle'], 1.)
        self.assertEqual(m['test_raw_mae'], 1.5)
        self.assertAlmostEqual(m['test_raw_rmse'], math.sqrt(2.5))
        self.assertAlmostEqual(m['test_raw_r2'], -1 / 9)
        expected_mape = ((math.log2(3) - 1) + (math.log2(5) - math.log2(3)) / math.log2(5)) / 2
        self.assertAlmostEqual(m['test_log_mape'], expected_mape)
        self.assertIsNone(comparison_columns(0, [{'popularity': 0, 'target_popularity': 0}])['test_raw_r2'])
        with self.assertRaises(ValueError):
            comparison_columns(0, [{'popularity': -1, 'target_popularity': 0}])

    def test_weibo_both_windows_prepare_from_shared_deduplicated_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = raw_fixture()
            events = raw[0]['1000']
            for earlier, later in ((2, 5), (4, 7), (6, 8)):
                events[earlier][2] = events[later][2]
            raw_path = root / 'original.pkl'
            raw_path.write_bytes(pickle.dumps(raw, protocol=4))
            source = file_source(raw_path)
            config = {**dataset_config('weibo'), 'raw_sha256': source['sha256'],
                      'raw_bytes': source['bytes'], 'cascades': 7}
            audit_dir = root / 'audit'
            worker.inspect(Namespace(dataset='weibo', raw=raw_path, output=audit_dir), config, 'fixed')
            audit_path = audit_dir / 'report.json'
            audit = worker.read(audit_path)
            cleaned_path = audit_dir / worker.WEIBO_DEDUPLICATED_FILE
            self.assertEqual(audit['original_source'], source)
            self.assertEqual(audit['source'], file_source(cleaned_path))
            self.assertEqual(audit['deduplication']['removed_reposts'], 3)
            args = Namespace(dataset='weibo', raw=raw_path, audit_report=audit_path,
                             prediction=86400)
            before = raw_path.read_bytes()

            def fake_encoder(*unused, **kwargs):
                data = args.output_data
                observation = args.observation
                cleaned = worker.load(data / 'datasets.pkl')
                self.assertEqual(cleaned[0]['1000'], [events[i] for i in (0, 1, 3, 5, 7, 8)])
                frozen = frozen_splits(cleaned[0])
                names = cache_names(observation, 86400)
                index = FutureLabelIndex(worker.load(data / names['target']))
                followers = worker.load(data / names['follower'])
                mapping = {cid: [v['internal_id'], index[cid]['future_increment'], v['split']] for cid, v in frozen.items()}
                worker.dump(data / names['global'], ([], {}, mapping, 1))
                for split in ('train', 'valid', 'test'):
                    worker.dump(data / names['graph_' + split],
                                graph_fixture(cleaned, frozen, index, followers, split, observation))
                metadata = start_image_preprocessing(data, 'disabled', observation, 86400, 100)
                finish_image_preprocessing(data, metadata)

            # Windows CI may lack symlink privilege. Test the source/target content and relative link argument.
            def emulate_symlink(path, target, **kwargs):
                self.assertFalse(Path(target).is_absolute())
                self.assertEqual((path.parent / target).resolve(), cleaned_path.resolve())
                shutil.copyfile(path.parent / target, path)

            with mock.patch.object(worker, 'ROOT', root), mock.patch.object(worker, 'confirmed_environment', return_value={'synthetic': True}), \
                    mock.patch.object(Path, 'symlink_to', autospec=True, side_effect=emulate_symlink), \
                    mock.patch.object(worker.subprocess, 'run', side_effect=fake_encoder) as encoder:
                for observation, observed_count, future_count in ((1800, 2, 2), (3600, 3, 1)):
                    args.observation = observation
                    args.output_data = root / f'data/weibo_o{observation}_p86400'
                    task = task_config(config, observation, 86400)
                    worker.prepare(args, config, 'fixed', task)
                    prepared, names = worker.prepared(args, config, task)
                    self.assertEqual(prepared['source'], audit['source'])
                    self.assertEqual(prepared['original_source'], source)
                    self.assertEqual(prepared['split_identity_sha256'], digest(frozen_splits(raw[0])))
                    targets = worker.load(args.output_data / names['target'])
                    followers = worker.load(args.output_data / names['follower'])
                    self.assertEqual(targets['source'], audit['source'])
                    self.assertEqual(followers['source']['sha256'], audit['source']['sha256'])
                    self.assertEqual(targets['records']['1000']['observed_reposts'], observed_count)
                    self.assertEqual(targets['records']['1000']['future_increment'], future_count)
                    self.assertEqual(sum(followers['records']['1000']['event_counts']), observed_count + 1)
                self.assertEqual(encoder.call_count, 2)
                self.assertEqual(raw_path.read_bytes(), before)
                with self.assertRaisesRegex(ValueError, 'exists'):
                    worker.prepare(args, config, 'fixed', task)
                cached_source = args.output_data / 'datasets.pkl'
                cleaned_bytes = cached_source.read_bytes()
                cached_source.write_bytes(cleaned_bytes + b'tampered')
                with self.assertRaisesRegex(ValueError, 'source fingerprint changed'):
                    worker.prepared(args, config, task)
                cached_source.write_bytes(cleaned_bytes)
                target = args.output_data / names['target']
                target.write_bytes(target.read_bytes() + b'tampered')
                with self.assertRaisesRegex(ValueError, 'fingerprints'):
                    worker.prepared(args, config, task)
                cleaned_path.write_bytes(cleaned_bytes + b'tampered')
                args.output_data = root / 'data/tampered'
                with self.assertRaisesRegex(ValueError, 'SHA256/size'):
                    worker.prepare(args, config, 'fixed', task)
                self.assertEqual(encoder.call_count, 2)

    def test_train_rejects_unverified_or_cross_task_cache_without_starting_child(self):
        task = task_config(dataset_config('weibo'), 1800, 86400)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            validation = folder / 'validation.json'
            worker.write(validation, {'status': 'PASS', 'real_deterministic_forward': False})
            args = Namespace(output=folder / 'new-run', validation_report=validation,
                dataset='weibo', output_data=folder / 'data', observation=1800, prediction=86400, device='cuda:0')
            record = {'commit': 'fixed'}
            with mock.patch.object(worker, 'prepared', return_value=(record, {})), \
                    mock.patch.object(worker.subprocess, 'run') as child:
                with self.assertRaisesRegex(ValueError, 'successful validation'):
                    worker.train(args, dataset_config('weibo'), 'fixed', task)
                child.assert_not_called()
            args.output.mkdir()
            with self.assertRaisesRegex(ValueError, 'output exists'):
                worker.train(args, dataset_config('weibo'), 'fixed', task)

    def test_hashtag_launch_selects_observed_follower_fusion(self):
        config = dataset_config('hashtag')
        task = task_config(config, 86400, 2419200)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            validation = folder / 'validation.json'
            args = Namespace(output=folder / 'run', validation_report=validation, dataset='hashtag',
                             output_data=folder / 'data', observation=86400, prediction=2419200, device='cuda:0')
            record = {'commit': 'fixed', 'cache_files': {}, 'split_identity_sha256': 'split'}
            worker.write(validation, {**record, 'status': 'PASS', 'real_deterministic_forward': True,
                                      'dataset': 'hashtag', 'task_config': task, 'fusion': worker.DETERMINISTIC_FUSION})
            with mock.patch.object(worker, 'prepared', return_value=(record, {})), \
                    mock.patch.object(worker, 'confirmed_environment', return_value={}), \
                    mock.patch.object(worker, 'graph_name', return_value='hashtag'), \
                    mock.patch.object(worker.subprocess, 'run') as child:
                worker.train(args, config, 'fixed', task)
            command = child.call_args.args[0]
            self.assertEqual(command[command.index('--fusion') + 1], 'observed-follower')
            self.assertEqual(command[command.index('--route') + 1], 'deterministic')

    def test_summary_checks_ids_recipe_and_preserves_original_run(self):
        from training.config import model_config
        raw = raw_fixture()
        frozen = frozen_splits(raw[0])
        target = prepare_targets(raw[0], SOURCE, 1800, 86400)
        task = target['config']
        test_ids = [cid for cid, row in frozen.items() if row['split'] == 'test']
        rows = [{'raw_cascade_id': cid, 'target_popularity': target['records'][cid]['future_increment'],
                 'popularity': 1.} for cid in test_ids]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data, run = root / 'data', root / 'run'
            data.mkdir(); run.mkdir()
            files = {'global': {'sha256': 'b' * 64, 'bytes': 123}}
            report = {'status': 'COMPLETE', 'test': {'cascades': len(rows)}, 'commit': 'fixed', 'source': SOURCE,
                'task_config': task, 'data_identity': files, 'best_epoch': 0, 'best_validation_pop': .5,
                'test_used_for_selection': False, 'route': worker.DETERMINISTIC_ROUTE,
                'model_config': model_config(worker.DETERMINISTIC_ROUTE, task),
                'objective_weights': {'kl_beta': 0., 'mse_beta': 0., 'tpp_beta': .13},
                'training_config': {'batch_size': 64, 'lr': .001, 'weight_decay': 1e-6, 'clip_norm': 5.,
                                    'patience': 10, 'seed': 7, 'max_seq': 100}}
            worker.write(run / 'report.json', report)
            worker.write(run / 'test_predictions.json', rows)
            worker.write(data / 'frozen_split_ids.json', frozen)
            worker.dump(data / cache_names(1800, 86400)['target'], target)
            (run / 'history.jsonl').write_text(json.dumps({'epoch': 0, 'optimizer_steps': 2,
                'validation': {'pop': .5}}) + '\n', encoding='utf-8')
            before = {f.name: f.read_bytes() for f in run.iterdir()}
            args = Namespace(dataset='weibo', output=root / 'summary', run_dir=run, output_data=data,
                             observation=1800, prediction=86400)
            prepared = {'cache_files': files, 'source': SOURCE, 'original_source': SOURCE,
                        'deduplication': {}, 'time_origin': 'stored Weibo relative seconds'}
            with mock.patch.object(worker, 'prepared', return_value=(prepared, {})):
                worker.summarize(args, dataset_config('weibo'), 'fixed', task)
            result = worker.read(args.output / 'comparison_metrics.json')
            self.assertEqual(result['status'], 'COMPLETE')
            self.assertEqual(result['optimizer_updates'], 2)
            self.assertEqual(result['comparison_metrics'], comparison_columns(.5, rows))
            self.assertEqual(before, {f.name: f.read_bytes() for f in run.iterdir()})


if __name__ == '__main__':
    unittest.main()
