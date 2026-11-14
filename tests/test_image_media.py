"""Hand image associations, historical invariance and real cache-writer flow."""
import ast
import copy
from collections import Counter
from contextlib import nullcontext, redirect_stdout
import io
import os
from pathlib import Path
import pickle
import shutil
import subprocess
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from data_processing.image_media import CascadeImages, encode_image_slots, indexed_files
from data_processing.image_preprocessing import IMAGE_METADATA


ROOT = Path(__file__).resolve().parents[1]
BASE = '4ac782f'


def root(urls=('A',)):
    return ['100', '1', 0, '', list(urls), []]


def repost(tid='101', uid='2', seconds=100, urls=('A',)):
    return ['100', '1', tid, uid, seconds, '', list(urls), []]


def function_from(tree, name):
    return next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)


def execute_global_index(fn, nodes, edges, dataset):
    """Run the actual graph indexing function; replace only neural backend/tensor allocation."""
    from data_processing.dataset_protocol import matches_dataset, graph_user_key
    class InputGraph:
        def nodes(self): return nodes
        def edges(self): return edges
    class Tensor:
        def __init__(self, value): self.value = np.asarray(value)
        def t(self): return self.value.T
    captured = {}
    class NetSMF:
        def __init__(self, *args): captured['arguments'] = args
        def forward(self, graph):
            captured['edges'] = graph.edge_index
            return np.arange(len(nodes) * 40).reshape(len(nodes), 40)
    namespace = {'matches_dataset': matches_dataset, 'graph_user_key': graph_user_key,
                 'FLAGS': SimpleNamespace(dataset=dataset, data='data/cache', cg_emb_dim=80),
                 'torch': SimpleNamespace(tensor=Tensor), 'Graph': lambda **kw: SimpleNamespace(**kw),
                 'NetSMF': NetSMF}
    exec(compile(ast.Module(body=[copy.deepcopy(fn)], type_ignores=[]), 'actual_global_index', 'exec'), namespace)
    with redirect_stdout(io.StringIO()):
        embedding, mapping = namespace['get_global_index_and_embedding'](InputGraph())
    return embedding, mapping, captured


class ImageMediaTests(unittest.TestCase):
    def setUp(self):
        self.temp_root = (ROOT / 'outputs').resolve()
        self.temp_root.mkdir(exist_ok=True)
        self.folder = Path(tempfile.mkdtemp(prefix='image_media_test_', dir=self.temp_root)).resolve()

    def tearDown(self):
        self.assertEqual(self.folder.parent, self.temp_root)
        shutil.rmtree(self.folder)

    def image(self, relative, value=b'image'):
        path = self.folder / 'photos' / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(value)
        return path

    def plan(self, events, max_seq=100):
        return CascadeImages(self.folder, '100', events, 10800, max_seq)

    def test_same_url_uses_one_observed_file_and_one_encoding(self):
        a = self.image('100/1/0.jpg', b'root')
        self.image('100/2/0.jpg', b'redundant-download')
        plan = self.plan([root(), repost()])
        self.assertEqual(plan.slots, {0: [a], 1: [a]})
        calls, cache = [], {}
        def encode(path):
            calls.append(path)
            return np.full((1, 512), 7, dtype=np.float32)
        first = encode_image_slots(plan.for_event(0), 1, encode, cache)
        second = encode_image_slots(plan.for_event(1), 1, encode, cache)
        self.assertEqual(calls, [a])
        self.assertIs(first[0], second[0])
        self.assertEqual(plan.stats['unique_image_files'], 1)
        self.assertEqual(plan.stats['reused_slots'], 1)

    def test_nonroot_and_partially_shared_urls_preserve_own_order(self):
        a = self.image('100/1/0.jpg')
        b = self.image('100/2/1.png', b'other')
        plan = self.plan([root(), repost(urls=('A', 'B'))])
        self.assertEqual(plan.for_event(1), [a, b])
        self.assertEqual(plan.max_slots, 2)

    def test_missing_slots_do_not_shift_later_image_or_mask(self):
        b = self.image('100/1/1.jpg')
        plan = self.plan([root(('A', 'B'))])
        self.assertEqual(plan.for_event(0), [None, b])
        encoded = encode_image_slots(plan.for_event(0), 2, lambda p: np.ones((1, 512)), {})
        self.assertEqual(encoded[0], [])
        self.assertEqual(encoded[1].shape, (1, 512))
        self.assertEqual(plan.stats['missing_slots'], 1)

    def test_future_events_and_files_cannot_supply_observed_images(self):
        before = self.plan([root()])
        self.image('100/2/0.jpg')
        after = self.plan([root(), repost(seconds=10801)])
        self.assertEqual(before.slots, after.slots)
        self.assertEqual(after.for_event(0), [None])
        self.assertEqual(after.for_event(1), [])

    def test_cutoff_included_truncated_event_cannot_supply_images(self):
        b = self.image('100/2/0.jpg')
        self.image('100/3/0.jpg')
        plan = self.plan([root(), repost(seconds=10800), repost('102', '3', 20, ('B',))], max_seq=2)
        self.assertEqual(plan.slots, {0: [b], 1: [b]})
        self.assertEqual(plan.for_event(2), [])

    def test_missing_root_can_reuse_same_url_from_observed_event(self):
        a = self.image('100/2/0.jpg')
        plan = self.plan([root(), repost()])
        self.assertEqual(plan.slots, {0: [a], 1: [a]})
        self.assertEqual(plan.stats['missing_slots'], 0)

    def test_conflicting_user_directory_is_not_guessed(self):
        a = self.image('100/1/0.jpg')
        self.image('100/2/0.jpg', b'ambiguous-A-or-B')
        plan = self.plan([root(), repost(), repost('102', '2', 200, ('B',))])
        self.assertEqual(plan.slots, {0: [a], 1: [a], 2: [None]})
        self.assertEqual(plan.stats['multi_media_observed_users'], 1)

    def test_hashtag_replays_download_indices_for_a_signed_user_across_events(self):
        events = [root(('https://x/root', 'invalid')),
                  repost('101', '-42', 20_000, ('https://x/future',)),
                  repost('102', '-42', 100, ('https://x/a', 'https://x/b')),
                  repost('103', '-42', 200, ('https://x/last',))]
        events[0][0:2] = ['-100', '-42']
        a = self.image('-100/-42/0.jpg')
        self.image('-100/-42/1.jpg')  # Future slot advances the index only.
        b = self.image('-100/-42/2.png')
        self.image('-100/-42/4.jpg')  # Truncated event must not supply a file.
        plan = CascadeImages(self.folder, '-100', events, 10800, 3, user_sequence=True)
        self.assertEqual(plan.slots, {0: [a, None], 2: [b, None]})
        self.assertEqual(plan.stats['missing_slots'], 2)

    def test_no_cross_cascade_or_recursive_image_search(self):
        self.image('200/1/0.jpg')
        self.image('100/1/nested/0.jpg')
        plan = self.plan([root()])
        self.assertEqual(plan.for_event(0), [None])

    def test_flat_samples_and_numeric_image_order_remain_usable(self):
        a = self.image('100/0.jpg')
        b = self.image('101/0.jpg')
        plan = self.plan([root(), repost(urls=('B',))])
        self.assertEqual(plan.slots, {0: [a], 1: [b]})
        paths = [self.image(f'300/{i}.jpg') for i in range(12)]
        self.assertEqual(indexed_files(self.folder/'photos/300', 12), paths)

    def test_duplicate_filename_index_and_empty_media(self):
        self.image('100/1/0.jpg')
        self.image('100/1/0.png')
        self.image('100/1/1.txt')
        self.assertEqual(self.plan([root()]).for_event(0), [None])
        empty = self.plan([root(())])
        self.assertEqual(empty.for_event(0), [])
        self.assertEqual(empty.max_slots, 1)
        self.assertEqual(encode_image_slots([], 1, lambda p: self.fail('unexpected encoding'), {}), [[]])
        with self.assertRaises(ValueError):
            encode_image_slots([None, None], 1, lambda p: None, {})

    def write_fixture(self, image_mode, dataset='twitter', encoder_error=False, anonymous=False):
        tree = ast.parse((ROOT/'gen_emb.py').read_text(encoding='utf-8-sig'))
        fn = function_from(tree, 'write_all_cascades')
        # Substitute only pretrained encoder backends; execute the actual event
        # loop, image resolver/cache, masks, labels, times and pickle writer.
        fn.body = [node for node in fn.body if not (
            isinstance(node, ast.FunctionDef) and node.name in ('get_text_embedding', 'get_image_embedding')
            or isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in
                ('tokenizer', 'model_text', 'model_image', 'processor') for t in node.targets)
            or isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Attribute) and isinstance(node.value.func.value, ast.Name)
                and node.value.func.value.id == 'model_image')]
        events = [root(), repost(), repost('102', '3', 200, ('B', 'missing')),
                  repost('103', '4', 20000, ('future',))]
        a = self.image('100/1/0.jpg')
        b = self.image('100/3/0.jpg')
        self.image('100/4/0.jpg')
        users = {str(i): [(False, 10, 2), i] for i in range(1, 5)}
        if dataset == 'weibo':
            users = {key: list(value[0]) for key, value in users.items()}
        uid_map = {str(i): (f'anon_u{i}Q' if anonymous else str(i)) for i in range(1, 5)}
        cid = 'QiGSk9B9G' if anonymous else '100'
        if anonymous:
            events[0][0], events[0][1] = cid, uid_map['1']
            for event in events[1:]:
                event[0], event[1], event[3] = cid, uid_map['1'], uid_map[event[3]]
            users = {uid_map[k]: value for k, value in users.items()}
        with (self.folder/'datasets.pkl').open('wb') as handle:
            pickle.dump(({cid: events}, {u: 0 for u in users}, users), handle)
        calls = []
        def encode(path):
            calls.append(path)
            return np.full((1, 512), 11 if path == a else 22, dtype=np.float32)
        def load_encoder():
            if image_mode == 'disabled':
                self.fail('disabled mode loaded CLIP')
            return encode
        class Graph:
            def add_node(self, node): pass
            def add_weighted_edges_from(self, edges): pass
        opened_raw = []
        def tracked_open(path, mode='r', *args, **kwargs):
            handle = open(path, mode, *args, **kwargs)
            if Path(path).name == 'datasets.pkl' and mode == 'rb':
                opened_raw.append(handle)
            return handle
        def graphwave(*args, **kwargs):
            if encoder_error:
                raise RuntimeError('intentional encoder failure after raw load')
            return np.zeros((len(kwargs['nodes_index']), 40)), None, None
        from data_processing.dataset_protocol import matches_dataset, graph_user_key
        namespace = {'matches_dataset': matches_dataset, 'graph_user_key': graph_user_key,
                     'open': tracked_open,
                     'pickle': pickle, 'np': np, 'Counter': Counter, 'CascadeImages': CascadeImages,
                     'encode_image_slots': encode_image_slots, 'load_clip_image_encoder': load_encoder,
                     'get_text_embedding': lambda text: np.ones((1, 768)),
                     'nx': SimpleNamespace(Graph=Graph), 'tqdm': lambda x: x,
                     'torch': SimpleNamespace(tensor=lambda x, dtype=None: np.asarray(x), long=np.int64),
                     'Data': lambda **kw: SimpleNamespace(**kw),
                     'graphwave_alg': graphwave,
                     'FLAGS': SimpleNamespace(data=str(self.folder)+os.sep, observation_time=10800, dataset=dataset,
                                              max_seq=100, cg_emb_dim=80, num_s=2, image_mode=image_mode)}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), 'actual_writer', 'exec'), namespace)
        no_photos = (patch.object(Path, 'iterdir', side_effect=AssertionError('photos were scanned'))
                     if image_mode == 'disabled' else nullcontext())
        with redirect_stdout(io.StringIO()), no_photos:
            try:
                namespace['write_all_cascades'](str(self.folder)+os.sep, np.zeros((4, 40)),
                                                {graph_user_key(uid_map[str(i)], dataset, self.folder): i-1
                                                 for i in range(1, 5)}, {cid: [0, 1, 'train']},
                                                1 if image_mode == 'disabled' else 2, 'train')
            finally:
                self.assertTrue(opened_raw and all(handle.closed for handle in opened_raw),
                                'Raw pickle handles must close before encoding and exception cleanup')
        with (self.folder/'train_t10800_s100.pkl').open('rb') as handle:
            payload = pickle.load(handle)
        return payload, calls

    def test_twitter_writer_is_independent_of_weibo_parent_directory_name(self):
        with tempfile.TemporaryDirectory(prefix='contains_weibo_', dir=self.temp_root) as folder:
            with patch.object(self, 'folder', Path(folder)):
                for mode in ('enabled', 'disabled'):
                    with self.subTest(image_mode=mode):
                        payload, _ = self.write_fixture(mode)
                        self.assertEqual(payload[4][0], [[0, 10, 2, 0], [1, 10, 2, 0], [2, 10, 2, 0]])
                        self.assertEqual(payload[8], [1])

    def test_writer_closes_raw_file_when_encoder_raises(self):
        with self.assertRaisesRegex(RuntimeError, 'intentional encoder failure'):
            self.write_fixture('disabled', encoder_error=True)

    def test_explicit_weibo_writer_reads_flat_users_without_path_detection(self):
        payload, calls = self.write_fixture('disabled', dataset='weibo')
        self.assertEqual(calls, [])
        self.assertEqual(payload[4][0], [[0, 10, 2, 0], [1, 10, 2, 0], [2, 10, 2, 0]])
        self.assertEqual(payload[3], [[0, 100 / 10800, 200 / 10800]])
        self.assertEqual(payload[8], [1])
        self.assertEqual(payload[11], [[[0], [0], [0]]])

    def test_actual_weibo_writer_accepts_anonymous_user_and_cascade_ids(self):
        payload, calls = self.write_fixture('disabled', dataset='weibo', anonymous=True)
        self.assertEqual(calls, [])
        self.assertEqual(payload[4][0], [[0, 10, 2, 0], [1, 10, 2, 0], [2, 10, 2, 0]])
        self.assertEqual(payload[8], [1])
        self.assertEqual(payload[11], [[[0], [0], [0]]])
        with (self.folder / 'datasets.pkl').open('rb') as handle:
            raw = pickle.load(handle)
        self.assertEqual(raw[0]['QiGSk9B9G'][0][1], 'anon_u1Q')

    def test_actual_writer_keeps_cache_schema_masks_and_observed_graph(self):
        payload, calls = self.write_fixture('enabled')
        a = self.folder/'photos/100/1/0.jpg'
        b = self.folder/'photos/100/3/0.jpg'
        self.assertEqual(len(payload), 12)
        self.assertEqual(payload[3], [[0, 100/10800, 200/10800]])
        self.assertEqual(payload[8], [1])
        self.assertEqual(payload[9:11], (2, 4))
        self.assertEqual(payload[11], [[[1, 0], [1, 0], [1, 0]]])
        self.assertEqual(np.asarray(payload[6]).shape, (1, 3, 2, 1, 512))
        np.testing.assert_array_equal(payload[6][0][0][0], np.full((1, 512), 11))
        np.testing.assert_array_equal(payload[6][0][1][0], np.full((1, 512), 11))
        np.testing.assert_array_equal(payload[6][0][2][0], np.full((1, 512), 22))
        self.assertEqual(calls, [a, b])
        np.testing.assert_array_equal(payload[2][0].edge_index, [[0, 0], [1, 2]])

    def test_disabled_writer_skips_files_and_clip_preserves_real_events(self):
        payload, calls = self.write_fixture('disabled')
        self.assertEqual(calls, [])
        self.assertEqual(len(payload), 12)
        self.assertEqual(payload[3], [[0, 100/10800, 200/10800]])
        self.assertEqual(payload[8], [1])
        self.assertEqual(payload[9:11], (1, 4))
        self.assertEqual(payload[11], [[[0], [0], [0]]])
        np.testing.assert_array_equal(payload[6], np.zeros((1, 3, 1, 1, 512)))
        np.testing.assert_array_equal(payload[2][0].edge_index, [[0, 0], [1, 2]])

    def test_disabled_plan_never_probes_even_existing_photos(self):
        self.image('100/1/0.jpg')
        with patch.object(Path, 'iterdir', side_effect=AssertionError('photos were scanned')):
            plan = CascadeImages(self.folder, '100', [root(), repost()], 10800, 100,
                                 use_images=False)
        self.assertEqual(plan.slots, {0: [], 1: []})
        self.assertEqual(plan.max_slots, 1)
        self.assertEqual(plan.stats['disabled_declared_slots'], 2)
        self.assertEqual(plan.stats['missing_slots'], 0)


class PreprocessingBoundaryTests(unittest.TestCase):
    def test_actual_global_index_preserves_twitter_and_supports_string_weibo_nodes(self):
        previous = ast.parse(subprocess.check_output(['git', 'show', f'{BASE}:gen_emb.py'], cwd=ROOT).decode('utf-8-sig'))
        current = ast.parse((ROOT / 'gen_emb.py').read_text(encoding='utf-8-sig'))
        old = execute_global_index(function_from(previous, 'get_global_index_and_embedding'),
                                   ['10', '20', '30'], [('30', '10')], 'twitter')
        new = execute_global_index(function_from(current, 'get_global_index_and_embedding'),
                                   ['10', '20', '30'], [('30', '10')], 'twitter')
        self.assertEqual(old[1], new[1])
        np.testing.assert_array_equal(old[0], new[0])
        np.testing.assert_array_equal(old[2]['edges'], new[2]['edges'])
        self.assertEqual(old[2]['arguments'], new[2]['arguments'])
        weibo = execute_global_index(function_from(current, 'get_global_index_and_embedding'),
                                     ['user_A', 'user_B', 'user_C'], [('user_C', 'user_A')], 'weibo')
        self.assertEqual(weibo[1], {'user_A': 0, 'user_B': 1, 'user_C': 2})
        np.testing.assert_array_equal(new[2]['edges'], weibo[2]['edges'])
        np.testing.assert_array_equal(new[0], weibo[0])
        with self.assertRaisesRegex(ValueError, 'collide'):
            execute_global_index(function_from(current, 'get_global_index_and_embedding'), [1, '1'], [], 'weibo')

    def test_graph_user_text_time_label_and_split_calculations_unchanged(self):
        previous = ast.parse(subprocess.check_output(
            ['git', '-c', f'safe.directory={ROOT.as_posix()}', 'show', f'{BASE}:gen_emb.py'],
            cwd=ROOT).decode('utf-8-sig'))
        current = ast.parse((ROOT/'gen_emb.py').read_text(encoding='utf-8-sig'))
        for name in ('get_cascades_num',):
            self.assertEqual(ast.dump(function_from(previous, name)), ast.dump(function_from(current, name)))
        # For this historical Twitter AST check, normalize only the new Weibo key adapter.
        # The actual old/new global-index runtime comparison above checks numeric-key parity.
        class TwitterKeyLookup(ast.NodeTransformer):
            def visit_Call(self, node):
                self.generic_visit(node)
                if isinstance(node.func, ast.Name) and node.func.id == 'graph_user_key':
                    return ast.Call(func=ast.Name(id='int', ctx=ast.Load()), args=[node.args[0]], keywords=[])
                return node
        current = TwitterKeyLookup().visit(current)
        important = {'label', 'gg', 'cascade_id', 'cascades_tweet_ids', 'cascades_id_dataset_split',
                     'cascade_temp_global_data', 'cascade_temp_local_data', 'cascade_temp_time_data',
                     'cascade_temp_user_data', 'cascade_temp_text_data', 'cascade_g', 'cascade_edge_list',
                     'cascade_temp_pyG_data', 'cascade_tweet_id', 'user_str_to_cascade_tweet_id',
                     'cascade_id_data', 'cascade_label_data', 'root_user_info', 'user_info', 'user_type'}
        def core(fn):
            return [ast.dump(n) for n in ast.walk(fn) if isinstance(n, (ast.Assign, ast.AugAssign, ast.Expr, ast.Return))
                    and important.intersection(t.id for t in ast.walk(n) if isinstance(t, ast.Name))]
        for name in ('get_max_photo_and_global_graph_and_label', 'write_all_cascades'):
            self.assertEqual(core(function_from(previous, name)), core(function_from(current, name)))
        self.assertFalse(any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                             and n.func.id == 'get_all_filenames' for n in ast.walk(current)))

    def test_main_refuses_old_caches_before_preprocessing(self):
        tree = ast.parse((ROOT/'gen_emb.py').read_text(encoding='utf-8-sig'))
        # Use an isolated existing-cache directory; no model dependencies/load.
        temp_root = (ROOT/'outputs').resolve()
        temp_root.mkdir(exist_ok=True)
        folder = Path(tempfile.mkdtemp(prefix='image_cache_guard_', dir=temp_root)).resolve()
        try:
            (folder/'global_10800.pkl').write_bytes(b'old-cache')
            namespace = {'time': SimpleNamespace(time=lambda: 0), 'os': os, 'IMAGE_METADATA': IMAGE_METADATA,
                         'FLAGS': SimpleNamespace(data=str(folder)+os.sep, observation_time=10800, max_seq=100),
                         'get_max_photo_and_global_graph_and_label': lambda *a, **kw: self.fail('old cache was reused')}
            exec(compile(ast.Module(body=[function_from(tree, 'main')], type_ignores=[]), 'cache_guard', 'exec'), namespace)
            with redirect_stdout(io.StringIO()), self.assertRaises(FileExistsError):
                namespace['main']([])
            self.assertEqual((folder/'global_10800.pkl').read_bytes(), b'old-cache')
        finally:
            self.assertEqual(folder.parent, temp_root)
            shutil.rmtree(folder)


if __name__ == '__main__':
    unittest.main()
