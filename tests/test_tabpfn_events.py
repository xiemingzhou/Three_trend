"""Small synthetic tests. No model weights, external caches or PyG required."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import pickle
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from data_processing import follower_bins, future_labels
from data_processing.tabpfn_cache import EventCache, write_cache
from data_processing.tabpfn_events import (RULE, SPLITS, VARIANT, content, contexts, prefix_structure, retained)
from tools import prepare_tabpfn_events as offline
from training.config import model_config, normalize_model_config

ROOT = Path(__file__).resolve().parents[1]


class FakeRegressor:
    """Include the actual history mean to make leakage detectable."""
    def __init__(self, **kwargs):
        self.options = kwargs

    def fit(self, x, y):
        self.mean = y.mean()

    def get_embeddings(self, x, data_source):
        assert data_source == 'test'
        return np.column_stack([x[:, :5], np.full(len(x), self.mean)]).squeeze()[None, ...]


class RecordingRegressor(FakeRegressor):
    def fit(self, x, y):
        super().fit(x, y)
        self.x, self.y = x.copy(), y.copy()

    def get_embeddings(self, x, data_source):
        self.query = x.copy()
        return np.tile(super().get_embeddings(x, data_source), 32)  # 6 -> 192


def follower(cid):
    return {'raw_cascade_id': cid, 'event_counts': [3, 1, 0, 0, 0, 1],
            'observed_positions_seconds': [(0, 0.), (1, 1.), (2, 10.), (3, 11.), (100, 60.)]}


class EventTests(unittest.TestCase):
    def test_variant_selection(self):
        import argparse
        from data_processing.tabpfn_cache import add_event_args, load_events, requested_variant
        parser = argparse.ArgumentParser()
        add_event_args(parser)
        self.assertIsNone(load_events(parser.parse_args([]), None, {}, 7))
        with self.assertRaisesRegex(ValueError, 'requires'):
            load_events(parser.parse_args(['--tabpfn-variant', VARIANT]), None, {}, 7)
        with self.assertRaises(ValueError):
            requested_variant(SimpleNamespace(tabpfn_variant='other'))

    def test_a3_only_permute_fit_labels(self):
        from data_processing.tabpfn_events import label_permutation
        rows = {s: {s + str(i): follower(s + str(i)) for i in range(20)} for s in SPLITS}
        task = future_labels.make_config(60, 120, 8)
        groups, info = contexts(rows, task, 100, 7)
        labels = {cid: i // 2 for i, cid in enumerate(rows['train'])}
        saved = labels.copy()
        shared, changed = {}, False
        for g in groups:
            seed_args = (7, info['training_ids_sha256'], task)
            order, audit = label_permutation(g, labels, *seed_args)
            self.assertEqual((order, audit), label_permutation(g, dict(reversed(list(labels.items()))), *seed_args))
            self.assertEqual(sorted(order), list(range(len(g.references))))
            self.assertEqual(order, shared.setdefault((g.fold, g.stage), order))
            g.label_order, g.label_digest = order, audit['labels_sha256']
            table = {k: np.full(5, i) for i, k in enumerate(g.references + g.queries)}
            model = offline.fit_context(g, {'train': table}, labels, RecordingRegressor)
            offline.query(model, table, g.queries, 128)
            original = [saved[cid] for cid, _ in g.references]
            np.testing.assert_equal(model.x, [table[k] for k in g.references])
            np.testing.assert_equal(model.query, [table[k] for k in g.queries])
            np.testing.assert_equal(model.y, [original[i] for i in order])
            self.assertEqual(sorted(model.y), sorted(original))
            self.assertEqual(audit['label_change_rate'], np.mean(model.y != original))
            changed |= bool(audit['label_change_rate'])
            g.label_digest = 'invalid'
            with self.assertRaisesRegex(ValueError, 'shuffled'):
                offline.fit_context(g, {'train': table}, labels, RecordingRegressor)
        self.assertTrue(changed)
        self.assertEqual(saved, labels)

    def test_ablation_cache_guards(self):
        from data_processing.tabpfn_cache import fingerprint, input_paths, layout
        with tempfile.TemporaryDirectory(dir=ROOT / 'data') as tmp:
            folder = Path(tmp)
            synthetic_files(folder)
            args = SimpleNamespace(graph_data=folder.name, max_seq=100, follower_cache=folder / 'follower.pkl',
                                   global_cache=folder / 'global.pkl', tabpfn_variant=VARIANT)
            index = future_labels.FutureLabelIndex(pickle.loads((folder / 'target.pkl').read_bytes()))
            identity = {k: fingerprint(v) for k, v in input_paths(args, index.config).items()}
            inputs, groups, labels = layout(args, index, 7, identity)
            args.tabpfn_variant = 'g3'
            original, baseline, targets = layout(args, index, 7, identity)
            self.assertEqual(labels, targets)
            self.assertEqual([g.queries for g in groups], [g.queries for g in baseline])
            self.assertEqual(inputs['sampling']['folds'], original['sampling']['folds'])
            self.assertTrue(inputs['audit'])
            for g, old in zip(groups, baseline):
                self.assertEqual(g.references, old.references)
                table = {key: np.ones(5) for key in g.references}
                model = offline.fit_context(g, {'train': table}, labels, RecordingRegressor)
                y = [targets[c] for c, _ in g.references]
                np.testing.assert_equal(model.y, [y[i] for i in g.label_order])
                self.assertEqual(inputs['audit'][g.name]['labels_sha256'],
                                 future_labels.config_digest(model.y.astype(int).tolist()))
            cache = folder / 'events'
            spec = {'inputs': inputs, 'features': {'columns': ['event_index']}}
            def extract(g):
                return np.ones((len(g.queries), 4))
            write_cache(cache, spec, groups, extract)
            EventCache(cache, inputs, groups)
            for wrong in (original, {**inputs, 'observation': 59}, {**inputs, 'rule': 'obsolete'},
                          {**inputs, 'audit': {}}):
                with self.assertRaises(ValueError):
                    EventCache(cache, wrong, groups)
            with self.assertRaises(FileExistsError):
                write_cache(cache, spec, groups, extract)
            partial = folder / 'partial'
            def interrupt(g):
                if g != groups[0]:
                    raise InterruptedError
                return extract(g)
            with self.assertRaises(InterruptedError):
                write_cache(partial, spec, groups, interrupt)
            with self.assertRaisesRegex(ValueError, 'Different input'):
                write_cache(partial, {'inputs': original}, baseline, extract)
            receipt = partial / (groups[0].name + '.json')
            record = json.loads(receipt.read_text())
            record['references'] = 'wrong'
            receipt.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, 'fingerprint'):
                write_cache(partial, spec, groups, extract)
            self.assertFalse((partial / 'manifest.json').exists())

    def test_prefix_edges_ties_and_repeated_users(self):
        x = prefix_structure([0, 1, 1, 3], [1, 2, 1, 3], [[0, 0, 2], [1, 2, 3]])
        np.testing.assert_allclose(x[2], [1, 1, 0, 2, 2, 2/3])
        np.testing.assert_allclose(x[3], [2, 2, 0, 1, 2, .75])
        np.testing.assert_equal(x[:2], prefix_structure([0, 1], [1, 2], [[0], [1]]))
        np.testing.assert_equal(x[:1], prefix_structure([0], [1], [[0], [0]]))
        for edges in ([[1], [0]], [[0, 0], [1, 1]], [[0], [0]]):
            with self.assertRaises(ValueError):
                prefix_structure([0, 1], [1, 2], edges)

    def test_image_pooling_excludes_padding(self):
        images = np.zeros((2, 3, 512))
        images[0, :, :] = np.array([1, 1000, 3])[:, None]
        _, pooled, counts = content([None] * 5 + [np.zeros((2, 768)), images, None, None,
                                                    [[1, 0, 1], [0, 0, 0]]])
        np.testing.assert_equal(counts, [2, 0])
        np.testing.assert_equal(pooled[0], 2.)
        np.testing.assert_equal(pooled[1], 0.)

    def test_oof_and_sampling(self):
        rows = {s: {s + str(i): follower(s + str(i)) for i in range(10)} for s in SPLITS}
        task = future_labels.make_config(60, 120, 8)
        groups, info = contexts(rows, task, 100, 7)
        shuffled = {s: dict(reversed(list(values.items()))) for s, values in rows.items()}
        self.assertEqual((groups, info), contexts(shuffled, future_labels.make_config(60, 120, 7),
                                                  100, 7))
        self.assertEqual(info['counts']['train']['retained'], [30, 10, 0, 0, 0, 0])
        self.assertEqual(info['counts']['train']['full'][-1], 10)
        row = follower('x')
        row['observed_positions_seconds'][-1] = (4, 60.)
        self.assertEqual([x[2] for x in retained(row, 60, 100)], [0, 0, 0, 1, 5])
        self.assertEqual(sum(len(g.queries) for g in groups), 120)
        for g in groups:
            ids = {k[0] for k in g.references}
            self.assertEqual(len(ids), len(g.references))
            self.assertEqual(len(ids), 8 if g.split == 'train' else 10)
            self.assertTrue(ids <= rows['train'].keys())
            self.assertFalse(ids.intersection(k[0] for k in g.queries))
            self.assertTrue(all((p <= 2) == (g.stage == 0) for _, p in g.references))
            labels = {cid: i for i, cid in enumerate(rows['train'])}
            tables = {'train': {key: np.ones(5) for key in g.references}}
            before = offline.fit_context(g, tables, labels, FakeRegressor)
            labels[g.queries[0][0]] = 10000
            self.assertEqual(before.mean, offline.fit_context(g, tables, labels, FakeRegressor).mean)
        with self.assertRaisesRegex(ValueError, 'constant'):
            offline.fit_context(g, tables, dict.fromkeys(labels, 1), FakeRegressor)

    def test_history_cap_after_fold_exclusion_and_before_fitting(self):
        # 12,501 roots give one fold exactly 10,000 candidates and four with 10,001.
        def root(cid):
            return {'raw_cascade_id': cid, 'event_counts': [1, 0, 0, 0, 0, 0],
                    'observed_positions_seconds': [(0, 0.)]}

        rows = {'train': {str(i): root(str(i)) for i in range(12_501)},
                'valid': {'v': root('v')}, 'test': {'t': root('t')}}
        task = future_labels.make_config(60, 120, 8)
        groups, info = contexts(rows, task, 100, 7)
        self.assertEqual(info['history_limit'], 10_000)
        self.assertEqual(len(groups), 7)
        self.assertEqual(sum(len(g.queries) for g in groups), 12_503)
        self.assertEqual(len(info['representatives'][0]), 12_501)
        for group in groups:
            eligible = sorted((cid, 0) for cid, f in info['folds'].items() if f != group.fold)
            selected = group.references
            self.assertEqual(len(selected), 10_000)
            self.assertEqual(len(set(selected)), 10_000)
            self.assertTrue(set(selected).issubset(eligible))
            if len(eligible) == 10_000:
                self.assertEqual(selected, eligible)
            self.assertEqual(info['histories'][group.name], {
                'eligible': len(eligible), 'selected': 10_000,
                'sha256': future_labels.config_digest(selected)})
        evaluation = [g.references for g in groups if g.split != 'train']
        self.assertEqual(evaluation[0], evaluation[1])
        self.assertNotEqual(evaluation[0], info['representatives'][0][:10_000])
        rows['train'] = dict(reversed(list(rows['train'].items())))
        self.assertEqual((groups, info), contexts(rows, future_labels.make_config(60, 120, 7), 100, 7))
        other, _ = contexts(rows, task, 100, 8)
        self.assertNotEqual(evaluation[0], next(g.references for g in other if g.split == 'valid'))

        rows['train'] = {str(i): root(str(i)) for i in range(9999)}
        below, _ = contexts(rows, task, 100, 7)
        self.assertEqual(len(next(g.references for g in below if g.split == 'valid')), 9999)

    def test_image_pca_and_raw_positions(self):
        from data_processing.tabpfn_events import event_table, fit_content
        images = np.zeros((3, 2, 512))
        images[1, 0] = 3
        images[2, :] = 9999
        item = [np.zeros((3, 40)), np.zeros((3, 40)),
                SimpleNamespace(edge_index=np.array([[0, 1], [1, 2]])), None,
                np.array([[7, 0, 1, 1]] * 3), np.zeros((3, 768)), images,
                None, None, np.array([[1, 0], [1, 0], [0, 0]])]
        row = {'raw_cascade_id': 'raw', 'event_counts': [2, 1, 0, 0, 0, 0],
               'observed_positions_seconds': [(0, 0.), (2, 10.), (5, 15.)]}
        pca = fit_content([item])
        self.assertEqual(pca['image']['n'], 2)
        self.assertEqual(pca['image']['rank'], 1)
        np.testing.assert_allclose(pca['image']['mean'], 1.5)
        names, table, missing = event_table([item], [row], 60, 100, pca)
        self.assertEqual(list(table), [('raw', 0), ('raw', 2), ('raw', 5)])
        x = table['raw', 5]
        self.assertEqual(x[names.index('event_index')], 3)
        self.assertEqual(x[names.index('depth')], 2)
        self.assertTrue(np.isnan(x[names.index('image_pc0')]))
        self.assertAlmostEqual(missing[names.index('image_pc0')], 1/3)
        self.assertEqual(x[names.index('image_available')], 0)
        self.assertEqual(x[names.index('log_count1')], 0)
        self.assertNotIn('user_id', names)

    def test_embedding_shape_and_legacy_defaults(self):
        for shape in ((1, 1, 12), (1, 12), (12,)):
            self.assertEqual(offline.embedding_matrix(np.zeros(shape), 1).shape, (1, 12))
        for x in (np.zeros((2, 3, 4)), np.zeros(3), np.zeros((3, 1)), np.full((3, 2), np.nan)):
            with self.assertRaises(ValueError):
                offline.embedding_matrix(x, 3)
        task = future_labels.make_config()
        config = model_config('variational', task)
        legacy = {k: v for k, v in config.items() if k not in ('event_encoder', 'tabpfn_dim')}
        self.assertEqual(normalize_model_config(legacy), config)
        for encoder, dim in [('supergat', 7), ('tabpfn', None), ('tabpfn', True), ('tabpfn', 1)]:
            with self.assertRaises(ValueError):
                model_config('variational', task, event_encoder=encoder, tabpfn_dim=dim,
                             fusion='observed-follower')

    def test_probe_rejects_batch_dependent_embeddings(self):
        class BatchDependent(FakeRegressor):
            def get_embeddings(self, x, data_source):
                return super().get_embeddings(x, data_source) + len(x) * 0.005

        group = SimpleNamespace(name='valid_f-1_b0', split='valid',
                                queries=[('v', 0), ('v', 1)], references=[('a', 0), ('b', 0)])
        tables = {'valid': {key: np.arange(5) for key in group.queries},
                  'train': {key: np.arange(5) for key in group.references}}
        with redirect_stdout(io.StringIO()), self.assertRaises(AssertionError):
            offline.probe(group, tables, {'a': 1, 'b': 2}, BatchDependent, 2)

    def test_partial_cache_resume_and_rejection(self):
        rows = {s: {s: follower(s)} for s in SPLITS}
        groups, _ = contexts(rows, future_labels.make_config(60, 120), 100, 7)
        expected = {'observation': 60, 'max_seq': 100}
        calls = []

        def extract(g):
            calls.append(g.name)
            if len(calls) == 2:
                raise InterruptedError
            return [[pos, 1] for _, pos in g.queries]

        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            folder = Path(tmp)
            with self.assertRaises(InterruptedError):
                write_cache(folder, {'inputs': expected}, groups, extract)
            self.assertFalse((folder / 'manifest.json').exists())
            with self.assertRaisesRegex(ValueError, 'Incomplete'):
                EventCache(folder, expected, groups)
            with self.assertRaises(ValueError):
                write_cache(folder, {'inputs': {}}, groups, extract)
            write_cache(folder, {'inputs': expected}, groups, extract)
            self.assertEqual(calls.count(groups[0].name), 1)
            cache = EventCache(folder, expected, groups)
            result = cache.for_split('train', [follower('train')])
            np.testing.assert_equal(result[0][:, 0], [0, 1, 2, 3])
            with self.assertRaises(ValueError):
                cache.for_split('train', [follower('valid')])
            with self.assertRaises(ValueError):
                cache.for_split('train', [follower('train'), follower('train')])
            shifted = follower('train')
            shifted['observed_positions_seconds'][3] = (4, 11.)
            with self.assertRaises(ValueError):
                cache.for_split('train', [shifted])
            with self.assertRaises(ValueError):
                EventCache(folder, {**expected, 'observation': 55}, groups)
            with (folder / (groups[0].name + '.npz')).open('ab') as f:
                f.write(b'corrupt')
            with self.assertRaisesRegex(ValueError, 'fingerprint'):
                EventCache(folder, expected, groups)


def synthetic_files(folder):
    def dump(name, data):
        (folder / name).write_bytes(pickle.dumps(data))

    ids = {'train': range(1, 7), 'valid': range(7, 9), 'test': range(9, 11)}
    cascades, mapping = {}, {}
    centers = {}
    for split, numbers in ids.items():
        parts = [[] for _ in range(9)] + [1, 1, []]
        centers[split] = {}
        for number in reversed(numbers):
            cid = str(number)
            centers[split][cid] = [float(number)] * 8
            times = [0, 10] if number % 2 else [0]
            mapping[cid] = [number, number, split]
            cascades[cid] = [[cid, 'user', '', 'root', [], []]] + [
                [cid, 'user', cid + '_' + str(i), 'user', t, '', [], []]
                for i, t in enumerate(times[1:] + [65] * number)]
            n = len(times)
            offsets = [[number / 20.] * 40] * n
            parts[0].append(offsets)
            parts[1].append(offsets)
            parts[2].append(SimpleNamespace(edge_index=np.array([[0], [n-1]])))
            parts[3].append([x / 60 for x in times])
            parts[4].append([[0, 10, 1, 0]] * n)
            parts[5].append([[[number / 20.] * 768]] * n)
            parts[6].append([[[[0.] * 512]]] * n)
            parts[7].append(number)
            parts[8].append(number)
            parts[11].append([[0]] * n)
        dump(f'{split}_t60_s100.pkl', tuple(parts))
    raw = (cascades, {'user': 0}, {'user': [0, 10, 1]})
    dump('raw.pkl', raw)
    source = future_labels.file_source(folder / 'raw.pkl')
    dump('global.pkl', ([], {}, mapping, 1))
    followers = follower_bins.prepare_records(raw, 60, user_schema='weibo')
    dump('follower.pkl', dict(followers, source=source))
    targets = future_labels.prepare_records(cascades, source, 60, 120, 8)
    dump('target.pkl', targets)
    dump('k7.pkl', future_labels.prepare_records(cascades, source, 60, 120, 7))
    from data_processing.retrieval_center import SCHEMA
    from data_processing.tabpfn_cache import fingerprint
    identity = {'raw_sha256': source['sha256'], 'raw_bytes': source['bytes'],
                'global': fingerprint(folder / 'global.pkl'), 'target': fingerprint(folder / 'target.pkl')}
    (folder / 'centers.json').write_text(json.dumps({
        'schema': SCHEMA, 'data_identity': identity, 'task_config': targets['config'],
        'top_k': 30, 'splits': centers}), encoding='utf-8')


def run(entry, flags):
    with patch.object(sys, 'argv', [entry.__file__, *map(str, flags)]), redirect_stdout(io.StringIO()):
        entry.main()


class LocalPipelineTests(unittest.TestCase):
    def test_synthetic_extraction_training_resume_and_prior(self):
        self.pipeline('g3')

    def test_ablation_training_resume_and_prior(self):
        self.pipeline(VARIANT)

    def pipeline(self, variant):
        ablated = variant == VARIANT
        regressor = RecordingRegressor if ablated else FakeRegressor
        dim = 192 if ablated else 6
        import torch
        from tools import train_trends, compare_prior_inference
        from data_processing.tabpfn_cache import fingerprint, input_paths, load_events
        from training.engine import build_model, dataset, initialize_on_training, loader, prepare_inputs
        with tempfile.TemporaryDirectory(dir=ROOT / 'data') as tmp:
            folder = Path(tmp)
            synthetic_files(folder)
            base = ['--graph-data', folder.name, '--global-cache', folder / 'global.pkl',
                    '--target-cache', folder / 'target.pkl', '--follower-cache', folder / 'follower.pkl']
            if ablated:
                base.extend(['--tabpfn-variant', variant])
            cache = folder / 'events'
            run(offline, base)
            with patch.dict(sys.modules, tabpfn=SimpleNamespace(TabPFNRegressor=regressor)), \
                    patch.object(FakeRegressor, '__init__', return_value=None) as init, \
                    patch.object(offline, 'version', return_value='synthetic'):
                run(offline, [*base, '--mode', 'extract', '--weights', folder / 'raw.pkl', '--output', cache])
            self.assertTrue(init.called)
            for call in init.call_args_list:
                self.assertEqual(call.kwargs['inference_precision'], torch.float32)
            manifest = json.loads((cache / 'manifest.json').read_text(encoding='utf-8'))
            self.assertEqual(manifest['spec']['inference_precision'], 'float32')
            args = SimpleNamespace(graph_data=folder.name, max_seq=100, follower_cache=folder / 'follower.pkl',
                                   global_cache=folder / 'global.pkl', target_cache=folder / 'k7.pkl',
                                   event_encoder='tabpfn', tabpfn_cache=cache)
            index = future_labels.FutureLabelIndex(pickle.loads(args.target_cache.read_bytes()))
            identity = {k: fingerprint(v) for k, v in input_paths(args, index.config).items()}
            if ablated:
                with self.assertRaisesRegex(ValueError, 'variant'):
                    load_events(args, index, identity, 7)
                args.tabpfn_variant = variant
            events = load_events(args, index, identity, 7)
            self.assertEqual(events.dim, dim)
            if ablated:
                self.assertEqual(events.identity['variant'], variant)
                self.assertEqual(events.identity['rule'], RULE)
            else:
                self.assertNotIn('variant', events.identity)
                self.assertNotIn('variant', manifest['spec']['inputs'])
            with self.assertRaises(ValueError):
                load_events(args, index, identity, 9)
            ds = dataset(args, index.config, 'train', events=events)
            model = build_model('variational', index.config, 'cpu', fusion='observed-follower',
                                event_encoder='tabpfn', tabpfn_dim=events.dim)
            initialize_on_training(model, 'variational', ds, 'cpu')
            model.eval()
            inputs = prepare_inputs(next(iter(loader(ds, 2))), 'variational', 'cpu')
            self.assertNotIn('cascade_label_data', inputs)
            self.assertIsNone(inputs['cascade_pyG_data'])
            self.assertIsNone(model.encoder.backbone.tweet_gnn)
            with torch.no_grad():
                kwargs = dict(inputs, noise=torch.zeros(2, 64))
                out = model(**kwargs)
                self.assertEqual(out['spatial_events'].shape, (2, 2, 100))
                self.assertEqual(out['graph_z'].shape, (2, 40))
                inputs['event_embeddings'][~inputs['mask'].bool()] = 1e6
                torch.testing.assert_close(model(**kwargs)['popularity'], out['popularity'])
            live = [*base, '--event-encoder', 'tabpfn', '--tabpfn-cache', cache, '--device', 'cpu',
                    '--retrieval-center-cache', folder / 'centers.json']
            train = [*live, '--batch-size', 6, '--fusion', 'observed-follower', '--tpp-beta', .13]
            active = folder / 'run'
            run(train_trends, [*train, '--epochs', 1, '--output', active])
            run(train_trends, [*train, '--epochs', 2, '--resume', active / 'last.pth'])
            run(train_trends, [*train, '--epochs', 2, '--output', folder / 'continuous'])
            last = torch.load(active / 'last.pth', map_location='cpu', weights_only=True)
            full = torch.load(folder / 'continuous' / 'last.pth', map_location='cpu', weights_only=True)
            for name, value in last['state_dict'].items():
                torch.testing.assert_close(value, full['state_dict'][name], atol=0, rtol=0)
            self.assertEqual(last['model_config']['tabpfn_dim'], dim)
            self.assertEqual(last['data_identity']['tabpfn_events'], events.identity)
            trained = build_model('variational', last['task_config'], 'cpu', fusion='observed-follower',
                                  event_encoder='tabpfn', tabpfn_dim=dim, retrieval_center_enabled=True)
            trained.load_state_dict(last['state_dict'], strict=True)
            parameters = dict(trained.named_parameters())
            optimizer = torch.optim.AdamW(trained.parameters())
            optimizer.load_state_dict(last['optimizer_state_dict'])
            for prefix in ('encoder.backbone.event_projection.', 'encoder.backbone.gg.',
                           'encoder.backbone.text_mlp2.', 'encoder.backbone.user_extract2.',
                           'encoder.backbone.temporal_model.', 'encoder.fusion.follower.',
                           'encoder.fusion.gate.', 'head.', 'retrieval_projection.'):
                moments = [optimizer.state[param]['exp_avg'] for name, param in parameters.items()
                           if name.startswith(prefix) and param in optimizer.state]
                self.assertTrue(any(float(m.abs().sum()) > 0 for m in moments), prefix)
            prior = ['--strategy', 'fixed_single', '--checkpoint', active / 'best.pth']
            run(compare_prior_inference, [*live, *prior, '--output', folder / 'eval'])
            report = json.loads((folder / 'eval' / 'report.json').read_text(encoding='utf-8'))
            self.assertTrue(report['baseline_check']['passed'])
            self.assertEqual(report['data_identity_checked']['tabpfn_events'], events.identity)
            if ablated:
                base = base[:-2]  # Exercise the unmodified default supergat path below.
            with self.assertRaisesRegex(ValueError, 'Checkpoint encoder'):
                run(compare_prior_inference, [*base, *prior, '--device', 'cpu', '--output', folder / 'wrong',
                                              '--retrieval-center-cache', folder / 'centers.json'])


if __name__ == '__main__':
    unittest.main()
