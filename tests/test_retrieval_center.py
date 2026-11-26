"""Cache, ranking, conditional projection and formal-entry smoke checks."""
import importlib.util
import json
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

from data_processing.future_labels import file_source, make_config, prepare_records
from data_processing.retrieval_center import (SCHEMA, SPLITS, TOP_K, check_checkpoint_center,
                                              load_retrieval_centers)
from tools.build_retrieval_center import mapped_cascades, observed_events, write_cache
from training.config import normalize_model_config


ROOT = Path(__file__).resolve().parents[1]
HAS_NEURAL = all(importlib.util.find_spec(name) is not None
                 for name in ('numpy', 'torch', 'torchdiffeq', 'torch_geometric', 'networkx'))


def source_identity(path):
    source = file_source(path)
    return {key: source[key] for key in ('sha256', 'bytes')}


def payload(task, ids, identity):
    return {'schema': SCHEMA, 'task_config': task, 'data_identity': identity,
            'retrieval_config': {'top_k': TOP_K},
            'splits': {split: {cid: [1.] * task['future_bins'] for cid in ids[split]} for split in SPLITS}}


class RetrievalCacheTests(unittest.TestCase):
    def test_validate_task_identity_vectors_duplicate_ids_and_checkpoint(self):
        task = make_config(future_bins=16)
        ids = {'train': ['0001'], 'valid': ['v'], 'test': ['t']}
        identity = {'raw_sha256': 'raw', 'raw_bytes': 4, 'global': {'sha256': 'g'}, 'target': {'sha256': 'f'}}
        with tempfile.TemporaryDirectory() as folder:
            cache = Path(folder) / 'center.json'
            value = payload(task, ids, identity)
            write_cache(cache, value)
            with self.assertRaises(FileExistsError):
                write_cache(cache, value)
            actual, fingerprint = load_retrieval_centers(cache, task, identity)
            self.assertEqual(actual['train']['0001'], [1.] * 16)
            self.assertEqual(fingerprint, source_identity(cache))
            with self.assertRaisesRegex(ValueError, 'task configuration'):
                load_retrieval_centers(cache, make_config(), identity)
            with self.assertRaisesRegex(ValueError, 'fingerprints'):
                load_retrieval_centers(cache, task, {**identity, 'raw_bytes': 5})
            cache.write_text(cache.read_text().replace('"0001":', '"0001":[],"0001":'))
            with self.assertRaisesRegex(ValueError, 'Duplicate'):
                load_retrieval_centers(cache, task, identity)
            value['splits']['train']['0001'] = [1.] * 15
            cache.write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError, 'Invalid retrieval center'):
                load_retrieval_centers(cache, task, identity)
        saved = {'retrieval_center': fingerprint}
        config = {'retrieval_center_enabled': True}
        check_checkpoint_center(config, saved, saved)
        with self.assertRaisesRegex(ValueError, 'retrieval setting'):
            check_checkpoint_center(config, saved, {})
        with self.assertRaisesRegex(ValueError, 'fingerprint'):
            check_checkpoint_center(config, saved, {'retrieval_center': {}})
        legacy = normalize_model_config({'fusion': 'observed-follower'})
        check_checkpoint_center(legacy, {}, {})
        with self.assertRaisesRegex(ValueError, 'retrieval setting'):
            check_checkpoint_center(legacy, {}, saved)

    def test_use_frozen_ids_and_include_full_observation_events(self):
        mapping = {str(i): [i, 0, 'train'] for i in range(TOP_K + 1)}
        mapping.update(v=[100, 0, 'valid'], t=[101, 0, 'test'])
        raw = dict.fromkeys([*reversed(mapping), 'not_in_window'])
        splits = mapped_cascades(raw, mapping)
        self.assertEqual(splits['train'], list(reversed(list(mapping)[:TOP_K + 1])))
        self.assertEqual(splits['valid'] + splits['test'], ['v', 't'])
        events = [['v', 'author', '', 'root', [], []]]
        events += [['v', 'author', f'e{i}', 'u', i, 'repost', [], []] for i in range(1, 104)]
        events += [['v', 'author', 'future', 'u', 105, 'private', [], []]]
        rows = observed_events(Path('.'), 'v', events, {'author': 0}, {'author': [0, 12, 3]},
                               103, dataset='weibo')
        self.assertEqual(len(rows), 104)
        self.assertEqual(rows[-1]['time'], 103)
        self.assertEqual(rows[-1]['profile'], ('unknown', 'unknown', 'unknown'))
        self.assertEqual(rows[0]['profile'], (12, 3, 0))


@unittest.skipUnless(HAS_NEURAL, 'requires NumPy, PyTorch, PyG, torchdiffeq and NetworkX')
class RetrievalModelTests(unittest.TestCase):
    def test_ranking_and_bin_aggregation(self):
        import numpy as np
        import torch
        from data_processing.retrieval_features import aggregate_center, rank_training_neighbors
        from tools.build_retrieval_center import prefix_graph

        device = torch.device('cpu')
        a = np.arange(31, dtype=np.float32)[:, None]
        b = np.column_stack((a[:, 0] * 10, a[:, 0] * 20))
        channels = tuple({'train': data, 'valid': data[:1].copy(), 'test': 1e8 * data[-1:]} for data in (a, b))
        ids, distance = rank_training_neighbors(channels, 'train', device, 7)
        self.assertFalse(np.any(ids == np.arange(31)[:, None]))
        self.assertEqual(ids[0, :2].tolist(), [1, 2])
        self.assertAlmostEqual(float(distance[0, 0]), 2 / float(a.var()), places=5)
        valid_ids, _ = rank_training_neighbors(channels, 'valid', device, 7)
        self.assertEqual(valid_ids[0].tolist(), list(range(30)))
        bins = np.array([[0, 3], [7, 0]])
        center, diagnostics = aggregate_center(bins, np.array([[0, 1]]), np.array([[0., np.log(3.)]]))
        np.testing.assert_allclose(center, [[.75, 1.5]])
        self.assertAlmostEqual(diagnostics['top1_weight_median'], .75)
        events = [{'post_id': 'r', 'parent_post_id': None, 'time': 0}]
        events += [{'post_id': str(i), 'parent_post_id': 'r', 'time': i} for i in range(1, 104)]
        self.assertEqual(len(prefix_graph('r', events)), 100)
        self.assertEqual(len(prefix_graph('r', events[:1]).edges), 0)

    def test_zero_projection_has_gradients_and_prior_ignores_query_targets(self):
        import torch
        from model.variational_popularity import VariationalPopularityModel
        from training.engine import prepare_inputs

        class Encoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.fusion = torch.nn.Module()
                self.fusion.observed = torch.nn.Linear(4, 64)

            def forward(self, features, **unused):
                self.test_inputs = unused
                return {'condition': self.fusion.observed(features)}

        device = torch.device('cpu')
        task = make_config(future_bins=16)
        models, states = [], []
        for enabled in (False, True):
            torch.manual_seed(7)
            model = VariationalPopularityModel(Encoder(), 16, task['tau_edges'], 1/8,
                                               latent_hidden=4, retrieval_center_enabled=enabled)
            # Match prior evaluation: disable curve attention dropout while keeping autograd.
            models.append(model.eval())
            states.append(torch.get_rng_state())
        plain, retrieval = models
        torch.testing.assert_close(states[0], states[1], rtol=0, atol=0)
        for name, value in plain.state_dict().items():
            torch.testing.assert_close(value, retrieval.state_dict()[name], rtol=0, atol=0)
        plain.head.record_finite_decreases = retrieval.head.record_finite_decreases = True
        batch = {'model_inputs': {'features': torch.ones(2, 4)}, 'target_config': task,
                 'fans_x': torch.zeros(2, 6, 3), 'fans_valid': torch.ones(2, 6, dtype=torch.bool),
                 'fans_observed': torch.zeros(2, dtype=torch.bool), 'retrieval_center': torch.ones(2, 16),
                 'follower_rows': [{'observed_positions_seconds': [(0, 0.)]}] * 2,
                 'targets': {'future_increment': torch.ones(2)}}
        noise = torch.zeros(2, 4)
        no_center = prepare_inputs({key: value for key, value in batch.items() if key != 'retrieval_center'},
                                   'variational', device)
        inputs = prepare_inputs(batch, 'variational', device)
        baseline = plain.predict(**no_center, noise=noise)
        initial = retrieval.predict(**inputs, noise=noise)
        for key in ('condition', 'prior_mu', 'popularity', 'log_cumulative'):
            torch.testing.assert_close(baseline[key], initial[key], rtol=0, atol=0)
        self.assertEqual(initial['log_cumulative'].shape, (2, 17))
        self.assertNotIn('retrieval_center', retrieval.encoder.test_inputs)
        optimizer = torch.optim.SGD(retrieval.retrieval_projection.parameters(), lr=.05)
        (initial['prior_mu'].sum() + initial['popularity'].sum()).backward()
        self.assertGreater(retrieval.retrieval_projection.weight.grad.abs().sum().item(), 0)
        optimizer.step()
        with torch.no_grad():
            updated = retrieval.predict(**inputs, noise=noise)
            changed_labels = {**batch, 'targets': {'future_increment': torch.full((2,), 1000.)}}
            repeated = retrieval.predict(**prepare_inputs(changed_labels, 'variational', device), noise=noise)
        for key in ('prior_mu', 'popularity'):
            self.assertFalse(torch.equal(initial[key], updated[key]))
            torch.testing.assert_close(updated[key], repeated[key], rtol=0, atol=0)

    def test_formal_cpu_train_evaluate_resume_and_legacy_checkpoint(self):
        import torch
        from torch_geometric.data import Data
        from data_processing.follower_bins import prepare_records as prepare_followers
        from training.engine import dataset, loader, prepare_inputs, build_model

        def execute(script, arguments, expected_error=None):
            result = subprocess.run([sys.executable, '-B', 'tools/' + script, *map(str, arguments)],
                                    cwd=ROOT, text=True, capture_output=True, timeout=180)
            if expected_error:
                self.assertNotEqual(result.returncode, 0, result.stdout)
                self.assertIn(expected_error, result.stderr)
            else:
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

        def dump(path, value):
            path.write_bytes(pickle.dumps(value, protocol=4))

        (ROOT / 'data').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / 'data', prefix='center_smoke_') as folder:
            data = Path(folder)
            raw_path, global_path, follower_path = (data / name for name in ('datasets.pkl', 'global.pkl', 'follower.pkl'))
            ids = {'train': ['1', '2', '3', '4'], 'valid': ['5', '6'], 'test': ['7', '8']}
            raw = ({cid: [[cid, 'u', '', 'root', [], []],
                          [cid, 'u', cid + 'a', 'u', 500, 'post', [], []],
                          [cid, 'u', cid + 'b', 'u', 3600, 'post', [], []]]
                    for split in SPLITS for cid in ids[split]}, {'u': 0}, {'u': [0, 10, 1]})
            dump(raw_path, raw)
            source = file_source(raw_path)
            followers = prepare_followers(raw, 1800, user_schema='weibo')
            followers['source'] = source
            dump(follower_path, followers)
            dump(global_path, ([], {}, {cid: [int(cid), 1, split] for split in SPLITS for cid in ids[split]}, 1))
            for split in SPLITS:
                parts = [[] for _ in range(9)] + [1, 1, []]
                for cid in ids[split]:
                    offsets = [[0.] * 40, [float(cid) / 100.] * 40]
                    parts[0].append(offsets)
                    parts[1].append(offsets)
                    parts[2].append(Data(edge_index=torch.tensor([[0], [1]], dtype=torch.long)))
                    parts[3].append([0., 500. / 1800])
                    parts[4].append([[0, 10, 1, 0]] * 2)
                    parts[5].append([[[0.] * 768]] * 2)
                    parts[6].append([[[[0.] * 512]]] * 2)
                    parts[7].append(int(cid))
                    parts[8].append(1)
                    parts[11].append([[0], [0]])
                dump(data / f'{split}_t1800_s100.pkl', tuple(parts))

            base = ['--graph-data', data.name, '--follower-cache', follower_path, '--global-cache', global_path,
                    '--batch-size', 2, '--device', 'cpu', '--log-every', 0]
            targets = {}
            for bins in (7, 16):
                target = data / f'future_to1800_tp86400_k{bins}_v1.pkl'
                dump(target, prepare_records(raw[0], source, 1800, 86400, bins))
                targets[bins] = target
            task = make_config(1800, 86400, 16)
            identity = {'raw_sha256': source['sha256'], 'raw_bytes': source['bytes'],
                        'global': source_identity(global_path), 'target': source_identity(targets[16])}
            center_path = data / 'center.json'
            value = payload(task, ids, identity)
            write_cache(center_path, value)
            common_train = ['--fusion', 'observed-follower', '--tpp-beta', '.13']
            eval_flags = ['--strategy', 'fixed_single']
            live_args = [*base, '--target-cache', targets[16], '--retrieval-center-cache', center_path]
            active = data / 'active'
            execute('train_trends.py', [*live_args, *common_train, '--future-bins', 16,
                                       '--epochs', 1, '--output', active])
            ds_args = SimpleNamespace(graph_data=data.name, follower_cache=follower_path,
                                      global_cache=global_path, target_cache=targets[16], max_seq=100)
            device = torch.device('cpu')
            ds = dataset(ds_args, task, 'valid', retrieval_centers=value['splits'])
            best = torch.load(active / 'best.pth', map_location=device, weights_only=True)
            model = build_model('variational', task, device, fusion='observed-follower', retrieval_center_enabled=True)
            model.load_state_dict(best['state_dict'])
            model.head.record_finite_decreases = True
            model.eval()
            with torch.no_grad():
                inputs = prepare_inputs(next(iter(loader(ds, 2))), 'variational', device)
                out = model.predict(**inputs, noise=torch.zeros(2, model.head.latent_hidden))
            self.assertEqual(out['log_cumulative'].shape, (2, 17))
            self.assertTrue(bool(model.retrieval_projection.weight.abs().sum() > 0))
            execute('compare_prior_inference.py', [*live_args, *eval_flags, '--checkpoint', active / 'best.pth',
                                                   '--output', data / 'active_eval'])
            execute('train_trends.py', [*live_args, *common_train, '--resume', active / 'last.pth', '--epochs', 2])
            self.assertEqual(json.loads((active / 'report.json').read_text())['completed_epochs'], 2)
            no_cache = [*base, '--target-cache', targets[16]]
            execute('compare_prior_inference.py', [*no_cache, *eval_flags, '--checkpoint', active / 'best.pth',
                                                   '--output', data / 'missing'], 'Checkpoint retrieval setting')
            execute('train_trends.py', [*no_cache, *common_train, '--resume', active / 'last.pth', '--epochs', 3],
                    'Checkpoint retrieval setting')
            execute('train_trends.py', [*no_cache, *common_train, '--future-bins', 0], 'target cache K=16')
            execute('train_trends.py', [*no_cache, *common_train, '--future-bins', 7], 'target cache K=16')
            changed = data / 'changed.json'
            changed.write_bytes(center_path.read_bytes() + b' ')
            execute('compare_prior_inference.py', [*no_cache, *eval_flags, '--checkpoint', active / 'best.pth',
                                                   '--retrieval-center-cache', changed, '--output', data / 'changed'],
                    'Checkpoint retrieval center fingerprint')
            value['data_identity'] = {**identity, 'raw_bytes': -1}
            wrong = data / 'wrong.json'
            write_cache(wrong, value)
            execute('train_trends.py', [*no_cache, *common_train, '--retrieval-center-cache', wrong],
                    'Retrieval center input fingerprints')
            value['data_identity'] = identity
            value['splits']['train'].pop('1')
            wrong_ids = data / 'wrong_ids.json'
            write_cache(wrong_ids, value)
            execute('train_trends.py', [*no_cache, *common_train, '--retrieval-center-cache', wrong_ids],
                    'Graph/retrieval split IDs differ')

            legacy_args = [*base, '--target-cache', targets[7]]
            legacy = data / 'legacy'
            execute('train_trends.py', [*legacy_args, *common_train, '--epochs', 1, '--output', legacy])
            for name in ('best.pth', 'last.pth'):
                checkpoint = legacy / name
                saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
                saved['model_config'].pop('retrieval_center_enabled')
                torch.save(saved, checkpoint)
            execute('compare_prior_inference.py', [*legacy_args, *eval_flags, '--checkpoint', legacy / 'best.pth',
                                                   '--output', data / 'legacy_eval'])
            execute('train_trends.py', [*no_cache, *common_train, '--resume', legacy / 'last.pth', '--epochs', 2],
                    'Resume model config differs')
            execute('train_trends.py', [*legacy_args, *common_train, '--resume', legacy / 'last.pth', '--epochs', 2])


if __name__ == '__main__':
    unittest.main()
