"""Check the offline center import and the normal train/evaluate/resume path."""
from contextlib import redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import pickle
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from data_processing.future_labels import file_source, make_config, prepare_records
from data_processing.retrieval_center import SCHEMA, SPLITS, TOP_K, check_checkpoint_center, load_retrieval_centers
from tools.import_retrieval_center import SPLIT_FILES, bind_center_ids, bind_center_rows, import_centers, write_output
from training.config import normalize_model_config


ROOT = Path(__file__).resolve().parents[1]
HAS_NEURAL = all(importlib.util.find_spec(name) is not None
                 for name in ('numpy', 'torch', 'torchdiffeq', 'torch_geometric'))


def dump(path, value):
    path.write_bytes(pickle.dumps(value, protocol=4))


class OfflineCenterTests(unittest.TestCase):
    def test_binds_file_ids_without_changing_their_order_or_precision(self):
        first, second = '1234567890123456780', '1234567890123456781'
        expected = {first, second}
        vectors = [[2.] * 16, [1.] * 16]
        self.assertEqual(bind_center_ids('train', [second, first], vectors, expected),
                         {second: vectors[0], first: vectors[1]})
        with self.assertRaisesRegex(ValueError, 'row counts'):
            bind_center_ids('train', [second, first], vectors[:1], expected)
        with self.assertRaisesRegex(ValueError, 'must be nonempty strings'):
            bind_center_ids('train', [int(second), first], vectors, expected)
        for invalid in ([second, second], [second, 'other']):
            with self.assertRaisesRegex(ValueError, 'query IDs differ'):
                bind_center_ids('train', invalid, vectors, expected)

    @unittest.skipUnless(importlib.util.find_spec('numpy'), 'requires NumPy')
    def test_imports_id_keyed_centers_without_observation_files(self):
        train_ids = ['1234567890123456780', '1234567890123456781']
        ids = {'train': train_ids, 'valid': ['v'], 'test': ['t']}
        with tempfile.TemporaryDirectory() as folder:
            data = Path(folder)
            target, global_cache = data / 'target.pkl', data / 'global.pkl'
            raw = {cid: [[cid, 'u', '', 'root', [], []]] for group in ids.values() for cid in group}
            source = {'sha256': '0' * 64, 'bytes': 1}
            dump(target, prepare_records(raw, source, 3600, 259200, 16))
            mapping = {cid: [cid, 0, split] for split, group in ids.items() for cid in group}
            dump(global_cache, ([], {}, mapping, 1))
            for split, stem in SPLIT_FILES.items():
                query_ids = list(reversed(ids[split]))
                vectors = [[float(i)] * 16 for i in range(len(query_ids))]
                dump(data / f'{stem}_t3600_center16_top30_maxseq100.pkl',
                     {'cascade_ids': query_ids, 'centers': vectors})
            payload = import_centers(data, target, global_cache)
            self.assertEqual(payload['splits']['train'], {train_ids[0]: [1.] * 16, train_ids[1]: [0.] * 16})
            self.assertTrue(all(set(source) == {'center'} for source in payload['sources'].values()))

    def test_binds_observation_order_to_exact_ids(self):
        first, second = '1234567890123456780', '1234567890123456781'
        label = {'observed_reposts': 0, 'future_increment': 2}
        index = {first: label, second: label}
        rows = [{'cascade_id': int(second), 'events': [{}], 'label': 2},
                {'cascade_id': first, 'events': [{}], 'label': 2}]
        first_vec, second_vec = [1.] * 7, [2.] * 7
        ids = {first, second}
        self.assertEqual(bind_center_rows('train', rows, [second_vec, first_vec], ids, index),
                         {first: first_vec, second: second_vec})
        with self.assertRaisesRegex(ValueError, 'row counts'):
            bind_center_rows('train', rows, [first_vec], ids, index)
        for invalid in ([rows[0], rows[0]], [rows[0], {**rows[1], 'cascade_id': 'other'}]):
            with self.assertRaisesRegex(ValueError, 'query IDs'):
                bind_center_rows('train', invalid, [first_vec, second_vec], ids, index)
        with self.assertRaisesRegex(ValueError, 'future total'):
            bind_center_rows('train', [rows[0], {**rows[1], 'label': 3}], [first_vec, second_vec], ids, index)

    def test_imports_current_center_rows_using_target_window_and_bins(self):
        ids = {'train': ['a', 'b'], 'valid': ['v'], 'test': ['t']}
        raw = {cid: [[cid, 'u', '', 'root', [], []]] for group in ids.values() for cid in group}
        source = {'sha256': '0' * 64, 'bytes': 1}
        mapping = {cid: [cid, 0, split] for split, group in ids.items() for cid in group}
        for dataset, observation, prediction, bins in (('weibo', 1800, 86400, 7),
                                                        ('twitter_A_images', 3600, 259200, 32)):
            with self.subTest(dataset=dataset), tempfile.TemporaryDirectory() as folder:
                data = Path(folder) / f'{dataset}_o{observation}_p{prediction}'
                data.mkdir()
                target, global_cache = data / 'target.pkl', data / 'global.pkl'
                dump(target, prepare_records(raw, source, observation, prediction, bins))
                dump(global_cache, ([], {}, mapping, 1))
                rows = {}
                for split, stem in SPLIT_FILES.items():
                    path = data / f'{stem}_t{observation}_center_k{bins}_top30.pkl'
                    rows[split] = [{'cascade_id': cid, 'center': [float(i)] * bins}
                                   for i, cid in enumerate(reversed(ids[split]))]
                    dump(path, rows[split])
                payload = import_centers(data, target, global_cache)
                self.assertEqual(payload['task_config'], make_config(observation, prediction, bins))
                self.assertEqual(payload['splits']['train'], {'b': [0.] * bins, 'a': [1.] * bins})
                self.assertTrue(all(set(source) == {'center'} for source in payload['sources'].values()))

                center_path = data / f'train_t{observation}_center_k{bins}_top30.pkl'
                dump(center_path, [rows['train'][0]] * 2)
                with self.assertRaisesRegex(ValueError, 'query IDs differ'):
                    import_centers(data, target, global_cache)
                rows['train'][0]['center'].pop()
                dump(center_path, rows['train'])
                with self.assertRaisesRegex(ValueError, 'Invalid retrieval center'):
                    import_centers(data, target, global_cache)

                (data / f'val_t{observation}_center_k{bins}_top30.pkl').unlink()
                with self.assertRaisesRegex(FileNotFoundError, 'incomplete center export.*val_'):
                    import_centers(data, target, global_cache)

    def test_cache_task_fingerprint_width_and_checkpoint(self):
        task = make_config(3600, 259200, 16)
        identity = {'raw_sha256': 'raw', 'raw_bytes': 1, 'global': {'sha256': 'g'}, 'target': {'sha256': 't'}}
        payload = {'schema': SCHEMA, 'task_config': task, 'top_k': TOP_K, 'data_identity': identity,
                   'splits': {split: {split: [1.] * 16} for split in SPLITS}}
        with tempfile.TemporaryDirectory() as folder:
            cache = Path(folder) / 'center.json'
            write_output(cache, payload)
            with self.assertRaises(FileExistsError):
                write_output(cache, payload)
            vectors, fingerprint = load_retrieval_centers(cache, task, identity)
            self.assertEqual(vectors['train']['train'], [1.] * 16)
            self.assertEqual(fingerprint['sha256'], file_source(cache)['sha256'])
            with self.assertRaisesRegex(ValueError, 'task configuration'):
                load_retrieval_centers(cache, make_config(10800, 259200, 16), identity)
            with self.assertRaisesRegex(ValueError, 'fingerprints'):
                load_retrieval_centers(cache, task, {**identity, 'raw_bytes': 5})
            missing_train = {split: payload['splits'][split] for split in ('valid', 'test')}
            cache.write_text(json.dumps({**payload, 'splits': missing_train}), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'requires train, valid and test'):
                load_retrieval_centers(cache, task, identity)
            for invalid in ([1.] * 7, [float('nan')] * 16):
                payload['splits']['train']['train'] = invalid
                cache.write_text(json.dumps(payload), encoding='utf-8')
                with self.assertRaisesRegex(ValueError, 'Invalid retrieval center'):
                    load_retrieval_centers(cache, task, identity)
        actual = {'retrieval_center': fingerprint}
        config = {'retrieval_center_enabled': True}
        check_checkpoint_center(config, actual, actual)
        with self.assertRaisesRegex(ValueError, 'retrieval setting'):
            check_checkpoint_center(config, actual, {})
        with self.assertRaisesRegex(ValueError, 'fingerprint'):
            check_checkpoint_center(config, actual, {'retrieval_center': {}})
        legacy = normalize_model_config({'fusion': 'observed-follower'})
        check_checkpoint_center(legacy, {}, {})
        with self.assertRaisesRegex(ValueError, 'retrieval setting'):
            check_checkpoint_center(legacy, {}, actual)


@unittest.skipUnless(HAS_NEURAL, 'requires NumPy, PyTorch, PyG and torchdiffeq')
class OfflineCenterModelTests(unittest.TestCase):
    def test_zero_initialization_and_prior_label_independence(self):
        import torch
        from model.variational_popularity import VariationalPopularityModel
        from training.engine import prepare_inputs

        class Encoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.fusion = torch.nn.Module()
                self.fusion.observed = torch.nn.Linear(4, 64)

            def forward(self, features, cascade_label_data, cascade_id_data, **observed):
                if 'retrieval_center' in observed:
                    raise AssertionError('Center must be consumed by the model after the encoder')
                return {'condition': self.fusion.observed(features)}

        task = make_config(3600, 259200, 16)
        models, rng_states = [], []
        for enabled in (False, True):
            torch.manual_seed(7)
            model = VariationalPopularityModel(Encoder(), 16, task['tau_edges'], 1 / 72,
                                               latent_hidden=4, retrieval_center_enabled=enabled)
            model.head.record_finite_decreases = True
            models.append(model.eval())  # Disable curve dropout while preserving autograd.
            rng_states.append(torch.get_rng_state())
        plain, retrieval = models
        torch.testing.assert_close(*rng_states, rtol=0, atol=0)
        batch = {'model_inputs': {'features': torch.ones(2, 4)}, 'target_config': task,
                 'fans_x': torch.zeros(2, 6, 3), 'fans_valid': torch.ones(2, 6, dtype=torch.bool),
                 'fans_observed': torch.zeros(2, dtype=torch.bool),
                 'follower_rows': [{'observed_positions_seconds': [(0, 0.)]}] * 2,
                 'targets': {'future_increment': torch.ones(2)}}
        device, noise = torch.device('cpu'), torch.zeros(2, 4)
        baseline = plain.predict(**prepare_inputs(batch, 'variational', device), noise=noise)
        batch['retrieval_center'] = torch.ones(2, 16)
        inputs = prepare_inputs(batch, 'variational', device)
        initial = retrieval.predict(**inputs, noise=noise)
        for key in ('condition', 'prior_mu', 'popularity', 'log_cumulative'):
            torch.testing.assert_close(baseline[key], initial[key], rtol=0, atol=0)
        self.assertEqual(initial['log_cumulative'].shape, (2, 17))
        optimizer = torch.optim.SGD(retrieval.retrieval_projection.parameters(), lr=.05)
        (initial['prior_mu'].sum() + initial['popularity'].sum()).backward()
        self.assertGreater(retrieval.retrieval_projection.weight.grad.abs().sum().item(), 0)
        optimizer.step()
        with torch.no_grad():
            updated = retrieval.predict(**inputs, noise=noise)
            batch['targets']['future_increment'].fill_(1000.)
            repeated = retrieval.predict(**prepare_inputs(batch, 'variational', device), noise=noise)
        for key in ('prior_mu', 'popularity'):
            self.assertFalse(torch.equal(initial[key], updated[key]))
            torch.testing.assert_close(updated[key], repeated[key], rtol=0, atol=0)

    def test_import_and_formal_cpu_train_eval_resume(self):
        import numpy as np
        import torch
        from torch_geometric.data import Data
        from data_processing.follower_bins import prepare_records as prepare_followers
        from tools import compare_prior_inference, train_trends
        from training.config import OBSERVED_ONLY_FUSION, ObjectiveWeights, model_config
        from training.engine import (build_model, dataset, fixed_prior_noise, initialize_on_training,
                                     loader, prepare_inputs, seed_all, train_forward)

        def run(entry, args):
            with patch.object(sys, 'argv', [entry.__file__, *map(str, args)]), redirect_stdout(io.StringIO()):
                entry.main()

        (ROOT / 'data').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / 'data', prefix='offline_center_smoke_') as folder:
            data = Path(folder)
            raw_path, global_path, follower_path, target_path = (data / name for name in
                ('datasets.pkl', 'global_3600.pkl', 'follower_to3600_l6_v1.pkl', 'future_to3600_tp259200_k7_v1.pkl'))
            ids = {'train': ['1', '2', '3', '4'], 'valid': ['5', '6'], 'test': ['7', '8']}
            raw = ({cid: [[cid, 'u', '', 'root', [], []],
                          [cid, 'u', cid + 'a', 'u', 500, 'post', [], []],
                          [cid, 'u', cid + 'b', 'u', 7200, 'post', [], []]]
                    for split in SPLITS for cid in ids[split]}, {'u': 0}, {'u': [0, 10, 1]})
            dump(raw_path, raw)
            source = file_source(raw_path)
            followers = prepare_followers(raw, 3600, user_schema='weibo')
            followers['source'] = source
            dump(follower_path, followers)
            dump(target_path, prepare_records(raw[0], source, 3600, 259200, 7))
            dump(global_path, ([], {}, {cid: [int(cid), 1, split] for split in SPLITS for cid in ids[split]}, 1))
            for split, stem in SPLIT_FILES.items():
                reverse = list(reversed(ids[split]))
                dump(data / f'{stem}_3600.pkl',
                     [{'cascade_id': cid, 'events': raw[0][cid][:2], 'label': 1} for cid in reverse])
                vectors = np.array([[float(cid)] * 7 for cid in reverse], dtype=np.float64)
                dump(data / f'{stem}_t3600_center7_top30_maxseq100.pkl', vectors)
                parts = [[] for _ in range(9)] + [1, 1, []]
                for cid in ids[split]:
                    offsets = [[0.] * 40, [float(cid) / 100.] * 40]
                    parts[0].append(offsets)
                    parts[1].append(offsets)
                    parts[2].append(Data(edge_index=torch.tensor([[0], [1]], dtype=torch.long)))
                    parts[3].append([0., 500. / 3600])
                    parts[4].append([[0, 10, 1, 0]] * 2)
                    parts[5].append([[[0.] * 768]] * 2)
                    parts[6].append([[[[0.] * 512]]] * 2)
                    parts[7].append(int(cid))
                    parts[8].append(1)
                    parts[11].append([[0], [0]])
                dump(data / f'{split}_t3600_s100.pkl', tuple(parts))

            payload = import_centers(data, target_path, global_path)
            center_path = data / 'center.json'
            write_output(center_path, payload)
            task = payload['task_config']
            args = SimpleNamespace(graph_data=data.name, follower_cache=follower_path, global_cache=global_path,
                                   target_cache=target_path, max_seq=100)
            ds = dataset(args, task, 'valid', retrieval_centers=payload['splits'])
            self.assertEqual(ds[0][3], [5.] * 7)  # Model cache order is reversed relative to the imported files.
            self.assertEqual(ds[1][3], [6.] * 7)

            device = torch.device('cpu')
            train_ds = dataset(args, task, 'train', retrieval_centers=payload['splits'])
            batch = next(iter(loader(train_ds, batch_size=2)))
            self.assertEqual(batch['raw_cascade_ids'], ids['train'][:2])
            inputs = prepare_inputs(batch, 'variational', device)
            full_fusion = 'observed-follower'
            seed_all(7)
            full = build_model('variational', task, device, fusion=full_fusion, retrieval_center_enabled=True)
            full_rng = torch.get_rng_state()
            seed_all(7)
            reduced = build_model('variational', task, device, fusion=OBSERVED_ONLY_FUSION,
                                  retrieval_center_enabled=True)
            torch.testing.assert_close(torch.get_rng_state(), full_rng, rtol=0, atol=0)
            full_params = dict(full.named_parameters())
            reduced_params = dict(reduced.named_parameters())
            self.assertTrue(any(name.startswith('encoder.fusion.follower.') for name in full_params))
            self.assertTrue(any(name.startswith('encoder.fusion.gate.') for name in full_params))
            removed = {name for name in full_params if name.startswith(('encoder.fusion.follower.', 'encoder.fusion.gate.'))}
            self.assertEqual(full_params.keys() - reduced_params.keys(), removed)
            self.assertEqual(reduced_params.keys() - full_params.keys(), set())
            for name, parameter in reduced_params.items():
                torch.testing.assert_close(parameter, full_params[name], rtol=0, atol=0)

            for model in (full, reduced):
                initialize_on_training(model, 'variational', train_ds, device)
                model.eval()
                model.head.record_finite_decreases = True
            noise = fixed_prior_noise(batch['raw_cascade_ids'], reduced.head.latent_hidden, 7, device)
            with torch.no_grad():
                full_out = full.predict(**inputs, noise=noise)
                prediction = reduced.predict(**inputs, noise=noise)
                expected = torch.nn.functional.gelu(full.encoder.fusion.observed(torch.cat(
                    (full_out['h_obs'], torch.log1p(full_out['interval_integrals'].clamp_min(0))), dim=-1)))
                torch.testing.assert_close(prediction['condition'], expected, rtol=0, atol=0)
                changed_fans = {**batch, 'fans_x': batch['fans_x'] + 100,
                                'fans_valid': ~batch['fans_valid'], 'fans_observed': ~batch['fans_observed']}
                changed_inputs = prepare_inputs(changed_fans, 'variational', device)
                for key in ('observed_curve', 'observed_valid', 'retrieval_center'):
                    torch.testing.assert_close(changed_inputs[key], inputs[key], rtol=0, atol=0)
                repeated = reduced.predict(**changed_inputs, noise=noise)
                for key in ('condition', 'popularity'):
                    torch.testing.assert_close(prediction[key], repeated[key], rtol=0, atol=0)
            for model in (full, reduced):
                with patch.object(model, 'variational_terms', wraps=model.variational_terms) as forward:
                    _, losses = train_forward(model, 'variational', batch, device, ObjectiveWeights(tpp_beta=.13),
                                              prior_noise=noise, posterior_noise=noise)
                for key in ('observed_curve', 'observed_valid', 'retrieval_center'):
                    torch.testing.assert_close(forward.call_args.kwargs[key], inputs[key], rtol=0, atol=0)
                torch.testing.assert_close(forward.call_args.kwargs['target_bins'], batch['targets']['future_bin_counts'])
                self.assertEqual(forward.call_args.kwargs['observed_reposts'].tolist(), [1, 1])
                self.assertEqual(losses['tpp_event_count'].item(), 4)
                self.assertTrue(all(torch.isfinite(value) for value in losses.values()))
                losses['objective'].backward()
                self.assertGreater(model.retrieval_projection.weight.grad.abs().sum().item(), 0)

            base = ['--graph-data', data.name, '--follower-cache', follower_path, '--global-cache', global_path,
                    '--target-cache', target_path, '--future-bins', 7, '--batch-size', 2, '--device', 'cpu',
                    '--log-every', 0]
            live = [*base, '--retrieval-center-cache', center_path]
            train_flags = ['--fusion', 'observed-follower', '--tpp-beta', '.13']
            active = data / 'run'
            run(train_trends, [*live, *train_flags, '--epochs', 1, '--output', active])
            best = torch.load(active / 'best.pth', map_location='cpu', weights_only=True)
            expected_config = model_config('variational', task, fusion=OBSERVED_ONLY_FUSION,
                                           retrieval_center_enabled=True)
            self.assertEqual(best['model_config'], expected_config)
            original = json.loads((active / 'run_config.json').read_text(encoding='utf-8'))
            self.assertEqual(original['model_config'], expected_config)
            self.assertEqual(original['data_identity'], best['data_identity'])
            self.assertGreater(best['state_dict']['retrieval_projection.weight'].abs().sum().item(), 0)
            prior = ['--strategy', 'fixed_single', '--checkpoint', active / 'best.pth']
            run(compare_prior_inference, [*live, *prior, '--output', data / 'evaluation'])
            prior_report = json.loads((data / 'evaluation' / 'report.json').read_text(encoding='utf-8'))
            self.assertEqual(prior_report['model_config'], expected_config)
            self.assertTrue(prior_report['baseline_check']['passed'])
            run(train_trends, [*live, '--tpp-beta', '.13', '--resume', active / 'last.pth', '--epochs', 2])
            report = json.loads((active / 'report.json').read_text(encoding='utf-8'))
            self.assertEqual(report['model_config'], expected_config)
            self.assertEqual(report['completed_epochs'], 2)
            self.assertEqual(report['test']['cascades'], 2)
            full_checkpoint = data / 'full.pth'
            torch.save({**best, 'model_config': model_config('variational', task, fusion=full_fusion,
                                                            retrieval_center_enabled=True),
                        'state_dict': full.state_dict()}, full_checkpoint)
            with self.assertRaisesRegex(ValueError, 'Resume model config differs'):
                run(train_trends, [*live, *train_flags, '--resume', full_checkpoint, '--epochs', 3])
            with self.assertRaisesRegex(ValueError, 'Checkpoint retrieval setting'):
                run(compare_prior_inference, [*base, *prior, '--output', data / 'missing'])
            changed = data / 'changed.json'
            changed.write_bytes(center_path.read_bytes() + b' ')
            with self.assertRaisesRegex(ValueError, 'Checkpoint retrieval center fingerprint'):
                run(compare_prior_inference, [*base, *prior, '--retrieval-center-cache', changed,
                                               '--output', data / 'changed'])


if __name__ == '__main__':
    unittest.main()
