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

    def test_formal_cpu_train_resume_and_prior_with_fixed_content(self):
        from training.content_experiment import GROUP

        self._formal_cpu_compare(image_enabled=True)
        if GROUP == '07':
            self._formal_cpu_compare(image_enabled=False)

    def test_qwen_last_valid_token_prefix_normalization(self):
        import torch
        from tools.prepare_content_features import text_embeddings

        mask = torch.tensor([[0, 1, 1], [1, 0, 0]])
        hidden = torch.zeros(2, 3, 2560)
        hidden[0, 2, :2] = torch.tensor([3., 4.])
        hidden[1, 0, :2] = torch.tensor([0., 7.])
        hidden[:, :, 768:] = 1000
        vectors = text_embeddings(hidden, mask)
        self.assertEqual(vectors.shape, (2, 768))
        torch.testing.assert_close(vectors[:, :2], torch.tensor([[.6, .8], [0., 1.]]))
        self.assertEqual(vectors[:, 2:].count_nonzero().item(), 0)

    def _formal_cpu_compare(self, *, image_enabled):
        import numpy as np
        import torch
        from PIL import Image
        from torch_geometric.data import Data
        from data_processing.content_features import ContentFeatures, DIM, ENCODERS
        from data_processing.follower_bins import prepare_records as prepare_followers
        from data_processing.image_preprocessing import start_image_preprocessing, finish_image_preprocessing
        from tools import compare_prior_inference, prepare_content_features, train_trends
        from training.content_experiment import COMBINATIONS, GROUP
        from training.engine import build_model, dataset, loader, seed_all

        def run(entry, args):
            with patch.object(sys, 'argv', [entry.__file__, *map(str, args)]), redirect_stdout(io.StringIO()):
                entry.main()

        with tempfile.TemporaryDirectory(dir=ROOT / 'data', prefix='content_compare_') as folder:
            data = Path(folder)
            raw_path = data / 'datasets.pkl'
            global_path = data / 'global_3600.pkl'
            follower_path = data / 'follower_to3600_l6_v1.pkl'
            target_path = data / 'future_to3600_tp259200_k7_v1.pkl'
            ids = {'train': ['1', '2', '3', '4'], 'valid': ['5', '6'], 'test': ['7', '8']}
            all_ids = [cid for split in SPLITS for cid in ids[split]]
            raw_cascades = {}
            for cid in all_ids:
                odd = int(cid) % 2
                urls = [f'https://fixture.test/{cid}/{slot}' for slot in range(3)] if image_enabled and odd else []
                raw_cascades[cid] = [[cid, '101', '', 'Root', urls, []]]
                raw_cascades[cid].append([cid, '101', str(100 + int(cid)), '101', 500, ' ', [], []])
                if odd:
                    raw_cascades[cid].append([cid, '101', str(300 + int(cid)), '101', 1000, None, [], []])
                raw_cascades[cid].append([cid, '101', str(200 + int(cid)), '101', 7200, 'FUTURE', [], []])
                if urls:
                    gallery = data / 'photos' / cid
                    gallery.mkdir(parents=True)
                    for slot, color in ((0, 30), (2, 90)):
                        with Image.new('RGB', (4, 4), (color, 0, 0)) as image:
                            image.save(gallery / f'{slot}.png')
            raw = (raw_cascades, {'101': 0}, {'101': [0, 10, 1]})
            dump(raw_path, raw)
            source = file_source(raw_path)
            followers = prepare_followers(raw, 3600, user_schema='weibo')
            followers['source'] = source
            dump(follower_path, followers)
            dump(target_path, prepare_records(raw_cascades, source, 3600, 259200, 7))
            dump(global_path, ([], {}, {cid: [int(cid), 1, split] for split in SPLITS for cid in ids[split]}, 1))
            capacity = 3 if image_enabled else 1
            for split, stem in SPLIT_FILES.items():
                reverse = list(reversed(ids[split]))
                dump(data / f'{stem}_3600.pkl',
                     [{'cascade_id': cid, 'events': raw_cascades[cid][:-1], 'label': 1} for cid in reverse])
                dump(data / f'{stem}_t3600_center7_top30_maxseq100.pkl',
                     np.array([[float(cid)] * 7 for cid in reverse], dtype=np.float64))
                parts = [[] for _ in range(9)] + [capacity, 1, []]
                for cid in ids[split]:
                    odd = int(cid) % 2
                    times = [0., 500. / 3600, 1000. / 3600] if odd else [0., 500. / 3600]
                    n = len(times)
                    graph_mask = [[1, 0, 1] if odd and image_enabled else [0] * capacity]
                    graph_mask += [[0] * capacity] * (n - 1)
                    offsets = [[float(cid) / 100.] * 40] * n
                    parts[0].append(offsets)
                    parts[1].append(offsets)
                    edges = torch.tensor([list(range(n - 1)), list(range(1, n))], dtype=torch.long)
                    parts[2].append(Data(edge_index=edges))
                    parts[3].append(times)
                    parts[4].append([[0, 10, 1, 0]] * n)
                    parts[5].append([[[.125] * 768]] * n)
                    parts[6].append([[[[.0625 if present else 0.] * 512] for present in mask]
                                     for mask in graph_mask])
                    parts[7].append(int(cid))
                    parts[8].append(1)
                    parts[11].append(graph_mask)
                dump(data / f'{split}_t3600_s100.pkl', tuple(parts))

            payload = import_centers(data, target_path, global_path)
            center_path = data / 'center.json'
            write_output(center_path, payload)
            task = payload['task_config']
            image_mode = 'enabled' if image_enabled else 'disabled'
            finish_image_preprocessing(data, start_image_preprocessing(data, image_mode, 3600, 259200, 100))
            baseline = prepare_content_features.baseline_identity(data, global_path, target_path, 100)

            def text_encode(texts):
                self.assertTrue(all(text in ('Root', ' ') for text in texts))
                return np.stack([np.full(DIM, .25 if text == 'Root' else .375, dtype=np.float32)
                                 for text in texts])

            def image_encode(paths):
                values = []
                for image_path in paths:
                    with Image.open(image_path) as image:
                        values.append(np.full(DIM, image.getpixel((0, 0))[0] / 100, dtype=np.float32))
                return np.stack(values)

            asset_args, caches = [], {}
            for kind in COMBINATIONS[GROUP]:
                path = data / f'{kind}_overlay'
                model_id, pooling = ENCODERS[kind]
                encoder = {'model_id': model_id, 'pooling': pooling, 'frozen': True, 'revision': 'a' * 40}
                args = SimpleNamespace(output=path, kind=kind, graph_dir=data, raw=raw_path,
                    global_cache=global_path, max_seq=100, dataset='twitter' if image_enabled else 'weibo',
                    photos=None, batch_size=2)
                prepare_content_features.prepare_overlay(
                    args, image_encode if kind == 'image' else text_encode, encoder, baseline)
                run(prepare_content_features, ['--kind', kind, '--graph-dir', data, '--global-cache', global_path,
                    '--target-cache', target_path, '--revision', 'a' * 40, '--verify-cache', path])
                caches[kind] = ContentFeatures(path, kind, task, image_mode, 100, baseline[3])
                asset_args.extend([f'--{kind}-feature-cache', path])

            args = SimpleNamespace(graph_data=data.name, follower_cache=follower_path, global_cache=global_path,
                                   target_cache=target_path, max_seq=100, image_mode=image_mode, feature_caches=caches)
            ds = dataset(args, task, 'valid', retrieval_centers=payload['splits'])
            self.assertEqual(ds[0][3], [5.] * 7)
            batch = next(iter(loader(ds, 2)))['model_inputs']
            mask = batch['mask_image_data']
            self.assertEqual(mask[0].tolist(), [[1, 0, 1], [0, 0, 0], [0, 0, 0]] if image_enabled else [[0], [0], [0]])
            image = batch['cascade_image_data']
            self.assertEqual(image.shape, (2, 3, capacity, 768 if 'image' in caches else 512))
            self.assertEqual(image[~mask.bool()].count_nonzero().item(), 0)
            if image_enabled:
                expected = [.3, .9] if 'image' in caches else [.0625, .0625]
                torch.testing.assert_close(image[0, 0, mask[0, 0].bool(), 0], torch.tensor(expected))
            text = batch['cascade_text_data']
            self.assertAlmostEqual(text[0, 0, 0].item(), .25 if 'text' in caches else .125)
            self.assertEqual(text[1, 2].count_nonzero().item(), 0)  # Event padding.
            if 'text' in caches:
                self.assertEqual(text[0, 1, 0].item(), .375)  # The raw whitespace is encoded.
                self.assertEqual(text[0, 2].count_nonzero().item(), 0)  # Null text on a real event.
            del ds, args, caches

            seed_all(7)
            baseline_model = build_model('variational', task, torch.device('cpu'), fusion='observed-follower',
                                         retrieval_center_enabled=True)
            seed_all(7)
            group_model = build_model('variational', task, torch.device('cpu'), fusion='observed-follower',
                                      retrieval_center_enabled=True, encoder_group=GROUP)
            for name, param in baseline_model.named_parameters():
                if 'image' in COMBINATIONS[GROUP] and '.image_mlp' in name:
                    continue
                torch.testing.assert_close(param, dict(group_model.named_parameters())[name], rtol=0, atol=0)

            live = ['--graph-data', data.name, '--follower-cache', follower_path, '--global-cache', global_path,
                    '--target-cache', target_path, '--future-bins', 7, '--batch-size', 2, '--device', 'cpu',
                    '--log-every', 0, '--retrieval-center-cache', center_path, *asset_args]
            flags = ['--fusion', 'observed-follower', '--tpp-beta', '.13']
            active = data / 'run'
            run(train_trends, [*live, *flags, '--epochs', 1, '--output', active])
            best = torch.load(active / 'best.pth', map_location='cpu', weights_only=True)
            self.assertEqual(best['model_config']['encoder_group'], GROUP)
            self.assertEqual(set(best['content_features']), set(COMBINATIONS[GROUP]))
            prior = ['--strategy', 'fixed_single', '--checkpoint', active / 'best.pth']
            run(compare_prior_inference, [*live, *prior, '--output', data / 'evaluation'])
            eval_report = json.loads((data / 'evaluation' / 'report.json').read_text(encoding='utf-8'))
            self.assertTrue(eval_report['baseline_check']['passed'])
            run(train_trends, [*live, *flags, '--resume', active / 'last.pth', '--epochs', 2])
            report = json.loads((active / 'report.json').read_text(encoding='utf-8'))
            self.assertEqual(report['completed_epochs'], 2)
            self.assertEqual(report['test']['cascades'], 2)
            shard = data / f'{COMBINATIONS[GROUP][0]}_overlay' / 'valid.npy'
            with shard.open('ab') as handle:
                handle.write(b'changed')
            with self.assertRaisesRegex(ValueError, 'shard fingerprint differs'):
                run(train_trends, [*live, *flags, '--resume', active / 'last.pth', '--epochs', 3])


if __name__ == '__main__':
    unittest.main()
