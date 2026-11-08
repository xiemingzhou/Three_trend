"""Frozen feature, fold isolation, probe math and paired-statistic contracts."""
import ast
import importlib.util
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import extract_vnoip_probe_features as extract
from tools import fit_vnoip_feature_probes as fit


def arrays(n=12):
    rng = np.random.default_rng(7)
    result = {key: rng.normal(size=(n, *shape)).astype(np.float32) for key, shape in extract.SHAPES.items()}
    result.update(raw_cascade_id=np.asarray([str(i) for i in range(n)]),
                  target=np.arange(n, dtype=np.int64) % 8, observed_length=np.arange(n, dtype=np.int64))
    result['p_readout'] = np.arange(n, dtype=np.float32)
    result['q_readout'] = result['p_readout'].copy()
    for path in ('p', 'q'):
        result[path + '_scale'] = np.full((n, 64), .5, dtype=np.float32)
        result[path + '_summary'] = extract.latent_summary(result[path + '_mu'], result[path + '_scale'], result[path + '_h'])
    return result


class FeatureProbePureTests(unittest.TestCase):
    def test_exact_features_dimensions_columns_and_oracle_flags(self):
        a = arrays()
        extract.validate_arrays(a)
        specs = extract.feature_specs()
        self.assertEqual(len(specs), 15)
        for name, specification in specs.items():
            matrix = extract.feature_matrix(a, name)
            self.assertEqual(matrix.shape, (12, specification['dimension']))
            self.assertNotIn('target', specification['blocks'])
            self.assertEqual(specification['oracle'], not specification['deployment_eligible'])
        latent = extract.feature_matrix(a, 'p_latent_only')
        np.testing.assert_array_equal(latent[:, :64], a['p_mu'])
        np.testing.assert_array_equal(latent[:, 64:128], a['p_scale'])
        np.testing.assert_array_equal(latent[:, 128 + 3*64 + 17], a['p_h'][:, 3, 17])
        np.testing.assert_array_equal(extract.feature_matrix(a, 'c_p_raw')[:, :64], a['c'])
        self.assertEqual(specs['pq_all']['dimension'], 1312)
        self.assertEqual(sum(s['oracle'] for s in specs.values()), 7)

    def test_summary_first_is_to_not_initial_z_and_deltas(self):
        h = np.arange(2 * 8 * 64).reshape(2, 8, 64).astype(float)
        mu, scale = np.zeros((2, 64)), np.ones((2, 64))
        summary = extract.latent_summary(mu, scale, h)
        self.assertEqual(summary.shape, (2, 392))
        np.testing.assert_equal(summary[:, 128:192], h[:, 0])
        np.testing.assert_equal(summary[:, 320:384], h[:, -1] - h[:, 0])
        np.testing.assert_equal(summary[:, 384:], np.sqrt(np.sum(h*h, axis=-1)))

    def test_arrays_reject_wrong_ids_shapes_counts_and_summary(self):
        for edit in ('ids', 'shape', 'counts', 'summary'):
            a = arrays()
            if edit == 'ids': a['raw_cascade_id'][1] = a['raw_cascade_id'][0]
            if edit == 'shape': a['p_log'] = a['p_log'][:, :7]
            if edit == 'counts': a['target'] = a['target'].astype(float) + .2
            if edit == 'summary': a['p_summary'][0, 0] += 1
            with self.assertRaises(ValueError): extract.validate_arrays(a)

    def test_scaler_fold_only_and_exact_constant_column(self):
        x = np.array([[1., .1], [3., .1], [1000., .1]])
        mean, scale = fit.scaler_fit(x[:2])
        np.testing.assert_equal(mean, [2., .1])
        np.testing.assert_equal(scale, [1., 1.])
        np.testing.assert_equal(((x[:2] - mean) / scale)[:, 1], [0., 0.])
        self.assertEqual(((x[2:] - mean) / scale)[0, 0], 998.)

    def test_ridge_svd_matches_independent_normal_equation(self):
        rng = np.random.default_rng(1)
        x, y = rng.normal(size=(50, 5)) + 3, rng.normal(size=50) + 2
        alpha = .7
        actual = fit.ridge_fit(x, y, alpha)
        centered = x - x.mean(0)
        expected = np.linalg.solve(centered.T @ centered + alpha * np.eye(5), centered.T @ (y-y.mean()))
        np.testing.assert_allclose(actual['coef'], expected, atol=1e-12)
        self.assertAlmostEqual(float(actual['intercept']), float(y.mean() - x.mean(0) @ expected))
        with self.assertRaises(ValueError): fit.ridge_fit(x, y, 0)

    def test_constant_feature_and_intercept_do_not_create_gain(self):
        x = np.linspace(-1, 1, 60).reshape(-1, 1)
        y = 3 + x[:, 0]
        def predict(value):
            mean, scale = fit.scaler_fit(value)
            model = fit.ridge_fit((value-mean)/scale, y, 1)
            model.update(mean=mean, scale=scale)
            return fit.artifact_predict(model, value, 'raw')
        np.testing.assert_allclose(predict(x), predict(np.column_stack([x, np.full(len(x), .17)])), atol=1e-12)

    def test_known_conditional_signal_and_no_signal_control(self):
        rng = np.random.default_rng(3)
        c, z = rng.normal(size=(2, 300))
        y = np.maximum(8 + 2*c + 2*z, 0)
        def evaluate(x):
            mean, scale = fit.scaler_fit(x[:200])
            model = fit.ridge_fit((x[:200]-mean)/scale, y[:200], 1.)
            model.update(mean=mean, scale=scale)
            return fit.artifact_predict(model, x[200:], 'raw')
        p = evaluate(c[:, None])
        q = evaluate(np.column_stack([c, z]))
        draws = rng.integers(0, 100, size=(1000, 100))
        comparison = fit.paired_comparison(p, q, y[200:], draws)
        self.assertTrue(comparison['increment_supported'])
        self.assertGreater(comparison['ci95'][0], 0)
        same = fit.paired_comparison(p, p, y[200:], draws)
        self.assertEqual(same['ci95'], [0., 0.])
        self.assertFalse(same['increment_supported'])

    def test_inverse_targets_and_undefined_r2(self):
        np.testing.assert_equal(fit.inverse_target(np.array([-2, 0, 3]), 'raw'), [0, 0, 3])
        np.testing.assert_allclose(fit.inverse_target(np.array([-2, 0, np.log1p(3)]), 'log1p'), [0, 0, 3])
        with self.assertRaises(ValueError): fit.inverse_target(np.array([10000.]), 'log1p')
        with self.assertRaises(ValueError): fit.metrics(np.array([1e200]), np.array([1.]))
        ci = fit.metric_ci(np.ones(4), np.zeros(4), np.tile(np.arange(4), (1000, 1)))
        self.assertIsNone(ci['r2']['ci95'])
        self.assertEqual(ci['r2']['undefined_replicates'], 1000)
        grouped = fit.grouped_evaluation(np.array([0., 2., 70.]), np.array([0., 2., 64.]), np.array([0, 10, 100]))
        self.assertIsNone(grouped['all']['bootstrap'])
        self.assertEqual(grouped['groups']['>=16']['n'], 1)
        self.assertEqual(grouped['groups']['>=64']['n'], 1)
        self.assertIsNone(grouped['groups']['>=64']['bootstrap'])

    def test_strata_exclusive_and_group_crossing_rejected(self):
        np.testing.assert_equal(extract.size_bin(np.array([0, 1, 3, 4, 7, 8, 15, 16, 63, 64])), [0, 1, 1, 2, 2, 3, 3, 4, 4, 5])
        target = np.repeat([0, 2, 5, 10, 30, 100], 5)
        ids = np.asarray([str(i) for i in range(30)])
        assignment = np.tile(np.arange(5), 6)
        extract.validate_folds(ids, target, assignment)
        ids[1] = ids[0]
        with self.assertRaises(ValueError): extract.validate_folds(ids, target, assignment)

    def test_hyperparameter_ties_and_incomplete_candidate_rejected(self):
        def candidate(alpha):
            return {'hyperparameters': {'alpha': alpha}, 'folds': [{'held_metrics': {'msle': 1.}} for _ in range(5)],
                    'errors': [], '_oof': np.ones(10)}
        self.assertEqual(fit.select_candidate([candidate(.1), candidate(1.)])['hyperparameters']['alpha'], 1.)
        failed = candidate(1.)
        failed['errors'] = [{'fold': 0, 'error': 'injected'}]
        with self.assertRaises(ValueError): fit.select_candidate([failed])
        choices = [dict(candidate(1), hyperparameters=hp) for hp in ({'width': 64, 'lr': .001},
                    {'width': 32, 'lr': .003}, {'width': 32, 'lr': .001})]
        self.assertEqual(fit.select_candidate(choices)['hyperparameters'], {'width': 32, 'lr': .001})

    def test_cv_orchestration_uses_shared_folds_without_global_valid(self):
        rng = np.random.default_rng(7)
        x, target = rng.normal(size=(60, 3)), np.arange(60) % 8
        assignment = np.tile(np.arange(5), 12)
        calls = []
        original_scaler = fit.scaler_fit
        def scaler(value):
            calls.append(value.copy())
            return original_scaler(value)
        def cheap_probe(a, y, hp, **kwargs):
            return fit.ridge_fit(a, y, 1.), {'best_epoch': 3, 'trained_epochs': 4, 'hit_epoch_cap': False}
        with patch.object(fit, 'scaler_fit', side_effect=scaler), patch.object(fit, 'mlp_fit', side_effect=cheap_probe), contextlib.redirect_stdout(io.StringIO()):
            result = fit.cv_feature(x, target, assignment, 'toy', io.StringIO())
        self.assertEqual(len(calls), 5)
        for fold, used in enumerate(calls):
            np.testing.assert_equal(used, x[assignment != fold])
        for mode in fit.TARGETS:
            for kind in ('ridge', 'mlp'):
                selected = fit.select_candidate(result[mode][kind])
                self.assertEqual([r['fold'] for r in selected['folds']], list(range(5)))
                self.assertTrue(np.isfinite(selected['_oof']).all())

    def test_checkpoint_mismatch_is_explicit(self):
        config = {'commit': extract.BASE, 'route': 'variational', 'image_mode': 'enabled',
                  'task_config': {'observation_seconds': 10800, 'prediction_seconds': 86400, 'future_bins': 7},
                  'model_config': {'include_follower': True, 'attribute_graph_direction': 'bidirectional', 'observed_otreg_strength': .1},
                  'training_config': {'seed': 7, 'batch_size': 64, 'max_seq': 100},
                  'training_protocol': {'name': 'vnoip_cosine'}, 'source': {}, 'data_identity': {}, 'objective_weights': {}}
        saved = {**config, 'checkpoint_kind': 'epoch_training', 'epoch': 6, 'best_epoch': 6, 'best_pop': extract.EXPECTED_MSLE}
        extract.check_source(saved, config)
        with self.assertRaises(ValueError): extract.check_source({**saved, 'epoch': 16}, config)
        with self.assertRaises(ValueError): extract.check_source({**saved, 'training_protocol': {'name': 'legacy_fixed'}}, config)

    def test_validation_locked_until_all_selected_and_lock_hash_matches(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            extract.write_json(root/'cv_selection.json', {})
            sha = extract.fingerprint(root/'cv_selection.json')
            selected = {f'{mode}/{kind}/{name}': {} for mode in fit.TARGETS for kind in ('ridge', 'mlp') for name in extract.feature_specs()}
            with patch.object(fit, 'load_arrays') as load:
                with self.assertRaises(ValueError): fit.locked_validation(root, {}, {}, [], root, sha)
                load.assert_not_called()
                with self.assertRaises(ValueError): fit.locked_validation(root, {}, selected, ['failed'], root, sha)
                load.assert_not_called()
                fit.locked_validation(root, {'files': {'valid': {}}}, selected, [], root, sha)
                self.assertEqual(load.call_count, 1)
                (root/'cv_selection.json').write_text('changed')
                with self.assertRaises(ValueError): fit.locked_validation(root, {}, selected, [], root, sha)
                self.assertEqual(load.call_count, 1)

    def test_feature_hash_and_new_output_protection(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            a = arrays()
            np.savez(root/'train.npz', **a)
            record = {'name': 'train.npz', **extract.fingerprint(root/'train.npz')}
            loaded = fit.load_arrays(root, record, 12)
            np.testing.assert_equal(loaded['raw_cascade_id'], a['raw_cascade_id'])
            record['bytes'] += 1
            with self.assertRaises(ValueError): fit.load_arrays(root, record, 12)
            with self.assertRaises(ValueError): extract.fresh_directory(root/'child', (root,))
            with self.assertRaises(ValueError): extract.fresh_directory(root)

    def test_imports_do_not_load_torch_or_source_model(self):
        code = "import sys;sys.modules['torch']=None;from tools import fit_vnoip_feature_probes;assert 'model' not in sys.modules"
        result = subprocess.run([sys.executable, '-B', '-c', code], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        tree = ast.parse((ROOT/'tools/extract_vnoip_probe_features.py').read_text(encoding='utf-8'))
        forbidden = [node for node in ast.walk(tree) if isinstance(node, ast.Attribute) and node.attr in ('backward', 'step', 'zero_grad')]
        self.assertEqual(forbidden, [])

    def test_end_to_end_lock_refit_validation_and_json_without_heavy_fits(self):
        train, valid = arrays(60), arrays(12)
        train['target'] = np.repeat([0, 2, 5, 10, 30, 100], 10)
        valid['raw_cascade_id'] = np.asarray([str(1000+i) for i in range(12)])
        def cheap_model(x, y, *args, **kwargs):
            return {'coef': np.zeros(x.shape[1]), 'intercept': np.asarray(y.mean())}
        def cheap_mlp(x, y, hp, **kwargs):
            return cheap_model(x, y), {'best_epoch': 1, 'trained_epochs': 1, 'hit_epoch_cap': False}
        def cheap_cv(x, target, assignment, name, events):
            result = {}
            for mode in fit.TARGETS:
                result[mode] = {}
                for kind in ('ridge', 'mlp'):
                    result[mode][kind] = [{'hyperparameters': {'alpha': 1.} if kind == 'ridge' else {'width': 32, 'lr': .001},
                        'folds': [{'fold': f, 'held_metrics': {'msle': 1.}, 'best_epoch': 1 if kind == 'mlp' else None,
                                   'hit_epoch_cap': False} for f in range(5)], 'errors': [], '_oof': np.ones(len(target))}]
            return result
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            feature_dir, output = root/'features', root/'fit'
            feature_dir.mkdir(); output.mkdir()
            fold_data = {'seed': 7, 'method': 'StratifiedGroupKFold', 'raw_cascade_id': train['raw_cascade_id'].tolist(),
                         'fold': np.tile(np.arange(5), 12).tolist()}
            extract.write_json(feature_dir/'folds.json', fold_data)
            manifest = {'schema': 'vnoip_probe_features_v1', 'status': 'FEATURES_COMPLETE', 'source_commit': extract.BASE,
                        'checkpoint': {'sha256': extract.CHECKPOINT_SHA}, 'baseline': {'passed': True, 'difference': 0},
                        'checkpoint_sha_unchanged': True, 'model_state_unchanged': True, 'parameter_gradients_absent': True,
                        'feature_sets': extract.feature_specs(), 'files': {'train': {'name': 'train'}, 'valid': {'name': 'valid'}},
                        'folds': {'name': 'folds.json', **extract.fingerprint(feature_dir/'folds.json')}}
            extract.write_json(feature_dir/'feature_manifest.json', manifest)
            opened = []
            def load(directory, record, expected):
                opened.append(record['name'])
                if record['name'] == 'valid':
                    locked = json.loads((output/'cv_selection.json').read_text())
                    self.assertEqual(len(locked['selected']), 60)
                    self.assertEqual(len(list((output/'models').glob('*.npz'))), 60)
                    return valid
                self.assertFalse((output/'cv_selection.json').exists())
                return train
            fake_threads = SimpleNamespace(threadpool_limits=lambda **kwargs: contextlib.nullcontext())
            report = {'status': 'RUNNING'}
            with patch.dict(sys.modules, {'threadpoolctl': fake_threads}), patch('importlib.metadata.version', return_value='fixture'), \
                 patch.object(fit, 'load_arrays', side_effect=load), patch.object(fit, 'cv_feature', side_effect=cheap_cv), \
                 patch.object(fit, 'ridge_svd', return_value=None), patch.object(fit, 'ridge_fit', side_effect=cheap_model), \
                 patch.object(fit, 'mlp_fit', side_effect=cheap_mlp), contextlib.redirect_stdout(io.StringIO()):
                fit.fit_all(SimpleNamespace(features=feature_dir, output=output), report)
            self.assertEqual(opened, ['train', 'valid'])
            self.assertEqual(report['status'], 'COMPLETE')
            self.assertEqual(len(report['models']), 60)
            self.assertTrue(all('delta_vs_c_only' in value and 'train' in value and 'valid' in value for value in report['models'].values()))
            self.assertEqual(len((output/'valid_predictions.jsonl').read_text().splitlines()), 12)
            json.dumps(report, allow_nan=False)


@unittest.skipUnless(importlib.util.find_spec('sklearn'), 'requires scikit-learn')
class FoldRuntimeTests(unittest.TestCase):
    def test_shared_stratified_group_folds_repeat_and_sparse_strata_fail(self):
        target = np.repeat([0, 2, 5, 10, 30, 100], 10)
        ids = np.asarray([str(i) for i in range(60)])
        first, second = extract.make_folds(ids, target), extract.make_folds(ids, target)
        self.assertEqual(first, second)
        extract.validate_folds(ids, target, np.asarray(first['fold']))
        with self.assertRaises(ValueError): extract.make_folds(ids[:15], target[:15])


@unittest.skipUnless(importlib.util.find_spec('torch'), 'requires torch for probe-only MLP')
class MLPProbeTests(unittest.TestCase):
    def test_mlp_is_deterministic_and_refit_uses_fixed_epoch_without_valid(self):
        rng = np.random.default_rng(7)
        x = rng.normal(size=(32, 3))
        y = np.maximum(2 + x[:, 0], 0)
        hp = {'width': 32, 'lr': .001}
        a, info = fit.mlp_fit(x, y, hp, epochs=2)
        b, _ = fit.mlp_fit(x, y, hp, epochs=2)
        self.assertEqual(info['trained_epochs'], 2)
        for key in a: np.testing.assert_array_equal(a[key], b[key])
        a.update(mean=np.zeros(3), scale=np.ones(3))
        self.assertTrue(np.isfinite(fit.artifact_predict(a, x, 'raw')).all())


NEURAL = all(importlib.util.find_spec(k) for k in ('torch', 'torchdiffeq', 'torch_geometric', 'sklearn'))


@unittest.skipUnless(NEURAL, 'requires source neural runtime')
class FrozenExtractionTests(unittest.TestCase):
    def test_actual_head_common_noise_and_path_outputs_finite(self):
        import torch
        from model.variational_popularity import VariationalPopularityHead
        from training.engine import fixed_prior_noise
        torch.manual_seed(7)
        head = VariationalPopularityHead(7, [i/7 for i in range(1,8)], 1/8).eval()
        for p in head.parameters(): p.requires_grad_(False)
        c = torch.randn(2, 64)
        curve = torch.tensor([[[0.,0.],[1.,1.]], [[0.,0.],[1.,1.]]])
        valid = torch.ones(2,2,dtype=torch.bool)
        noise = fixed_prior_noise(['a','b'],64,7,torch.device('cpu'))
        with torch.no_grad():
            original = head(c, curve, valid, noise=noise)
            out = head.variational_terms(c, curve, valid, torch.ones(2,7,dtype=torch.int64),
                observed_reposts=torch.ones(2,dtype=torch.int64), prior_noise=noise, posterior_noise=noise)
        torch.testing.assert_close(original['log_cumulative'], out['prior_path']['log_cumulative'])
        self.assertEqual(out['prior_path']['latent_trajectory'].shape, (2,8,64))
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in head.parameters()))


if __name__ == '__main__':
    unittest.main()
