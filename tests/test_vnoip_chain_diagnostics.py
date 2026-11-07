"""Diagnostic-only contracts, including real-head checks when dependencies exist."""
import copy
import importlib.util
import json
import math
from pathlib import Path
import pickle
import random
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import diagnose_vnoip_chain as diag


class PureDiagnosticTests(unittest.TestCase):
    def test_derangement_repeatability_and_global_rng(self):
        for n in (2, 3, 48, 64):
            ids = [str(i) for i in range(n)]
            before = random.getstate()
            order = diag.permutation(ids)
            self.assertEqual(order, diag.permutation(ids))
            self.assertEqual(sorted(order), list(range(n)))
            self.assertTrue(all(i != j for i, j in enumerate(order)))
            self.assertEqual(before, random.getstate())
        with self.assertRaises(ValueError):
            diag.permutation(['a'])
        with self.assertRaises(ValueError):
            diag.permutation(['a', 'a'])

    def test_lengths_boundary_and_full_counts(self):
        empty = {'observed_positions_seconds': [(0, 0.)]}
        at_end = {'observed_positions_seconds': [(0, 0.), (1, 10800.)]}
        long = {'observed_positions_seconds': [(i, float(i)) for i in range(102)]}
        self.assertEqual(diag.length_info(empty), (0, 2, False))
        self.assertEqual(diag.length_info(at_end), (1, 2, False))
        self.assertEqual(diag.length_info(long), (101, 103, True))
        result = diag.length_summary([empty, at_end, long])
        self.assertEqual(result['observed_reposts']['max'], 101)
        self.assertEqual(result['observed_reposts_gt100_ratio'], 1/3)
        self.assertEqual(result['bands']['100-299']['n'], 1)
        self.assertEqual(result['bands']['>=300']['n'], 0)
        with self.assertRaises(ValueError):
            diag.length_info({'observed_positions_seconds': [(0, 0.), (1, 1.), (1, 2.)]})

    def test_quantiles_spearman_ties_and_undefined(self):
        self.assertEqual(diag.quantile([0, 10], .9), 9)
        self.assertAlmostEqual(diag.spearman([1, 1, 3], [4, 4, 5]), 1)
        self.assertAlmostEqual(diag.spearman([1, 2, 3], [3, 2, 1]), -1)
        self.assertIsNone(diag.spearman([1, 1], [2, 3]))
        self.assertIsNone(diag.spearman([], []))

    def test_production_metric_gate_is_not_relaxed_or_replaced_by_replay(self):
        failed = diag.baseline_check(.8581799247368529 * 3696, 3696,
                                     diag.EXPECTED_MSLE, diag.EXPECTED_MSLE, {}, True)
        self.assertFalse(failed['passed'])
        self.assertEqual(failed['atol'], 1e-5)
        passed = diag.baseline_check(diag.EXPECTED_MSLE * 3696, 3696, 0., 0., {}, True)
        self.assertTrue(passed['passed'])
        partial = diag.baseline_check(128., 128, 1., 1., {}, False)
        self.assertIsNone(partial['passed'])

    def test_identity_and_checkpoint_rejection(self):
        diag.check_identity({'valid': {'bytes': 3}}, {'valid': {'bytes': 3}})
        with self.assertRaisesRegex(ValueError, 'valid'):
            diag.check_identity({'valid': {'bytes': 3}}, {'valid': {'bytes': 4}})
        config = {k: {} for k in ('task_config', 'model_config', 'source', 'data_identity',
                                  'training_config', 'training_protocol', 'objective_weights')}
        config.update(commit=diag.BASE_COMMIT, route='variational')
        saved = dict(config, checkpoint_kind='epoch_training', epoch=6, best_epoch=6, best_pop=diag.EXPECTED_MSLE)
        diag.check_checkpoint(saved, config)
        for key, value in [('epoch', 16), ('best_pop', 123), ('training_protocol', {'name': 'legacy_fixed'})]:
            with self.assertRaises(ValueError):
                diag.check_checkpoint({**saved, key: value}, config)

    def test_no_overwrite_or_nested_input_output(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp) / 'run'
            run.mkdir()
            for path in (run, run / 'sub', Path(temp)):
                with self.assertRaises(ValueError):
                    diag.fresh_output(path, run)
            new = Path(temp) / 'diag'
            self.assertEqual(diag.fresh_output(new, run), new.resolve())
            with self.assertRaises(ValueError):
                diag.fresh_output(new, run)

    def test_lengths_cli_without_torch_import_and_failure_report(self):
        from data_processing.follower_bins import SCHEMA_VERSION
        with tempfile.TemporaryDirectory() as temp:
            run, sidecar_path, output = (Path(temp) / name for name in ('run', 'sidecar.pkl', 'output'))
            run.mkdir()
            source = {'sha256': 'a', 'bytes': 3, 'path': 'data/twitter/datasets.pkl'}
            payload = {'schema_version': SCHEMA_VERSION, 'source': {**source, 'path': '/original/server/datasets.pkl'},
                       'config': {'observation_seconds': 10800},
                       'records': {'a': {'observed_positions_seconds': [(0, 0.), (1, 2.)]}}}
            sidecar_path.write_bytes(pickle.dumps(payload))
            config = {'commit': diag.BASE_COMMIT, 'route': 'variational', 'image_mode': 'enabled', 'source': source,
                      'task_config': {'observation_seconds': 10800, 'prediction_seconds': 86400, 'future_bins': 7},
                      'training_config': {'seed': 7, 'batch_size': 64, 'max_seq': 100},
                      'training_protocol': {'name': 'vnoip_cosine'},
                      'model_config': {'include_follower': True, 'attribute_graph_direction': 'bidirectional',
                                       'observed_otreg_strength': .1},
                      'data_identity': {'follower': diag.fingerprint(sidecar_path)}}
            diag.dump(run / 'run_config.json', config)
            (run / 'best.pth').write_bytes(b'not deserialized in lengths phase')
            # Fail loudly if the lengths command accidentally imports Torch.
            code = ("import sys,runpy;sys.modules['torch']=None;"
                    "sys.argv=['tools/diagnose_vnoip_chain.py']+sys.argv[1:];"
                    "runpy.run_path('tools/diagnose_vnoip_chain.py',run_name='__main__')")
            command = [sys.executable, '-B', '-c', code, '--run-dir', str(run), '--phase', 'lengths',
                       '--follower-cache', str(sidecar_path), '--output', str(output)]
            result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads((output / 'report.json').read_text(encoding='utf-8'))
            self.assertEqual(report['status'], 'LENGTHS_ONLY')
            self.assertFalse(report['checkpoint_loaded'])
            before = (run / 'best.pth').read_bytes()
            sidecar_path.write_bytes(b'changed')
            command[-1] = str(Path(temp) / 'failure')
            result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            failed = json.loads((Path(command[-1]) / 'report.json').read_text(encoding='utf-8'))
            self.assertEqual(failed['status'], 'FAILED')
            self.assertIn('identity mismatch', failed['error'])
            self.assertEqual((run / 'best.pth').read_bytes(), before)

    def test_aggregate_point_contributions_changed_counts_and_bands(self):
        def record(i):
            return {'observed_reposts': i, 'target_popularity': i,
                    'variants': {'p/base': {'popularity': float(i)}, 'q/base': {'popularity': float(i)},
                                 'q/future_zero': {'popularity': float(i), 'changes': {'mu': {'l2': .1}}}},
                    'attention': {'future_mass_heads': [.2, .3]},
                    'gaussian_kl': .1, 'terminal_alignment': .001, 'weighted_terminal_alignment': .0004,
                    'pq_trend_change': {'l2': 1.}, 'pq_terminal_latent_change': {'l2': 2.},
                    'reconstruction': {'p': [8.] + [16.] * 7, 'q': [1.] * 8},
                    'strategies': {name: float(i) for name in ('fixed_single', 'latent_mean', 'mc_raw_mean', 'mc_log_mean')},
                    'future_zero_changed': bool(i), 'future_shuffle_changed': False}
        result = diag.aggregate([record(0), record(1)])
        p = result['per_time_reconstruction']['p']
        self.assertEqual(p['to_contribution'], 1)
        self.assertEqual(p['future_contribution'], 14)
        self.assertEqual(p['all_points_mse'], p['to_contribution'] + p['future_contribution'])
        self.assertEqual(result['actually_changed_future_samples']['future_zero_changed'], 1)
        self.assertEqual(result['performance']['q/future_zero']['actually_changed_only']['cascades'], 1)
        self.assertIsNone(result['performance']['p/base']['by_observed_length']['>=300'])
        self.assertEqual(result['prior_strategies']['fixed_single']['log2']['msle'], 0)


NEURAL = all(importlib.util.find_spec(name) is not None for name in ('torch', 'torchdiffeq', 'torch_geometric', 'sklearn'))


@unittest.skipUnless(NEURAL, 'requires torch, torchdiffeq and existing model import dependencies; execute on server')
class NeuralDiagnosticTests(unittest.TestCase):
    def setUp(self):
        import torch
        from model.variational_popularity import VariationalPopularityHead
        torch.manual_seed(7)
        self.head = VariationalPopularityHead(7, [i / 7 for i in range(1, 8)], 1/8,
                                               condition_hidden=4, latent_hidden=4, heads=2).eval()
        self.c = torch.randn(2, 4)
        self.curve = torch.tensor([[[0., 0.], [1., .4], [1., 1.]],
                                   [[0., 0.], [1., .1], [math.log2(3), 1.]]])
        self.valid = torch.ones(2, 3, dtype=torch.bool)
        self.bins = torch.tensor([[1, 0, 0, 1, 0, 0, 0], [0, 2, 0, 0, 0, 0, 1]])
        self.observed = torch.tensor([1, 2])
        self.noise = torch.randn(2, 4)

    def test_true_pair_matches_forward_and_future_isolates_prior(self):
        import torch
        before = copy.deepcopy(self.head.state_dict())
        with torch.no_grad(), diag.FrozenModel(self.head, {}, before):
            p, q, out, capture = diag.true_pair(self.head, self.c, self.curve, self.valid,
                                               self.bins, self.observed, self.noise)
            predicted = self.head(self.c, self.curve, self.valid, noise=self.noise)
            torch.testing.assert_close(p['pop'], predicted['popularity'])
            torch.testing.assert_close(q['pop'], out['popularity'])
            torch.testing.assert_close(q['z'], q['mu'] + q['scale'] * self.noise)
            altered_p, _, altered_out, _ = diag.true_pair(self.head, self.c, self.curve, self.valid,
                                                         torch.zeros_like(self.bins), self.observed, self.noise)
            for key in p:
                torch.testing.assert_close(p[key], altered_p[key])
            # An arbitrary untrained head is allowed to ignore the future. Test
            # target delivery/isolation, not a promised learned sensitivity.
            self.assertFalse(torch.equal(out['target_log_cumulative'], altered_out['target_log_cumulative']))
            summary = diag.capture_summary(capture, self.valid.sum(1))
            self.assertEqual(summary['future_mass_heads'].shape, (2, 2))
            self.assertEqual(len(self.head.curve_encoder._forward_hooks), 0)

    def test_production_entrypoint_replay_uses_exact_condition_and_encodes_once(self):
        import torch
        from types import SimpleNamespace
        from model.variational_popularity import VariationalPopularityModel
        class Encoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.fusion = SimpleNamespace(graph=SimpleNamespace(out_features=4))
                self.calls = 0
            def forward(self, features, **kwargs):
                self.calls += 1
                return {'condition': features}
        model = VariationalPopularityModel(Encoder(), 7, [i/7 for i in range(1, 8)], 1/8,
                                           latent_hidden=4, heads=2).eval()
        inputs = {'features': self.c, 'observed_curve': self.curve, 'observed_valid': self.valid}
        with torch.no_grad():
            original, replay, _, deltas, _, _ = diag.reference_baseline(model, inputs, ['a', 'b'], torch.device('cpu'))
            self.assertEqual(model.encoder.calls, 1)
            self.assertIs(original['condition'], self.c)
            torch.testing.assert_close(original['popularity'], replay)
            for delta in deltas.values():
                torch.testing.assert_close(delta, torch.zeros_like(delta), atol=1e-6, rtol=1e-5)

    def test_attention_reconstruction_and_padding(self):
        import torch
        module = self.head.curve_encoder.pop_transformer
        query, keys = torch.randn(2, 1, 4), torch.randn(2, 5, 4)
        valid = torch.tensor([[1, 1, 0, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.bool)
        with torch.no_grad():
            weights = diag.attention_weights(module, query, keys, valid)
            values = (keys @ module.W_v).view(2, 5, 2, 4).permute(0, 2, 1, 3)
            attended = (weights.unsqueeze(2) @ values).permute(0, 2, 1, 3).reshape(2, 1, 8) @ module.W_o
            torch.testing.assert_close(attended, module.multi_head_attention(query, keys, keys, valid))
            self.assertTrue((weights[0, :, 2:] == 0).all())
            torch.testing.assert_close(weights.sum(-1), torch.ones(2, 2))
            changed = keys.clone()
            changed[0, 2:] = 100000
            torch.testing.assert_close(weights, diag.attention_weights(module, query, changed, valid))

    def test_readout_interventions_preserve_path_and_distinguish_zeros(self):
        import torch
        trend = torch.rand(2, 8)
        original = trend.clone()
        with torch.no_grad():
            for p in self.head.seq_feature.parameters():
                p.zero_()
            self.head.seq_feature[-1].bias.fill_(.5)
            for p in self.head.pred.parameters():
                p.fill_(.1)
            order = torch.tensor([1, 0])
            zero_curve = diag.readout_ablation(self.head, self.c, trend, order, 'trend_zero')
            zero_feature = diag.readout_ablation(self.head, self.c, trend, order, 'feature_zero')
            self.assertFalse(torch.equal(zero_curve[0], zero_feature[0]))
            torch.testing.assert_close(trend, original, atol=0, rtol=0)
            shuffled = diag.readout_ablation(self.head, self.c, trend, order, 'c_shuffle')
            torch.testing.assert_close(shuffled[1], self.c[order])
            torch.testing.assert_close(shuffled[2], original)

    def test_hooks_cleanup_on_failure_and_state_guard(self):
        import torch
        encoder = self.head.curve_encoder
        with self.assertRaisesRegex(RuntimeError, 'injected'):
            with diag.CurveCapture(encoder):
                raise RuntimeError('injected')
        self.assertEqual(len(encoder._forward_hooks), 0)
        self.assertEqual(len(encoder.pop_transformer._forward_pre_hooks), 0)
        before = copy.deepcopy(self.head.state_dict())
        with self.assertRaisesRegex(ValueError, 'modified model'):
            with torch.no_grad(), diag.FrozenModel(self.head, {}, before):
                next(self.head.parameters()).add_(1)

    def test_full_batch_diagnostics_repeats_and_never_updates(self):
        import torch
        from training.engine import fixed_prior_noise
        ids = ['a', 'b']
        noise = fixed_prior_noise(ids, 4, 7, torch.device('cpu'))
        with torch.no_grad():
            baseline = self.head(self.c, self.curve, self.valid, noise=noise)['popularity']
            cache = {'ids': ids, 'c': self.c, 'curve': self.curve, 'valid': self.valid, 'bins': self.bins,
                     'observed': self.observed, 'noise': noise, 'baseline': baseline, 'baseline_decode_seconds': 0.}
            before = copy.deepcopy(self.head.state_dict())
            first = diag.batch_diagnostics(self.head, cache, torch.device('cpu'))
            second = diag.batch_diagnostics(self.head, cache, torch.device('cpu'))
            for key in first['strategies']:
                torch.testing.assert_close(first['strategies'][key], second['strategies'][key])
            for key, value in self.head.state_dict().items():
                torch.testing.assert_close(value, before[key], atol=0, rtol=0)
            self.assertTrue(all(p.grad is None for p in self.head.parameters()))
            for source in ('p', 'q'):
                torch.testing.assert_close(first['variants'][source + '/latent_mean']['changes']['scale']['l2'], torch.zeros(2))
                self.assertTrue((first['variants'][source + '/c_shuffle']['changes']['latent']['l2'] == 0).all())
            p, q, _, _ = diag.true_pair(self.head, self.c, self.curve, self.valid, self.bins, self.observed, noise)
            for source, base in (('p', p), ('q', q)):
                expected = torch.linalg.vector_norm(base['scale'] * noise, dim=-1)
                for name in ('latent_mean', 'latent_double_noise'):
                    torch.testing.assert_close(first['variants'][source + '/' + name]['changes']['z']['l2'], expected)
            draws = [baseline]
            for i in range(1, 4):
                extra = fixed_prior_noise(ids, 4, 7, torch.device('cpu'), sample_index=i)
                draws.append(self.head(self.c, self.curve, self.valid, noise=extra)['popularity'])
            torch.testing.assert_close(first['strategies']['mc_raw_mean'], torch.stack(draws).mean(0))
            torch.testing.assert_close(first['strategies']['mc_log_mean'], torch.expm1(torch.log1p(torch.stack(draws)).mean(0)))


if __name__ == '__main__':
    unittest.main()
