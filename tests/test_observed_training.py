"""Direct readout contract plus real synthetic GNN/ConCat forward/backward checks."""
import contextlib
import copy
import importlib.util
import io
from pathlib import Path
from types import SimpleNamespace
import unittest

from training.observed_config import (BRANCH_READOUT, CHECKPOINT_SCHEMA, READOUTS, FOLLOWER_READOUTS, GATED_READOUTS,
                                      input_width, model_config, validate_checkpoint_identity)
from tools.train_observed import parse_args


HAS_RUNTIME = all(importlib.util.find_spec(name) is not None
                  for name in ('torch', 'torch_geometric', 'torchdiffeq', 'numpy', 'sklearn'))


class ObservedConfigTests(unittest.TestCase):
    def test_branch_default_and_distinct_checkpoint_identities(self):
        self.assertIn(BRANCH_READOUT, READOUTS)
        self.assertEqual(model_config()['readout'], BRANCH_READOUT)
        self.assertEqual([input_width(mode) for mode in READOUTS], [64, 65, 129, 169, 64, 64])
        for mode in READOUTS:
            expected = {'checkpoint_schema': CHECKPOINT_SCHEMA, 'model_config': model_config(mode),
                        'data_identity': {'raw': 'frozen'}, 'training_config': {'seed': 7}}
            validate_checkpoint_identity(copy.deepcopy(expected), expected)
            for other in READOUTS:
                if other != mode:
                    with self.assertRaises(ValueError):
                        validate_checkpoint_identity({**expected, 'model_config': model_config(other)}, expected)
            for key in expected:
                with self.assertRaises(ValueError):
                    validate_checkpoint_identity({k: v for k, v in expected.items() if k != key}, expected)

    def test_observed_strength_validation(self):
        for strength in (-1, True, None, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                model_config(observed_otreg_strength=strength)
        self.assertEqual(model_config(observed_otreg_strength=0)['observed_otreg_strength'], 0)

    def test_cli_preserves_recipe_and_rejects_accidental_variational_options(self):
        args = parse_args(['--output', 'outputs/check'])
        self.assertEqual((args.seed, args.batch_size, args.lr, args.weight_decay, args.clip_norm,
                          args.epochs, args.patience, args.max_seq), (7, 64, .001, 1e-6, 5., 50, 10, 100))
        self.assertEqual(args.observed_otreg_strength, .1)
        self.assertEqual(args.attribute_graph_direction, 'bidirectional')
        self.assertTrue(args.skip_test)
        for options in ([], ['--output', 'x', '--resume', 'y'], ['--resume', 'x', '--check-only'],
                        ['--output', 'x', '--route', 'variational'], ['--output', 'x', '--kl-beta', '.4'],
                        ['--output', 'x', '--max-seq', '99'], ['--output', 'x', '--lr', 'nan']):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args(options)

    def test_legacy_sources_are_not_rewired(self):
        root = Path(__file__).resolve().parents[1]
        self.assertNotIn('train_observed', (root / 'tools/train_trends.py').read_text(encoding='utf-8'))
        self.assertNotIn('observed_popularity', (root / 'training/engine.py').read_text(encoding='utf-8'))


@unittest.skipUnless(HAS_RUNTIME, 'requires torch, PyG, torchdiffeq, numpy and sklearn')
class ObservedNeuralTests(unittest.TestCase):
    def setUp(self):
        import torch
        torch.set_num_threads(1)
        torch.manual_seed(71)

    def fixture(self):
        import torch
        from torch_geometric.data import Data
        from data_processing.future_labels import make_config
        from model.utils.future_data import future_collate_fn
        items = []
        times = ([0., .3], [0.])
        for i, ts in enumerate(times):
            n = len(ts)
            edges = torch.tensor([[0], [1]], dtype=torch.long) if n == 2 else torch.empty(2, 0, dtype=torch.long)
            image_mask = torch.zeros(n, 2)
            if i == 0:
                image_mask[0, 0] = 1
            base = (torch.randn(n, 40), torch.randn(n, 40), Data(edge_index=edges, num_nodes=n),
                    torch.tensor(ts)[:, None], torch.tensor([[1., 100., 12., 1.]] * n),
                    torch.randn(n, 768), torch.randn(n, 2, 512), torch.tensor(i), torch.tensor(n), image_mask)
            row = {'raw_cascade_id': str(i), 'fans_x': [[2., .5, 1.]] * 6,
                   'fans_valid': [True] * 6, 'fans_observed': True,
                   'observed_positions_seconds': [(j, t * 10800) for j, t in enumerate(ts)]}
            bins = [1 + i, 0, 0, 0, 0, 0, 0]
            targets = {'raw_cascade_id': str(i), 'future_bin_counts': bins,
                       'future_increment': sum(bins), 'future_cumulative': [sum(bins[:j+1]) for j in range(7)]}
            items.append(((base, row), targets, make_config()))

        class Dataset:
            base = SimpleNamespace(base=SimpleNamespace(cascade_time_data=times))

            def __len__(self):
                return len(items)

            def __getitem__(self, index):
                return items[index]

        return Dataset(), future_collate_fn(items)

    def test_all_real_models_forward_backward_and_isolation(self):
        import torch
        from model.observed_popularity import build_observed_model
        from training.observed import preflight
        for mode in READOUTS:
            with self.subTest(readout=mode):
                ds, _ = self.fixture()
                torch.manual_seed(7)
                model = build_observed_model(mode)
                self.assertEqual(model.pred.linear1.in_features, input_width(mode))
                self.assertEqual((model.pred.linear1.out_features, model.pred.linear2.out_features), (128, 64))
                self.assertEqual(hasattr(model, 'follower'), mode in FOLLOWER_READOUTS)
                self.assertFalse(hasattr(model.backbone, 'pred'))
                self.assertFalse(any(token in name for name, _ in model.named_modules()
                                     for token in ('prior_distribution', 'post_distribution', 'curve_encoder', 'future_ode')))
                self.assertEqual(hasattr(model, 'fusion'), mode in GATED_READOUTS)
                result = preflight(model, ds, torch.device('cpu'))
                self.assertEqual(result['status'], 'PREFLIGHT_PASSED')
                self.assertTrue(result['observed_energy_regularization_active'])
                if model.graph_summary_used:
                    self.assertGreater(result['gradients'][0]['graph_summary_feature']['norm'], 0)
                if mode == 'main_upper_no_graph_gate':
                    self.assertFalse(result['graph_projection_executed'])
                    self.assertTrue(result['gnn_to_concat_executed'])
                    self.assertEqual(result['gate_branch_order'], ['observed', 'follower'])
                    self.assertIn('unused_graph_gate_weights', result['isolation_checks'])
                    self.assertIn('unused_graph_prediction', result['isolation_checks'])
                    self.assertNotIn('graph_projection', result['gradients'][0])

    def test_same_seed_keeps_backbone_initialization_identical(self):
        import torch
        from model.observed_popularity import build_observed_model
        states = []
        for mode in READOUTS:
            torch.manual_seed(7)
            states.append(build_observed_model(mode).backbone.state_dict())
        for key, expected in states[0].items():
            for state in states[1:]:
                torch.testing.assert_close(state[key], expected, atol=0, rtol=0)

    def test_main_upper_reuses_main_encoder_weights_and_computation_exactly(self):
        import torch
        from model.observed_popularity import build_observed_model
        from model.trends import build_upper_encoder
        from training.observed import prepare_inputs, train_step, evaluate
        _, batch = self.fixture()
        torch.manual_seed(7)
        reference = build_upper_encoder(include_follower=True).eval()
        torch.manual_seed(7)
        direct = build_observed_model('main_upper').eval()
        expected = {k: v for k, v in reference.state_dict().items() if not k.startswith('backbone.pred.')}
        self.assertEqual(set(direct.upper.state_dict()), set(expected))
        for key, value in direct.upper.state_dict().items():
            torch.testing.assert_close(value, expected[key], atol=0, rtol=0)
        with torch.no_grad():
            inputs = prepare_inputs(batch, direct, torch.device('cpu'))
            original = reference(**copy.deepcopy(inputs), cascade_label_data=None)
            actual = direct(**copy.deepcopy(inputs))
            for key in ('condition', 'gate_weights', 'graph_z', 'h_obs', 'interval_integrals'):
                torch.testing.assert_close(actual[key], original[key], atol=0, rtol=0)
            torch.testing.assert_close(actual['popularity'], direct.pred(original['condition']).squeeze(-1))
        metrics, _ = evaluate(direct, [batch], torch.device('cpu'))
        summary = metrics['gate_summary']
        self.assertEqual(summary['branch_order'], ['graph', 'observed', 'follower'])
        self.assertEqual(summary['cascades'], 2)
        torch.testing.assert_close(torch.tensor(summary['mean']), actual['gate_weights'].double().mean(0).float())
        optimizer = torch.optim.AdamW(direct.parameters(), lr=.001)
        direct.train()
        _, _, gradients = train_step(direct, batch, optimizer, torch.device('cpu'), diagnose=True)
        for key in ('graph_projection', 'observed_projection', 'gate', 'graph_summary_feature', 'follower'):
            self.assertGreater(gradients[key]['norm'], 0, key)

    def test_original_three_readouts_unchanged_against_frozen_third_branch(self):
        import subprocess
        import types
        import torch
        from model.observed_popularity import build_observed_model
        from training.observed import prepare_inputs
        source = subprocess.check_output(['git', 'show', '5c88d9b:model/observed_popularity.py'],
                                         cwd=Path(__file__).resolve().parents[1], text=True, encoding='utf-8')
        legacy = types.ModuleType('legacy_observed_readout')
        legacy.__package__ = 'model'
        exec(compile(source, '<frozen observed model>', 'exec'), legacy.__dict__)
        _, batch = self.fixture()
        for mode in READOUTS[:3]:
            torch.manual_seed(7)
            old = legacy.build_observed_model(mode).eval()
            torch.manual_seed(7)
            new = build_observed_model(mode).eval()
            self.assertEqual(set(old.state_dict()), set(new.state_dict()))
            for key in old.state_dict():
                torch.testing.assert_close(old.state_dict()[key], new.state_dict()[key], atol=0, rtol=0)
            with torch.no_grad():
                inputs = prepare_inputs(batch, new, torch.device('cpu'))
                torch.testing.assert_close(old(**copy.deepcopy(inputs))['popularity'],
                                           new(**copy.deepcopy(inputs))['popularity'], atol=0, rtol=0)

    def test_new_readouts_have_no_unexecuted_head_or_new_parameter_aliases(self):
        import torch
        from model.observed_popularity import build_observed_model
        from training.observed import train_step
        _, batch = self.fixture()
        def aliases(model):
            names = {}
            for name, parameter in model.named_parameters(remove_duplicate=False):
                names.setdefault(id(parameter), []).append(name.removeprefix('upper.'))
            return {frozenset(group) for group in names.values() if len(group) > 1}
        # ConCat already registers shared dynamics through multiple paths.
        # Preserve these original aliases; reject any new wrapper duplication.
        original_aliases = aliases(build_observed_model('h_obs_integral_follower'))
        for mode in READOUTS[3:]:
            model = build_observed_model(mode).train()
            optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
            train_step(model, batch, optimizer, torch.device('cpu'))
            self.assertFalse([name for name, p in model.named_parameters() if p.grad is None])
            self.assertFalse([key for key in model.state_dict() if 'backbone.pred.' in key])
            self.assertEqual(aliases(model), original_aliases)

    def test_readout_concatenates_exact_features_and_baseline_ignores_integral(self):
        import torch
        from torch import nn
        from model.observed_popularity import ObservedPopularityModel
        from model.spatiotemporal import Predictor

        class Backbone(nn.Module):
            def __init__(self):
                super().__init__()
                self.pred = Predictor(64)
                self.h = torch.randn(2, 64)
                self.integral = torch.tensor([[0.], [3.]])
                self.graph = torch.randn(2, 40)

            def encode_observed(self, **kwargs):
                assert kwargs['cascade_label_data'] is None
                return {'h_obs': self.h, 'interval_integrals': self.integral, 'graph_z': self.graph}

        for mode in (mode for mode in READOUTS if mode not in GATED_READOUTS):
            model = ObservedPopularityModel(Backbone(), mode)
            extra = {} if mode not in FOLLOWER_READOUTS else {'fans_x': torch.ones(2, 6, 3),
                       'fans_valid': torch.ones(2, 6, dtype=torch.bool), 'fans_observed': torch.ones(2, dtype=torch.bool)}
            captured = []
            hook = model.pred.linear1.register_forward_pre_hook(lambda module, args: captured.append(args[0].detach()))
            first = model(**extra)['popularity']
            hook.remove()
            torch.testing.assert_close(captured[0][:, :64], model.backbone.h, atol=0, rtol=0)
            if mode != 'h_obs':
                torch.testing.assert_close(captured[0][:, 64:65], torch.log1p(model.backbone.integral))
            else:
                model.backbone.integral.fill_(999)
                torch.testing.assert_close(first, model()['popularity'], atol=0, rtol=0)
            if model.graph_summary_used:
                torch.testing.assert_close(captured[0][:, 129:], model.backbone.graph, atol=0, rtol=0)
                torch.testing.assert_close(captured[0][:, 65:129], model.follower(**{
                    'x': extra['fans_x'], 'valid': extra['fans_valid'], 'observed': extra['fans_observed']}))
            with self.assertRaises(TypeError):
                model(target_bins=torch.ones(2, 7), **extra)
            if mode not in FOLLOWER_READOUTS:
                with self.assertRaises(TypeError):
                    model(fans_x=torch.ones(2, 6, 3))

    def test_two_way_gate_preserves_shared_initialization_rng_and_exact_feature_meaning(self):
        import torch
        from model.observed_popularity import build_observed_model
        from training.observed import prepare_inputs, evaluate
        _, batch = self.fixture()
        torch.manual_seed(7)
        reference = build_observed_model('main_upper').eval()
        reference_rng = torch.get_rng_state().clone()
        torch.manual_seed(7)
        model = build_observed_model('main_upper_no_graph_gate').eval()
        torch.testing.assert_close(torch.get_rng_state(), reference_rng, atol=0, rtol=0)
        old, new = reference.state_dict(), model.state_dict()
        removed_prefixes = ('upper.fusion.graph.', 'upper.fusion.gate.')
        for key, value in old.items():
            if not key.startswith(removed_prefixes):
                torch.testing.assert_close(new[key], value, atol=0, rtol=0)
        self.assertEqual(set(new), {k for k in old if not k.startswith('upper.fusion.graph.')})
        torch.testing.assert_close(model.fusion.gate.weight, reference.fusion.gate.weight[1:, 64:], atol=0, rtol=0)
        torch.testing.assert_close(model.fusion.gate.bias, reference.fusion.gate.bias[1:], atol=0, rtol=0)
        self.assertFalse(hasattr(model.fusion, 'graph'))
        self.assertEqual((model.fusion.gate.in_features, model.fusion.gate.out_features), (128, 2))
        self.assertEqual(sum(p.numel() for p in reference.parameters()) - sum(p.numel() for p in model.parameters()), 2945)
        with torch.no_grad():
            inputs = prepare_inputs(batch, model, torch.device('cpu'))
            out = model(**copy.deepcopy(inputs))
            o = torch.nn.functional.gelu(reference.fusion.observed(torch.cat(
                (out['h_obs'], torch.log1p(out['interval_integrals'].clamp_min(0))), -1)))
            f = reference.fusion.follower(inputs['fans_x'], inputs['fans_valid'], inputs['fans_observed'])
            expected_weights = reference.fusion.gate(torch.cat((torch.zeros_like(o), o, f), -1))[:, 1:].softmax(-1)
            expected_condition = (torch.stack((o, f), 1) * expected_weights[..., None]).sum(1)
            torch.testing.assert_close(out['gate_weights'], expected_weights, atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(out['condition'], expected_condition, atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(out['popularity'], reference.pred(expected_condition).squeeze(-1), atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(out['gate_weights'].sum(-1), torch.ones(2))
            self.assertEqual(out['condition'].shape, (2, 64))
            for graph in (torch.full_like(out['graph_z'], 1e6), torch.full_like(out['graph_z'], float('nan'))):
                changed = model.fusion(graph, out['h_obs'], out['interval_integrals'],
                    inputs['fans_x'], inputs['fans_valid'], inputs['fans_observed'])
                for key in ('gate_weights', 'condition'):
                    torch.testing.assert_close(changed[key], out[key], atol=0, rtol=0)
        metrics, _ = evaluate(model, [batch], torch.device('cpu'))
        summary = metrics['gate_summary']
        self.assertEqual(summary['branch_order'], ['observed', 'follower'])
        self.assertEqual(len(summary['mean']), 2)
        torch.testing.assert_close(torch.tensor(summary['mean']), out['gate_weights'].mean(0))

    def test_removed_summary_has_no_gradient_but_gnns_train_through_concat_without_energy(self):
        import torch
        from model.observed_popularity import build_observed_model
        from training.observed import prepare_inputs, train_step
        _, batch = self.fixture()
        model = build_observed_model('main_upper_no_graph_gate', observed_otreg_strength=0).train()
        out = model(**prepare_inputs(batch, model, torch.device('cpu')))
        out['graph_z'].retain_grad()
        out['popularity'].sum().backward()
        self.assertIsNone(out['graph_z'].grad)
        self.assertTrue(any(p.grad is not None and p.grad.norm() > 0 for p in model.backbone.tweet_gnn.parameters()))
        self.assertTrue(any(p.grad is not None and p.grad.norm() > 0 for p in model.backbone.cascade_gnn.parameters()))
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
        _, _, gradients = train_step(model, batch, optimizer, torch.device('cpu'), diagnose=True)
        self.assertNotIn('graph_projection', gradients)
        self.assertEqual(set(gradients), {'tweet_gnn', 'cascade_gnn', 'observed_concat', 'predictor',
                                         'follower', 'observed_projection', 'gate'})
        for name, result in gradients.items():
            self.assertGreater(result['norm'], 0, name)
            self.assertEqual(result['parameters_without_gradient'], 0, name)

    def test_two_way_preflight_rejects_graph_leaks_into_gate_or_condition(self):
        import torch
        from unittest.mock import patch
        from model.observed_popularity import build_observed_model
        from training.observed import preflight
        for leak in ('gate', 'condition'):
            with self.subTest(leak=leak):
                ds, _ = self.fixture()
                model = build_observed_model('main_upper_no_graph_gate')
                original = model.fusion.forward
                def leaking_fusion(graph_z, *args):
                    result = original(graph_z, *args)
                    extra = .001 * graph_z.mean(-1, keepdim=True)
                    if leak == 'gate':
                        adjustment = torch.cat((extra, torch.zeros_like(extra)), -1)
                        result['gate_weights'] = (result['gate_weights'].log() + adjustment).softmax(-1)
                    else:
                        result['condition'] = result['condition'] + extra
                    return result
                message = 'Unused-graph-gate' if leak == 'gate' else 'Unused-graph-prediction'
                with patch.object(model.fusion, 'forward', side_effect=leaking_fusion):
                    with self.assertRaisesRegex(AssertionError, message + ' isolation check failed'):
                        preflight(model, ds, torch.device('cpu'))

    def test_direct_loss_has_no_auxiliary_terms_and_eval_is_label_isolated(self):
        import torch
        from model.objectives import prediction_terms
        from model.observed_popularity import build_observed_model
        from training.observed import prepare_inputs, evaluate
        _, batch = self.fixture()
        model = build_observed_model().eval()
        with torch.no_grad():
            out = model(**prepare_inputs(batch, model, torch.device('cpu')))
        loss = prediction_terms(out, batch['targets'])
        self.assertEqual(set(loss), {'pop'})
        expected = ((torch.log2(1 + out['popularity']) - torch.log2(1 + batch['targets']['future_increment'])) ** 2).mean()
        torch.testing.assert_close(loss['pop'], expected)
        metrics, predictions = evaluate(model, [batch], torch.device('cpu'))
        changed = copy.deepcopy(batch)
        changed['targets'] = {key: torch.zeros_like(value) for key, value in batch['targets'].items()}
        other_metrics, other_predictions = evaluate(model, [changed], torch.device('cpu'))
        self.assertEqual([p['popularity'] for p in predictions], [p['popularity'] for p in other_predictions])
        self.assertNotEqual(metrics['pop'], other_metrics['pop'])
        self.assertFalse(metrics['stochastic_sampling'])
        changed['model_inputs']['cascade_label_data'] = torch.ones(2)
        with self.assertRaises(ValueError):
            prepare_inputs(changed, model, torch.device('cpu'))

    def test_isolation_comparison_accepts_one_fp32_ulp_but_rejects_real_changes(self):
        import torch
        from training.observed import assert_prediction_isolation
        reference = torch.tensor([0., .65], dtype=torch.float32)
        candidate = torch.nextafter(reference, torch.full_like(reference, float('inf')))
        check = assert_prediction_isolation(reference, candidate, 'Future-label')
        self.assertGreater(check['max_absolute_difference'], 0)
        self.assertLess(check['max_absolute_difference'], 1e-6)
        for changed in (reference + 1e-3, torch.full_like(reference, float('nan'))):
            with self.assertRaisesRegex(AssertionError, 'Future-label isolation check failed'):
                assert_prediction_isolation(reference, changed, 'Future-label')

    def test_gated_preflight_survives_repeated_forward_roundoff(self):
        import torch
        from unittest.mock import patch
        from model.observed_popularity import build_observed_model
        from training.observed import preflight
        ds, _ = self.fixture()
        model = build_observed_model('main_upper')
        predict = model.predict
        calls = 0
        def one_ulp_after_first(**inputs):
            nonlocal calls
            out = predict(**inputs)
            calls += 1
            if calls > 1:
                value = out['popularity']
                out['popularity'] = torch.nextafter(value, torch.full_like(value, float('inf')))
            return out
        with patch.object(model, 'predict', side_effect=one_ulp_after_first):
            result = preflight(model, ds, torch.device('cpu'))
        self.assertEqual(result['status'], 'PREFLIGHT_PASSED')
        self.assertGreater(result['isolation_checks']['future_labels']['max_absolute_difference'], 0)

    def test_gated_preflight_still_rejects_injected_future_label_dependence(self):
        import torch
        from unittest.mock import patch
        from model.observed_popularity import build_observed_model
        from training.observed import preflight, prepare_inputs
        ds, _ = self.fixture()
        model = build_observed_model('main_upper')
        predict = model.predict
        def intentionally_leaking_inputs(batch, model, device):
            inputs = prepare_inputs(batch, model, device)
            inputs['_test_future_label'] = batch['targets']['future_increment'].float()
            return inputs
        def intentionally_leaking_prediction(**inputs):
            target = inputs.pop('_test_future_label')
            out = predict(**inputs)
            out['popularity'] = out['popularity'] + .001 * target
            return out
        # Intentionally bypass the input contract only inside this negative
        # test; production prepare_inputs still rejects labels unconditionally.
        with patch('training.observed.prepare_inputs', side_effect=intentionally_leaking_inputs), \
                patch.object(model, 'predict', side_effect=intentionally_leaking_prediction):
            with self.assertRaisesRegex(AssertionError, 'Future-label isolation check failed'):
                preflight(model, ds, torch.device('cpu'))

    def test_epoch_checkpoint_rng_and_optimizer_roundtrip(self):
        import tempfile
        import torch
        from model.observed_popularity import build_observed_model
        from training.engine import seed_all, capture_rng, restore_rng
        from training.observed import train_step
        _, batch = self.fixture()
        seed_all(7)
        model = build_observed_model().train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=1e-6)
        generator = torch.Generator().manual_seed(7)
        train_step(model, batch, optimizer, torch.device('cpu'))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'last.pth'
            torch.save({'state_dict': model.state_dict(), 'optimizer': optimizer.state_dict(),
                        'rng': capture_rng(generator, torch.device('cpu'))}, path)
            expected, _, _ = train_step(model, batch, optimizer, torch.device('cpu'))
            saved = torch.load(path, weights_only=True)
            clone = build_observed_model().train()
            clone.load_state_dict(saved['state_dict'])
            clone_optimizer = torch.optim.AdamW(clone.parameters(), lr=.001, weight_decay=1e-6)
            clone_optimizer.load_state_dict(saved['optimizer'])
            restore_rng(saved['rng'], generator, torch.device('cpu'))
            actual, _, _ = train_step(clone, batch, clone_optimizer, torch.device('cpu'))
            self.assertAlmostEqual(expected, actual, places=6)
            for key, value in model.state_dict().items():
                torch.testing.assert_close(value, clone.state_dict()[key], atol=2e-6, rtol=2e-6)


if __name__ == '__main__':
    unittest.main()
