"""Scalar training contract: independent loss arithmetic and staged engine checks.

Small diagnostic encoder only; real GNN/cache integration belongs to step 6.
"""
import copy
import importlib.util
import math
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch


HAS_NEURAL_RUNTIME = all(importlib.util.find_spec(name) is not None
                         for name in ('torch', 'torchdiffeq', 'torch_geometric'))


@unittest.skipUnless(HAS_NEURAL_RUNTIME, 'requires torch, torchdiffeq and existing model import dependencies')
class PopularityTrainingTests(unittest.TestCase):
    def test_observed_energy_strength_changes_gradient_not_forward(self):
        import torch
        from model.temporal.concat_neural import TimeVariableODE

        class ConstantDrift(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.rate = torch.nn.Parameter(torch.tensor(2.))

            def forward(self, time, states):
                return tuple(torch.ones_like(state) * self.rate for state in states)

        outputs = []
        for strength in (0., .0001, .1):
            drift = ConstantDrift()
            solver = TimeVariableODE(drift, atol=1e-6, rtol=1e-6, energy_regularization=strength)
            trajectory, = solver.integrate(torch.tensor([0.]), torch.tensor([1.]),
                                            (torch.zeros(1, 1),))
            endpoint = trajectory[-1].sum()
            endpoint.backward()
            # x(1)=w; E=w^2, hence d(x+lambda*E)/dw=1+2*lambda*w.
            self.assertAlmostEqual(float(endpoint.detach()), 2., places=4)
            self.assertAlmostEqual(float(drift.rate.grad), 1 + 4 * strength, places=4)
            outputs.append(endpoint.detach())
        torch.testing.assert_close(outputs[0], outputs[-1], atol=1e-5, rtol=1e-5)

    def labels(self, bins):
        return {'future_bin_counts': bins, 'future_increment': bins.sum(-1),
                'future_cumulative': bins.cumsum(-1)}

    def fixture(self):
        import torch
        from data_processing.future_labels import make_config
        from model.variational_popularity import VariationalPopularityModel
        class Encoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.fusion = torch.nn.Module()
                self.fusion.observed = torch.nn.Linear(4, 4)

            def forward(self, features, cascade_label_data, **unused):
                assert cascade_label_data is None
                return {'condition': self.fusion.observed(features)}

        torch.manual_seed(234)
        task = make_config()
        model = VariationalPopularityModel(Encoder(), 7, task['tau_edges'], 1/8,
                                           latent_hidden=4, rtol=1e-6, atol=1e-7)
        batch = {'model_inputs': {'features': torch.tensor([[.2, -.1, .4, .3], [.5, .2, -.3, .1]]),
                                  'mask': torch.ones(2, 1, dtype=torch.bool)},
                 'fans_x': torch.zeros(2, 6, 3), 'fans_valid': torch.ones(2, 6, dtype=torch.bool),
                 'fans_observed': torch.zeros(2, dtype=torch.bool), 'raw_cascade_ids': ['a', 'b'],
                 'follower_rows': [{'observed_positions_seconds': [(0, 0.), (1, 30.), (2, 40.)]},
                                   {'observed_positions_seconds': [(0, 0.)]}],
                 'target_config': task,
                 'targets': self.labels(torch.tensor([[2, 0, 3, 1, 0, 2, 1], [0, 1, 0, 0, 0, 0, 0]]))}
        return model, batch

    def test_hand_posterior_loss_coefficients_and_gradients(self):
        import torch
        from model.objectives import task_objective
        from training.config import ObjectiveWeights
        prediction = torch.tensor([0., 3.], dtype=torch.float64, requires_grad=True)
        bins = torch.tensor([[3., 0.], [0., 8.]], dtype=torch.float64, requires_grad=True)
        names = ('gaussian_kl', 'terminal_alignment', 'posterior_reconstruction', 'prior_reconstruction')
        auxiliary = {name: prediction.new_tensor(value, requires_grad=True)
                     for name, value in zip(names, (2., 3., 4., 5.))}
        generated = {'popularity': prediction, 'prediction_source': 'posterior', 'loss_terms': auxiliary,
                     'prior_path': object()}  # The scalar objective must never inspect this path.
        actual = task_objective('variational', generated, self.labels(bins))
        expected_pop = (4 + (2-math.log2(9))**2) / 2
        self.assertAlmostEqual(actual['pop'].item(), expected_pop, places=13)
        self.assertAlmostEqual(actual['objective'].item(), expected_pop + .4*(2+3) + .5*(4+5), places=13)
        self.assertEqual(set(actual), {'objective', 'pop', *names})
        actual['objective'].backward()
        expected_gradient = [-2/math.log(2), (2-math.log2(9))/(4*math.log(2))]
        torch.testing.assert_close(prediction.grad, prediction.new_tensor(expected_gradient), atol=1e-13, rtol=1e-13)
        self.assertIsNone(bins.grad)
        for name in names:
            self.assertEqual(auxiliary[name].grad.item(), .4 if name in names[:2] else .5)
        unweighted = task_objective('variational', generated, self.labels(bins), ObjectiveWeights(0., 0.))
        torch.testing.assert_close(unweighted['objective'], actual['pop'], atol=0, rtol=0)

    def test_rejects_broadcast_invalid_targets_and_prior_main_supervision(self):
        import torch
        from model.objectives import prediction_terms, task_objective
        target = self.labels(torch.tensor([[0, 1], [2, 0]]))
        for prediction in (torch.zeros(2, 1), torch.zeros(1), torch.tensor([-1., 2.]),
                           torch.tensor([float('nan'), 2.]), torch.tensor([0, 2])):
            with self.assertRaises(ValueError):
                prediction_terms({'popularity': prediction}, target)
        for bad in ({**target, 'future_increment': target['future_increment'][:, None]},
                    {**target, 'future_cumulative': torch.zeros(2, 2)},
                    self.labels(torch.full((2, 2), .5))):
            with self.assertRaises(ValueError):
                prediction_terms({'popularity': torch.zeros(2)}, bad)
        with self.assertRaisesRegex(ValueError, 'posterior'):
            task_objective('variational', {'popularity': torch.zeros(2), 'prediction_source': 'prior'}, target)

    def test_engine_uses_new_factory_and_full_raw_observed_counts(self):
        import torch
        from training.config import ObjectiveWeights, model_config
        from training.engine import build_model, prepare_inputs, train_forward
        model, batch = self.fixture()
        with patch('training.engine.build_variational_popularity_model', return_value=model) as factory:
            self.assertIs(build_model('variational', batch['target_config'], torch.device('cpu')), model)
            factory.assert_called_once_with(**model_config('variational', batch['target_config']))
        actual_model = build_model('variational', batch['target_config'], torch.device('cpu'))
        self.assertEqual((actual_model.head.rtol, actual_model.head.atol), (1e-5, 1e-7))
        self.assertIsInstance(actual_model, type(model))
        self.assertEqual(actual_model.head.future_bins, 7)
        self.assertEqual(actual_model.head.pred.linear1.in_features, 72)
        self.assertTrue(hasattr(actual_model.encoder.fusion, 'follower'))
        self.assertEqual(actual_model.encoder.backbone.attribute_graph_direction, 'bidirectional')
        self.assertEqual(actual_model.encoder.backbone.temporal_model.ode_solver.energy_regularization, .1)
        # Checkpoint the actual setting, even when it differs from the new default.
        from training.engine import checkpoint_payload
        actual_model.encoder.backbone.attribute_graph_direction = 'outward'
        saved = checkpoint_payload(actual_model, torch.optim.AdamW(actual_model.parameters()), 'variational',
            batch['target_config'], {}, ObjectiveWeights(), torch.Generator().manual_seed(7))
        self.assertEqual(saved['model_config']['attribute_graph_direction'], 'outward')
        reduced = build_model('variational', batch['target_config'], torch.device('cpu'),
                              observed_otreg_strength=.0001)
        self.assertEqual(reduced.encoder.backbone.temporal_model.ode_solver.energy_regularization, .0001)
        self.assertEqual((reduced.head.rtol, reduced.head.atol), (1e-5, 1e-7))
        # Persist the live solver's value rather than silently recording the default.
        reduced.encoder.backbone.temporal_model.ode_solver.energy_regularization = .0002
        reduced_saved = checkpoint_payload(reduced, torch.optim.AdamW(reduced.parameters()), 'variational',
            batch['target_config'], {}, ObjectiveWeights(), torch.Generator().manual_seed(7))
        self.assertEqual(reduced_saved['model_config']['observed_otreg_strength'], .0002)
        inputs = prepare_inputs(batch, 'variational', torch.device('cpu'))
        self.assertFalse(set(batch['targets']).intersection(inputs))
        self.assertNotIn('cascade_label_data', inputs)
        model.eval()
        with patch.object(model, 'variational_terms', wraps=model.variational_terms) as call:
            generated, losses = train_forward(model, 'variational', batch, torch.device('cpu'),
                                               ObjectiveWeights(), torch.zeros(2, 4), torch.zeros(2, 4))
        self.assertEqual(call.call_args.kwargs['observed_reposts'].tolist(), [2, 0])
        self.assertEqual(call.call_args.kwargs['target_bins'].dtype, torch.int64)
        self.assertEqual(generated['prediction_source'], 'posterior')
        target = generated['target_log_cumulative'].detach().tolist()
        for key, path in (('posterior_reconstruction', 'posterior_path'), ('prior_reconstruction', 'prior_path')):
            actual = generated[path]['log_cumulative'].detach().tolist()
            hand_mean = sum((a-t)**2 for row, targets in zip(actual, target) for a, t in zip(row, targets)) / 16
            self.assertAlmostEqual(losses[key].item(), hand_mean, places=5)
        losses['objective'].backward()
        for network in (model.head.prior_distribution, model.head.post_distribution,
                        model.head.intensity_ode_func, model.head.pred, model.encoder):
            gradients = [p.grad for p in network.parameters() if p.grad is not None]
            self.assertTrue(gradients and all(torch.isfinite(g).all() for g in gradients))
            self.assertGreater(sum(g.abs().sum().item() for g in gradients), 0)
        changed = copy.deepcopy(batch)
        changed['model_inputs']['cascade_label_data'] = batch['targets']['future_increment']
        with self.assertRaises(ValueError):
            prepare_inputs(changed, 'variational', torch.device('cpu'))

    def test_two_way_variational_fusion_ignores_graph_summary_and_trains_both_gnns(self):
        import torch
        from torch_geometric.data import Data
        from training.config import ObjectiveWeights
        from training.engine import build_model, evaluate, prepare_inputs, train_forward

        _, batch = self.fixture()
        batch['model_inputs'] = {
            'cascade_local_data': torch.randn(2, 3, 40),
            'cascade_global_data': torch.randn(2, 3, 40),
            'mask': torch.tensor([[1, 1, 1], [1, 0, 0]], dtype=torch.bool),
            'cascade_time_data': torch.tensor([[0., 30/10800, 40/10800], [0., 0., 0.]]),
            'cascade_user_data': torch.tensor([1., 10., 2., 1.]).expand(2, 3, 4),
            'cascade_text_data': torch.randn(2, 3, 768),
            'cascade_image_data': torch.zeros(2, 3, 1, 512),
            'mask_image_data': torch.zeros(2, 3, 1),
            'cascade_pyG_data': [Data(edge_index=torch.tensor([[0, 0], [1, 2]])),
                                 Data(edge_index=torch.empty(2, 0, dtype=torch.long))],
        }
        device = torch.device('cpu')
        model = build_model('variational', batch['target_config'], device, fusion='observed-follower')
        backbone = model.encoder.backbone
        model.eval()
        inputs = prepare_inputs(batch, 'variational', device)
        observed_inputs = {k: v for k, v in inputs.items() if k not in ('observed_curve', 'observed_valid')}
        with torch.no_grad():
            encoded = model.encode_context(observed_inputs)
            original = backbone.encode_observed

            def changed_summary(*args, **kwargs):
                output = original(*args, **kwargs)
                return {**output, 'graph_z': output['graph_z'] + 100.}

            with patch.object(backbone, 'encode_observed', side_effect=changed_summary):
                altered = model.encode_context(observed_inputs)
        self.assertEqual(encoded['condition'].shape, (2, 64))
        self.assertEqual(encoded['gate_weights'].shape, (2, 2))
        self.assertFalse(hasattr(model.encoder.fusion, 'graph'))
        torch.testing.assert_close(encoded['gate_weights'].sum(-1), torch.ones(2))
        for key in ('condition', 'gate_weights'):
            torch.testing.assert_close(encoded[key], altered[key], rtol=0, atol=0)

        model.train()
        noise = torch.zeros(2, model.head.latent_hidden)
        generated, losses = train_forward(model, 'variational', batch, device,
                                          ObjectiveWeights(tpp_beta=.1), noise, noise)
        self.assertEqual(generated['prediction_source'], 'posterior')
        # The two-way condition retains the same ConCat likelihood and event mask.
        from model.objectives import task_objective
        base = task_objective('variational', generated, batch['targets'], ObjectiveWeights())
        loglik = generated['unvalidated_loglik']
        loglik.retain_grad()
        self.assertEqual(int(losses['tpp_event_count']), 4)
        torch.testing.assert_close(losses['tpp_nll'], -loglik.sum() / 4)
        torch.testing.assert_close(losses['objective'], base['objective'] + .1 * losses['tpp_nll'])
        losses['objective'].backward()
        torch.testing.assert_close(loglik.grad, torch.full_like(loglik, -.1 / 4))
        for gnn in (backbone.tweet_gnn, backbone.cascade_gnn):
            gradients = [p.grad for p in gnn.parameters() if p.grad is not None]
            self.assertTrue(gradients and all(torch.isfinite(g).all() for g in gradients))
            self.assertGreater(sum(g.abs().sum().item() for g in gradients), 0.)
        with patch.object(model.head.post_distribution, 'forward', side_effect=AssertionError('posterior used')):
            metrics, _ = evaluate(model, 'variational', [batch], device, seed=7)
        self.assertFalse(metrics['posterior_used'])

    def test_single_noise_is_stable_by_id_and_batch_partition(self):
        import torch
        from training.engine import fixed_prior_noise
        device = torch.device('cpu')
        state = torch.get_rng_state()
        together = fixed_prior_noise(['a', 'b'], 4, 11, device)
        separate = torch.cat([fixed_prior_noise([cid], 4, 11, device) for cid in ('a', 'b')])
        self.assertEqual(together.shape, (2, 4))
        torch.testing.assert_close(together, separate, atol=0, rtol=0)
        torch.testing.assert_close(torch.get_rng_state(), state, atol=0, rtol=0)
        self.assertFalse(torch.equal(together[0], together[1]))

    def test_indexed_noise_preserves_baseline_and_has_independent_stable_draws(self):
        import hashlib
        import torch
        from training.engine import fixed_prior_noise
        device = torch.device('cpu')
        legacy = []
        for cid in ('a', 'b'):
            digest = hashlib.sha256(f'11:{cid}'.encode('utf-8')).digest()
            generator = torch.Generator().manual_seed(int.from_bytes(digest[:8], 'big') % (2 ** 63))
            legacy.append(torch.randn(4, generator=generator))
        baseline = fixed_prior_noise(['a', 'b'], 4, 11, device)
        torch.testing.assert_close(baseline, torch.stack(legacy), atol=0, rtol=0)
        state = torch.get_rng_state()
        indexed = fixed_prior_noise(['a', 'b'], 4, 11, device, sample_index=1)
        separate = torch.cat([fixed_prior_noise([cid], 4, 11, device, sample_index=1) for cid in ('a', 'b')])
        torch.testing.assert_close(indexed, separate, atol=0, rtol=0)
        torch.testing.assert_close(state, torch.get_rng_state(), atol=0, rtol=0)
        self.assertFalse(torch.equal(indexed, baseline))
        self.assertFalse(torch.equal(indexed, fixed_prior_noise(['a', 'b'], 4, 11, device, sample_index=2)))
        for value in (-1, True, .5):
            with self.assertRaises(ValueError):
                fixed_prior_noise(['a'], 4, 11, device, sample_index=value)

    def test_e1_reuses_context_and_odes_without_changing_baseline_or_weights(self):
        import torch
        from training.engine import evaluate, prepare_inputs
        from training.prior_evaluation import predict_prior_strategies
        model, batch = self.fixture()
        model.eval()
        state = {name: value.clone() for name, value in model.state_dict().items()}
        inputs = prepare_inputs(batch, 'variational', torch.device('cpu'))
        def reject_posterior(*unused):
            raise AssertionError('E1 used posterior')
        hook = model.head.post_distribution.register_forward_hook(reject_posterior)
        try:
            with patch.object(model, 'encode_context', wraps=model.encode_context) as encoder, \
                    patch.object(model.head, '_context', wraps=model.head._context) as context, \
                    patch.object(model.head, '_solve', wraps=model.head._solve) as solve, \
                    patch.object(model.head, '_sample', wraps=model.head._sample) as sample:
                output, _ = predict_prior_strategies(model, inputs, batch['raw_cascade_ids'], 11)
            self.assertEqual(encoder.call_count, 1)
            self.assertEqual(context.call_count, 1)
            self.assertEqual(solve.call_count, 5)  # one mean plus four MC; single reuses MC sample zero
            self.assertTrue(torch.equal(sample.call_args_list[1].args[1], torch.zeros(2, 4)))
            metrics, rows = evaluate(model, 'variational', [batch], torch.device('cpu'), 11)
            torch.testing.assert_close(output['fixed_single'], torch.tensor([r['popularity'] for r in rows]),
                                       atol=1e-6, rtol=1e-6)
            mean, _ = predict_prior_strategies(model, inputs, batch['raw_cascade_ids'], 11,
                                              strategies=('latent_mean',))
            torch.testing.assert_close(mean['latent_mean'], output['latent_mean'], atol=0, rtol=0)
            self.assertTrue((output['mc_raw_mean'] + 1e-6 >= output['mc_log_mean']).all())
            for name, value in state.items():
                torch.testing.assert_close(model.state_dict()[name], value, atol=0, rtol=0)
            self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))
        finally:
            hook.remove()

    def test_e1_metrics_are_label_independent_inference_and_restore_mode(self):
        import torch
        from training.prior_evaluation import evaluate_prior_strategies
        model, batch = self.fixture()
        model.train()
        first, _ = evaluate_prior_strategies(model, 'variational', [batch], torch.device('cpu'), 11, log_every=0)
        self.assertTrue(model.training)
        changed = copy.deepcopy(batch)
        changed['targets'] = self.labels(torch.zeros(2, 7, dtype=torch.int64))
        second, _ = evaluate_prior_strategies(model, 'variational', [changed], torch.device('cpu'), 11, log_every=0)
        for name in first:
            self.assertEqual([r['popularity'] for r in first[name]['predictions']],
                             [r['popularity'] for r in second[name]['predictions']])
            self.assertNotEqual(first[name]['metrics']['log2']['msle'], second[name]['metrics']['log2']['msle'])
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            evaluate_prior_strategies(model, 'variational', [batch, batch], torch.device('cpu'), 11,
                                      strategies=('fixed_single',), log_every=0)
        self.assertTrue(model.training)

    def test_e1_arithmetic_and_log_averages_share_the_same_draws(self):
        import torch
        from training.engine import prepare_inputs
        from training.prior_evaluation import predict_prior_strategies
        model, batch = self.fixture()
        model.eval()
        inputs = prepare_inputs(batch, 'variational', torch.device('cpu'))
        # Call order: fixed draw zero, latent mean, fixed draws one through three.
        draws = [torch.tensor(values) for values in ([0., 8.], [3., 4.], [8., 0.], [0., 8.], [8., 0.])]
        with patch.object(model.head, '_solve', return_value={'log_cumulative': torch.zeros(2, 8)}) as solve, \
                patch.object(model.head, 'readout', side_effect=draws):
            output, _ = predict_prior_strategies(model, inputs, batch['raw_cascade_ids'], 11)
        self.assertEqual(solve.call_count, 5)
        torch.testing.assert_close(output['fixed_single'], torch.tensor([0., 8.]))
        torch.testing.assert_close(output['latent_mean'], torch.tensor([3., 4.]))
        torch.testing.assert_close(output['mc_raw_mean'], torch.tensor([4., 4.]))
        torch.testing.assert_close(output['mc_log_mean'], torch.tensor([2., 2.]))

    def test_evaluation_is_prior_only_repeatable_and_labels_follow_prediction(self):
        import torch
        from training.engine import evaluate
        model, batch = self.fixture()
        model.train()
        def reject_posterior(*unused):
            raise AssertionError('Evaluation invoked posterior')
        hook = model.head.post_distribution.register_forward_hook(reject_posterior)
        try:
            with patch.object(model, 'predict', wraps=model.predict) as call:
                metrics, predictions = evaluate(model, 'variational', [batch], torch.device('cpu'), 11)
            self.assertTrue(model.training)
            self.assertEqual(call.call_count, 1)
            self.assertEqual(call.call_args.kwargs['noise'].shape, (2, 4))
            self.assertNotIn('num_samples', call.call_args.kwargs)
            repeat, repeated = evaluate(model, 'variational', [batch], torch.device('cpu'), 11)
            self.assertEqual(metrics, repeat)
            self.assertEqual(predictions, repeated)
            changed = copy.deepcopy(batch)
            changed['targets'] = self.labels(torch.zeros(2, 7, dtype=torch.int64))
            changed_metrics, changed_predictions = evaluate(model, 'variational', [changed], torch.device('cpu'), 11)
            self.assertEqual([p['popularity'] for p in predictions], [p['popularity'] for p in changed_predictions])
            self.assertNotEqual(metrics['pop'], changed_metrics['pop'])
            self.assertEqual(metrics['samples'], 1)
            self.assertFalse(metrics['posterior_used'])
            self.assertNotIn('bins', metrics)
            self.assertEqual(set(predictions[0]), {'raw_cascade_id', 'popularity', 'target_popularity'})
        finally:
            hook.remove()

    def test_mmcas_metrics_match_actual_source_and_mark_undefined_values(self):
        import numpy as np
        from model.utils import utils
        from training.metrics import mmcas_metrics
        prediction, target = [0., 3., 8.], [3., 0., 15.]
        actual = mmcas_metrics(prediction, target)
        for name in ('msle', 'male', 'pcc', 'mape', 'smape', 'r2'):
            source = getattr(utils, name)(np.array(prediction)[:, None], np.array(target)[:, None])
            self.assertEqual(actual[name], float(np.asarray(source).reshape(-1)[0]))
        single = mmcas_metrics([0.], [0.])
        self.assertIsNone(single['pcc'])
        self.assertIsNone(single['r2'])
        self.assertEqual(single['msle'], 0.)

    def test_optimizer_rng_disk_resume_and_old_checkpoint_rejection(self):
        import numpy as np
        import torch
        from training.config import CHECKPOINT_SCHEMA, ObjectiveWeights
        from training.engine import (checkpoint_payload, load_training_checkpoint, restore_rng,
                                     seed_all, train_step)
        model, batch = self.fixture()
        seed_all(17)
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        weights = ObjectiveWeights()
        device = torch.device('cpu')
        generator = torch.Generator().manual_seed(17)
        train_step(model, 'variational', batch, optimizer, device, weights)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'last.pth'
            torch.save(checkpoint_payload(model, optimizer, 'variational', batch['target_config'], {}, weights,
                                           generator, checkpoint_kind='diagnostic'), path)
            def draw():
                return (random.random(), np.random.rand(), torch.rand(1).item(),
                        torch.randperm(5, generator=generator).tolist())
            expected_draw = draw()
            expected_losses, _ = train_step(model, 'variational', batch, optimizer, device, weights)
            saved = load_training_checkpoint(path, device)
            self.assertEqual(saved['checkpoint_schema'], CHECKPOINT_SCHEMA)
            self.assertEqual(saved['model_config']['rtol'], model.head.rtol)
            self.assertEqual(saved['model_config']['atol'], model.head.atol)
            clone, _ = self.fixture()
            clone.load_state_dict(saved['state_dict'], strict=True)
            clone.train()
            cloned_optimizer = torch.optim.AdamW(clone.parameters(), lr=1e-3)
            cloned_optimizer.load_state_dict(saved['optimizer_state_dict'])
            restore_rng(saved['rng_state'], generator, device)
            self.assertEqual(draw(), expected_draw)
            actual_losses, _ = train_step(clone, 'variational', batch, cloned_optimizer, device, weights)
            for name in expected_losses:
                self.assertAlmostEqual(actual_losses[name], expected_losses[name], places=5)
            for name, expected in model.state_dict().items():
                torch.testing.assert_close(clone.state_dict()[name], expected, atol=2e-6, rtol=2e-6)
            actual_optimizer = cloned_optimizer.state_dict()
            expected_optimizer = optimizer.state_dict()
            self.assertEqual(actual_optimizer['param_groups'], expected_optimizer['param_groups'])
            for key, state in expected_optimizer['state'].items():
                for name, value in state.items():
                    torch.testing.assert_close(actual_optimizer['state'][key][name], value, atol=2e-6, rtol=2e-6)
            torch.save({**saved, 'checkpoint_schema': 'trend_training_v1'}, path)
            with self.assertRaisesRegex(ValueError, 'Incompatible checkpoint'):
                load_training_checkpoint(path, device)


if __name__ == '__main__':
    unittest.main()
