"""Source readout structure locally; scalar-head mechanisms on neural runtime."""
import ast
import copy
import importlib.util
import math
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]


def source_class(tree, name):
    return next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)


def method(cls, name):
    return next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name)


def seq_layers(cls):
    return next(n.value for n in method(cls, '__init__').body if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Attribute) and t.attr == 'seq_feature' for t in n.targets))


class SourceReadoutTests(unittest.TestCase):
    def test_predictor_and_sequence_layers_match_source(self):
        original = ast.parse((ROOT/'tools/reference_vnoip.py').read_text(encoding='utf-8-sig'))
        current = ast.parse((ROOT/'model/variational_popularity.py').read_text(encoding='utf-8-sig'))
        old, new = source_class(original, 'Predictor'), source_class(current, 'Predictor')
        # super(Predictor,self) and super() differ only in Python spelling.
        for name, offset in (('__init__', 1), ('forward', 0)):
            self.assertEqual([ast.dump(n) for n in method(old, name).body[offset:]],
                             [ast.dump(n) for n in method(new, name).body[offset:]])
        self.assertEqual(ast.dump(seq_layers(source_class(original, 'VNOIP'))),
                         ast.dump(seq_layers(source_class(current, 'VariationalPopularityHead'))))


HAS_NEURAL_RUNTIME = all(importlib.util.find_spec(name) is not None
                         for name in ('torch', 'torchdiffeq', 'torch_geometric'))


@unittest.skipUnless(HAS_NEURAL_RUNTIME, 'requires torch, torchdiffeq and existing model import dependencies')
class PopularityHeadTests(unittest.TestCase):
    def setUp(self):
        import torch
        torch.manual_seed(1234)
        self.condition = torch.tensor([[.2, -.1, .4, .3], [.5, .2, -.3, .1]], dtype=torch.float64)
        self.curve = torch.tensor([[[0., 0.], [math.log2(3), .25], [math.log2(11), 1.]],
                                   [[0., 0.], [0., 1.], [float('nan'), float('nan')]]], dtype=torch.float64)
        self.valid = torch.tensor([[True, True, True], [True, True, False]])
        self.observed = torch.tensor([10, 0])
        self.bins = torch.tensor([[2, 0, 3, 1, 0, 2, 1], [0, 1, 0, 0, 0, 0, 0]])
        self.noise = torch.zeros(2, 4, dtype=torch.float64)

    def head(self, condition_hidden=4):
        from model.variational_popularity import VariationalPopularityHead
        return VariationalPopularityHead(7, [i/7 for i in range(1, 8)], 1/8,
                                          condition_hidden=condition_hidden, latent_hidden=4,
                                          atol=1e-8, rtol=1e-8).double().eval()

    def train_result(self, head, bins=None):
        return head.variational_terms(self.condition, self.curve, self.valid,
                                      self.bins if bins is None else bins,
                                      observed_reposts=self.observed,
                                      prior_noise=self.noise, posterior_noise=self.noise)

    def test_source_readout_weight_parity_and_default_dimensions(self):
        import torch
        from types import SimpleNamespace
        head = self.head(condition_hidden=64)
        tree = ast.parse((ROOT/'tools/reference_vnoip.py').read_text(encoding='utf-8-sig'))
        namespace = {'nn': torch.nn, 'F': torch.nn.functional}
        cls = source_class(tree, 'Predictor')
        exec(compile(ast.Module(body=[cls], type_ignores=[]), '<source Predictor>', 'exec'), namespace)
        reference_pred = namespace['Predictor'](72).double()
        reference_pred.load_state_dict(head.pred.state_dict())
        assignment = ast.Assign(targets=[ast.Attribute(value=ast.Name(id='self', ctx=ast.Load()),
                                                       attr='seq_feature', ctx=ast.Store())],
                                value=seq_layers(source_class(tree, 'VNOIP')))
        namespace.update(self=SimpleNamespace(), num_units=8)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[assignment], type_ignores=[])),
                     '<source seq_feature>', 'exec'), namespace)
        reference_seq = namespace['self'].seq_feature.double()
        reference_seq.load_state_dict(head.seq_feature.state_dict())
        c, trend = torch.randn(2, 64, dtype=torch.float64), torch.randn(2, 8, dtype=torch.float64)
        expected = reference_pred(torch.cat((c, reference_seq(trend)), -1)).squeeze(-1)
        torch.testing.assert_close(head.readout(c, trend), expected, atol=0, rtol=0)
        self.assertEqual((head.pred.linear1.in_features, head.pred.linear1.out_features), (72, 144))
        self.assertEqual((head.pred.linear2.out_features, head.pred.linear3.out_features), (72, 1))

    def test_condition_enters_both_distributions_without_projection(self):
        import torch
        from model.variational_popularity import VariationalPopularityHead
        for width in (4, 6):
            with self.subTest(condition_hidden=width):
                head = self.head(condition_hidden=width)
                condition = torch.cat((self.condition, self.condition[:, :width-4]), -1)
                encodings, contexts = [], []
                hooks = [head.curve_encoder.register_forward_hook(
                    lambda module, args, out: encodings.append(out.detach().clone()))]
                hooks.extend(network.register_forward_pre_hook(
                    lambda module, args: contexts.append(args[0].detach().clone()))
                    for network in (head.prior_distribution, head.post_distribution))
                try:
                    head.variational_terms(condition, self.curve, self.valid, self.bins,
                                           observed_reposts=self.observed,
                                           prior_noise=self.noise, posterior_noise=self.noise)
                finally:
                    for hook in hooks:
                        hook.remove()
                self.assertEqual(len(contexts), 2)
                for context, encoding in zip(contexts, encodings):
                    torch.testing.assert_close(context, torch.cat((encoding, condition), -1), atol=0, rtol=0)
                self.assertIsInstance(head.condition_project, torch.nn.Identity)
                self.assertFalse(any(key.startswith('condition_project.') for key in head.state_dict()))
                self.assertEqual(head.prior_distribution.linears[0].in_features, 4+width)
                self.assertEqual(head.post_distribution.linears[0].in_features, 4+width)
        default = VariationalPopularityHead(7, [i/7 for i in range(1, 8)], 1/8)
        for network in (default.prior_distribution, default.post_distribution):
            self.assertEqual([(layer.in_features, layer.out_features) for layer in network.linears],
                             [(128, 128)] * 3)
        self.assertEqual(sum(p.numel() for p in default.condition_project.parameters()), 0)

    def test_source_order_samples_q_then_p_before_solving_q_then_p(self):
        import torch
        head = self.head()
        events, draws, solved = [], [], []
        original_sample, original_solve = head._sample, head._solve
        def tracked_sample(distribution, noise=None):
            events.append('sample')
            z = original_sample(distribution, noise)
            draws.append((distribution, z))
            return z
        def tracked_solve(z):
            events.append('solve')
            solved.append(z)
            return original_solve(z)
        head._sample, head._solve = tracked_sample, tracked_solve
        initial_rng = torch.get_rng_state()
        result = head.variational_terms(self.condition, self.curve, self.valid, self.bins,
                                        observed_reposts=self.observed)
        self.assertEqual(events, ['sample', 'sample', 'solve', 'solve'])
        self.assertIs(draws[0][0].loc, result['posterior_mu'])
        self.assertIs(draws[1][0].loc, result['prior_mu'])
        self.assertIs(solved[0], draws[0][1])
        self.assertIs(solved[1], draws[1][1])
        # Run the original two Normal.rsample calls from the same RNG state.
        # eval mode disables attention dropout, so no earlier draw intervenes.
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(initial_rng)
            expected_q = draws[0][0].rsample()
            expected_p = draws[1][0].rsample()
        torch.testing.assert_close(draws[0][1], expected_q, atol=0, rtol=0)
        torch.testing.assert_close(draws[1][1], expected_p, atol=0, rtol=0)

    def test_predict_is_prior_only_in_both_modes_and_samples_once(self):
        import torch
        head = self.head()
        calls = []
        handle = head.intensity_ode_func.register_forward_hook(lambda *args: calls.append(1))
        def reject_posterior(*args):
            raise AssertionError('Prediction called posterior network')
        post_hook = head.post_distribution.register_forward_hook(reject_posterior)
        solves = []
        original_solve = head._solve
        def counted_solve(*args, **kwargs):
            solves.append(1)
            return original_solve(*args, **kwargs)
        head._solve = counted_solve
        for mode in (False, True):
            head.train(mode)
            out = head.predict(self.condition, self.curve, self.valid,
                               noise=None if mode else self.noise)
            self.assertEqual(out['prediction_source'], 'prior')
            self.assertEqual(out['popularity'].shape, (2,))
            self.assertEqual(out['log_cumulative'].shape, (2, 8))
            self.assertTrue(torch.isfinite(out['popularity']).all() and (out['popularity'] > 0).all())
            self.assertFalse({'bins', 'total', 'cumulative_increment'}.intersection(out))
        self.assertEqual(len(solves), 2)
        self.assertTrue(calls)
        post_hook.remove()
        handle.remove()
        with self.assertRaises(TypeError):
            head.predict(self.condition, self.curve, self.valid, num_samples=2)

    def test_posterior_curve_packing_and_cumulative_target(self):
        import torch
        head = self.head()
        curves = []
        handle = head.curve_encoder.register_forward_pre_hook(
            lambda module, args: curves.append((args[0].detach().clone(), args[1].clone())))
        result = self.train_result(head)
        handle.remove()
        self.assertEqual(len(curves), 2)
        expected_counts = [[10, 12, 12, 15, 16, 16, 18, 19], [0, 0, 1, 1, 1, 1, 1, 1]]
        target = torch.tensor([[math.log2(1+n) for n in row] for row in expected_counts], dtype=torch.float64)
        torch.testing.assert_close(result['target_log_cumulative'], target, atol=1e-14, rtol=1e-14)
        combined, valid = curves[1]
        for row, length in enumerate((3, 2)):
            torch.testing.assert_close(combined[row, length:, 0][:7], target[row, 1:])
            torch.testing.assert_close(combined[row, length:length+7, 1],
                                       torch.tensor([2/8, 3/8, 4/8, 5/8, 6/8, 7/8, 1.], dtype=torch.float64))
            self.assertEqual(valid[row].sum().item(), length+7)
            self.assertEqual(combined[row, length-1, 1].item(), 1/8)
        self.assertEqual(result['prediction_source'], 'posterior')
        torch.testing.assert_close(result['popularity'],
                                   head.readout(self.condition, result['posterior_path']['log_cumulative']), atol=0, rtol=0)

    def test_changed_targets_affect_posterior_not_prior(self):
        import torch
        head = self.head()
        # An explicit curve summary isolates data dependence from random attention weights.
        class CurveSummary(torch.nn.Module):
            def forward(self, curve, valid):
                clean = curve.masked_fill(~valid[..., None], 0)
                values = clean.sum(1)/valid.sum(1, keepdim=True)
                return torch.cat((values, values), -1)
        head.curve_encoder = CurveSummary()
        head.post_distribution = torch.nn.Linear(8, 8, bias=False).double()
        with torch.no_grad():
            head.post_distribution.weight.zero_()
            head.post_distribution.weight[:4, :4].copy_(torch.eye(4, dtype=torch.float64))
        changed = self.bins.clone()
        changed[:, 0] += 100
        first, second = self.train_result(head), self.train_result(head, changed)
        torch.testing.assert_close(first['prior_mu'], second['prior_mu'], atol=0, rtol=0)
        torch.testing.assert_close(first['prior_path']['log_cumulative'],
                                   second['prior_path']['log_cumulative'], atol=0, rtol=0)
        self.assertGreater((first['posterior_mu']-second['posterior_mu']).abs().max().item(), .01)

    def test_main_popularity_gradient_reaches_posterior_ode_encoder_not_prior_or_labels(self):
        import torch
        from model.variational_popularity import VariationalPopularityModel
        class Encoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.fusion = torch.nn.Module()
                self.fusion.graph = torch.nn.Linear(4, 4)
            def forward(self, features, cascade_label_data, cascade_id_data=None):
                assert cascade_label_data is None
                return {'condition': self.fusion.graph(features)}
        model = VariationalPopularityModel(Encoder(), 7, [i/7 for i in range(1, 8)], 1/8,
                                           latent_hidden=4, atol=1e-8, rtol=1e-8).double().eval()
        with torch.no_grad():
            for network in (model.head.seq_feature, model.head.pred):
                for parameter in network.parameters():
                    parameter.fill_(.1)
            for parameter in model.head.intensity_ode_func.parameters():
                parameter.zero_()
            model.head.intensity_ode_func.dec_net[0].weight[0, 0] = .5
            model.head.intensity_ode_func.dec_net[2].weight[0, 0] = .5
        observed = self.observed.double().requires_grad_()
        bins = self.bins.double().requires_grad_()
        result = model.variational_terms(features=self.condition, observed_curve=self.curve,
                                         observed_valid=self.valid, target_bins=bins, observed_reposts=observed,
                                         prior_noise=self.noise, posterior_noise=self.noise)
        loss = torch.nn.functional.mse_loss(torch.log2(1+result['popularity']),
                                            torch.log2(1+bins.detach().sum(-1)))
        loss.backward()
        for network in (model.head.post_distribution, model.head.intensity_ode_func,
                        model.head.pred, model.encoder):
            gradients = [p.grad for p in network.parameters() if p.grad is not None]
            self.assertTrue(gradients and all(torch.isfinite(g).all() for g in gradients))
            self.assertGreater(sum(g.abs().sum().item() for g in gradients), 0)
        self.assertTrue(all(p.grad is None for p in model.head.prior_distribution.parameters()))
        self.assertIsNone(observed.grad)
        self.assertIsNone(bins.grad)

    def test_padding_single_batch_and_state_reload(self):
        import torch
        head = self.head()
        expected = head.predict(self.condition, self.curve, self.valid, noise=self.noise)
        changed = self.curve.clone()
        changed[1, 2] = 1e6
        actual = head.predict(self.condition, changed, self.valid, noise=self.noise)
        torch.testing.assert_close(actual['popularity'], expected['popularity'], atol=0, rtol=0)
        one = head.predict(self.condition[:1], self.curve[:1], self.valid[:1], noise=self.noise[:1])
        self.assertEqual(one['popularity'].shape, (1,))
        clone = self.head()
        clone.load_state_dict(copy.deepcopy(head.state_dict()), strict=True)
        reloaded = clone.predict(self.condition, self.curve, self.valid, noise=self.noise)
        torch.testing.assert_close(reloaded['popularity'], expected['popularity'], atol=0, rtol=0)

    def test_invalid_count_noise_and_prediction_targets_are_rejected(self):
        import torch
        from model.variational_popularity import VariationalPopularityModel
        head = self.head()
        with self.assertRaisesRegex(ValueError, 'observed count'):
            head.variational_terms(self.condition, self.curve, self.valid, self.bins,
                                   observed_reposts=self.observed+1)
        with self.assertRaises(ValueError):
            head.predict(self.condition, self.curve, self.valid, noise=self.noise[None])
        with self.assertRaises(TypeError):
            head.predict(self.condition, self.curve, self.valid, target_bins=self.bins)
        model = VariationalPopularityModel.__new__(VariationalPopularityModel)
        torch.nn.Module.__init__(model)
        for name in ('cascade_label_data', 'target_bins', 'targets', 'future_bin_counts',
                     'future_increment', 'future_cumulative', 'seq', 'cum_seq', 'label'):
            with self.assertRaises(TypeError):
                model.encode_context({name: self.bins})


if __name__ == '__main__':
    unittest.main()
