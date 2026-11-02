"""Compare cleanup to the actual preceding commit, without restoring old files."""
import ast
import copy
import importlib.util
import math
from pathlib import Path
import subprocess
import unittest


ROOT = Path(__file__).resolve().parents[1]
BASE_COMMIT = '48f159f2509b838da664e86628942ec1077cc357'


def previous_tree(path):
    source = subprocess.check_output(['git', '-c', f'safe.directory={ROOT.as_posix()}',
                                      'show', f'{BASE_COMMIT}:{path}'], cwd=ROOT)
    return ast.parse(source.decode('utf-8-sig'))


def named(tree, name):
    return next(node for node in tree.body if getattr(node, 'name', None) == name)


class CleanupStructureTests(unittest.TestCase):
    def test_shared_components_and_active_methods_are_preserved(self):
        previous = previous_tree('model/variational.py')
        current = ast.parse((ROOT/'model/variational.py').read_text(encoding='utf-8-sig'))
        for name in ('positive_integer', 'truncated_normal_mean', 'FutureODEFunc',
                     'MaskedCurveAttention', 'CurveEncoder', 'validate_curve'):
            self.assertEqual(ast.dump(named(previous, name)), ast.dump(named(current, name)), name)
        before = named(previous_tree('model/variational_popularity.py'), 'VariationalPopularityHead')
        after = named(ast.parse((ROOT/'model/variational_popularity.py').read_text(encoding='utf-8-sig')),
                      'VariationalPopularityHead')
        for name in ('_sample', '_solve', 'readout', 'forward', 'predict', 'variational_terms'):
            current_method = copy.deepcopy(named(after, name))
            if name == 'variational_terms':
                # The supervised prior extension adds exactly one readout entry.
                # Every pre-existing statement and return field must stay intact.
                returned = current_method.body[-1].value
                indices = [i for i, key in enumerate(returned.keys)
                           if isinstance(key, ast.Constant) and key.value == 'prior_popularity']
                self.assertEqual(len(indices), 1)
                index = indices[0]
                expected = ast.parse("self.readout(condition, prior_path['log_cumulative'])", mode='eval').body
                self.assertEqual(ast.dump(returned.values[index]), ast.dump(expected))
                returned.keys.pop(index)
                returned.values.pop(index)
            self.assertEqual(ast.dump(named(before, name)), ast.dump(current_method), name)
        old_base = named(previous, 'VariationalFutureHead')
        self.assertEqual(ast.dump(named(old_base, '_normal')), ast.dump(named(after, '_normal')))
        class DirectCondition(ast.NodeTransformer):
            def visit_Call(self, node):
                if (isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name)
                        and node.func.value.id == 'self' and node.func.attr == 'condition_project'):
                    return node.args[0]
                return self.generic_visit(node)
        self.assertEqual(ast.dump(DirectCondition().visit(named(old_base, '_context'))),
                         ast.dump(named(after, '_context')))
        self.assertEqual([ast.unparse(base) for base in after.bases], ['nn.Module'])

    def test_deleted_paths_have_no_remaining_python_imports(self):
        for path in ('model/future.py', 'model/prediction.py', 'tools/validate_deterministic.py',
                     'tools/validate_prediction_summary.py', 'tools/validate_variational.py',
                     'tools/validate_training.py'):
            self.assertFalse((ROOT/path).exists(), path)
        forbidden_modules = {'model.future', 'model.prediction'}
        forbidden_names = {'VariationalFutureHead', 'VariationalTrendModel', 'build_variational_model',
                           'DeterministicFutureHead', 'DeterministicTrendModel', 'build_deterministic_model',
                           'summarize_bins'}
        for folder in ('model', 'training', 'tools', 'tests'):
            for path in (ROOT/folder).rglob('*.py'):
                tree = ast.parse(path.read_text(encoding='utf-8-sig'))
                for node in ast.walk(tree):
                    if isinstance(node, ast.ImportFrom):
                        module = node.module or ''
                        self.assertNotIn(module, forbidden_modules, str(path))
                        if node.level == 1 and path.parent == ROOT/'model':
                            self.assertNotIn(module, {'future', 'prediction'}, str(path))
                        self.assertFalse(forbidden_names.intersection(alias.name for alias in node.names), str(path))
                    elif isinstance(node, ast.Import):
                        self.assertFalse(forbidden_modules.intersection(alias.name for alias in node.names), str(path))


HAS_NEURAL_RUNTIME = all(importlib.util.find_spec(name) is not None
                         for name in ('torch', 'torchdiffeq', 'torch_geometric'))


@unittest.skipUnless(HAS_NEURAL_RUNTIME, 'requires torch, torchdiffeq and existing model import dependencies')
class CleanupNumericalTests(unittest.TestCase):
    def test_previous_v2_weights_predictions_terms_and_gradients(self):
        import torch
        from data_processing.future_labels import cumulative_time_grid
        from model.cumulative_ode import cumulative_log_targets, integrate_cumulative_trend
        from model.variational import CurveEncoder, FutureODEFunc, positive_integer, validate_curve
        from model.variational_popularity import Predictor, VariationalPopularityHead
        from model.vnoip_source.mlp import MLP
        # Compile only the two previous class definitions in memory. No old
        # imports/CLI/readouts run, and no snapshot or helper file is created.
        namespace = {'__name__': 'previous_popularity_fixture', 'math': math, 'torch': torch,
                     'nn': torch.nn, 'F': torch.nn.functional, 'Normal': torch.distributions.Normal,
                     'kl_divergence': torch.distributions.kl_divergence,
                     'CurveEncoder': CurveEncoder, 'FutureODEFunc': FutureODEFunc,
                     'positive_integer': positive_integer, 'validate_curve': validate_curve,
                     'MLP': MLP, 'Predictor': Predictor, 'cumulative_time_grid': cumulative_time_grid,
                     'cumulative_log_targets': cumulative_log_targets,
                     'integrate_cumulative_trend': integrate_cumulative_trend}
        base = named(previous_tree('model/variational.py'), 'VariationalFutureHead')
        head = named(previous_tree('model/variational_popularity.py'), 'VariationalPopularityHead')
        exec(compile(ast.Module(body=[base, head], type_ignores=[]), '<previous v2 head>', 'exec'), namespace)
        previous_head = namespace['VariationalPopularityHead']
        curve = torch.tensor([[[0., 0.], [math.log2(3), .25], [math.log2(11), 1.]],
                              [[0., 0.], [0., 1.], [float('nan'), float('nan')]]], dtype=torch.float64)
        valid = torch.tensor([[True, True, True], [True, True, False]])
        observed = torch.tensor([10, 0])
        bins = torch.tensor([[2, 0, 3, 1, 0, 2, 1], [0, 1, 0, 0, 0, 0, 0]])
        noise = torch.tensor([[.1, -.2, .3, -.4], [-.3, .4, -.1, .2]], dtype=torch.float64)
        for width in (4, 6):
            with self.subTest(condition_hidden=width):
                options = dict(future_bins=7, future_edges=[i/7 for i in range(1, 8)],
                               observation_fraction=1/8, condition_hidden=width, latent_hidden=4,
                               rtol=1e-8, atol=1e-9)
                old = previous_head(**options).double().eval()
                new = VariationalPopularityHead(**options).double().eval()
                new.load_state_dict(old.state_dict(), strict=True)
                self.assertEqual(list(old.state_dict()), list(new.state_dict()))
                condition = torch.linspace(-.3, .4, 2*width, dtype=torch.float64).reshape(2, width)
                before = old.predict(condition, curve, valid, noise=noise)
                after = new.predict(condition, curve, valid, noise=noise)
                self.assertEqual(before.keys(), after.keys())
                for name in before:
                    if torch.is_tensor(before[name]):
                        torch.testing.assert_close(after[name], before[name], atol=0, rtol=0)
                    else:
                        self.assertEqual(after[name], before[name])
                inputs = [condition.clone().requires_grad_(), condition.clone().requires_grad_()]
                results = [module.variational_terms(c, curve, valid, bins, observed_reposts=observed,
                                                     prior_noise=noise, posterior_noise=-noise)
                           for module, c in zip((old, new), inputs)]
                for key in ('popularity', 'prior_mu', 'prior_scale', 'posterior_mu', 'posterior_scale',
                            'target_log_cumulative'):
                    torch.testing.assert_close(results[1][key], results[0][key], atol=0, rtol=0)
                for group in ('prior_path', 'posterior_path', 'loss_terms'):
                    self.assertEqual(results[0][group].keys(), results[1][group].keys())
                    for key in results[0][group]:
                        torch.testing.assert_close(results[1][group][key], results[0][group][key], atol=0, rtol=0)
                for result in results:
                    terms = result['loss_terms']
                    target_popularity = bins.sum(-1).to(result['popularity'])
                    loss = (torch.mean((torch.log2(1+result['popularity']) - torch.log2(1+target_popularity))**2)
                            + .5*(terms['posterior_reconstruction'] + terms['prior_reconstruction'])
                            + .4*(terms['gaussian_kl'] + terms['terminal_alignment']))
                    loss.backward()
                old_parameters, new_parameters = dict(old.named_parameters()), dict(new.named_parameters())
                self.assertEqual(list(old_parameters), list(new_parameters))
                for key, parameter in old_parameters.items():
                    actual = new_parameters[key].grad
                    if parameter.grad is None:
                        self.assertIsNone(actual, key)
                    else:
                        torch.testing.assert_close(actual, parameter.grad, atol=1e-10, rtol=1e-10)
                torch.testing.assert_close(inputs[1].grad, inputs[0].grad, atol=1e-10, rtol=1e-10)


if __name__ == '__main__':
    unittest.main()
