"""Literal source-grid checks locally; analytic ODE/target checks need torch."""
import importlib.util
import math
import io
import json
from pathlib import Path
from contextlib import redirect_stdout
import tempfile
import unittest
from unittest.mock import patch

from data_processing.future_labels import cumulative_time_grid, make_config


class CumulativeGridTests(unittest.TestCase):
    def test_seven_bins_use_root_then_observed_and_future_points(self):
        grid = cumulative_time_grid(make_config()['tau_edges'], 10800 / 86400)
        self.assertEqual(grid, [0., 1/8, 2/8, 3/8, 4/8, 5/8, 6/8, 7/8, 1.])
        self.assertEqual([t * 24 for t in grid[1:]], [3, 6, 9, 12, 15, 18, 21, 24])

    def test_single_interval_and_irregular_grid(self):
        self.assertEqual(cumulative_time_grid([1.], .25), [0., .25, 1.])
        self.assertEqual(cumulative_time_grid([.25, .75, 1.], .5), [0., .5, .625, .875, 1.])

    def test_invalid_fractions_and_edges(self):
        for fraction in (0, 1, -.1, float('nan'), float('inf'), True):
            with self.assertRaises(ValueError):
                cumulative_time_grid([1.], fraction)
        for edges in ([], [0., 1.], [.5], [.5, .5, 1.], [1., .5], [float('nan'), 1.], [True]):
            with self.assertRaises(ValueError):
                cumulative_time_grid(edges, .125)

    def test_float64_grid_collapse_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'collapses'):
            cumulative_time_grid([1e-20, 1.], .5)


HAS_NEURAL_RUNTIME = all(importlib.util.find_spec(name) is not None
                         for name in ('torch', 'torchdiffeq', 'torch_geometric'))


@unittest.skipUnless(HAS_NEURAL_RUNTIME, 'requires torch, torchdiffeq and existing model import dependencies')
class CumulativeODETests(unittest.TestCase):
    def test_raw_targets_include_observed_base_and_detach(self):
        import torch
        from model.cumulative_ode import cumulative_log_targets
        observed = torch.tensor([10., 0.], dtype=torch.float64, requires_grad=True)
        bins = torch.tensor([[2., 0., 3., 1., 0., 2., 1.], [0., 1., 0., 0., 0., 0., 0.]],
                            dtype=torch.float64, requires_grad=True)
        target = cumulative_log_targets(observed, bins, reference=torch.zeros(2, 4, dtype=torch.float64))
        counts = [[10, 12, 12, 15, 16, 16, 18, 19], [0, 0, 1, 1, 1, 1, 1, 1]]
        expected = torch.tensor([[math.log2(1 + n) for n in row] for row in counts], dtype=torch.float64)
        torch.testing.assert_close(target, expected, atol=1e-14, rtol=1e-14)
        self.assertFalse(target.requires_grad)
        integer_target = cumulative_log_targets(observed.detach().long(), bins.detach().long(), reference=target)
        torch.testing.assert_close(integer_target, target, atol=0, rtol=0)

    def test_invalid_raw_targets_are_rejected(self):
        import torch
        from model.cumulative_ode import cumulative_log_targets
        reference = torch.zeros(1, 4)
        for observed, bins in ((torch.tensor([1.]), torch.tensor([[.5]])),
                               (torch.tensor([-1.]), torch.tensor([[1.]])),
                               (torch.tensor([1.]), torch.tensor([[float('nan')]])),
                               (torch.tensor([True]), torch.tensor([[True]])),
                               (torch.tensor([1.]), torch.ones(2, 7))):
            with self.assertRaises(ValueError):
                cumulative_log_targets(observed, bins, reference=reference)

    def test_analytic_solve_from_root_and_adjoint_gradients(self):
        import torch
        from model.cumulative_ode import integrate_cumulative_trend

        class LinearDynamics(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.velocity = torch.nn.Parameter(torch.tensor([.5, -.25], dtype=torch.float64))
                self.rate = torch.nn.Parameter(torch.tensor(2., dtype=torch.float64))

            def forward(self, t, states):
                z, r = states
                return self.velocity.expand_as(z), self.rate.expand_as(r)

        times = torch.tensor([1/8, 2/8, 3/8, 4/8, 5/8, 6/8, 7/8, 1.], dtype=torch.float64)
        for batch in (1, 2):
            dynamics = LinearDynamics()
            z0 = torch.tensor([[1., -1.]] * batch, dtype=torch.float64, requires_grad=True)
            result = integrate_cumulative_trend(dynamics, z0, future_edges=[i/7 for i in range(1, 8)],
                                                observation_fraction=1/8, atol=1e-10, rtol=1e-10)
            torch.testing.assert_close(result['log_cumulative'], (2*times).expand(batch, -1), atol=1e-9, rtol=1e-9)
            expected_z = z0[:, None] + times[None, :, None]*dynamics.velocity
            torch.testing.assert_close(result['latent_trajectory'], expected_z, atol=1e-9, rtol=1e-9)
            self.assertTrue((result['log_cumulative'][:, 0] > 0).all())
            self.assertEqual(set(result), {'log_cumulative', 'latent_trajectory'})
            (result['log_cumulative'].sum() + result['latent_trajectory'].sum()).backward()
            torch.testing.assert_close(z0.grad, torch.full_like(z0, 8.), atol=1e-8, rtol=1e-8)
            torch.testing.assert_close(dynamics.velocity.grad, torch.full_like(dynamics.velocity, batch*4.5), atol=1e-8, rtol=1e-8)
            torch.testing.assert_close(dynamics.rate.grad, dynamics.rate.new_tensor(batch*4.5), atol=1e-8, rtol=1e-8)

    def test_existing_positive_rate_dynamics_on_original_time_grid(self):
        import torch
        from model.cumulative_ode import integrate_cumulative_trend
        from model.variational import FutureODEFunc
        dynamics = FutureODEFunc(4).double()
        with torch.no_grad():
            for parameter in dynamics.parameters():
                parameter.zero_()
        z0 = torch.ones(2, 4, dtype=torch.float64)
        result = integrate_cumulative_trend(dynamics, z0, future_edges=[i/7 for i in range(1, 8)],
                                            observation_fraction=1/8, atol=1e-10, rtol=1e-10)
        # mu=0, sigma=.55: the exact half-normal expectation is .55*sqrt(2/pi).
        times = torch.tensor([1/8, 2/8, 3/8, 4/8, 5/8, 6/8, 7/8, 1.], dtype=torch.float64)
        expected = (.55*math.sqrt(2/math.pi)*times).expand(2, -1)
        torch.testing.assert_close(result['log_cumulative'], expected, atol=1e-9, rtol=1e-9)
        torch.testing.assert_close(result['latent_trajectory'], z0[:, None].expand(2, 8, 4), atol=1e-9, rtol=1e-9)

    def failure_fixture(self, kind='decrease'):
        import torch
        from model.variational import FutureODEFunc
        dynamics = FutureODEFunc(4)
        z0 = torch.ones(2, 4)
        latent = torch.ones(9, 2, 4)
        count = torch.arange(9, dtype=torch.float32).reshape(9, 1, 1).expand(9, 2, 1).clone()
        if kind == 'decrease':
            count[4, 1, 0] = count[3, 1, 0] - .001
        elif kind == 'latent_nan':
            latent[3, 0, 0] = float('nan')
        elif kind == 'count_inf':
            count[8, 0, 0] = float('inf')
        return dynamics, z0, latent, count

    def test_failure_separates_nonfinite_and_decreasing_states_without_repair(self):
        from model.cumulative_ode import CumulativeODEError, integrate_cumulative_trend
        for kind in ('decrease', 'latent_nan', 'count_inf'):
            dynamics, z0, latent, count = self.failure_fixture(kind)
            with patch('model.cumulative_ode.odeint_adjoint', return_value=(latent, count)):
                with self.assertRaises(CumulativeODEError) as caught:
                    integrate_cumulative_trend(dynamics, z0, future_edges=[i/7 for i in range(1, 8)],
                                               observation_fraction=1/8, rtol=1e-3, atol=1e-4)
            error = caught.exception
            self.assertIsInstance(error, FloatingPointError)
            json.dumps(error.diagnostics, allow_nan=False)
            self.assertEqual(error.diagnostics['latent_nonfinite'], int(kind == 'latent_nan'))
            self.assertEqual(error.diagnostics['log_count_nonfinite'], int(kind == 'count_inf'))
            self.assertEqual(error.diagnostics['decreasing_intervals'], int(kind == 'decrease'))
            self.assertEqual(error.snapshot['rtol'], 1e-3)
            self.assertEqual(error.snapshot['atol'], 1e-4)
            if kind == 'decrease':
                self.assertEqual(error.diagnostics['examples'][0]['sample_index'], 1)
                self.assertLess(error.diagnostics['min_finite_delta'], -1e-6)

    def test_record_mode_preserves_finite_decreases_and_rejects_nonfinite_states(self):
        import torch
        from model.cumulative_ode import CumulativeODEError, integrate_cumulative_trend
        from training.ode_diagnostics import ODEMonotonicityStats

        for kind in ('decrease', 'latent_nan', 'count_inf'):
            dynamics, z0, latent, count = self.failure_fixture(kind)
            with patch('model.cumulative_ode.odeint_adjoint', return_value=(latent, count)):
                if kind != 'decrease':
                    with self.assertRaises(CumulativeODEError):
                        integrate_cumulative_trend(dynamics, z0, future_edges=[i/7 for i in range(1, 8)],
                                                   observation_fraction=1/8, record_finite_decreases=True)
                    continue
                result = integrate_cumulative_trend(
                    dynamics, z0, future_edges=[i/7 for i in range(1, 8)],
                    observation_fraction=1/8, record_finite_decreases=True)
            torch.testing.assert_close(result['log_cumulative'], count[1:, :, 0].T, rtol=0, atol=0)
            stats = ODEMonotonicityStats('train epoch=1', 'posterior')
            output = io.StringIO()
            with redirect_stdout(output):
                stats.record(result, ['a', 'b'])
            logged = json.loads(output.getvalue().removeprefix('ODE_DECREASE '))
            self.assertEqual(logged['examples'][0]['raw_cascade_id'], 'b')
            self.assertEqual(stats.summary()['decreasing_samples'], 1)
            self.assertEqual(stats.summary()['decreasing_sample_fraction'], .5)

    def test_failure_snapshot_is_isolated_loadable_and_replay_is_bounded(self):
        import torch
        from model.cumulative_ode import CumulativeODEError, integrate_cumulative_trend
        from training.ode_diagnostics import save_ode_failure
        from tools.inspect_ode_failure import main
        dynamics, z0, latent, count = self.failure_fixture()
        with patch('model.cumulative_ode.odeint_adjoint', return_value=(latent, count)):
            with self.assertRaises(CumulativeODEError) as caught:
                integrate_cumulative_trend(dynamics, z0, future_edges=[i/7 for i in range(1, 8)],
                                           observation_fraction=1/8, rtol=1e-3, atol=1e-4)
        root = (Path(__file__).resolve().parents[1]/'outputs').resolve()
        root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='ode_failure_test_', dir=root) as folder:
            self.assertEqual(Path(folder).resolve().parent, root)
            report_path, snapshot_path = save_ode_failure(caught.exception, folder, epoch=3, step=4,
                                                          raw_cascade_ids=['a', 'b'])
            report = json.loads(report_path.read_text(encoding='utf-8'))
            self.assertEqual((report['epoch'], report['step']), (3, 4))
            self.assertFalse(report['resumable_checkpoint'])
            saved = torch.load(snapshot_path, map_location='cpu', weights_only=True)
            z0.zero_()
            self.assertEqual(saved['initial_latent'].sum().item(), 8.)
            self.assertTrue(all(not value.requires_grad for value in saved['state_dict'].values()))
            def solve(func, initial, times, **kwargs):
                states = initial[0].expand(len(times), *initial[0].shape).clone()
                trajectory = times.reshape(-1, 1, 1).expand(-1, len(z0), 1).clone()
                if kwargs['atol'] == 1e-4:
                    trajectory[4, 1, 0] = trajectory[3, 1, 0] - .001
                return states, trajectory
            output = io.StringIO()
            with patch('sys.argv', ['inspect_ode_failure', '--snapshot', str(snapshot_path), '--device', 'cpu']), \
                    patch('model.cumulative_ode.odeint_adjoint', side_effect=solve) as solver, redirect_stdout(output):
                main()
            replay = json.loads(output.getvalue())
            self.assertEqual(solver.call_count, 3)
            self.assertFalse(replay['task_training'])
            self.assertEqual([case['status'] for case in replay['cases']], ['REJECTED', 'VALID', 'VALID'])
            output = io.StringIO()
            with patch('sys.argv', ['inspect_ode_failure', '--snapshot', str(snapshot_path),
                                   '--device', 'cpu', '--check-backward']), \
                    patch('model.cumulative_ode.odeint_adjoint', side_effect=solve), redirect_stdout(output):
                main()
            replay = json.loads(output.getvalue())
            # The mock solver ignores ODE parameters; it must not pass a real gradient check.
            self.assertEqual(replay['cases'][0]['backward']['status'], 'NOT_RUN_INVALID_TRAJECTORY')
            self.assertEqual(replay['cases'][1]['backward']['status'], 'MISSING_GRADIENT')

    def test_new_default_float32_solve_and_adjoint_gradients_are_finite(self):
        import torch
        from model.cumulative_ode import integrate_cumulative_trend
        from model.variational import FutureODEFunc
        torch.manual_seed(43)
        dynamics = FutureODEFunc(4)
        initial = torch.randn(2, 4, requires_grad=True)
        result = integrate_cumulative_trend(dynamics, initial, future_edges=[i/7 for i in range(1, 8)],
                                            observation_fraction=1/8)
        self.assertEqual(result['log_cumulative'].dtype, torch.float32)
        (result['log_cumulative'].square().mean()+result['latent_trajectory'].square().mean()).backward()
        for value in [initial] + list(dynamics.parameters()):
            self.assertIsNotNone(value.grad)
            self.assertTrue(torch.isfinite(value.grad).all())


if __name__ == '__main__':
    unittest.main()
