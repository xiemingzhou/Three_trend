"""Independent schedule/compatibility checks and optional real autograd checks."""
import ast
import copy
import importlib.util
import math
from pathlib import Path
import random
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from training.config import CHECKPOINT_SCHEMA
from training.protocol import (COSINE_CHECKPOINT_SCHEMA, UpdateSchedule, checkpoint_protocol,
                               resolve_protocol, restore_schedule, source_cosine_lr, validate_optimizer)

HAS_RUNTIME = all(importlib.util.find_spec(name) is not None
                  for name in ('torch', 'torch_geometric', 'torchdiffeq'))


class ProtocolTests(unittest.TestCase):
    def checkpoint(self, name='vnoip_cosine', count=2, total=8):
        protocol = resolve_protocol(name)
        schedule = UpdateSchedule(protocol, total if name == 'vnoip_cosine' else None)
        for _ in range(count):
            schedule.after_step()
        return {'checkpoint_schema': COSINE_CHECKPOINT_SCHEMA if name == 'vnoip_cosine' else CHECKPOINT_SCHEMA,
                'training_protocol': protocol, 'scheduler_state': schedule.state_dict(),
                'global_step': count, 'epoch': 0, 'history': [{'optimizer_steps': count}]}

    def test_defaults_and_explicit_overrides(self):
        old, new = resolve_protocol(), resolve_protocol('vnoip_cosine')
        self.assertEqual((old['lr'], old['betas'], old['clip_norm']), (.001, [.9, .999], 5.))
        self.assertEqual((new['lr'], new['betas'], new['clip_norm']), (.002, [.9, .98], 0.))
        for p in (old, new):
            self.assertEqual((p['eps'], p['weight_decay'], p['warmup_steps'], p['ema']), (1e-8, 1e-6, 0, False))
        explicit = resolve_protocol('vnoip_cosine', lr=.003, clip_norm=2., weight_decay=0.)
        self.assertEqual((explicit['lr'], explicit['clip_norm'], explicit['weight_decay']), (.003, 2., 0.))

    def test_invalid_values_and_unsupported_protocol_are_rejected(self):
        for key in ('lr', 'clip_norm', 'weight_decay'):
            for value in (-1., float('nan'), float('inf'), True, '1'):
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    resolve_protocol(**{key: value})
        with self.assertRaises(ValueError):
            resolve_protocol(lr=0.)
        with self.assertRaises(ValueError):
            resolve_protocol('unknown')

    def test_hand_lr_values_endpoint_and_formal_budget(self):
        self.assertEqual(source_cosine_lr(0, 8, .002), .002)
        self.assertAlmostEqual(source_cosine_lr(2, 8, .002), .001 * (1 + math.sqrt(2) / 2), places=16)
        self.assertEqual(source_cosine_lr(4, 8, .002), .001)
        self.assertGreater(source_cosine_lr(7, 8, .002), 0.)
        self.assertEqual(source_cosine_lr(8, 8, .002), 0.)
        self.assertEqual(source_cosine_lr(9, 8, .002), 0.)
        self.assertEqual(math.ceil(17248 / 64) * 50, 13500)
        self.assertEqual(source_cosine_lr(6750, 13500, .002), .001)
        for args in [(True, 8, .002), (-1, 8, .002), (0, 0, .002), (0, 8, 0)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                source_cosine_lr(*args)

    def test_actual_source_functions_when_available(self):
        source = Path(__file__).resolve().parents[2] / 'VNOIP-main/VNOIP-main/model/utils/utils.py'
        if not source.exists():
            self.skipTest('Original sibling source not available; independent formula checks still run')
        tree = ast.parse(source.read_text(encoding='utf-8'))
        funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                 and n.name in ('cosine_decay', 'learning_rate_schedule')]
        namespace = {'math': math}
        exec(compile(ast.Module(body=funcs, type_ignores=[]), str(source), 'exec'), namespace)
        for total in (1, 8, 13500):
            for step in sorted(set((0, total // 2, total - 1, total))):
                self.assertEqual(source_cosine_lr(step, total, .002),
                                 namespace['learning_rate_schedule'](step, 0, .002, total))

    def test_step_is_set_before_update_and_counter_commits_afterwards(self):
        schedule = UpdateSchedule(resolve_protocol('vnoip_cosine'), 8)
        optimizer = SimpleNamespace(param_groups=[{'lr': -1}])
        for step in range(8):
            lr = schedule.before_step(optimizer)
            self.assertEqual(schedule.completed_steps, step)
            self.assertEqual(optimizer.param_groups[0]['lr'], source_cosine_lr(step, 8, .002))
            schedule.after_step()
            self.assertEqual(schedule.last_lr, lr)
        with self.assertRaises(ValueError):
            schedule.before_step(optimizer)

    def test_counter_not_consumed_when_optimizer_did_not_succeed(self):
        schedule = UpdateSchedule(resolve_protocol('vnoip_cosine'), 8)
        optimizer = SimpleNamespace(param_groups=[{'lr': 0}])
        schedule.before_step(optimizer)
        self.assertEqual(schedule.completed_steps, 0)
        self.assertIsNone(schedule.last_lr)
        schedule.before_step(optimizer)
        self.assertEqual(optimizer.param_groups[0]['lr'], .002)

    def test_cosine_resume_rejects_budget_protocol_and_corrupt_counters(self):
        saved = self.checkpoint()
        protocol = resolve_protocol('vnoip_cosine')
        restored = UpdateSchedule(protocol, 8)
        restore_schedule(saved, protocol, restored, 2)
        self.assertEqual(restored.next_lr(), source_cosine_lr(2, 8, .002))
        for changed in (UpdateSchedule(protocol, 16), UpdateSchedule(resolve_protocol(), None)):
            with self.assertRaises(ValueError):
                restore_schedule(saved, changed.protocol, changed, 2)
        for key, value in [('global_step', 1), ('epoch', 1), ('history', [{'optimizer_steps': 1}])]:
            corrupt = {**saved, key: value}
            with self.subTest(key=key), self.assertRaises(ValueError):
                restore_schedule(corrupt, protocol, UpdateSchedule(protocol, 8), 2)
        for key, value in [('last_lr', .99), ('completed_steps', 9), ('completed_steps', True)]:
            corrupt = copy.deepcopy(saved)
            corrupt['scheduler_state'][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                checkpoint_protocol(corrupt)

    def test_legacy_v2_missing_metadata_restores_and_may_extend_budget(self):
        protocol = resolve_protocol()
        old = {'checkpoint_schema': CHECKPOINT_SCHEMA, 'epoch': 0,
               'history': [{'optimizer_steps': 2}],
               'training_config': {'lr': .001, 'clip_norm': 5., 'weight_decay': 1e-6}}
        schedule = UpdateSchedule(protocol)
        restore_schedule(old, protocol, schedule, 2)
        for _ in range(100):
            self.assertEqual(schedule.next_lr(), .001)
            schedule.after_step()
        with self.assertRaises(ValueError):
            restore_schedule(old, resolve_protocol('vnoip_cosine'),
                             UpdateSchedule(resolve_protocol('vnoip_cosine'), 8), 2)
        self.assertEqual(checkpoint_protocol(old), protocol)

    def test_v3_requires_its_own_protocol_state_and_is_not_legacy_v2(self):
        saved = self.checkpoint()
        for key in ('training_protocol', 'scheduler_state', 'global_step'):
            bad = dict(saved)
            bad.pop(key)
            with self.subTest(key=key), self.assertRaises(ValueError):
                checkpoint_protocol(bad)
        with self.assertRaises(ValueError):
            checkpoint_protocol({**saved, 'checkpoint_schema': CHECKPOINT_SCHEMA})
        with self.assertRaises(ValueError):
            checkpoint_protocol({'checkpoint_schema': 'trend_training_v1'})

    def test_optimizer_coverage_and_hyperparameters(self):
        parameters = [SimpleNamespace(numel=lambda: 3), SimpleNamespace(numel=lambda: 2)]
        model = SimpleNamespace(parameters=lambda: iter(parameters),
                                named_parameters=lambda: iter(zip(('first', 'second'), parameters)))
        protocol = resolve_protocol('vnoip_cosine')
        group = {'params': parameters, 'lr': .002, 'betas': (.9, .98), 'eps': 1e-8, 'weight_decay': 1e-6}
        result = validate_optimizer(model, SimpleNamespace(param_groups=[group]), protocol, expected_lr=.002)
        self.assertEqual((result['parameter_tensors'], result['parameter_elements'], result['self_attns_parameter_tensors']), (2, 5, 0))
        for change in ({'params': parameters[:1]}, {'params': parameters * 2}, {'betas': (.9, .999)},
                       {'eps': .1}, {'weight_decay': .1}, {'lr': .1}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_optimizer(model, SimpleNamespace(param_groups=[{**group, **change}]), protocol, expected_lr=.002)

    def test_actual_cli_early_stop_selection_and_final_test_order(self):
        script = Path(__file__).resolve().parents[1] / 'tools/train_trends.py'
        tree = ast.parse(script.read_text(encoding='utf-8'))
        main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'main')
        training = next(n for n in main.body if isinstance(n, ast.For) and isinstance(n.iter, ast.Call)
                        and isinstance(n.iter.func, ast.Name) and n.iter.func.id == 'range')
        improved = next(n for n in training.body if isinstance(n, ast.Assign)
                        and any(isinstance(t, ast.Name) and t.id == 'improved' for t in n.targets))
        selection = next(n for n in training.body if isinstance(n, ast.If)
                         and isinstance(n.test, ast.Name) and n.test.id == 'improved')
        stop = next(n for n in training.body if isinstance(n, ast.If)
                    and any(isinstance(x, ast.Break) for x in ast.walk(n)))
        simulation = ast.parse('''
def simulate(values):
    best_pop, best_epoch, stale = float('inf'), -1, 0
    args = SimpleNamespace(patience=10)
    seen = []
    for epoch, value in enumerate(values):
        validation = {'pop': value}
        seen.append(epoch)
    return len(seen), best_pop, best_epoch, stale
''')
        loop = simulation.body[0].body[3]
        loop.body = [loop.body[0], copy.deepcopy(improved), copy.deepcopy(selection), loop.body[1], copy.deepcopy(stop)]
        namespace = {'SimpleNamespace': SimpleNamespace}
        exec(compile(ast.fix_missing_locations(simulation), 'actual_cli_selection', 'exec'), namespace)
        self.assertEqual(namespace['simulate']([3., 2.] + [2.] * 10 + [1.]), (12, 2., 1, 10))
        self.assertEqual(namespace['simulate']([3., 2.] + [2.] * 9 + [1.] + [1.] * 10), (22, 1., 11, 10))
        calls = lambda n: [x for x in ast.walk(n) if isinstance(x, ast.Call)
                           and isinstance(x.func, ast.Name) and x.func.id == 'evaluate']
        self.assertEqual(len(calls(training)), 1)
        self.assertEqual(len(calls(main)), 2)
        final = next(n for n in main.body if isinstance(n, ast.If) and isinstance(n.test, ast.UnaryOp)
                     and isinstance(n.test.operand, ast.Attribute) and n.test.operand.attr == 'skip_test')
        self.assertLess(main.body.index(training), main.body.index(final))
        restored_best = next(i for i, n in enumerate(main.body) if isinstance(n, ast.Expr)
                             and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Attribute)
                             and n.value.func.attr == 'load_state_dict')
        self.assertLess(restored_best, main.body.index(final))

    def test_old_main_loader_rejects_new_schema(self):
        import subprocess
        root = Path(__file__).resolve().parents[1]
        source = subprocess.check_output(['git', '-c', 'safe.directory=' + root.as_posix(), '-C', str(root),
                                          'show', 'e7b1985:training/engine.py'], text=True, encoding='utf-8')
        node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)
                    and n.name == 'load_training_checkpoint')
        payload = self.checkpoint()
        namespace = {'torch': SimpleNamespace(load=lambda *a, **kw: payload), 'CHECKPOINT_SCHEMA': CHECKPOINT_SCHEMA}
        exec(compile(ast.Module(body=[node], type_ignores=[]), 'old_main_loader', 'exec'), namespace)
        with self.assertRaisesRegex(ValueError, 'Incompatible checkpoint'):
            namespace['load_training_checkpoint']('unused', 'cpu')

    def test_loader_uses_cpu_even_for_a_cuda_resume_request(self):
        # Execute the actual loader without importing the unavailable neural stack.
        script = Path(__file__).resolve().parents[1] / 'training/engine.py'
        node = next(n for n in ast.parse(script.read_text(encoding='utf-8')).body
                    if isinstance(n, ast.FunctionDef) and n.name == 'load_training_checkpoint')
        calls = []
        payload = self.checkpoint()
        def fake_load(path, **kwargs):
            calls.append(kwargs)
            return payload
        namespace = {'torch': SimpleNamespace(load=fake_load), 'checkpoint_protocol': checkpoint_protocol}
        exec(compile(ast.Module(body=[node], type_ignores=[]), 'actual_cpu_loader', 'exec'), namespace)
        for requested_device in ('cpu', 'cuda:0', 'cuda:3'):
            self.assertIs(namespace['load_training_checkpoint']('unused', requested_device), payload)
            self.assertEqual(calls[-1], {'map_location': 'cpu', 'weights_only': True})


@unittest.skipUnless(HAS_RUNTIME, 'requires torch, torchdiffeq and torch_geometric')
class ProtocolAutogradTests(unittest.TestCase):
    def test_cuda_resume_keeps_step_on_cpu_and_moments_on_parameter_device(self):
        import tempfile
        import torch
        from training.engine import load_training_checkpoint, train_step
        from training.protocol import build_optimizer
        if not torch.cuda.is_available():
            self.skipTest('Requires a CUDA device for mixed CPU-step/GPU-moment regression')
        device = torch.device('cuda:0')
        x = torch.tensor([[.2, -.3], [.4, .1]], device=device)
        y = torch.tensor([[.7], [-.2]], device=device)
        def forward(model, *unused):
            return {}, {'objective': (model(x) - y).square().mean()}
        for name in ('legacy_fixed', 'vnoip_cosine'):
            with self.subTest(protocol=name), tempfile.TemporaryDirectory() as folder:
                torch.manual_seed(19)
                model = torch.nn.Linear(2, 1).to(device)
                protocol = resolve_protocol(name)
                optimizer = build_optimizer(model, protocol)
                schedule = UpdateSchedule(protocol, 4 if name == 'vnoip_cosine' else None)
                with patch('training.engine.train_forward', side_effect=forward):
                    train_step(model, 'variational', {}, optimizer, device, None, protocol['clip_norm'], schedule)
                path = Path(folder) / 'state.pth'
                torch.save({'checkpoint_schema': COSINE_CHECKPOINT_SCHEMA if name == 'vnoip_cosine' else CHECKPOINT_SCHEMA,
                            'training_protocol': protocol, 'scheduler_state': schedule.state_dict(), 'global_step': 1,
                            'state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict()}, path)
                saved = load_training_checkpoint(path, device)
                self.assertTrue(all(v.device.type == 'cpu' for v in saved['state_dict'].values()))
                clone = torch.nn.Linear(2, 1).to(device)
                clone.load_state_dict(saved['state_dict'])
                cloned_optimizer = build_optimizer(clone, protocol)
                cloned_optimizer.load_state_dict(saved['optimizer_state_dict'])
                restored = UpdateSchedule(protocol, schedule.total_steps)
                restored.load_state_dict(saved['scheduler_state'])
                def compare_states():
                    expected, actual = optimizer.state_dict(), cloned_optimizer.state_dict()
                    self.assertEqual(expected['param_groups'], actual['param_groups'])
                    for key, state in expected['state'].items():
                        self.assertEqual(state['step'].device.type, 'cpu')
                        self.assertEqual(actual['state'][key]['step'].device.type, 'cpu')
                        for field in ('exp_avg', 'exp_avg_sq'):
                            self.assertEqual(actual['state'][key][field].device, device)
                        for field, value in state.items():
                            torch.testing.assert_close(actual['state'][key][field], value, atol=1e-7, rtol=1e-6)
                compare_states()
                with patch('training.engine.train_forward', side_effect=forward):
                    train_step(model, 'variational', {}, optimizer, device, None, protocol['clip_norm'], schedule)
                    train_step(clone, 'variational', {}, cloned_optimizer, device, None, protocol['clip_norm'], restored)
                compare_states()
                self.assertEqual(schedule.state_dict(), restored.state_dict())
                for key, value in model.state_dict().items():
                    torch.testing.assert_close(clone.state_dict()[key], value, atol=1e-7, rtol=1e-6)

    def test_disabled_clipping_and_actual_lr_order(self):
        import torch
        from training.engine import train_step
        from training.protocol import build_optimizer
        model = torch.nn.Linear(1, 1, bias=False)
        protocol = resolve_protocol('vnoip_cosine')
        optimizer = build_optimizer(model, protocol)
        schedule = UpdateSchedule(protocol, 8)
        device = torch.device('cpu')
        seen = []
        original_step = optimizer.step
        def step(*a, **kw):
            seen.append((schedule.completed_steps, optimizer.param_groups[0]['lr'], model.weight.grad.item()))
            return original_step(*a, **kw)
        with patch.object(optimizer, 'step', side_effect=step), patch('training.engine.train_forward') as forward:
            for i in range(2):
                forward.return_value = ({}, {'objective': (model.weight * 100).sum()})
                _, norm = train_step(model, 'variational', {}, optimizer, device, None, 0., schedule)
                self.assertEqual(norm, 100.)
                self.assertEqual(seen[-1], (i, source_cosine_lr(i, 8, .002), 100.))
                self.assertEqual(schedule.completed_steps, i + 1)
        with patch('training.engine.train_forward', return_value=({}, {'objective': (model.weight * 100).sum()})):
            train_step(model, 'variational', {}, optimizer, device, None, 5.)
            self.assertLessEqual(model.weight.grad.item(), 5.00001)
        before = schedule.completed_steps
        with patch('training.engine.train_forward', return_value=({}, {'objective': (model.weight * float('inf')).sum()})):
            with self.assertRaises(FloatingPointError):
                train_step(model, 'variational', {}, optimizer, device, None, 0., schedule)
        self.assertEqual(schedule.completed_steps, before)
        with patch('training.engine.train_forward', return_value=({}, {'objective': model.weight.sum()})), \
                patch.object(optimizer, 'step', side_effect=RuntimeError('failed update')):
            with self.assertRaisesRegex(RuntimeError, 'failed update'):
                train_step(model, 'variational', {}, optimizer, device, None, 0., schedule)
        self.assertEqual(schedule.completed_steps, before)

    def test_model_forward_loss_and_legacy_update_remain_unchanged(self):
        import torch
        from test_popularity_training import PopularityTrainingTests
        from training.engine import train_forward, train_step
        from training.config import ObjectiveWeights
        from training.protocol import build_optimizer
        model, batch = PopularityTrainingTests().fixture()
        clone = copy.deepcopy(model)
        weights, device = ObjectiveWeights(), torch.device('cpu')
        prior, post = torch.zeros(2, 4), torch.ones(2, 4) * .1
        model.eval()
        a, la = train_forward(model, 'variational', batch, device, weights, prior, post)
        for name in ('legacy_fixed', 'vnoip_cosine'):
            build_optimizer(model, resolve_protocol(name))
            b, lb = train_forward(model, 'variational', batch, device, weights, prior, post)
            torch.testing.assert_close(a['popularity'], b['popularity'], atol=0, rtol=0)
            for key in la:
                torch.testing.assert_close(la[key], lb[key], atol=0, rtol=0)
        model.train(); clone.train()
        old = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=1e-6)
        new = build_optimizer(clone, resolve_protocol())
        state = torch.get_rng_state()
        train_step(model, 'variational', batch, old, device, weights, 5.)
        torch.set_rng_state(state)
        train_step(clone, 'variational', batch, new, device, weights, 5., UpdateSchedule(resolve_protocol()))
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, clone.state_dict()[key], atol=0, rtol=0)

    def test_disk_resume_model_optimizer_schedule_rng_and_loader_order(self):
        import tempfile
        import numpy as np
        import torch
        from test_popularity_training import PopularityTrainingTests
        from training.config import ObjectiveWeights
        from training.engine import (checkpoint_payload, load_training_checkpoint,
                                     restore_rng, seed_all, train_step)
        from training.protocol import build_optimizer
        model, batch = PopularityTrainingTests().fixture()
        model.train()
        protocol, device, weights = resolve_protocol('vnoip_cosine'), torch.device('cpu'), ObjectiveWeights()
        seed_all(71)
        generator = torch.Generator().manual_seed(71)
        optimizer, schedule = build_optimizer(model, protocol), UpdateSchedule(protocol, 8)
        train_step(model, 'variational', batch, optimizer, device, weights, 0., schedule)
        def draw():
            order = torch.cat([row[0] for row in torch.utils.data.DataLoader(
                torch.utils.data.TensorDataset(torch.arange(9)), batch_size=3,
                shuffle=True, generator=generator)]).tolist()
            return (random.random(), np.random.rand(), torch.rand(1).item(),
                    order)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'last.pth'
            torch.save(checkpoint_payload(model, optimizer, 'variational', batch['target_config'], {}, weights,
                generator, checkpoint_kind='protocol_diagnostic', training_protocol=protocol,
                scheduler_state=schedule.state_dict(), global_step=1, epoch=0,
                history=[{'optimizer_steps': 1}]), path)
            expected_draw = draw()
            expected_loss, _ = train_step(model, 'variational', batch, optimizer, device, weights, 0., schedule)
            saved = load_training_checkpoint(path, device)
            self.assertEqual(saved['checkpoint_schema'], COSINE_CHECKPOINT_SCHEMA)
            clone, _ = PopularityTrainingTests().fixture()
            clone.load_state_dict(saved['state_dict'], strict=True)
            clone.train()
            cloned_optimizer = build_optimizer(clone, protocol)
            cloned_optimizer.load_state_dict(saved['optimizer_state_dict'])
            restored = UpdateSchedule(protocol, 8)
            restore_schedule(saved, protocol, restored, 1)
            restore_rng(saved['rng_state'], generator, device)
            self.assertEqual(draw(), expected_draw)
            actual_loss, _ = train_step(clone, 'variational', batch, cloned_optimizer, device, weights, 0., restored)
            self.assertEqual(restored.state_dict(), schedule.state_dict())
            for key in expected_loss:
                self.assertAlmostEqual(expected_loss[key], actual_loss[key], places=5)
            for key, value in model.state_dict().items():
                torch.testing.assert_close(value, clone.state_dict()[key], atol=2e-6, rtol=2e-6)
            a, b = optimizer.state_dict(), cloned_optimizer.state_dict()
            self.assertEqual(a['param_groups'], b['param_groups'])
            for key, state in a['state'].items():
                for name, value in state.items():
                    torch.testing.assert_close(value, b['state'][key][name], atol=2e-6, rtol=2e-6)


if __name__ == '__main__':
    unittest.main()
