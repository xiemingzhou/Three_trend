"""⑪ shared count-space readout and both real observed prediction routes.

Uses the already audited ⑫ task config/ID join. No task objective or training;
the diagnostic backward checks only that the new readout preserves gradients.
"""
import argparse
import copy
import json
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from model.prediction import summarize_bins
from model.future import build_deterministic_model
from model.variational import build_variational_model
from model.utils.follower_data import FollowerCascadeData
from model.utils.future_data import FutureTargetData, future_collate_fn
from model.utils.observed_curve import collate_observed_curves
from data_processing.future_labels import FutureLabelIndex


def expect_error(kind, function):
    try:
        function()
    except kind:
        return
    raise AssertionError(f'Expected {kind.__name__}')


def check_summary(out):
    bins, total, cumulative = out['bins'], out['total'], out['cumulative_increment']
    assert total.shape == bins.shape[:-1] and cumulative.shape == bins.shape
    assert all(value.dtype == bins.dtype and value.device == bins.device for value in (total, cumulative))
    assert torch.isfinite(total).all() and torch.isfinite(cumulative).all()
    assert (bins >= 0).all() and (cumulative.diff(dim=-1) >= 0).all()
    torch.testing.assert_close(total, cumulative[..., -1], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(total, bins.sum(-1), atol=0, rtol=0)
    torch.testing.assert_close(cumulative, bins.cumsum(-1), atol=0, rtol=0)


def hand_checks(device):
    bins = torch.tensor([[2., 3., 0., 4.]], device=device, requires_grad=True)
    out = summarize_bins(bins)
    assert out['bins'] is bins  # preserve original values/storage/autograd
    torch.testing.assert_close(out['total'], bins.new_tensor([9.]), atol=0, rtol=0)
    torch.testing.assert_close(out['cumulative_increment'], bins.new_tensor([[2., 5., 5., 9.]]), atol=0, rtol=0)
    (out['total'].sum() + out['cumulative_increment'].sum()).backward()
    torch.testing.assert_close(bins.grad, bins.new_tensor([[5., 4., 3., 2.]]), atol=0, rtol=0)
    for value in (torch.zeros(1, 1, device=device), torch.zeros(3, 2, 1, device=device),
                  torch.tensor([[0., .5, 1.25]], dtype=torch.float64, device=device)):
        check_summary(summarize_bins(value))
    # Count-space Monte Carlo mean, not mean(log count) then inverse transform.
    samples = torch.tensor([[[0., 8.]], [[8., 0.]]], device=device)
    per_sample = summarize_bins(samples)
    point = summarize_bins(samples.mean(0))
    torch.testing.assert_close(point['bins'], samples.new_tensor([[4., 4.]]), atol=0, rtol=0)
    torch.testing.assert_close(point['total'], samples.new_tensor([8.]), atol=0, rtol=0)
    torch.testing.assert_close(point['cumulative_increment'], samples.new_tensor([[4., 8.]]), atol=0, rtol=0)
    torch.testing.assert_close(point['total'], per_sample['total'].mean(0))
    torch.testing.assert_close(point['cumulative_increment'], per_sample['cumulative_increment'].mean(0))
    for bad in ([1., 2.], torch.zeros(2, device=device), torch.zeros(0, 2, device=device),
                torch.zeros(1, 0, device=device), torch.zeros(1, 1, 1, 1, device=device),
                torch.zeros(1, 2, dtype=torch.int64, device=device),
                torch.tensor([[-1., 2.]], device=device),
                torch.tensor([[float('nan')]], device=device), torch.tensor([[float('inf')]], device=device)):
        expect_error(ValueError, lambda: summarize_bins(bad))
    huge = torch.full((1, 3), torch.finfo(torch.float32).max, device=device)
    expect_error(FloatingPointError, lambda: summarize_bins(huge))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--target-cache', type=Path, required=True)
    parser.add_argument('--graph-data', default='mmcas_Twitter')
    parser.add_argument('--follower-cache', type=Path, required=True)
    parser.add_argument('--global-cache', type=Path, required=True)
    parser.add_argument('--samples', type=int, default=3)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--deterministic-checkpoint', type=Path, help='Optional existing ⑩ model.pth for strict backward-compatible load')
    parser.add_argument('--variational-checkpoint', type=Path, help='Optional existing ⑨ model.pth for strict backward-compatible load')
    args = parser.parse_args()
    if args.samples < 2:
        parser.error('Need at least two samples to test sample aggregation')
    device = torch.device(args.device)
    torch.manual_seed(7)
    hand_checks(device)
    with args.target_cache.open('rb') as handle:
        index = FutureLabelIndex(pickle.load(handle))
    task = index.config
    observed = FollowerCascadeData(SimpleNamespace(data=args.graph_data), args.follower_cache,
                                  args.global_cache, observation_time=f'{task["observation_seconds"]:g}', seq_len=100)
    ds = FutureTargetData(observed, args.target_cache, expected_config=task)
    lengths = [len(row) for row in observed.base.cascade_local_data]
    if len(ds) < 2 or min(lengths) == max(lengths):
        raise ValueError('Need two real samples with unequal graph lengths')
    selected = [min(range(len(ds)), key=lengths.__getitem__), max(range(len(ds)), key=lengths.__getitem__)]
    feature_keys = {'cascade_local_data', 'cascade_global_data', 'cascade_time_data',
                    'cascade_user_data', 'cascade_text_data', 'cascade_image_data'}
    def batch(indices, route):
        value = future_collate_fn([ds[i] for i in indices])
        base = {key: v.to(device=device, dtype=torch.float32) if key in feature_keys
                else v.to(device) if torch.is_tensor(v) else copy.deepcopy(v)
                for key, v in value['model_inputs'].items()}
        result = {**base, 't0': torch.tensor([0.], device=device), 't1': torch.tensor([1.], device=device),
                  **{key: value[key].to(device) for key in ('fans_x', 'fans_valid', 'fans_observed')}}
        if route == 'variational':
            curve, valid = collate_observed_curves(value['follower_rows'], task['observation_seconds'], device=device)
            result.update(observed_curve=curve, observed_valid=valid)
        return result
    Path('outputs').mkdir(exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix='prediction_summary_validation_', dir='outputs'))
    route_reports = {}
    for route in ('deterministic', 'variational'):
        config = {'future_bins': task['future_bins']}
        factory = build_deterministic_model
        if route == 'variational':
            factory = build_variational_model
            config.update(future_edges=task['tau_edges'], observation_seconds=task['observation_seconds'],
                          prediction_seconds=task['prediction_seconds'])
        model = factory(**config).to(device).eval()
        old_checkpoint = getattr(args, route + '_checkpoint')
        if old_checkpoint:
            old = torch.load(old_checkpoint, map_location=device, weights_only=True)
            old_config = old['model_config']
            if old_config['future_bins'] != task['future_bins']:
                raise ValueError('Historical checkpoint K differs from target task')
            if route == 'variational' and any(old_config[key] != config[key]
                                              for key in ('future_edges', 'observation_seconds', 'prediction_seconds')):
                raise ValueError('Historical VNOIP checkpoint time grid differs from target task')
            model.load_state_dict(old['state_dict'], strict=True)
        noise = torch.randn(args.samples, 2, 64, device=device)
        def predict(indices):
            kwargs = {'num_samples': args.samples, 'noise': noise[:, :len(indices)]} if route == 'variational' else {}
            return model.predict(**batch(indices, route), **kwargs)
        with torch.no_grad():
            predict(selected)  # initialize inherited ActNorm once
            for indices in (selected[:1], selected):
                out = predict(indices)
                check_summary(out)
                assert out['total'].shape == (len(indices),)
                assert out['bins'].shape == (len(indices), task['future_bins'])
                if route == 'deterministic':
                    # New readout leaves the old deterministic head exact.
                    torch.testing.assert_close(out['bins'], model.head(out['condition']), atol=0, rtol=0)
                else:
                    samples = {'bins': out['samples_bins'], 'total': out['sample_total'],
                               'cumulative_increment': out['sample_cumulative_increment']}
                    check_summary(samples)
                    torch.testing.assert_close(out['bins'], out['samples_bins'].mean(0), atol=0, rtol=0)
                    torch.testing.assert_close(out['total'], out['sample_total'].mean(0))
                    torch.testing.assert_close(out['cumulative_increment'], out['sample_cumulative_increment'].mean(0))
                    torch.testing.assert_close(out['sample_cumulative_increment'], out['sample_trajectory_counts'][..., 1:], atol=2e-5, rtol=1e-4)
            baseline = predict(selected)
            inputs = batch(selected, route)
            kwargs = {'num_samples': args.samples, 'noise': noise} if route == 'variational' else {}
            expect_error(TypeError, lambda: model.predict(**inputs, **kwargs, target_bins=torch.zeros(2, task['future_bins'], device=device)))
            poisoned = {**inputs, 'cascade_label_data': object()}
            after = model.predict(**poisoned, **kwargs)
            for key in ('bins', 'total', 'cumulative_increment'):
                torch.testing.assert_close(after[key], baseline[key])
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        head_parameter = (model.head.future[-1].weight if route == 'deterministic'
                          else model.head.prior_distribution.linears[-1].weight)
        checked = {'head': head_parameter, 'follower': model.encoder.fusion.follower.project.weight,
                   'observed': model.encoder.fusion.observed.weight, 'graph': model.encoder.backbone.cg.linear1.weight}
        before = {name: value.detach().clone() for name, value in checked.items()}
        out = predict(selected)
        # Isolated gradient diagnostic, with no target/loss module or task training.
        (out['total'].square().mean() + out['cumulative_increment'].square().mean()).backward()
        for name, parameter in model.named_parameters():
            if parameter.grad is not None:
                assert torch.isfinite(parameter.grad).all(), name
        for name, parameter in checked.items():
            assert parameter.grad is not None and parameter.grad.abs().sum() > 0, name
        optimizer.step()
        for name, parameter in checked.items():
            assert not torch.equal(before[name], parameter), name
        checkpoint = run_dir / (route + '.pth')
        torch.save({'state_dict': model.state_dict(), 'model_config': config}, checkpoint)
        saved = torch.load(checkpoint, map_location=device, weights_only=True)
        restored = factory(**saved['model_config']).to(device).eval()
        restored.load_state_dict(saved['state_dict'], strict=True)
        with torch.no_grad():
            original = predict(selected)
            kwargs = {'num_samples': args.samples, 'noise': noise} if route == 'variational' else {}
            reloaded = restored.predict(**batch(selected, route), **kwargs)
            for key in ('bins', 'total', 'cumulative_increment'):
                torch.testing.assert_close(original[key], reloaded[key], atol=1e-5, rtol=1e-4)
        route_reports[route] = {'status': 'PASS', 'historical_checkpoint': str(old_checkpoint) if old_checkpoint else None,
                                'single_and_unequal_batch': True, 'gradient_update': True, 'disk_reload': True,
                                'samples': args.samples if route == 'variational' else None}
    report = {'status': 'PASS', 'step': '11', 'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
              'torch': torch.__version__, 'device': str(device), 'task_config': task,
              'target_config_sha256': index.payload['config_sha256'], 'source': index.source,
              'joined_training_cascades': len(ds), 'checked_raw_ids': [ds.rows[i]['raw_cascade_id'] for i in selected],
              'routes': route_reports, 'task_training': False, 'real_target_supervision_performed': False,
              'evidence': 'hand total/cumulative/derivative; zero/K=1/batch/sample and dtype checks; count-space sample mean; same raw bins; no future prediction inputs; diagnostic gradients/update; strict state reload'}
    (run_dir / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f'PASS: step 11 both routes; report={run_dir / "report.json"}; no task training')


if __name__ == '__main__':
    main()
