"""Validate step ⑩ on existing aligned real caches; no labels/task training."""
import argparse
import copy
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from model.future import DeterministicFutureHead, build_deterministic_model
from model.utils.follower_data import FollowerCascadeData, follower_collate_fn
from reference_multitrend import MultiTrendHead as ReferenceHead


def head_checks(device, configured_k):
    # Source comparison uses identical weights/conditions, without old snapshot
    # inputs or the reference total/cumsum outputs.
    for k in sorted({1, configured_k, 8}):
        source = ReferenceHead(40, 64, 1, k, hidden=16).to(device).eval()
        head = DeterministicFutureHead(k, hidden=16).to(device).eval()
        head.future.load_state_dict(source.future.state_dict())
        for b in (1, 3):
            condition = torch.randn(b, 16, device=device)
            with torch.no_grad():
                actual = head(condition)
                expected = torch.nn.functional.softplus(source.future(condition))
            torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
            assert actual.shape == (b, k) and torch.isfinite(actual).all() and (actual >= 0).all()
    # Hand-computed softplus, independent of new/source forward implementations.
    head = DeterministicFutureHead(3, hidden=4).to(device).eval()
    logits = [-20., 0., 20.]
    with torch.no_grad():
        for parameter in head.parameters():
            parameter.zero_()
        head.future[-1].bias.copy_(torch.tensor(logits, device=device))
        actual = head(torch.randn(2, 4, device=device))
    expected = torch.tensor([math.log1p(math.exp(v)) for v in logits], device=device)
    torch.testing.assert_close(actual, expected[None].expand_as(actual), atol=1e-6, rtol=1e-5)
    # Saturated negative logits may underflow to zero; nonnegative is required,
    # not a fictitious strictly-positive lower bound.
    with torch.no_grad():
        head.future[-1].bias.copy_(torch.tensor([-1000., 0., 1000.], device=device))
        extreme = head(torch.zeros(1, 4, device=device))
    assert torch.isfinite(extreme).all() and (extreme >= 0).all()
    for invalid_k in (0, -1, True, 1.5, None):
        try:
            DeterministicFutureHead(invalid_k)
        except ValueError:
            pass
        else:
            raise AssertionError(f'Invalid K accepted: {invalid_k}')
    for invalid in (torch.zeros(4, device=device), torch.zeros(2, 5, device=device),
                    torch.full((2, 4), float('nan'), device=device)):
        try:
            head(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid condition accepted')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--future-bins', type=int, required=True, help='Explicit K; current confirmed task uses K=6')
    parser.add_argument('--graph-data', default='mmcas_Twitter')
    parser.add_argument('--follower-cache', type=Path, required=True)
    parser.add_argument('--global-cache', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    if args.future_bins < 1:
        parser.error('K must be positive')
    torch.manual_seed(7)
    device = torch.device(args.device)
    head_checks(device, args.future_bins)
    ds = FollowerCascadeData(SimpleNamespace(data=args.graph_data), args.follower_cache,
                             args.global_cache, seq_len=100)
    if len(ds) < 2:
        raise ValueError('Need two real graph samples')
    lengths = [len(s) for s in ds.base.cascade_local_data]
    short = min(range(len(ds)), key=lengths.__getitem__)
    long = max(range(len(ds)), key=lengths.__getitem__)
    if lengths[short] == lengths[long]:
        raise ValueError('Need unequal graph lengths')
    model = build_deterministic_model(future_bins=args.future_bins).to(device).eval()
    features = {'cascade_local_data', 'cascade_global_data', 'cascade_time_data',
                'cascade_user_data', 'cascade_text_data', 'cascade_image_data'}

    def batch(indices):
        value = follower_collate_fn([ds[i] for i in indices])
        # Labels are absent from the actual prediction call.
        base = {k: v.to(device=device, dtype=torch.float32) if k in features
                else v.to(device) if torch.is_tensor(v) else copy.deepcopy(v)
                for k, v in value['model_inputs'].items() if k != 'cascade_label_data'}
        return {**base, 't0': torch.tensor([0.], device=device), 't1': torch.tensor([1.], device=device),
                **{k: value[k].to(device) for k in ('fans_x', 'fans_valid', 'fans_observed')}}

    with torch.no_grad():
        # Initialize inherited ActNorm buffers before the state comparison.
        model.predict(**batch([short, long]))
        for indices in ([short], [short, long]):
            out = model.predict(**batch(indices))
            assert out['bins'].shape == (len(indices), args.future_bins)
            assert (out['bins'] >= 0).all() and torch.isfinite(out['bins']).all()
            assert out['total'].shape == (len(indices),)
            torch.testing.assert_close(out['total'], out['bins'].sum(-1))
            torch.testing.assert_close(out['cumulative_increment'], out['bins'].cumsum(-1))
        baseline = model.predict(**batch([short, long]))
        poisoned = batch([short, long])
        poisoned['cascade_label_data'] = object()
        torch.testing.assert_close(model.predict(**poisoned)['bins'], baseline['bins'], atol=1e-5, rtol=1e-4)
        try:
            model.predict(**batch([short]), target_bins=torch.zeros(1, args.future_bins, device=device))
        except TypeError:
            pass
        else:
            raise AssertionError('Prediction must reject future targets')
        changed_input = batch([short, long])
        changed_input['fans_x'][..., 0] += 2
        changed = model.predict(**changed_input)
        assert not torch.allclose(baseline['bins'], changed['bins']), 'Follower condition must reach head'
        # Head attachment preserves encoder computations exactly.
        encoder_only = model.encoder(**{**batch([short, long]), 'cascade_label_data': None})
        for key in ('condition', 'graph_z', 'h_obs', 'interval_integrals', 'z_f'):
            torch.testing.assert_close(baseline[key], encoder_only[key], atol=1e-5, rtol=1e-4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    checked = {'head.input': model.head.future[0].weight,
               'head.output': model.head.future[2].weight,
               'follower.project': model.encoder.fusion.follower.project.weight,
               'fusion.observed': model.encoder.fusion.observed.weight,
               'graph.cg': model.encoder.backbone.cg.linear1.weight}
    before = {name: parameter.detach().clone() for name, parameter in checked.items()}
    model(**batch([short, long]))['bins'].square().mean().backward()
    for name, parameter in model.named_parameters():
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all(), name
    for name, parameter in checked.items():
        assert parameter.grad is not None and parameter.grad.abs().sum() > 0, name
    optimizer.step()
    for name, parameter in checked.items():
        assert not torch.equal(before[name], parameter), name
    Path('outputs').mkdir(exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix='deterministic_validation_', dir='outputs'))
    config = {'future_bins': args.future_bins, 'include_follower': True, 'fusion_hidden': 64}
    checkpoint = run_dir / 'model.pth'
    torch.save({'state_dict': model.state_dict(), 'model_config': config}, checkpoint)
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    restored = build_deterministic_model(**saved['model_config']).to(device).eval()
    restored.load_state_dict(saved['state_dict'])
    with torch.no_grad():
        torch.testing.assert_close(model.predict(**batch([short, long]))['bins'],
                                   restored.predict(**batch([short, long]))['bins'], atol=1e-5, rtol=1e-4)
    report = {'status': 'PASS', 'step': '10', 'future_bins': args.future_bins,
              'future_bins_role': 'explicit configuration; confirmed task K=6, To=10800, Tp=86400 equal-width',
              'torch': torch.__version__, 'device': str(device),
              'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
              'graph_data': args.graph_data, 'joined_cascades': len(ds),
              'checked_raw_ids': [ds.rows[i]['raw_cascade_id'] for i in (short, long)],
              'source': ds.source, 'task_training': False,
              'total_or_cumulative_implemented': True,
              'evidence': 'source-weight parity; hand softplus; B=1/unequal graph lengths; no target dependency; follower response; encoder unchanged; diagnostic gradient/update; disk reload'}
    (run_dir / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f'PASS: step 10 deterministic head; report={run_dir / "report.json"}; no task training')


if __name__ == '__main__':
    main()
