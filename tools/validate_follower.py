"""Follower/three-way engineering verification; no future head or task training."""
import argparse
import copy
import json
import pickle
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from model.follower import CausalResidualBlock, FollowerTCN
from model.trends import ThreeTrendFusion, build_upper_encoder
from model.utils.follower_data import FollowerCascadeData, follower_collate_fn
from data_processing.follower_bins import SCHEMA_VERSION, FEATURE_NAMES
from reference_multitrend import CausalResidualBlock as ReferenceBlock


def tcn_checks(device):
    source = ReferenceBlock(16, 2).to(device).eval()
    migrated = CausalResidualBlock(16, 2).to(device).eval()
    migrated.load_state_dict(source.state_dict())
    x = torch.randn(3, 16, 9, device=device)
    torch.testing.assert_close(migrated(x), source(x), atol=1e-6, rtol=1e-5)
    tcn = FollowerTCN(hidden=16).to(device).eval()
    features = torch.rand(3, 6, 3, device=device)
    valid = torch.ones(3, 6, dtype=torch.bool, device=device)
    observed = torch.tensor([True, True, False], device=device)
    baseline = tcn(features, valid, observed)
    changed = features.clone()
    changed[:, 3:] += 10
    torch.testing.assert_close(tcn.sequence(features, valid)[:, :3],
                               tcn.sequence(changed, valid)[:, :3], atol=1e-6, rtol=1e-5)
    padded_features = torch.cat((features, torch.rand(3, 4, 3, device=device)), 1)
    padded_valid = torch.cat((valid, torch.zeros(3, 4, dtype=torch.bool, device=device)), 1)
    torch.testing.assert_close(baseline, tcn(padded_features, padded_valid, observed),
                               atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(baseline[2], tcn.missing)
    empty_mask = torch.zeros_like(valid)
    torch.testing.assert_close(tcn(features, empty_mask, observed),
                               tcn.missing[None].expand(3, -1))
    # Empty bins at the end are REAL valid bins; read the final time, not the
    # last bin containing an event or a known attribute.
    features[:, -2:] = features.new_tensor([0., 0., 1.])
    torch.testing.assert_close(tcn(features, valid, observed)[:2],
                               tcn.sequence(features, valid)[:2, -1])
    variable = valid.clone()
    variable[1, 4:] = False
    torch.testing.assert_close(tcn(features, variable, observed)[1],
                               tcn(features[1:2, :4], variable[1:2, :4], observed[1:2])[0])
    bad = valid.clone()
    bad[0, 2] = False
    try:
        tcn.sequence(features, bad)
    except ValueError:
        pass
    else:
        raise AssertionError('Internal mask gaps must not stand for missing attributes')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', type=Path, required=True, help='Follower sidecar, including new full Twitter data')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--graph-data', help='Optional: existing graph-cache dataset directory name')
    parser.add_argument('--integration-cache', type=Path, help='Sidecar from the SAME raw data as graph caches')
    parser.add_argument('--global-cache', type=Path, help='global_10800.pkl from that SAME graph preprocessing')
    args = parser.parse_args()
    if any((args.graph_data, args.integration_cache, args.global_cache)) and not all(
            (args.graph_data, args.integration_cache, args.global_cache)):
        parser.error('Graph integration requires all three --graph-data/--integration-cache/--global-cache')
    torch.manual_seed(7)
    device = torch.device(args.device)
    tcn_checks(device)
    with args.cache.open('rb') as handle:
        payload = pickle.load(handle)
    assert payload['schema_version'] == SCHEMA_VERSION
    assert payload['config']['feature_names'] == list(FEATURE_NAMES)
    rows = list(payload['records'].values())
    selected = [r for r in rows if r['fans_observed']][:2]
    if len(selected) < 2:
        raise ValueError('Need at least two real cascades with known attributes for diagnostic gradients')
    x = torch.tensor([r['fans_x'] for r in selected], dtype=torch.float32, device=device)
    valid = torch.tensor([r['fans_valid'] for r in selected], dtype=torch.bool, device=device)
    known = torch.tensor([r['fans_observed'] for r in selected], dtype=torch.bool, device=device)
    sample = payload['records'].get('1537057226770481152')
    if sample is not None and payload['config']['bins'] == 6 and payload['config']['observation_seconds'] == 10800:
        assert sample['known_follower_sums'] == [694993, 0, 122, 488, 654, 0], 'User-supplied sample hand-count mismatch'
    fusion = ThreeTrendFusion(40, 64, hidden=64).to(device).eval()
    inputs = {'graph_z': torch.randn(2, 40, device=device),
              'h_obs': torch.randn(2, 64, device=device),
              'interval_integrals': torch.rand(2, 1, device=device),
              'fans_x': x, 'fans_valid': valid, 'fans_observed': known}
    out = fusion(**inputs)
    assert out['gate_weights'].shape == (2, 3)
    torch.testing.assert_close(out['gate_weights'].sum(-1), torch.ones(2, device=device))
    altered = {**inputs, 'fans_x': x.clone()}
    altered['fans_x'][..., 0] += 2
    assert not torch.allclose(out['condition'], fusion(**altered)['condition'])
    for value in out.values():
        assert torch.isfinite(value).all()
    optimizer = torch.optim.AdamW(fusion.parameters(), lr=1e-3)
    before = fusion.follower.project.weight.detach().clone()
    out['condition'].square().mean().backward()
    for name, parameter in fusion.named_parameters():
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all(), name
    for name, parameter in {'follower.project': fusion.follower.project.weight,
                             'follower.conv': fusion.follower.blocks[0].conv.weight,
                             'gate': fusion.gate.weight}.items():
        assert parameter.grad is not None and parameter.grad.abs().sum() > 0, name
    optimizer.step()
    assert not torch.equal(before, fusion.follower.project.weight)
    output_root = Path('outputs')
    output_root.mkdir(exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix='follower_validation_', dir=output_root))
    checkpoint = run_dir / 'fusion.pth'
    torch.save(fusion.state_dict(), checkpoint)
    restored = ThreeTrendFusion(40, 64, hidden=64).to(device).eval()
    restored.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    torch.testing.assert_close(restored(**inputs)['condition'], fusion(**inputs)['condition'],
                               atol=1e-6, rtol=1e-5)
    integration = None
    if args.graph_data:
        ds = FollowerCascadeData(SimpleNamespace(data=args.graph_data), args.integration_cache,
                                 args.global_cache, seq_len=100)
        if len(ds) < 2:
            raise ValueError('Need two graph samples')
        lengths = [len(s) for s in ds.base.cascade_local_data]
        short, long = min(range(len(ds)), key=lengths.__getitem__), max(range(len(ds)), key=lengths.__getitem__)
        if lengths[short] == lengths[long]:
            raise ValueError('Need unequal graph lengths')
        encoder = build_upper_encoder(include_follower=True).to(device).eval()
        features = {'cascade_local_data', 'cascade_global_data', 'cascade_time_data',
                    'cascade_user_data', 'cascade_text_data', 'cascade_image_data'}

        def batch(indices):
            value = follower_collate_fn([ds[i] for i in indices])
            base = {k: v.to(device=device, dtype=torch.float32) if k in features
                    else v.to(device) if torch.is_tensor(v) else copy.deepcopy(v)
                    for k, v in value['model_inputs'].items()}
            return {**base, 't0': torch.tensor([0.], device=device), 't1': torch.tensor([1.], device=device),
                    **{k: value[k].to(device) for k in ('fans_x', 'fans_valid', 'fans_observed')}}

        for indices in ([short], [short, long]):
            output = encoder(**batch(indices))
            assert output['condition'].shape == (len(indices), 64)
            assert output['gate_weights'].shape == (len(indices), 3)
            assert all(torch.isfinite(v).all() for v in output.values())
        # Identical graph observations with changed follower input must change
        # condition/z_f, but leave upstream graph/ConCat outputs unchanged.
        with torch.no_grad():
            reference = encoder(**batch([short, long]))
            changed_batch = batch([short, long])
            changed_batch['fans_x'][..., 0] += 2
            changed = encoder(**changed_batch)
            for key in ('graph_z', 'h_obs', 'interval_integrals'):
                torch.testing.assert_close(reference[key], changed[key], atol=1e-5, rtol=1e-4)
            assert not torch.allclose(reference['condition'], changed['condition'])
        opt = torch.optim.AdamW(encoder.parameters(), lr=1e-3)
        before = encoder.fusion.follower.project.weight.detach().clone()
        output = encoder(**batch([short, long]))
        output['condition'].square().mean().backward()
        for name, parameter in encoder.named_parameters():
            if parameter.grad is not None:
                assert torch.isfinite(parameter.grad).all(), name
        for parameter in (encoder.fusion.follower.project.weight, encoder.backbone.cg.linear1.weight,
                          encoder.fusion.observed.weight):
            assert parameter.grad is not None and parameter.grad.abs().sum() > 0
        opt.step()
        assert not torch.equal(before, encoder.fusion.follower.project.weight)
        torch.save(encoder.state_dict(), run_dir / 'encoder.pth')
        reload_encoder = build_upper_encoder(include_follower=True).to(device).eval()
        reload_encoder.load_state_dict(torch.load(run_dir / 'encoder.pth', map_location=device, weights_only=True))
        with torch.no_grad():
            torch.testing.assert_close(encoder(**batch([short, long]))['condition'],
                                       reload_encoder(**batch([short, long]))['condition'], atol=1e-5, rtol=1e-4)
        integration = {'graph_data': args.graph_data, 'joined_cascades': len(ds),
                       'checked_raw_ids': [ds.rows[i]['raw_cascade_id'] for i in (short, long)],
                       'cache_source': ds.source}
    report = {'status': 'PASS', 'torch': torch.__version__, 'device': str(device),
              'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
              'follower_source': payload['source'], 'summary': payload['summary'],
              'checked_follower_ids': [r['raw_cascade_id'] for r in selected],
              'graph_integration': integration, 'task_training': False,
              'evidence': 'reference block parity; causal/padding/missing checks; real follower inputs; three-way gating; diagnostic gradient/update; disk reload'}
    (run_dir / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f'PASS: follower/three-way validation; graph integration={integration is not None}; report={run_dir / "report.json"}; no task training')


if __name__ == '__main__':
    main()
