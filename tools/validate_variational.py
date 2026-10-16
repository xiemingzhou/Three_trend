"""⑨ numerical checks and optional real upper-encoder integration.

No real future labels or task training. Synthetic targets test only the
variational mechanism; explicit K/Tp/edges here are validation settings.
"""
import argparse
import ast
import copy
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from model.variational import (VariationalFutureHead, FutureODEFunc,
                               MaskedCurveAttention, truncated_normal_mean,
                               build_variational_model)
from model.vnoip_source.TransformerBlock import TransformerBlock
from model.utils.observed_curve import collate_observed_curves


def expect_error(error_type, function):
    try:
        function()
    except error_type:
        return
    raise AssertionError(f'Expected {error_type.__name__}')


def reference_tail(alpha):
    # Independent numerical quadrature of the conditional positive excess,
    # with substitution v=alpha*x. Not the implementation's continued fraction.
    width, steps = 40., 8000
    step = width / steps
    denominator = numerator = 0.
    for i in range(steps + 1):
        v = i * step
        weight = 1 if i in (0, steps) else 4 if i % 2 else 2
        density = math.exp(-v - v * v / (2 * alpha * alpha))
        denominator += weight * density
        numerator += weight * v * density
    return numerator / denominator / alpha


def source_checks(device):
    tree = ast.parse((Path(__file__).parent / 'reference_vnoip.py').read_text(encoding='utf-8-sig'))
    # Execute only the untouched scalar mean and ODE class, avoiding source
    # encoder imports. The snapshot itself remains byte-identical to VNOIP.
    nodes = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))
             and n.name in ('trunc_normal_mean', 'ODEFunc')]
    namespace = {'torch': torch, 'nn': torch.nn}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), 'reference_vnoip', 'exec'), namespace)
    source = namespace['ODEFunc'](8).to(device).eval()
    target = FutureODEFunc(8).to(device).eval()
    target.load_state_dict(source.state_dict())
    for b in (1, 3):
        x, y = torch.randn(b, 8, device=device), torch.zeros(b, 1, device=device)
        dx, dy = source(torch.tensor(0., device=device), (x, y))
        actual_dx, actual_dy = target(torch.tensor(0., device=device), (x, y))
        torch.testing.assert_close(actual_dx, dx, atol=0, rtol=0)
        torch.testing.assert_close(actual_dy[:, 0], dy, atol=2e-5, rtol=2e-4)
        assert actual_dy.shape == y.shape
    source_attention = TransformerBlock(8, 8, 8, n_heads=2).to(device).eval()
    attention = MaskedCurveAttention(8, 8, 8, n_heads=2).to(device).eval()
    attention.load_state_dict(source_attention.state_dict())
    query, values = torch.randn(3, 1, 8, device=device), torch.randn(3, 5, 8, device=device)
    with torch.no_grad():
        torch.testing.assert_close(source_attention(query, values, values), attention(query, values, values), atol=0, rtol=0)
        mask = torch.tensor([[True, True, True, False, False]] * 3, device=device)
        expected = source_attention(query, values[:, :3], values[:, :3])
        torch.testing.assert_close(attention(query, values, values, mask), expected, atol=1e-6, rtol=1e-5)
    alphas = [-20., -1., 0., 1., 7.99, 8., 20., 100., 10000.]
    for dtype, tolerance in ((torch.float64, 1e-8), (torch.float32, 1e-4)):
        mu = -torch.tensor(alphas, device=device, dtype=dtype, requires_grad=True)
        actual = truncated_normal_mean(mu, torch.ones_like(mu))
        expected = []
        for alpha in alphas:
            if alpha >= 1:
                expected.append(reference_tail(alpha))
            else:
                expected.append(-alpha + math.sqrt(2 / math.pi) * math.exp(-alpha * alpha / 2)
                                / math.erfc(alpha / math.sqrt(2)))
        torch.testing.assert_close(actual, actual.new_tensor(expected), rtol=tolerance, atol=tolerance * 0.01)
        assert (actual > 0).all() and torch.isfinite(actual).all()
        gradient, = torch.autograd.grad(actual.sum(), mu)
        assert torch.isfinite(gradient).all()
    bad = namespace['trunc_normal_mean'](torch.tensor([-20.], device=device), torch.ones(1, device=device))
    assert (bad < 0).all(), 'Check documents a source numerical defect, not source tail parity'


def curve_fixture(device):
    # Root plus unsorted/repeated-user-equivalent events; full sidecar count
    # exceeds a hypothetical graph prefix. Boundary event at To is included.
    rows = [{'observed_positions_seconds': [(0, 0.), (1, 8.), (2, 2.), (101, 10.)]},
            {'observed_positions_seconds': [(0, 0.)]}]
    curve, valid = collate_observed_curves(rows, 10, device=device)
    expected = [[0., 0.], [1., .2], [math.log2(3), .8], [2., 1.]]
    torch.testing.assert_close(curve[0], curve.new_tensor(expected))
    torch.testing.assert_close(curve[1, :2], curve.new_tensor([[0., 0.], [0., 1.]]))
    assert valid.tolist() == [[True] * 4, [True, True, False, False]]
    return curve, valid


def assert_paths(paths, k):
    assert paths['bins'].shape[-1] == k
    for key in ('bins', 'log_cumulative', 'trajectory_counts', 'latent_trajectory'):
        assert torch.isfinite(paths[key]).all(), key
    assert (paths['bins'] >= 0).all()
    assert (paths['trajectory_counts'][..., 0] == 0).all()
    assert (paths['log_cumulative'].diff(dim=-1) >= -1e-6).all()
    torch.testing.assert_close(paths['bins'], paths['trajectory_counts'].diff(dim=-1), atol=2e-5, rtol=1e-4)


def head_checks(device, k, edges, fraction):
    source_checks(device)
    curve, valid = curve_fixture(device)
    condition = torch.randn(2, 8, device=device)
    for bins, grid in ((1, [1.]), (3, [.1, .7, 1.]), (k, edges)):
        head = VariationalFutureHead(bins, grid, fraction, condition_hidden=8, latent_hidden=8).to(device).eval()
        for batch in (1, 2):
            noise = torch.randn(2, batch, 8, device=device)
            result = head.predict(condition[:batch], curve[:batch], valid[:batch], num_samples=2, noise=noise)
            assert result['samples_bins'].shape == (2, batch, bins)
            torch.testing.assert_close(result['bins'], result['samples_bins'].mean(0))
            assert_paths({'bins': result['samples_bins'], 'log_cumulative': result['sample_log_cumulative'],
                          'trajectory_counts': result['sample_trajectory_counts'],
                          'latent_trajectory': result['sample_latent_trajectory']}, bins)
    head = VariationalFutureHead(k, edges, fraction, condition_hidden=8, latent_hidden=8).to(device).eval()
    noise = torch.randn(1, 2, 8, device=device)
    result = head(condition, curve, valid, noise=noise)
    def no_posterior(*args):
        raise AssertionError('Prior-only prediction executed posterior')
    hook = head.post_distribution.register_forward_hook(no_posterior)
    head.predict(condition, curve, valid, noise=noise)
    head.train()
    head.predict(condition, curve, valid, noise=noise)  # mode must not choose the posterior
    hook.remove()
    head.eval()
    dirty = curve.clone()
    dirty[~valid] = float('nan')
    torch.testing.assert_close(result['bins'], head(condition, dirty, valid, noise=noise)['bins'])
    changed = head(condition + 10, curve, valid, noise=noise)
    assert not torch.equal(changed['prior_mu'], result['prior_mu'])
    assert not torch.equal(changed['bins'], result['bins'])
    # Headwise stochasticity remains active under eval(), with explicit noise
    # making comparisons reproducible without relying on global RNG ordering.
    assert not torch.equal(head(condition, curve, valid)['samples_bins'],
                           head(condition, curve, valid)['samples_bins'])
    targets = (torch.arange(2 * k, device=device).reshape(2, k) % 4).float()
    diagnostic = head.variational_terms(condition, curve, valid, targets,
                                        prior_noise=noise[0], posterior_noise=noise[0])
    changed_target = head.variational_terms(condition, curve, valid, targets + 5,
                                           prior_noise=noise[0], posterior_noise=noise[0])
    torch.testing.assert_close(diagnostic['prior_mu'], changed_target['prior_mu'], atol=0, rtol=0)
    torch.testing.assert_close(diagnostic['prior_path']['bins'], changed_target['prior_path']['bins'], atol=0, rtol=0)
    assert not torch.equal(diagnostic['posterior_mu'], changed_target['posterior_mu'])
    p_mu, p_sd = diagnostic['prior_mu'], diagnostic['prior_scale']
    q_mu, q_sd = diagnostic['posterior_mu'], diagnostic['posterior_scale']
    hand_kl = ((p_sd / q_sd).log() + (q_sd.square() + (q_mu - p_mu).square()) / (2 * p_sd.square()) - .5).sum() / 2
    torch.testing.assert_close(diagnostic['loss_terms']['gaussian_kl'], hand_kl, atol=1e-6, rtol=1e-4)
    expected_log = torch.cat((targets.new_zeros(2, 1), torch.log2(1 + targets.cumsum(-1))), -1)
    torch.testing.assert_close(diagnostic['target_log_cumulative'], expected_log, atol=0, rtol=0)
    for name, value in diagnostic['loss_terms'].items():
        assert value.ndim == 0 and torch.isfinite(value) and value >= -1e-6, name
    assert_paths(diagnostic['prior_path'], k)
    assert_paths(diagnostic['posterior_path'], k)
    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3)
    checked = {'prior': head.prior_distribution.linears[-1].weight,
               'posterior': head.post_distribution.linears[-1].weight,
               'curve': head.curve_encoder.pop_encoder.linears[0].weight,
               'ode': head.intensity_ode_func.dec_net[-1].weight,
               'hidden_ode': head.intensity_ode_func.hidden_net[0].weight}
    before = {name: p.detach().clone() for name, p in checked.items()}
    # Sum only for an isolated mechanism diagnostic; not a configured task loss.
    sum(diagnostic['loss_terms'].values()).backward()
    for name, p in head.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), name
    for name, p in checked.items():
        assert p.grad is not None and p.grad.abs().sum() > 0, name
    optimizer.step()
    for name, p in checked.items():
        assert not torch.equal(before[name], p), name
    for bad_k in (0, -1, True, None, 1.5):
        expect_error(ValueError, lambda: VariationalFutureHead(bad_k, edges, fraction))
    for bad_edges in ([0., 1.], [1., .5], [float('nan')] * k, [1.] * (k + 1)):
        expect_error(ValueError, lambda: VariationalFutureHead(k, bad_edges, fraction))
    expect_error(ValueError, lambda: head(condition, curve, valid, num_samples=0))
    expect_error(ValueError, lambda: head(condition, curve, valid, noise=noise.double()))
    expect_error(ValueError, lambda: head.variational_terms(condition, curve, valid, -targets - 1))
    expect_error(ValueError, lambda: head.variational_terms(condition, curve, valid, targets + .5))
    expect_error(TypeError, lambda: head.predict(condition, curve, valid, target_bins=targets))
    invalid_mask = valid.clone()
    invalid_mask[1] = torch.tensor([True, False, True, False], device=device)
    expect_error(ValueError, lambda: head(condition, curve, invalid_mask))
    return head, condition, curve, valid, noise


def integration_checks(args, device):
    from model.utils.follower_data import FollowerCascadeData, follower_collate_fn
    ds = FollowerCascadeData(SimpleNamespace(data=args.graph_data), args.follower_cache,
                             args.global_cache, seq_len=100,
                             observation_time=f'{args.observation_seconds:g}')
    lengths = [len(s) for s in ds.base.cascade_local_data]
    if len(lengths) < 2 or min(lengths) == max(lengths):
        raise ValueError('Need unequal real graph lengths')
    indices = [min(range(len(ds)), key=lengths.__getitem__), max(range(len(ds)), key=lengths.__getitem__)]
    config = {'future_bins': args.future_bins, 'future_edges': args.edges,
              'prediction_seconds': args.prediction_seconds, 'observation_seconds': args.observation_seconds}
    model = build_variational_model(**config).to(device).eval()
    features = {'cascade_local_data', 'cascade_global_data', 'cascade_time_data',
                'cascade_user_data', 'cascade_text_data', 'cascade_image_data'}
    def batch(selected):
        value = follower_collate_fn([ds[i] for i in selected])
        inputs = {k: v.to(device=device, dtype=torch.float32) if k in features
                  else v.to(device) if torch.is_tensor(v) else copy.deepcopy(v)
                  for k, v in value['model_inputs'].items() if k != 'cascade_label_data'}
        curve, valid = collate_observed_curves(value['follower_rows'], args.observation_seconds, device=device)
        return {**inputs, 't0': torch.tensor([0.], device=device), 't1': torch.tensor([1.], device=device),
                **{k: value[k].to(device) for k in ('fans_x', 'fans_valid', 'fans_observed')},
                'observed_curve': curve, 'observed_valid': valid}
    noise = torch.randn(1, 2, 64, device=device)
    with torch.no_grad():
        model.predict(**batch(indices), noise=noise)  # initialize inherited ActNorm
        for selected in (indices[:1], indices):
            result = model.predict(**batch(selected), noise=noise[:, :len(selected)])
            assert result['bins'].shape == (len(selected), args.future_bins)
            assert result['total'].shape == (len(selected),)
            torch.testing.assert_close(result['total'], result['bins'].sum(-1))
            torch.testing.assert_close(result['cumulative_increment'], result['bins'].cumsum(-1))
        baseline = model.predict(**batch(indices), noise=noise)
        poisoned = batch(indices)
        poisoned['cascade_label_data'] = object()
        torch.testing.assert_close(model.predict(**poisoned, noise=noise)['bins'], baseline['bins'])
        expect_error(TypeError, lambda: model.predict(**batch(indices), target_bins=torch.zeros(2, args.future_bins, device=device)))
        changed = batch(indices)
        changed['fans_x'][..., 0] += 2
        response = model.predict(**changed, noise=noise)
        assert not torch.equal(response['prior_mu'], baseline['prior_mu'])
        assert not torch.equal(response['bins'], baseline['bins'])
        encoder_inputs = {key: value for key, value in batch(indices).items()
                          if key not in ('observed_curve', 'observed_valid')}
        encoder = model.encoder(**encoder_inputs, cascade_label_data=None)
        for key in ('condition', 'graph_z', 'h_obs', 'interval_integrals', 'z_f'):
            torch.testing.assert_close(encoder[key], baseline[key], atol=1e-5, rtol=1e-4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    checked = {'prior': model.head.prior_distribution.linears[-1].weight,
               'follower': model.encoder.fusion.follower.project.weight,
               'observed': model.encoder.fusion.observed.weight,
               'graph': model.encoder.backbone.cg.linear1.weight}
    before = {name: p.detach().clone() for name, p in checked.items()}
    model.predict(**batch(indices), noise=noise)['bins'].square().mean().backward()
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), name
    for name, p in checked.items():
        assert p.grad is not None and p.grad.abs().sum() > 0, name
    optimizer.step()
    for name, p in checked.items():
        assert not torch.equal(before[name], p), name
    return model, config, batch(indices), noise, {
        'joined_cascades': len(ds), 'checked_raw_ids': [ds.rows[i]['raw_cascade_id'] for i in indices],
        'source': ds.source, 'graph_data': args.graph_data}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--future-bins', type=int, required=True)
    parser.add_argument('--prediction-seconds', type=float, required=True, help='Explicit Tp; current confirmed task uses 86400')
    parser.add_argument('--observation-seconds', type=float, default=10800)
    parser.add_argument('--future-edges', type=float, nargs='+', help='Explicit tau right edges; otherwise uniform validation grid')
    parser.add_argument('--graph-data')
    parser.add_argument('--follower-cache', type=Path)
    parser.add_argument('--global-cache', type=Path)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    if args.future_bins < 1 or not (math.isfinite(args.prediction_seconds) and math.isfinite(args.observation_seconds)
                                   and 0 < args.observation_seconds < args.prediction_seconds):
        parser.error('Require K>0 and finite Tp>To>0')
    if any((args.graph_data, args.follower_cache, args.global_cache)) and not all((args.graph_data, args.follower_cache, args.global_cache)):
        parser.error('Real integration requires graph-data, follower-cache and global-cache together')
    args.edges = args.future_edges if args.future_edges is not None else [i / args.future_bins for i in range(1, args.future_bins + 1)]
    torch.manual_seed(7)
    device = torch.device(args.device)
    head, condition, curve, valid, noise = head_checks(
        device, args.future_bins, args.edges, args.observation_seconds / args.prediction_seconds)
    Path('outputs').mkdir(exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix='variational_validation_', dir='outputs'))
    head_config = {'future_bins': args.future_bins, 'future_edges': args.edges,
                   'observation_fraction': args.observation_seconds / args.prediction_seconds,
                   'condition_hidden': 8, 'latent_hidden': 8}
    torch.save({'state_dict': head.state_dict(), 'head_config': head_config}, run_dir / 'head.pth')
    saved = torch.load(run_dir / 'head.pth', map_location=device, weights_only=True)
    restored = VariationalFutureHead(**saved['head_config']).to(device).eval()
    restored.load_state_dict(saved['state_dict'])
    with torch.no_grad():
        torch.testing.assert_close(head(condition, curve, valid, noise=noise)['bins'], restored(condition, curve, valid, noise=noise)['bins'])
    integration = None
    if args.graph_data:
        model, config, inputs, integration_noise, integration = integration_checks(args, device)
        torch.save({'state_dict': model.state_dict(), 'model_config': config}, run_dir / 'model.pth')
        saved = torch.load(run_dir / 'model.pth', map_location=device, weights_only=True)
        restored = build_variational_model(**saved['model_config']).to(device).eval()
        restored.load_state_dict(saved['state_dict'])
        with torch.no_grad():
            torch.testing.assert_close(model.predict(**inputs, noise=integration_noise)['bins'],
                                       restored.predict(**inputs, noise=integration_noise)['bins'], atol=1e-5, rtol=1e-4)
    report = {'status': 'PASS', 'step': '9', 'torch': torch.__version__, 'device': str(device),
              'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
              'future_bins': args.future_bins, 'tau_edges': args.edges,
              'observation_seconds': args.observation_seconds, 'prediction_seconds': args.prediction_seconds,
              'time_config_role': 'explicit configuration; confirmed task To=10800, Tp=86400, K=6 equal-width',
              'graph_integration': integration, 'task_training': False,
              'real_future_labels': False, 'synthetic_posterior_diagnostic': True,
              'evidence': 'source network/attention parity; independent tail quadrature; B=1/batch; irregular edges; padding; prior-only prediction; posterior target response; hand Gaussian KL; count inverse/differences; adjoint gradients/update; fixed-noise disk reload'}
    (run_dir / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f'PASS: step 9 variational generator; graph integration={integration is not None}; report={run_dir / "report.json"}; no task training')


if __name__ == '__main__':
    main()
