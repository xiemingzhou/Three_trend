"""Compare one captured future ODE at original/tighter precision, no training."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--device', help='Defaults to the original device; same device for baseline replay')
    args = parser.parse_args()
    import torch
    from model.cumulative_ode import CumulativeODEError, integrate_cumulative_trend
    from model.variational import FutureODEFunc
    saved = torch.load(args.snapshot, map_location='cpu', weights_only=True)
    if saved['schema'] != 'cumulative_ode_failure_v1' or saved['ode_class'] != 'FutureODEFunc':
        raise ValueError('Need a FutureODEFunc failure snapshot from the production trainer')
    device = torch.device(args.device or saved['device'])
    original_dtype = saved['initial_latent'].dtype
    cases = [('original', original_dtype, saved['rtol'], saved['atol']),
             ('tighter', original_dtype, min(saved['rtol'], 1e-5), min(saved['atol'], 1e-7)),
             ('tighter_float64', torch.float64, min(saved['rtol'], 1e-7), min(saved['atol'], 1e-9))]
    report = {'snapshot': str(args.snapshot), 'context': saved.get('context'),
              'original_diagnostics': saved['diagnostics'], 'device': str(device),
              'torch': str(torch.__version__), 'task_training': False, 'cases': []}
    curves = []
    for name, dtype, rtol, atol in cases:
        dynamics = FutureODEFunc(saved['initial_latent'].shape[1]).to(device=device, dtype=dtype)
        dynamics.load_state_dict({key: value.to(device=device, dtype=dtype)
                                  for key, value in saved['state_dict'].items()}, strict=True)
        dynamics.eval()
        latent = saved['initial_latent'].to(device=device, dtype=dtype)
        row = {'name': name, 'dtype': str(dtype), 'rtol': rtol, 'atol': atol}
        curve = None
        try:
            with torch.no_grad():
                result = integrate_cumulative_trend(dynamics, latent, future_edges=saved['future_edges'],
                    observation_fraction=saved['observation_fraction'], rtol=rtol, atol=atol)
            curve = result['log_cumulative'].cpu()
            with_zero = torch.cat((curve.new_zeros(len(curve), 1), curve), -1)
            row.update(status='VALID', min_log_cumulative=curve.min().item(),
                       max_log_cumulative=curve.max().item(),
                       min_sampled_increment=(with_zero[:, 1:] - with_zero[:, :-1]).min().item(),
                       first_two_curves=curve[:2].tolist())
        except CumulativeODEError as error:
            row.update(status='REJECTED', diagnostics=error.diagnostics)
        except Exception as error:
            row.update(status='SOLVER_ERROR', error_type=type(error).__name__, error=str(error))
        report['cases'].append(row)
        curves.append(curve)
    if curves[-1] is not None:
        reference = curves[-1].double()
        for row, curve in zip(report['cases'], curves):
            if curve is not None:
                row['max_abs_difference_from_tighter_float64'] = (curve.double()-reference).abs().max().item()
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
