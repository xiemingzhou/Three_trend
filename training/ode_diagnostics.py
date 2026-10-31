"""Persist a rejected future ODE solve; never create a resumable checkpoint."""
import json
from pathlib import Path
import uuid


def save_ode_failure(error, output, *, epoch, step, raw_cascade_ids):
    import torch
    stem = Path(output) / f'ode_failure_epoch{epoch}_step{step}_{uuid.uuid4().hex[:8]}'
    snapshot_path = stem.with_suffix('.pt')
    report_path = stem.with_suffix('.json')
    context = {'epoch': epoch, 'step': step, 'raw_cascade_ids': list(raw_cascade_ids),
               'torch': str(torch.__version__), 'snapshot': str(snapshot_path),
               'resumable_checkpoint': False}
    report = {**context, **error.diagnostics, 'rtol': error.snapshot['rtol'],
              'atol': error.snapshot['atol'], 'dtype': error.snapshot['dtype'],
              'device': error.snapshot['device']}
    with snapshot_path.open('xb') as handle:
        torch.save({**error.snapshot, 'context': context}, handle)
    with report_path.open('x', encoding='utf-8') as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
    return report_path, snapshot_path
