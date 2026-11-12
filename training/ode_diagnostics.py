"""Record finite future ODE decreases and persist rejected solves."""
import json
from pathlib import Path
import uuid


class ODEMonotonicityStats:
    def __init__(self, stage, branch):
        self.stage = stage
        self.branch = branch
        self.batches = 0
        self.samples = 0
        self.decreasing_samples = 0
        self.decreasing_intervals = 0
        self.max_decrease = 0.

    def record(self, path, raw_ids):
        self.batches += 1
        self.samples += len(raw_ids)
        diagnostics = path.get('monotonicity')
        if diagnostics is None:
            return
        self.decreasing_samples += diagnostics['decreasing_samples']
        self.decreasing_intervals += diagnostics['decreasing_intervals']
        self.max_decrease = max(self.max_decrease, -diagnostics['min_finite_delta'])
        examples = [{**row, 'raw_cascade_id': raw_ids[row['sample_index']]} for row in diagnostics['examples']]
        print('ODE_DECREASE ' + json.dumps({
            'stage': self.stage, 'branch': self.branch, 'batch': self.batches,
            'samples': len(raw_ids), 'decreasing_samples': diagnostics['decreasing_samples'],
            'decreasing_intervals': diagnostics['decreasing_intervals'],
            'min_delta': diagnostics['min_finite_delta'], 'examples': examples,
        }, ensure_ascii=False, allow_nan=False), flush=True)

    def summary(self):
        return {'samples': self.samples, 'decreasing_samples': self.decreasing_samples,
                'decreasing_sample_fraction': self.decreasing_samples / self.samples if self.samples else 0.,
                'decreasing_intervals': self.decreasing_intervals, 'max_decrease': self.max_decrease}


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
