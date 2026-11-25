"""Export frozen Three_trend tasks to the original ConCat/VNOIP dataset format."""

import argparse
from bisect import bisect_left
from contextlib import ExitStack
import json
from pathlib import Path
import pickle
import subprocess
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_processing.future_labels import (
    FutureLabelIndex, audit_global_mapping, event_times, file_source, load_cascades,
    load_global_mapping, make_config, precise_id,
)


TASKS = {
    'TW1': (3600, 259200, (17248, 3696, 3695), 12),
    'TW3': (10800, 259200, (17248, 3696, 3695), 12),
    'WB05': (1800, 86400, (3923, 840, 840), 4),
    'WB1': (3600, 86400, (3923, 840, 840), 32),
    'HT1': (86400, 2419200, (3006, 644, 643), 12),
    'HT3': (259200, 2419200, (6410, 1374, 1373), 32),
}
SPLITS = {'train': 'train', 'valid': 'val', 'test': 'test'}
MAX_SEQ = 100


def export_raw(raw, mapping, targets, observation, prediction, intervals, staging):
    cascades = {precise_id(cid): events for cid, events in raw.items()}
    if len(cascades) != len(raw) or not targets.records.keys() <= cascades.keys():
        raise ValueError('Missing raw cascade IDs or duplicate canonical IDs')

    edges = make_config(observation, prediction, intervals)['boundaries_seconds'][1:] if intervals else []
    ids = {split: [] for split in SPLITS}
    sequences = {split: [] for split in SPLITS}
    users = {}
    with ExitStack() as stack:
        files = {split: stack.enter_context((staging / f'{name}_{observation}.txt').open('x', encoding='utf-8'))
                 for split, name in SPLITS.items()}
        for cid, (internal, scalar, split) in mapping.items():
            raw_id = precise_id(cid)
            internal = int(precise_id(internal))
            # The author trainers cast IDs to float32 before saving predictions.
            if not 0 <= internal < 2**24:
                raise ValueError(f'{raw_id}: cache ID cannot be represented losslessly in native predictions')
            events = cascades[raw_id]
            root = precise_id(events[0][1])
            observed = []
            bins = [0] * intervals
            future = 0
            for event, seconds in zip(events[1:], event_times(raw_id, events)):
                if seconds <= observation:
                    observed.append((seconds, event))
                elif seconds <= prediction:
                    future += 1
                    if intervals:
                        bins[bisect_left(edges, seconds)] += 1
            reference = targets[raw_id]
            if (root, len(observed), future) != (reference['root_user_id'], reference['observed_reposts'], scalar):
                raise ValueError(f'{raw_id}: raw root or event counts differ from the frozen cache')

            root_index = users.setdefault(root, len(users))
            fields = [str(internal), f'{root_index}:0']
            observed.sort(key=lambda entry: entry[0])
            for seconds, event in observed[:MAX_SEQ - 1]:
                parent = users.setdefault(precise_id(event[1]), len(users))
                child = users.setdefault(precise_id(event[3]), len(users))
                fields.append(f'{parent},{child}:{seconds!r}')
            files[split].write('\t'.join([*fields, str(scalar)]) + '\n')
            ids[split].append({'id': internal, 'raw_cascade_id': raw_id, 'target_popularity': int(scalar),
                               'observed_sequence_length': len(fields) - 1})
            if intervals:
                sequences[split].append([1 + len(observed), *bins])  # Native sequence format counts the root.

    if intervals:
        for split, name in SPLITS.items():
            with (staging / f'{name}_{observation}_{intervals}.pkl').open('xb') as handle:
                pickle.dump(sequences[split], handle, protocol=4)
    return ids


def verify_native_pickles(staging, observation, ids):
    import numpy as np

    for split, name in SPLITS.items():
        path = staging / f'{name}_t{observation}_s{MAX_SEQ}.pkl'
        with path.open('rb') as handle:
            features, labels, actual_ids = pickle.load(handle)
        expected = ids[split]
        if (len(features) != len(expected)
                or labels != [row['target_popularity'] for row in expected]
                or [int(value) for value in actual_ids] != [row['id'] for row in expected]):
            raise ValueError(f'{path}: native preprocessing changed frozen rows or labels')
        for values, row in zip(features, expected):
            array = np.asarray(values)
            if not (array.shape == (row['observed_sequence_length'], 81) and np.isfinite(array).all()
                    and array[0, 0] == 0 and array[-1, 0] <= 1 and (np.diff(array[:, 0]) >= 0).all()):
                raise ValueError(f'{path}: invalid event features for {row["raw_cascade_id"]}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=('concat', 'vnoip'), required=True)
    parser.add_argument('--task', choices=TASKS, required=True)
    parser.add_argument('--native-repo', type=Path, required=True, help='Directory containing native train.py')
    parser.add_argument('--source-cache', type=Path, required=True)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()

    observation, prediction, expected_sizes, vnoip_intervals = TASKS[args.task]
    intervals = vnoip_intervals if args.model == 'vnoip' else 0
    cache = args.source_cache.resolve(strict=True)
    output = args.output_dir.resolve()
    native = args.native_repo.resolve(strict=True)
    global_path = cache / f'global_{observation}.pkl'
    target_path = cache / f'future_to{observation}_tp{prediction}_k7_v1.pkl'
    inputs = {'raw': file_source(args.raw.resolve(strict=True)), 'global': file_source(global_path),
              'frozen_targets': file_source(target_path), 'native_embedding': file_source(native / 'gen_emb.py')}
    identity = {'schema': 'three_trend_native_baseline_v1', 'model': args.model, 'task': args.task,
                'observation_seconds': observation, 'prediction_seconds': prediction,
                'future_intervals': intervals, 'max_seq': MAX_SEQ,
                'inputs': {kind: {k: fp[k] for k in ('sha256', 'bytes')} for kind, fp in inputs.items()}}
    manifest = output / 'preparation.json'
    if output.exists():
        recorded = json.loads(manifest.read_text(encoding='utf-8')) if manifest.is_file() else {}
        expected_files = {f'{name}_t{observation}_s{MAX_SEQ}.pkl' for name in SPLITS.values()}
        if intervals:
            expected_files.update(f'{name}_{observation}_{intervals}.pkl' for name in SPLITS.values())
        if (recorded.get('identity') != identity or not (output / 'cascade_ids.json').is_file()
                or any(not (output / name).is_file() for name in expected_files)):
            raise ValueError(f'{output}: incompatible or incomplete preparation, choose a new output directory')
        print(f'Reusing validated native input directory: {output}', flush=True)
        return

    with target_path.open('rb') as handle:
        targets = FutureLabelIndex(pickle.load(handle), expected_source=inputs['raw'],
                                   expected_config=make_config(observation, prediction, 7))
    mapping = load_global_mapping(global_path)
    audit = audit_global_mapping(targets, mapping)
    if audit['sidecar_records_outside_mapping'] or tuple(audit['splits'][s] for s in SPLITS) != expected_sizes:
        raise ValueError(f'{args.task}: split differs from the frozen task: {audit}')

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.native-baseline-', dir=output.parent) as temporary:
        staging = Path(temporary) / output.name
        staging.mkdir()
        ids = export_raw(load_cascades(inputs['raw']['path']), mapping, targets,
                         observation, prediction, intervals, staging)
        # Older CogDL uses np.int in alias_setup. Restore the name only inside the embedding subprocess.
        run_embedding = ('import numpy as np, runpy; '
                         'np.__dict__.setdefault("int", int); runpy.run_path("gen_emb.py", run_name="__main__")')
        subprocess.run([sys.executable, '-B', '-u', '-c', run_embedding, '--data', staging.as_posix() + '/',
                        '--observation_time', str(observation), '--max_seq', str(MAX_SEQ)], cwd=native, check=True)
        verify_native_pickles(staging, observation, ids)
        (staging / 'cascade_ids.json').write_text(json.dumps(ids, ensure_ascii=False, indent=2), encoding='utf-8')
        report = {'identity': identity, 'audit': audit, 'source_paths': inputs}
        (staging / 'preparation.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        staging.rename(output)
    print(f'Prepared native {args.model} inputs: {output}', flush=True)


if __name__ == '__main__':
    main()
