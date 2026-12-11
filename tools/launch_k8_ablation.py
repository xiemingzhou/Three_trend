"""Run the module ablations against the frozen Qwen3 Top-30 K=8 complete model."""

import argparse
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_processing.dataset_protocol import TRAIN_OPTIONS
from data_processing.follower_bins import precise_id
from data_processing.future_labels import FutureLabelIndex, audit_global_mapping, file_source, load_global_mapping
from data_processing.image_preprocessing import IMAGE_METADATA, read_image_preprocessing
from data_processing.retrieval_center import SPLITS, load_retrieval_centers

FULL_PROJECT = 'Three_trend_two_way_tpp_offline_center'
FULL_RUN = 'k8_Qwen3_top30_tpp0p13_seed7_158_20261207_122211_KY4wLG'
FULL_COMMIT = 'fb2166d84ff9b661b4273250e4b5ec7fa58b81a8'
TWITTER_1H_TARGET = 'twitter_A_Qwen3_k8_top30_tpp0p13_seed7_139_gpu0_20261205_152053_kyuDaD'
WINDOWS = {
    'twitter-1h': ('twitter_A_images', 3600, 259200, 0),
    'twitter-3h': ('twitter_A_images', 10800, 259200, 1),
    'weibo-30m': ('weibo', 1800, 86400, 5),
    'weibo-1h': ('weibo', 3600, 86400, 5),
    'hashtag-1d': ('hashtag', 86400, 2419200, 2),
    'hashtag-3d': ('hashtag', 259200, 2419200, 4),
}
PROFILES = {
    'ablation/offline-center-no-follower-trend': ('01_no_follower', 'observed-only', 0.13, 0.1, True),
    'ablation/offline-center-gru-observation': ('02_gru', 'observed-follower', 0.0, 0.0, True),
    'ablation/offline-center-no-retrieval-k8': ('03_no_retrieval', 'observed-follower', 0.13, 0.1, False),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def file_identity(path):
    source = file_source(path)
    return {key: source[key] for key in ('sha256', 'bytes')}


def frozen_window(projects, window):
    dataset, observation, prediction, gpu = WINDOWS[window]
    graph_name = f'{dataset}_o{observation}_p{prediction}'
    graph = projects / 'Three_trend_cache' / 'data' / graph_name
    outputs = projects / FULL_PROJECT / 'outputs'
    reference = outputs / FULL_RUN / f'gpu{gpu}' / graph_name
    target_dir = outputs / TWITTER_1H_TARGET / graph_name if window == 'twitter-1h' else reference
    target = target_dir / f'future_to{observation}_tp{prediction}_k8_v1.pkl'
    follower = graph / f'follower_to{observation}_l6_v1.pkl'
    global_cache = graph / f'global_{observation}.pkl'
    center = reference / 'Qwen3_top30_k8.json'
    report = read_json(reference / 'run' / 'report.json')
    task = report['task_config']
    require(report['status'] == 'COMPLETE' and report['commit'] == FULL_COMMIT
            and (task['observation_seconds'], task['prediction_seconds'], task['future_bins'])
            == (observation, prediction, 8), f'{window}: unexpected complete-model baseline')
    recipe_keys = ('batch-size', 'lr', 'weight-decay', 'clip-norm', 'patience', 'seed', 'max-seq')
    recipe = {key.replace('-', '_'): TRAIN_OPTIONS[key] for key in recipe_keys}
    model = report['model_config']
    require(report['training_config'] == recipe
            and report['objective_weights'] == {'tpp_beta': 0.13, 'mse_beta': 0.5, 'kl_beta': 0.4}
            and model['fusion'] == 'observed-follower' and model['include_follower']
            and model['retrieval_center_enabled'] and model['attribute_graph_direction'] == 'bidirectional'
            and (model['observed_otreg_strength'], model['rtol'], model['atol']) == (0.1, 1e-5, 1e-7),
            f'{window}: complete-model recipe differs')
    with target.open('rb') as handle:
        index = FutureLabelIndex(pickle.load(handle), expected_config=task)
    identity = {'raw_sha256': index.source['sha256'], 'raw_bytes': index.source['bytes'],
                'target_config_sha256': index.payload['config_sha256']}
    inputs = {'target': target, 'follower': follower, 'global': global_cache}
    max_seq = TRAIN_OPTIONS['max-seq']
    inputs.update({f'graph_{split}': graph / f'{split}_t{observation}_s{max_seq}.pkl' for split in SPLITS})
    image = read_image_preprocessing(graph, index.source, index.config, max_seq)
    if image is not None:
        inputs['image_preprocessing'] = graph / IMAGE_METADATA
    identity.update({key: file_identity(path) for key, path in inputs.items()})
    mapping = load_global_mapping(global_cache)
    audit = audit_global_mapping(index, mapping)
    ids = {split: set() for split in SPLITS}
    for cid, row in mapping.items():
        ids[row[2]].add(precise_id(cid))
    predictions = read_json(reference / 'run' / 'test_predictions.json')
    labels = {row['raw_cascade_id']: row['target_popularity'] for row in predictions}
    require(len(predictions) == len(labels) == report['test']['cascades']
            and report['valid_cascades'] == len(ids['valid'])
            and labels == {cid: index[cid]['future_increment'] for cid in ids['test']},
            f'{window}: frozen split IDs or test labels differ')
    centers, identity['retrieval_center'] = load_retrieval_centers(center, index.config, identity)
    require(all(ids[split] == centers[split].keys() for split in SPLITS), f'{window}: center IDs differ')
    require(read_json(center).get('retrieval_export') == {'variant': 'Qwen3', 'max_seq': max_seq}
            and identity == report['data_identity'], f'{window}: baseline fingerprints or center variant differ')
    inputs['graph'] = graph
    inputs['center'] = center
    return inputs, identity, reference, audit['splits']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--projects', type=Path, required=True)
    parser.add_argument('--queue', type=Path)
    parser.add_argument('--commit', required=True)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('windows', choices=WINDOWS, nargs='+')
    args = parser.parse_args()
    branch = subprocess.check_output(['git', 'branch', '--show-current'], cwd=ROOT, text=True).strip()
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    status = subprocess.check_output(['git', '--no-optional-locks', 'status', '--porcelain'], cwd=ROOT, text=True)
    require(branch in PROFILES and commit == args.commit and not status, 'Unexpected branch, commit or dirty checkout')
    group, fusion, tpp, energy, retrieval = PROFILES[branch]
    require(len(set(args.windows)) == len(args.windows), 'Duplicate windows')
    if not args.check_only:
        require(args.queue is not None and args.queue.is_dir(), 'An existing queue directory is required')
        require(os.environ.get('CUDA_VISIBLE_DEVICES', '').isdigit(), 'Set one physical GPU index')
    print(f'branch={branch} commit={commit} group={group} gpu={os.environ.get("CUDA_VISIBLE_DEVICES")} '
          f'baseline_commit={FULL_COMMIT}', flush=True)
    for window in args.windows:
        inputs, identity, reference, counts = frozen_window(args.projects, window)
        print(json.dumps({'status': 'PREFLIGHT_PASS', 'window': window, 'baseline': str(reference / 'run'),
                          'inputs': {k: str(v) for k, v in inputs.items()}, 'counts': counts,
                          'baseline_input_fingerprints': identity, 'use_retrieval': retrieval}), flush=True)
        if args.check_only:
            continue
        output = args.queue / f'{window}_{group}_k8_seed7'
        log = output.with_suffix('.log')
        command = [sys.executable, '-B', '-u', 'tools/train_trends.py', '--device', 'cuda:0',
                   '--future-bins', '8', '--tpp-beta', str(tpp),
                   '--graph-data', str(inputs['graph']), '--global-cache', str(inputs['global']),
                   '--follower-cache', str(inputs['follower']), '--target-cache', str(inputs['target']),
                   '--output', str(output)]
        if fusion != 'observed-only':
            command.extend(('--fusion', fusion))
        for key, val in {**TRAIN_OPTIONS, 'observed-otreg-strength': energy}.items():
            command.extend((f'--{key}', str(val)))
        if retrieval:
            command.extend(('--retrieval-center-cache', str(inputs['center'])))
        print(f'START window={window} output={output} log={log}', flush=True)
        with log.open('x', encoding='utf-8') as stream:
            print(json.dumps(command, ensure_ascii=False), file=stream, flush=True)
            result = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            raise SystemExit(f'FAILED window={window} exit={result.returncode} log={log}')
        report = read_json(output / 'report.json')
        expected = dict(identity)
        if not retrieval:
            del expected['retrieval_center']
        model = report['model_config']
        require(report['status'] == 'COMPLETE' and report['data_identity'] == expected
                and model['fusion'] == fusion and model['include_follower'] == (fusion != 'observed-only')
                and model['retrieval_center_enabled'] == retrieval
                and (model.get('observation_encoder') == 'gru') == (group == '02_gru')
                and report['test']['cascades'] == counts['test'] and (output / 'test_predictions.json').is_file(),
                f'{window}: missing or inconsistent test output, log={log}')
        print(f'COMPLETE window={window} output={output}', flush=True)
    print(f'QUEUE_COMPLETE group={group} check_only={args.check_only}', flush=True)


if __name__ == '__main__':
    main()
