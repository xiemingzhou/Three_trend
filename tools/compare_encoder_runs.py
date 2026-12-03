"""Validate final 05–08 artifacts and report the fixed factorial contrasts."""
import argparse
import json
from pathlib import Path

from official_inputs import (ENCODER_WINDOWS, WINDOWS, check_reference, check_reports, paths, require)

MODALITIES = {'06': ('image',), '07': ('text',), '08': ('image', 'text')}


def paired_results(projects, key, runs):
    window = WINDOWS[key]
    baseline, labels, metrics = check_reports(paths(projects, window)['full'], window)
    check_reference(baseline, window, True)
    outcomes = {'05': metrics}
    manifests = {}
    for group, run in runs.items():
        report, actual_labels, outcome = check_reports(run, window)
        check_reference(report, window, True)
        require(report['model_config'].get('encoder_group') == group, f'{run}: wrong comparison group')
        require(report['task_config'] == baseline['task_config'] and actual_labels == labels,
                f'{run}: task, test cascade IDs or real counts differ')
        fingerprint_keys = {kind + '_feature_cache' for kind in MODALITIES[group]}
        identity = report['data_identity']
        require(set(identity) == set(baseline['data_identity']) | fingerprint_keys
                and all(identity[k] == v for k, v in baseline['data_identity'].items()),
                f'{run}: frozen graph, global, follower, target or center differs')
        require(report['image_mode'] == baseline['image_mode'], f'{run}: image protocol differs')
        manifests[group] = {kind: identity[kind + '_feature_cache'] for kind in MODALITIES[group]}
        outcomes[group] = outcome
    if key == 'weibo-30m':
        require(baseline['image_mode'] == 'disabled', 'Weibo must use its original no-image protocol')
        source = {'06': '05', '08': '07'}
        pairs = ('07-05',)
    else:
        require(baseline['image_mode'] == 'enabled', 'Image-enabled comparison requires the original image protocol')
        require(manifests['08']['image'] == manifests['06']['image']
                and manifests['08']['text'] == manifests['07']['text'],
                '08 did not use the same ViT and Qwen cache bytes as 06 and 07')
        source = {}
        pairs = ('07-05', '08-06', '06-05', '08-07')
    measures = ('test_log2_msle', 'test_log_mape')
    deltas = {}
    for pair in pairs:
        new, old = pair.split('-')
        deltas[pair] = {metric: outcomes[new][metric] - outcomes[old][metric] for metric in measures}
    return {'window': key, 'results': outcomes, 'reused_no_image': source, 'deltas': deltas}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--projects', type=Path, required=True)
    parser.add_argument('--window', choices=ENCODER_WINDOWS, required=True)
    for group in MODALITIES:
        parser.add_argument(f'--run-{group}', type=Path)
    args = parser.parse_args()
    supplied = {group: path for group in MODALITIES if (path := getattr(args, 'run_' + group)) is not None}
    required = {'07'} if args.window == 'weibo-30m' else set(MODALITIES)
    if supplied.keys() != required:
        parser.error('Supply only --run-07 for Weibo, and 06/07/08 for each image-enabled window')
    print(json.dumps(paired_results(args.projects, args.window, supplied), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
