"""Validate final 05–09 artifacts against the frozen K=8 baseline."""
import argparse
import json
from pathlib import Path

from official_inputs import (ENCODER_BINS, ENCODER_WINDOWS, WINDOWS, check_encoder_baseline,
                             check_reference, check_reports, encoder_paths, require)

FEATURE_KEYS = {
    '06': ('image_feature_cache',),
    '07': ('text_feature_cache',),
    '08': ('image_feature_cache', 'text_feature_cache'),
    '09': ('joint_content',),
}


def paired_results(projects, key, runs):
    window = WINDOWS[key]
    factorial = runs.keys() - {'09'}
    required = {'07'} if key == 'weibo-30m' else {'06', '07', '08'}
    require(factorial == required or set(runs) == {'09'},
            'Supply 09 alone, or all applicable factorial groups with optional 09')
    baseline, labels, metrics = check_reports(encoder_paths(projects, key)['full'], window)
    check_encoder_baseline(baseline, window)
    outcomes = {'05': metrics}
    manifests = {}
    for group, run in runs.items():
        report, actual_labels, outcome = check_reports(run, window)
        check_reference(report, window, True, future_bins=ENCODER_BINS)
        model = report['model_config']
        if group == '09':
            require(model.get('joint_content_enabled') is True, f'{run}: expected the joint encoder')
        else:
            require(model.get('encoder_group') == group, f'{run}: wrong comparison group')
        require(report['task_config'] == baseline['task_config'] and actual_labels == labels,
                f'{run}: task, test cascade IDs or real counts differ')
        fingerprint_keys = set(FEATURE_KEYS[group])
        identity = report['data_identity']
        require(set(identity) == set(baseline['data_identity']) | fingerprint_keys
                and all(identity[k] == v for k, v in baseline['data_identity'].items()),
                f'{run}: frozen graph, global, follower, target or center differs')
        require(report['image_mode'] == baseline['image_mode'], f'{run}: image protocol differs')
        manifests[group] = {name: identity[name] for name in FEATURE_KEYS[group]}
        outcomes[group] = outcome
    expected_mode = 'disabled' if key == 'weibo-30m' else 'enabled'
    require(baseline['image_mode'] == expected_mode, 'Baseline image protocol differs')
    source = {}
    pairs = []
    if factorial:
        if key == 'weibo-30m':
            source = {'06': '05', '08': '07'}
            pairs.append('07-05')
        else:
            require(manifests['08']['image_feature_cache'] == manifests['06']['image_feature_cache']
                    and manifests['08']['text_feature_cache'] == manifests['07']['text_feature_cache'],
                    '08 did not use the same ViT and Qwen cache bytes as 06 and 07')
            pairs.extend(('07-05', '08-06', '06-05', '08-07'))
    if '09' in runs:
        pairs.append('09-05')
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
    for group in FEATURE_KEYS:
        parser.add_argument(f'--run-{group}', type=Path)
    args = parser.parse_args()
    supplied = {group: path for group in FEATURE_KEYS if (path := getattr(args, 'run_' + group)) is not None}
    try:
        results = paired_results(args.projects, args.window, supplied)
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
