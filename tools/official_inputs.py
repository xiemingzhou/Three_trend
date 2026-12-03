"""Resolve audited K=7/Top-30 runs and check experiment inputs before training."""

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import pickle
import sys


@dataclass(frozen=True)
class Window:
    graph: str
    observation: int
    prediction: int
    full_suffix: str
    no_retrieval_run: str
    center_suffix: str
    counts: tuple


WINDOWS = {
    'twitter-1h': Window('twitter_A_images_o3600_p259200', 3600, 259200,
        'offline_top30_seed7_gpu3_20261126_220223',
        'twitter_A_images_o3600_p259200_k7_two_way_tpp0p13_seed7_gpu4_20261124_214808_892764749',
        'id_v1', (17248, 3696, 3695)),
    'twitter-3h': Window('twitter_A_images_o10800_p259200', 10800, 259200,
        'top30_seed7_151_gpu4_20261130_192911',
        'twitter_A_images_o10800_p259200_k7_two_way_tpp0p13_seed7_gpu1_20261124_214845_475982641',
        '20261130_192911', (17248, 3696, 3695)),
    'weibo-30m': Window('weibo_o1800_p86400', 1800, 86400,
        'top30_seed7_158_gpu2_20261130_011129',
        'weibo_o1800_p86400_k7_two_way_tpp0p13_seed7_gpu0_20261124_135135_397982791',
        'id_v1', (3923, 840, 840)),
    'weibo-1h': Window('weibo_o3600_p86400', 3600, 86400,
        'top30_seed7_151_gpu2_20261130_190628',
        'weibo_o3600_p86400_k7_two_way_tpp0p13_seed7_gpu0_20261124_135157_937751016',
        '20261130_190628', (3923, 840, 840)),
    'hashtag-1d': Window('hashtag_o86400_p2419200', 86400, 2419200,
        'top30_seed7_158_gpu2_20261130_195821', 'tpp_sweep_hashtag_1d28d_20261123_142839_2411467/beta_0p13',
        '20261130_195821', (3006, 644, 643)),
    'hashtag-3d': Window('hashtag_o259200_p2419200', 259200, 2419200,
        'top30_seed7_158_gpu5_20261130_205554',
        'hashtag_o259200_p2419200_k7_two_way_tpp0p13_seed7_gpu1_20261125_125703_787922911',
        '20261130_205554', (6410, 1374, 1373)),
}
SPLITS = ('train', 'valid', 'test')
FULL = 'Three_trend_two_way_tpp_offline_center'
NO_RETRIEVAL = 'Three_trend_full_no_graph_gate_tpp_151'
FOLLOWER_ABLATION = 'Three_trend_no_follower_trend'
ENCODER_WINDOWS = ('twitter-1h', 'weibo-30m', 'hashtag-1d')
RECIPE = {'batch_size': 64, 'lr': .001, 'weight_decay': 1e-6, 'clip_norm': 5.,
          'patience': 10, 'seed': 7, 'max_seq': 100}
WEIGHTS = {'kl_beta': .4, 'mse_beta': .5, 'tpp_beta': .13}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def paths(projects, window):
    baseline = projects / FULL / 'outputs'
    graph = Path('data') / window.graph
    return {
        'graph': graph,
        'target': graph / f'future_to{window.observation}_tp{window.prediction}_k7_v1.pkl',
        'follower': graph / f'follower_to{window.observation}_l6_v1.pkl',
        'global': graph / f'global_{window.observation}.pkl',
        'retrieval_center': baseline / 'retrieval_centers' / f'{window.graph}_k7_top30_{window.center_suffix}.json',
        'full': baseline / f'{window.graph}_k7_two_way_tpp0p13_{window.full_suffix}',
        'no_retrieval': projects / NO_RETRIEVAL / 'outputs' / window.no_retrieval_run,
    }


def check_reports(run, window):
    report = read_json(run / 'report.json')
    predictions = read_json(run / 'test_predictions.json')
    targets = {row['raw_cascade_id']: row['target_popularity'] for row in predictions}
    test_count = window.counts[2]
    require(report['status'] == 'COMPLETE' and report['test']['cascades'] == len(predictions) == len(targets) == test_count,
            f'{run}: incomplete reports, incorrect test count or duplicate IDs')
    require(report['valid_cascades'] == window.counts[1], f'{run}: unexpected validation count')
    msle = math.fsum((math.log2(1 + r['popularity']) - math.log2(1 + r['target_popularity'])) ** 2
                     for r in predictions) / test_count
    log_mape = math.fsum(abs(math.log2(2 + r['popularity']) - math.log2(2 + r['target_popularity']))
                         / math.log2(2 + r['target_popularity']) for r in predictions) / test_count
    require(math.isclose(msle, report['test']['pop'], rel_tol=1e-5, abs_tol=1e-6)
            and math.isclose(log_mape, report['test']['legacy_get_smape'], rel_tol=1e-5, abs_tol=1e-6),
            f'{run}: metrics differ from metrics recomputed on predictions')
    return report, targets, {'directory': str(run), 'commit': report['commit'],
                             'validation_log2_msle': report['best_validation_pop'], 'test_log2_msle': msle,
                             'test_log_mape': log_mape, 'test_cascades': test_count}


def check_reference(report, window, retrieval):
    task = report['task_config']
    require((task['observation_seconds'], task['prediction_seconds'], task['future_bins'])
            == (window.observation, window.prediction, 7), 'Baseline uses a different task')
    require(report['training_config'] == RECIPE and report['objective_weights'] == WEIGHTS,
            'Baseline training recipe differs')
    model = report['model_config']
    require(model['fusion'] == 'observed-follower' and model['include_follower']
            and bool(model.get('retrieval_center_enabled')) == retrieval
            and model['attribute_graph_direction'] == 'bidirectional'
            and model['observed_otreg_strength'] == .1 and model['rtol'] == 1e-5 and model['atol'] == 1e-7,
            'Baseline model configuration differs')


def audit_results(projects):
    follower_exp = projects / FOLLOWER_ABLATION
    require(follower_exp.is_dir(), f'Cannot find follower experiment directory: {follower_exp}')
    follower_reports = [path for folder in ('outputs', 'runs')
                        for path in sorted((follower_exp / folder).rglob('report.json'))]
    for key, window in WINDOWS.items():
        entry = {'window': key, 'follower': []}
        current = paths(projects, window)
        try:
            full, targets, entry['full'] = check_reports(current['full'], window)
            no_retrieval, hist_targets, entry['no_retrieval'] = check_reports(current['no_retrieval'], window)
            check_reference(full, window, True)
            check_reference(no_retrieval, window, False)
            require(full['task_config'] == no_retrieval['task_config'] and targets == hist_targets,
                    'Full and no-retrieval task, test IDs or labels differ')
            require({k: v for k, v in full['data_identity'].items() if k != 'retrieval_center'}
                    == no_retrieval['data_identity'], 'No-retrieval input fingerprints differ')
            entry['paired'] = True
        except (OSError, KeyError, ValueError, TypeError) as error:
            entry['error'] = str(error)
            yield entry
            continue
        for path in follower_reports:
            try:
                candidate = read_json(path)
                if (candidate.get('task_config') != full['task_config']
                        or candidate.get('model_config', {}).get('fusion') != 'observed-only'):
                    continue
                report, actual_targets, metrics = check_reports(path.parent, window)
                require(actual_targets == targets and report['data_identity'] == full['data_identity'],
                        'Follower run test labels or inputs differ')
                require(report['training_config'] == RECIPE and report['objective_weights'] == WEIGHTS
                        and report['model_config']['retrieval_center_enabled']
                        and not report['model_config']['include_follower'], 'Follower run recipe differs')
                entry['follower'].append(metrics)
            except (OSError, KeyError, ValueError, TypeError) as error:
                entry['follower'].append({'directory': str(path.parent), 'error': str(error)})
        yield entry


def preflight(projects, window, variant):
    # This file travels beside the deployment bundle. The current directory is the experiment checkout.
    sys.path.insert(0, str(Path.cwd()))
    from data_processing.follower_bins import precise_id
    from data_processing.future_labels import FutureLabelIndex, file_source
    from data_processing.image_preprocessing import IMAGE_METADATA, read_image_preprocessing
    from data_processing.retrieval_center import load_retrieval_centers

    current = paths(projects, window)
    graph = current['graph']
    require(graph.is_symlink() and graph.samefile(projects / 'Three_trend_cache' / graph),
            f'{graph} must resolve to the shared cache')
    retrieval = variant != '04'
    baseline = current['full'] if retrieval else current['no_retrieval']
    reference, test_labels, metrics = check_reports(baseline, window)
    check_reference(reference, window, retrieval)
    with current['target'].open('rb') as handle:
        index = FutureLabelIndex(pickle.load(handle), expected_config=reference['task_config'])
    identity = {'raw_sha256': index.source['sha256'], 'raw_bytes': index.source['bytes'],
                'target_config_sha256': index.payload['config_sha256']}
    files = {key: current[key] for key in ('target', 'follower', 'global')}
    files.update({f'graph_{split}': graph / f'{split}_t{window.observation}_s100.pkl' for split in SPLITS})
    if read_image_preprocessing(graph, index.source, index.config, 100) is not None:
        files['image_preprocessing'] = graph / IMAGE_METADATA
    for key, path in files.items():
        identity[key] = {k: value for k, value in file_source(path).items() if k in ('sha256', 'bytes')}
        require(identity[key] == reference['data_identity'].get(key), f'Fingerprint differs for {path}')

    with current['global'].open('rb') as handle:
        _, _, mapping, _ = pickle.load(handle)
    ids = {split: set() for split in SPLITS}
    for raw_id, row in mapping.items():
        ids[row[2]].add(precise_id(raw_id))
    require(tuple(map(len, ids.values())) == window.counts and sum(map(len, ids.values())) == len(mapping),
            'Frozen split counts or ID uniqueness differ')
    for split, split_ids in ids.items():
        require(split_ids <= index.records.keys(), f'Missing target IDs for {split}')
    require({cid: index[cid]['future_increment'] for cid in ids['test']} == test_labels,
            'Baseline test IDs or labels differ')
    if retrieval:
        center = current['retrieval_center']
        centers, identity['retrieval_center'] = load_retrieval_centers(center, index.config, identity)
        require(all(ids[split] == centers[split].keys() for split in SPLITS), 'Retrieval query IDs differ')
        print(f'center={center.resolve()}')
    require(identity == reference['data_identity'], 'Baseline input fingerprints differ')
    print(json.dumps({'baseline': metrics, 'raw_cascade_counts': dict(zip(SPLITS, window.counts)),
                      'data_identity': identity}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('audit', 'fields', 'preflight'))
    parser.add_argument('--projects', type=Path, required=True)
    parser.add_argument('--window', choices=WINDOWS)
    parser.add_argument('--variant', choices=('01', '02', '04', '06', '07', '08', '09'))
    args = parser.parse_args()
    if args.action == 'audit':
        for entry in audit_results(args.projects):
            print(json.dumps(entry, ensure_ascii=False))
        return
    if args.window is None or args.variant is None:
        parser.error('fields and preflight need --window and --variant')
    if args.variant in ('06', '07', '08', '09') and args.window not in ENCODER_WINDOWS:
        parser.error('Encoder comparisons use Twitter 1h, Weibo 30m and Hashtag 1d only')
    if args.variant in ('06', '08') and args.window == 'weibo-30m':
        parser.error('The formal no-image Weibo case reuses 05 or 07')
    window = WINDOWS[args.window]
    if args.action == 'preflight':
        preflight(args.projects, window, args.variant)
        return
    current = paths(args.projects, window)
    center = current['retrieval_center'] if args.variant != '04' else '-'
    for value in (window.graph, current['target'], current['follower'], current['global'], center):
        print(value)


if __name__ == '__main__':
    main()
