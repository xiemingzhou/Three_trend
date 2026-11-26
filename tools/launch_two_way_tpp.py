"""Launch one cached two-way TPP experiment on one selected physical GPU."""
import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import pickle
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_processing.dataset_protocol import cache_names, dataset_config, task_config, train_arguments
from data_processing.future_labels import DEFAULT_FUTURE_BINS, FutureLabelIndex
from data_processing.image_preprocessing import read_image_preprocessing


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=('twitter', 'weibo', 'hashtag'), required=True)
    parser.add_argument('--observation', type=int, required=True, help='Observation cutoff in seconds')
    parser.add_argument('--future-bins', type=int, default=DEFAULT_FUTURE_BINS)
    parser.add_argument('--tpp-beta', type=float, default=0.1)
    parser.add_argument('--retrieval-center-cache', type=Path)
    parser.add_argument('--gpu', required=True, help='One physical GPU index or GPU UUID')
    parser.add_argument('--output-root', type=Path, default=ROOT / 'outputs')
    parser.add_argument('--dry-run', action='store_true', help='Check caches and print command without launching')
    args = parser.parse_args(argv)
    if args.future_bins < 1:
        parser.error('--future-bins must be positive')
    if not math.isfinite(args.tpp_beta) or args.tpp_beta < 0:
        parser.error('--tpp-beta must be finite and nonnegative')
    retrieval_path = args.retrieval_center_cache
    if retrieval_path is not None:
        retrieval_path = retrieval_path.resolve()
        if not retrieval_path.is_file():
            parser.error('Missing retrieval center cache: ' + str(retrieval_path))
    gpu_is_index = args.gpu.isascii() and args.gpu.isdecimal()
    gpu_is_uuid = (args.gpu.startswith('GPU-') and len(args.gpu) > 4
                   and all(c.isascii() and (c.isalnum() or c == '-') for c in args.gpu))
    if not (gpu_is_index or gpu_is_uuid):
        parser.error('Select one physical GPU index or GPU UUID')
    config = dataset_config(args.dataset)
    prediction = 259200 if args.dataset == 'twitter' else config['settings'][0][1]
    task = task_config(config, args.observation, prediction, args.future_bins)
    graph_prefix = 'twitter_A_images' if args.dataset == 'twitter' else args.dataset
    graph_data = f'{graph_prefix}_o{args.observation}_p{prediction}'
    data = ROOT / 'data' / graph_data
    names = cache_names(args.observation, prediction, args.future_bins)
    missing = [str(data / name) for name in names.values() if not (data / name).is_file()]
    if missing:
        parser.error('Missing cache files:\n' + '\n'.join(missing))
    with (data / names['target']).open('rb') as handle:
        index = FutureLabelIndex(pickle.load(handle), expected_config=task)
    image_record = read_image_preprocessing(data, index.source, task, max_seq=100)
    if image_record is None or image_record['image_mode'] != config['image_mode']:
        parser.error('Image mode differs from this dataset experiment')

    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    beta = str(args.tpp_beta).replace('.', 'p')
    retrieval = '_retrieval30' if retrieval_path is not None else ''
    run = args.output_root.resolve() / (
        f'{graph_data}_k{args.future_bins}_two_way_tpp{beta}{retrieval}_seed7_gpu{args.gpu}_{stamp}')
    command = [sys.executable, '-B', '-u', str(ROOT / 'tools/train_trends.py'),
               *train_arguments(graph_data, data, run, args.observation, prediction, future_bins=args.future_bins),
               '--fusion', 'observed-follower', '--tpp-beta', str(args.tpp_beta)]
    if retrieval_path is not None:
        command.extend(['--retrieval-center-cache', str(retrieval_path)])
    environment = os.environ.copy()
    environment.update(CUDA_VISIBLE_DEVICES=args.gpu, PYTHONDONTWRITEBYTECODE='1')
    print(f'CUDA_VISIBLE_DEVICES={args.gpu} {shlex.join(command)}', flush=True)
    if args.dry_run:
        return

    run.parent.mkdir(parents=True, exist_ok=True)
    log = Path(str(run) + '.log')
    with log.open('x', encoding='utf-8') as handle:
        process = subprocess.Popen(command, cwd=ROOT, env=environment, stdin=subprocess.DEVNULL,
                                   stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
    Path(str(run) + '.pid').write_text(str(process.pid) + '\n', encoding='utf-8')
    Path(str(run) + '.launch.json').write_text(json.dumps({
        'pid': process.pid, 'dataset': args.dataset, 'task_config': task,
        'cuda_visible_devices': args.gpu, 'logical_device': 'cuda:0',
        'cache_directory': str(data.resolve()), 'training_command': command,
        'output': str(run), 'log': str(log),
    }, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'PID={process.pid}\nOUTPUT={run}\nLOG={log}\nREPORT={run / "report.json"}', flush=True)
    print('查看日志：' + shlex.join(['tail', '-n', '50', '-f', str(log)]), flush=True)


if __name__ == '__main__':
    main()
