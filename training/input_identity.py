"""Fingerprint the original scalar-supervision inputs for training and evaluation."""
from pathlib import Path

from data_processing.future_labels import file_source
from data_processing.image_preprocessing import IMAGE_METADATA, read_image_preprocessing


def fingerprint_inputs(args, index, splits):
    task = index.config
    graph = Path('data') / args.graph_data
    image_record = read_image_preprocessing(graph, index.source, task, args.max_seq)
    identity = {'raw_sha256': index.source['sha256'], 'raw_bytes': index.source['bytes'],
                'target_config_sha256': index.payload['config_sha256']}
    paths = {'target': args.target_cache, 'follower': args.follower_cache, 'global': args.global_cache}
    if image_record is not None:
        paths['image_preprocessing'] = graph / IMAGE_METADATA
    paths.update({f'graph_{split}': graph / f'{split}_t{task["observation_seconds"]:g}_s{args.max_seq}.pkl'
                  for split in splits})
    for key, path in paths.items():
        source = file_source(path)
        identity[key] = {name: source[name] for name in ('sha256', 'bytes')}
    return identity, image_record
