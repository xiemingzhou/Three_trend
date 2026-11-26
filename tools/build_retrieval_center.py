"""Build the offline Top-30 Qwen + NetLSD center cache on a frozen split."""
import argparse
from importlib.metadata import version
import json
import math
from pathlib import Path
import pickle
import sys
from tempfile import NamedTemporaryFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_processing.dataset_protocol import dataset_config, task_config
from data_processing.follower_bins import precise_id
from data_processing.future_labels import (FutureLabelIndex, audit_global_mapping, check_future_bins,
                                            file_source, load_global_mapping)
from data_processing.image_media import CascadeImages
from data_processing.retrieval_center import IDENTITY_KEYS, SCHEMA, SPLITS, TOP_K


SOURCE_SHA256 = {
    'gen_emb.py': '047e9f535a5ad48b7b8986f27f037131d7f2181d276647b4c223f7fbfd4fd110',
    'gen_retrival2.py': '09fd052ef287ec7e88b2e87ccaf0df51a99a9426b0e309b36ef791c54ff2587c',
    'gen_retrival_center.py': '272ab9211dbf515fe90f16a65f3f2f8fb25124a3eeaefdd5148dbb20741dedbd',
}
GRAPH_EVENT_LIMIT = 100


def observed_events(data, cid, events, user_types, users, observation, *, dataset):
    weibo = dataset == 'weibo'
    images = CascadeImages(data, cid, events, observation, len(events),
                           use_images=not weibo, user_sequence=dataset == 'hashtag')
    rows = []
    for i, event in enumerate(events):
        if i == 0:
            post, user, _, text, _, _ = event
            parent, seconds = None, 0.
        else:
            parent, _, post, user, seconds, text, _, _ = event
            if seconds > observation:
                continue
            parent = precise_id(parent)
        if not math.isfinite(seconds) or not 0 <= seconds <= observation:
            raise ValueError(f'{cid}: invalid observed event time')
        if text is not None and not isinstance(text, str):
            raise ValueError(f'{cid}: invalid observed event text')
        record = users.get(user)
        if record is not None and not weibo:
            record = record[0]
        # Long cascades can have missing user metadata past the graph prefix.
        fans, following = ('unknown', 'unknown') if record is None else record[1:]
        rows.append({'post_id': precise_id(post), 'parent_post_id': parent, 'time': seconds,
                     'text': text or '', 'images': [p for p in images.for_event(i) if p is not None],
                     'profile': (fans, following, user_types.get(user, 'unknown'))})
    if not rows or rows[0]['post_id'] != cid:
        raise ValueError(f'{cid}: missing or mismatched root')
    return rows


def prefix_graph(cid, events):
    import networkx as nx

    parents = {event['post_id']: event['parent_post_id'] for event in events}
    if len(parents) != len(events):
        raise ValueError(f'{cid}: duplicate observed post ID')
    # The source expands root paths for the earliest 100 events.
    graph = nx.Graph()
    graph.add_node(cid)
    prefix = sorted(events, key=lambda event: event['time'])[:GRAPH_EVENT_LIMIT]
    for event in prefix:
        node, chain = event['post_id'], []
        while node not in graph:
            if node in chain or node not in parents:
                raise ValueError(f'{cid}: cycle or missing observed parent at {node}')
            chain.append(node)
            node = parents[node]
        path = [node, *reversed(chain)]
        graph.add_edges_from(zip(path, path[1:]))
    return graph


def mapped_cascades(raw_cascades, mapping):
    split_by_id = {precise_id(cid): row[2] for cid, row in mapping.items()}
    found, splits = set(), {split: [] for split in SPLITS}
    for key in raw_cascades:
        cid = precise_id(key)
        if cid not in split_by_id:
            continue
        if cid in found:
            raise ValueError(f'Duplicate raw cascade {cid}')
        found.add(cid)
        splits[split_by_id[cid]].append(key)
    if found != set(split_by_id) or not all(splits.values()):
        raise ValueError('Raw cascades do not cover every mapped ID and split')
    if len(splits['train']) <= TOP_K:
        raise ValueError(f'Top-{TOP_K} with train self exclusion requires at least {TOP_K + 1} training IDs')
    return splits


def write_cache(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False)
    temporary = Path(handle.name)
    try:
        with handle:
            json.dump(payload, handle, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
        lock = path.with_name(path.name + '.lock')
        lock.touch(exist_ok=False)
        try:
            if path.exists():
                raise FileExistsError(path)
            temporary.replace(path)
        finally:
            lock.unlink()
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=('twitter', 'weibo', 'hashtag'), required=True)
    parser.add_argument('--data', type=Path, required=True, help='Prepared graph data directory with datasets.pkl')
    parser.add_argument('--target-cache', type=Path, required=True)
    parser.add_argument('--global-cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--future-bins', type=int, help='Check the target cache K when supplied')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--qwen-model', default='Qwen/Qwen3-VL-Embedding-2B')
    parser.add_argument('--qwen-revision', help='Hugging Face revision, resolved to a commit for the cache')
    parser.add_argument('--qwen-local-files-only', action='store_true')
    parser.add_argument('--distance-batch-size', type=int, default=256)
    args = parser.parse_args()
    if args.distance_batch_size < 1 or args.output.exists():
        parser.error('Need a positive distance batch size and a fresh output path')

    with args.target_cache.open('rb') as handle:
        index = FutureLabelIndex(pickle.load(handle))
    task = index.config
    check_future_bins(task, args.future_bins)
    observation, prediction, bins = (task[key] for key in ('observation_seconds', 'prediction_seconds', 'future_bins'))
    requested = task_config(dataset_config(args.dataset), observation, prediction, bins)
    if requested != task:
        raise ValueError('Expected the dataset task time and binning setup')
    raw_path = args.data / 'datasets.pkl'
    source = file_source(raw_path)
    if any(source[key] != index.source[key] for key in ('sha256', 'bytes')):
        raise ValueError('Raw data fingerprint differs from target cache source')
    mapping = load_global_mapping(args.global_cache)
    audit_global_mapping(index, mapping)
    identity = {'raw_sha256': source['sha256'], 'raw_bytes': source['bytes']}
    for key, path in (('global', args.global_cache), ('target', args.target_cache)):
        fingerprint = file_source(path)
        identity[key] = {field: fingerprint[field] for field in ('sha256', 'bytes')}
    with raw_path.open('rb') as handle:
        cascades, user_types, profiles = pickle.load(handle)
    keys_by_split = mapped_cascades(cascades, mapping)
    ids = {split: [precise_id(key) for key in keys_by_split[split]] for split in SPLITS}

    import numpy as np
    import torch
    from data_processing.retrieval_features import (QWEN_INSTRUCTION, aggregate_center, load_qwen,
                                                     netlsd_embeddings, qwen_embeddings, rank_training_neighbors)

    device = torch.device(args.device)
    model, processor, vision, revision = load_qwen(
        args.qwen_model, device, 'bfloat16', revision=args.qwen_revision, local_files_only=args.qwen_local_files_only)
    multimodal, graphs = {}, {}
    for split in SPLITS:
        prefix_graphs = []

        def rows():
            for key, cid in zip(keys_by_split[split], ids[split], strict=True):
                events = observed_events(args.data, cid, cascades[key], user_types, profiles,
                                         observation, dataset=args.dataset)
                if len(events) != index[cid]['observed_reposts'] + 1:
                    raise ValueError(f'{cid}: observed event count differs from target cache')
                prefix_graphs.append(prefix_graph(cid, events))
                yield events

        print(f'Encoding {split}: {len(ids[split])} cascades', flush=True)
        multimodal[split] = qwen_embeddings(ids[split], rows(), model, processor, vision, device=device,
                                            batch_size=1, max_length=32000, instruction=QWEN_INSTRUCTION)
        graphs[split] = netlsd_embeddings(prefix_graphs)
    del model, processor
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    train_bins = np.asarray([index[cid]['future_bin_counts'] for cid in ids['train']], dtype=np.int64)
    splits, diagnostics = {}, {}
    for split in SPLITS:
        neighbors, distances = rank_training_neighbors((multimodal, graphs), split, device, args.distance_batch_size)
        center, diagnostics[split] = aggregate_center(train_bins, neighbors, distances)
        splits[split] = dict(zip(ids[split], center.tolist(), strict=True))
    config = {'dataset': args.dataset, 'top_k': TOP_K, 'graph_event_limit': GRAPH_EVENT_LIMIT,
              'netlsd_timescales': 250, 'qwen_model': args.qwen_model, 'qwen_revision': revision,
              'qwen_dtype': str(torch.float32 if device.type == 'cpu' else torch.bfloat16),
              'qwen_max_length': 32000, 'qwen_segment_batch_size': 1, 'qwen_instruction': QWEN_INSTRUCTION,
              'distance': 'train-z-score mean squared distance, Qwen + NetLSD', 'distance_batch_size': args.distance_batch_size,
              'weights': 'softmax(-combined_distance)', 'value': 'log2(1 + future bin count)',
              'packages': {name: version(name) for name in ('torch', 'transformers', 'qwen-vl-utils', 'netlsd', 'networkx')},
              'adapted_from_sha256': SOURCE_SHA256}
    write_cache(args.output, {'schema': SCHEMA, 'task_config': task,
                              'data_identity': {key: identity[key] for key in IDENTITY_KEYS},
                              'retrieval_config': config, 'diagnostics': diagnostics, 'splits': splits})
    print(json.dumps({'output': str(args.output), 'config': config, 'diagnostics': diagnostics}, indent=2))


if __name__ == '__main__':
    main()
