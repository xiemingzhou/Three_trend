"""Extract one frozen Qwen3-VL-Embedding-2B vector per observed graph event."""
import argparse
from collections import Counter
from contextlib import ExitStack
import functools
import hashlib
from importlib import metadata
import json
import math
from pathlib import Path
import pickle
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_processing.follower_bins import precise_id
from data_processing.future_labels import FutureLabelIndex, audit_global_mapping, load_global_mapping
from data_processing.image_media import CascadeImages
from data_processing.image_preprocessing import IMAGE_METADATA, read_image_preprocessing
from data_processing.joint_content import (CONTENT_DIM, MANIFEST, MODEL_ID, REVISION, SCHEMA, SPLITS,
                                           JointContentCache, fingerprint, split_files)

PROMPT = "Represent the user's input."


def load_pickle(path):
    with Path(path).open('rb') as handle:
        return pickle.load(handle)


def write_json(path, value):
    with path.open('x', encoding='utf-8') as handle:
        json.dump(value, handle, ensure_ascii=False, allow_nan=False)
        handle.write('\n')


def baseline_identity(graph_dir, global_cache, target_cache, max_seq):
    index = FutureLabelIndex(load_pickle(target_cache))
    task = index.config
    image_record = read_image_preprocessing(graph_dir, index.source, task, max_seq)
    if image_record is None:
        raise ValueError('Need COMPLETE baseline image preprocessing metadata')
    parts = {split: graph_dir / f'{split}_t{task["observation_seconds"]:g}_s{max_seq}.pkl'
             for split in SPLITS}
    identity = {'raw_sha256': index.source['sha256'], 'raw_bytes': index.source['bytes'],
                'target_config_sha256': index.payload['config_sha256'], 'target': fingerprint(target_cache),
                'global': fingerprint(global_cache),
                'image_preprocessing': fingerprint(graph_dir / IMAGE_METADATA)}
    identity.update({'graph_' + split: fingerprint(path) for split, path in parts.items()})
    return index, image_record['image_mode'], parts, identity


def event_inputs(cid, events, times, masks, observation, max_seq, size, *, dataset, graph_dir, photos, use_images):
    if not events or len(events[0]) != 6 or precise_id(events[0][0]) != cid:
        raise ValueError(f'{cid}: raw graph root ID differs')
    selected = [(0, 0., events[0][3])]
    for position, event in enumerate(events[1:max_seq], 1):
        if len(event) != 8:
            raise ValueError(f'{cid}/{position}: expected eight-field repost')
        seconds = float(event[4])
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError(f'{cid}/{position}: invalid observed event time')
        if seconds <= observation:
            selected.append((position, seconds, event[5]))
    if len(selected) != len(times) or len(masks) != len(times) or any(
            not math.isclose(float(actual), seconds / observation, abs_tol=1e-7, rel_tol=1e-6)
            for actual, (_, seconds, _) in zip(times, selected)):
        raise ValueError(f'{cid}: raw/graph observed event order or times differ')
    images = CascadeImages(graph_dir, cid, events, observation, max_seq, use_images=use_images,
                           user_sequence=dataset == 'hashtag', photos_dir=photos)
    for (position, _, raw_text), mask in zip(selected, masks):
        if len(mask) != size or any(value not in (0, 1) for value in mask):
            raise ValueError(f'{cid}/{position}: invalid original image slot mask')
        paths = images.for_event(position)
        if len(paths) > size:
            raise ValueError(f'{cid}/{position}: original image slot capacity differs')
        active = []
        for slot, on in enumerate(mask):
            if on:
                if not use_images or slot >= len(paths) or paths[slot] is None:
                    raise ValueError(f'{cid}/{position}/{slot}: original active image cannot be recovered')
                active.append(paths[slot])
        if raw_text is not None and not isinstance(raw_text, str):
            raise ValueError(f'{cid}/{position}: expected original text or None')
        text = raw_text if raw_text and raw_text.strip() else None
        yield position, text, active


class FrozenQwenEncoder:
    def __init__(self, model_path, revision, device):
        import torch
        from sentence_transformers import SentenceTransformer

        if model_path is None:
            from huggingface_hub import snapshot_download

            model_path = Path(snapshot_download(MODEL_ID, revision=revision, local_files_only=True))
        if model_path.name != revision:
            raise ValueError('Use the local snapshot directory named by the exact Hugging Face commit')
        path = model_path.resolve(strict=True)
        paths = sorted(file for file in path.rglob('*') if file.is_file() and
                       file.suffix in {'.json', '.jinja', '.safetensors', '.model', '.txt'})
        weights = [file for file in paths if file.suffix == '.safetensors']
        if not (path / 'modules.json').is_file() or not weights:
            raise ValueError('Need the local Sentence Transformers Qwen3-VL-Embedding-2B snapshot')
        self.device = torch.device(device)
        dtype = torch.bfloat16 if self.device.type == 'cuda' else torch.float32
        self.model = SentenceTransformer(str(path), device=str(self.device), local_files_only=True,
                                         trust_remote_code=False, model_kwargs={'torch_dtype': dtype})
        self.model.eval()
        self.model.requires_grad_(False)
        if self.model.get_sentence_embedding_dimension() != CONTENT_DIM or not all(
                self.model.supports(modality) for modality in ('text', 'image', 'message')):
            raise ValueError('Checkpoint does not provide 2048-D multimodal Qwen embedding')
        processor = self.model.processor
        self.identity = {'model_id': MODEL_ID, 'revision': revision, 'local_snapshot': str(path),
                         'snapshot_name_matches_revision': model_path.name == revision,
                         'processor': f'{type(processor).__module__}.{type(processor).__qualname__}',
                         'snapshot_files': {file.relative_to(path).as_posix(): fingerprint(file) for file in paths},
                         'versions': {package: metadata.version(package) for package in
                                      ('sentence-transformers', 'transformers', 'torch', 'Pillow')},
                         'device': str(self.device), 'compute_dtype': str(dtype),
                         'max_seq_length': self.model.max_seq_length,
                         'extra_normalization': False,
                         'prompt': PROMPT, 'image_decode': 'Pillow RGB', 'frozen': True}

    def __call__(self, events):
        from PIL import Image

        # A single multimodal dict, with the original positions retained in the
        # image list, produces one embedding even when an event has several photos.
        payload = []
        with ExitStack() as stack:
            for text, paths in events:
                item = {}
                if text is not None:
                    item['text'] = text
                if paths:
                    images = []
                    for path in paths:
                        with Image.open(path) as image:
                            images.append(stack.enter_context(image.convert('RGB')))
                    item['image'] = images
                payload.append(item)
            embeddings = self.model.encode(payload, batch_size=len(payload), convert_to_tensor=True,
                                           show_progress_bar=False, prompt=PROMPT)
            return embeddings.detach().float().cpu().numpy()


def encode_split(output, split, graph_path, expected, cascades, encode, batch_size, event_options, image_fingerprint):
    graph = load_pickle(graph_path)
    if not isinstance(graph, (tuple, list)) or len(graph) != 12:
        raise ValueError(f'{split}: expected original twelve-part graph')
    rows, times, masks = graph[7], graph[3], graph[11]
    size = int(graph[9])
    ids = [precise_id(value) for value in rows]
    if (size < 1 or not ids or len(set(ids)) != len(ids) or set(ids) != expected.keys()
            or len(ids) != len(times) or len(ids) != len(masks)
            or list(graph[8]) != [expected[key][1] for key in ids]):
        raise ValueError(f'{split}: original graph IDs, labels or event counts differ')
    del graph, rows
    event_count = sum(map(len, times))
    index_path, vector_path = split_files(output, split)
    vectors = np.lib.format.open_memmap(vector_path, mode='w+', dtype=np.float32, shape=(event_count, CONTENT_DIM))
    records, pending, indices = [], [], []
    counts = Counter()
    observed_digest = hashlib.sha256()

    def flush():
        if pending:
            values = np.asarray(encode(pending), dtype=np.float32)
            if values.shape != (len(pending), CONTENT_DIM) or not np.isfinite(values).all():
                raise ValueError(f'{split}: the encoder did not return finite 2048-D vectors')
            vectors[indices] = values
            pending.clear()
            indices.clear()

    offset = 0
    for internal_id, cascade_times, image_masks in zip(ids, times, masks):
        cid, _ = expected[internal_id]
        positions, missing = [], []
        if cid not in cascades:
            raise ValueError(f'{split}/{cid}: raw cascade missing')
        for position, text, images in event_inputs(cid, cascades[cid], cascade_times, image_masks, size=size,
                                                   **event_options):
            positions.append(position)
            source = [cid, position, text, [image_fingerprint(image) for image in images]]
            observed_digest.update(json.dumps(source, ensure_ascii=False, separators=(',', ':')).encode('utf-8') + b'\n')
            if text is None and not images:
                vectors[offset] = 0.
                missing.append(position)
                counts['missing_content_events'] += 1
            else:
                modality = 'text_image' if text is not None and images else 'text_only' if text is not None else 'image_only'
                counts[modality] += 1
                counts['active_images'] += len(images)
                pending.append((text, images))
                indices.append(offset)
                if len(pending) == batch_size:
                    flush()
            offset += 1
        records.append([cid, positions, missing])
    flush()
    if offset != event_count:
        raise ValueError(f'{split}: wrote an unexpected number of vectors')
    vectors.flush()
    del vectors
    write_json(index_path, records)
    return {'cascades': len(ids), 'events': event_count,
            'missing_content_events': counts['missing_content_events'], 'modalities': dict(counts),
            'observed_inputs_sha256': observed_digest.hexdigest(),
            'files': {'index': fingerprint(index_path), 'vectors': fingerprint(vector_path)}}


def prepare_cache(graph_dir, raw_path, global_cache, target_cache, output, dataset, max_seq, photos,
                  encode, encoder_identity, batch_size, commit=None):
    if output.exists() or output.is_symlink():
        raise FileExistsError('Use a fresh experiment-owned joint content output directory')
    index, image_mode, parts, identity = baseline_identity(graph_dir, global_cache, target_cache, max_seq)
    raw_fingerprint = fingerprint(raw_path)
    if raw_fingerprint != {'sha256': identity['raw_sha256'], 'bytes': identity['raw_bytes']}:
        raise ValueError('Raw file fingerprint differs from the frozen graph/target source')
    if (dataset == 'weibo') != (image_mode == 'disabled'):
        raise ValueError('Expected disabled images only for the formal Weibo dataset')
    if image_mode == 'enabled':
        photos = graph_dir / 'photos' if photos is None else photos
        if not photos.is_dir():
            raise ValueError('Original enabled-image gallery is missing')
    else:
        photos = None
    mapping = load_global_mapping(global_cache)
    audit_global_mapping(index, mapping)
    expected = {split: {} for split in SPLITS}
    for cid, (internal_id, label, split) in mapping.items():
        expected[split][precise_id(internal_id)] = (precise_id(cid), int(label))
    raw = load_pickle(raw_path)
    if not isinstance(raw, (tuple, list)) or len(raw) != 3 or not isinstance(raw[0], dict):
        raise ValueError('Expected original three-part raw dataset')
    cascades = {precise_id(cid): events for cid, events in raw[0].items()}
    if len(cascades) != len(raw[0]):
        raise ValueError('Duplicate canonical raw cascade IDs')
    del raw

    output.mkdir(parents=True, exist_ok=False)
    options = {'observation': index.config['observation_seconds'], 'max_seq': max_seq, 'dataset': dataset,
               'graph_dir': graph_dir, 'photos': photos, 'use_images': image_mode == 'enabled'}
    image_fingerprint = functools.lru_cache(maxsize=2048)(fingerprint)
    splits = {}
    for split in SPLITS:
        splits[split] = encode_split(output, split, parts[split], expected[split], cascades, encode,
                                     batch_size, options, image_fingerprint)
        print(f'{split}: {splits[split]["cascades"]} cascades, {splits[split]["events"]} events', flush=True)
    manifest = {'schema': SCHEMA, 'status': 'COMPLETE', 'dataset': dataset, 'dimension': CONTENT_DIM,
                'dtype': 'float32', 'task_config': index.config, 'max_seq': max_seq, 'image_mode': image_mode,
                'data_identity': identity, 'splits': splits, 'batch_size': batch_size, 'encoder': encoder_identity,
                'photos': str(photos.resolve()) if photos is not None else None, 'commit': commit}
    write_json(output / MANIFEST, manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--graph-dir', type=Path, required=True)
    parser.add_argument('--global-cache', type=Path, required=True)
    parser.add_argument('--target-cache', type=Path, required=True)
    parser.add_argument('--max-seq', type=int, default=100)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--output', type=Path)
    action.add_argument('--verify-cache', type=Path)
    parser.add_argument('--dataset', choices=('twitter', 'weibo', 'hashtag'))
    parser.add_argument('--raw', type=Path, help='Exact raw pickle referenced by the frozen target sidecar')
    parser.add_argument('--photos', type=Path, help='Original gallery, defaults to GRAPH_DIR/photos')
    parser.add_argument('--model-path', type=Path, help='Local HF snapshot; defaults to the locally cached revision')
    parser.add_argument('--revision', help='Immutable 40-character Qwen model Hub commit')
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if min(args.batch_size, args.max_seq) < 1:
        parser.error('Require positive batch size and sequence cap')
    if args.verify_cache:
        if args.revision is not None and not REVISION.fullmatch(args.revision):
            parser.error('--revision requires an immutable lower-case Qwen model SHA')
        index, image_mode, _, identity = baseline_identity(args.graph_dir, args.global_cache, args.target_cache, args.max_seq)
        verified = JointContentCache(args.verify_cache, index.config, args.max_seq, image_mode, identity)
        if args.revision is not None and verified.manifest['encoder']['revision'] != args.revision:
            raise ValueError('Joint content encoder revision differs from --revision')
        print(json.dumps({'status': 'PASS', 'cache': str(args.verify_cache), 'manifest_fingerprint': verified.identity,
                          'splits': verified.manifest['splits']}, ensure_ascii=False))
        return
    if args.dataset is None or args.raw is None or args.revision is None or not REVISION.fullmatch(args.revision):
        parser.error('Extraction requires --dataset, --raw and an immutable lower-case --revision SHA')
    if args.output.exists() or args.output.is_symlink():
        parser.error('Extraction needs a fresh output directory')
    encode = FrozenQwenEncoder(args.model_path, args.revision, args.device)
    commit = subprocess.check_output(['git', '-C', str(Path(__file__).resolve().parents[1]), 'rev-parse', 'HEAD'],
                                     text=True).strip()
    prepare_cache(args.graph_dir, args.raw, args.global_cache, args.target_cache, args.output, args.dataset,
                  args.max_seq, args.photos, encode, encode.identity, args.batch_size, commit)
    print(f'COMPLETE: {args.output / MANIFEST}', flush=True)


if __name__ == '__main__':
    main()
