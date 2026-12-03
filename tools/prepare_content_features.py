"""Extract frozen ViT or Qwen features against the original graph caches."""
import argparse
import hashlib
from contextlib import ExitStack
from functools import lru_cache
from importlib import metadata
import json
import math
from pathlib import Path
import pickle
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_processing.content_features import (ContentFeatures, DIM, ENCODERS, SCHEMA, SPLITS,
                                              REVISION, fingerprint, shard_paths)
from data_processing.follower_bins import precise_id
from data_processing.future_labels import FutureLabelIndex, audit_global_mapping, load_global_mapping
from data_processing.image_media import CascadeImages
from data_processing.image_preprocessing import IMAGE_METADATA, read_image_preprocessing


TEXT_MAX_LENGTH = 512


def load_pickle(path):
    with path.open('rb') as handle:
        return pickle.load(handle)


def write_json(path, value):
    with path.open('x', encoding='utf-8') as handle:
        json.dump(value, handle, ensure_ascii=False, allow_nan=False)
        handle.write('\n')


def baseline_identity(graph_dir, global_cache, target_cache, max_seq):
    index = FutureLabelIndex(load_pickle(target_cache))
    task = index.config
    preprocessed = read_image_preprocessing(graph_dir, index.source, task, max_seq)
    if preprocessed is None:
        raise ValueError('Need the frozen graph image preprocessing record')
    files = {s: graph_dir / f'{s}_t{task["observation_seconds"]:g}_s{max_seq}.pkl' for s in SPLITS}
    identity = {'raw_sha256': index.source['sha256'], 'raw_bytes': index.source['bytes'],
                'target_config_sha256': index.payload['config_sha256'], 'target': fingerprint(target_cache),
                'global': fingerprint(global_cache), 'image_preprocessing': fingerprint(graph_dir / IMAGE_METADATA)}
    identity.update({f'graph_{s}': fingerprint(path) for s, path in files.items()})
    return index, preprocessed['image_mode'], files, identity


def observed_events(cid, raw, normalized_times, observation, max_seq):
    if not raw or len(raw[0]) != 6 or precise_id(raw[0][0]) != cid:
        raise ValueError(f'{cid}: expected the original six-field root')
    selected = [(0, 0., raw[0][3])]
    for position, event in enumerate(raw[1:max_seq], 1):
        if len(event) != 8:
            raise ValueError(f'{cid}/{position}: invalid raw repost')
        seconds = float(event[4])
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError(f'{cid}/{position}: invalid event time')
        if seconds <= observation:
            selected.append((position, seconds, event[5]))
    if len(selected) != len(normalized_times) or any(
            not math.isclose(float(actual), seconds / observation, abs_tol=1e-7, rel_tol=1e-6)
            for actual, (_, seconds, _) in zip(normalized_times, selected)):
        raise ValueError(f'{cid}: observed event order/time differs from the frozen graph')
    return selected


def active_slots(masks, capacity):
    if capacity < 1 or any(len(row) != capacity or any(on not in (0, 1) for on in row) for row in masks):
        raise ValueError('Invalid frozen image mask')
    return [[slot for slot, on in enumerate(row) if on] for row in masks]


def text_embeddings(hidden, mask):
    import torch
    from torch.nn.functional import normalize

    if hidden.shape[-1] != 2560 or mask.shape != hidden.shape[:2] or not mask.any(-1).all():
        raise ValueError('Qwen3-Embedding-4B expects at least one valid token and 2560 hidden channels')
    positions = torch.arange(mask.size(1), device=mask.device).expand_as(mask)
    last = positions.masked_fill(~mask.bool(), -1).max(dim=1).values
    rows = torch.arange(len(last), device=mask.device)
    return normalize(hidden[rows, last, :DIM].float(), p=2, dim=-1)


class FrozenEncoder:
    def __init__(self, kind, revision, snapshot, device):
        import torch
        from transformers import AutoImageProcessor, AutoModel, AutoTokenizer
        from huggingface_hub import snapshot_download

        model_id, pooling = ENCODERS[kind]
        # Fetching weights is an explicit user step. Extraction reads a revision locally.
        snapshot = snapshot or Path(snapshot_download(model_id, revision=revision, local_files_only=True))
        if snapshot.name != revision:
            raise ValueError('Use the local snapshot directory named by the exact Hugging Face commit')
        snapshot = snapshot.resolve(strict=True)
        self.kind, self.device = kind, torch.device(device)
        dtype = torch.bfloat16 if kind == 'text' and self.device.type == 'cuda' else torch.float32
        weights = sorted(snapshot.glob('*.safetensors'))
        if not weights:
            raise ValueError('The exact encoder snapshot must include SafeTensors weights')
        options = {'local_files_only': True, 'trust_remote_code': False}
        self.model = AutoModel.from_pretrained(str(snapshot), use_safetensors=True, torch_dtype=dtype, **options)
        self.model.to(self.device).eval().requires_grad_(False)
        if kind == 'text':
            self.processor = AutoTokenizer.from_pretrained(str(snapshot), padding_side='left', **options)
            settings = {'max_length': TEXT_MAX_LENGTH, 'padding_side': 'left', 'prompt': None,
                        'normalization': 'l2 after 768-d prefix', 'missing_text': 'zeros for null'}
        else:
            self.processor = AutoImageProcessor.from_pretrained(str(snapshot), use_fast=False, **options)
            settings = {'decode': 'Pillow RGB', 'processor': 'checkpoint config',
                        'processor_implementation': 'slow'}
        expected_type = 'qwen3' if kind == 'text' else 'vit'
        expected_width = 2560 if kind == 'text' else DIM
        if (self.model.config.model_type != expected_type or self.model.config.hidden_size != expected_width):
            raise ValueError('Snapshot architecture does not match the requested encoder')
        files = sorted(path for path in snapshot.iterdir() if path.is_file()
                       and path.suffix in ('.json', '.safetensors', '.txt', '.model', '.jinja'))
        self.identity = {'model_id': model_id, 'revision': revision, 'frozen': True, 'pooling': pooling,
                         'processor': type(self.processor).__name__, 'compute_dtype': str(dtype),
                         'device': str(self.device), 'settings': settings,
                         'snapshot_files': {path.name: fingerprint(path) for path in files},
                         'versions': {p: metadata.version(p) for p in ('transformers', 'torch', 'Pillow')}}

    def __call__(self, items):
        import torch

        with torch.inference_mode(), ExitStack() as stack:
            if self.kind == 'text':
                inputs = self.processor(items, padding=True, truncation=True, max_length=TEXT_MAX_LENGTH,
                                        return_tensors='pt').to(self.device)
                hidden = self.model(**inputs, use_cache=False).last_hidden_state
                values = text_embeddings(hidden, inputs['attention_mask'])
            else:
                from PIL import Image
                images = []
                for path in items:
                    with Image.open(path) as image:
                        images.append(stack.enter_context(image.convert('RGB')))
                inputs = self.processor(images=images, return_tensors='pt').to(self.device)
                values = self.model(**inputs).last_hidden_state[:, 0, :]
            return values.float().cpu().numpy()


def encode_split(directory, kind, split, graph_path, expected, raw, task, max_seq, dataset, photos,
                 encode, batch_size):
    graph = load_pickle(graph_path)
    if not isinstance(graph, (list, tuple)) or len(graph) != 12:
        raise ValueError(f'{split}: expected the original twelve-field graph')
    ids = [precise_id(value) for value in graph[7]]
    times, labels, capacity, masks = graph[3], graph[8], int(graph[9]), graph[11]
    if (not ids or len(set(ids)) != len(ids) or set(ids) != expected.keys()
            or not len(ids) == len(times) == len(labels) == len(masks)
            or list(labels) != [expected[cid][1] for cid in ids]):
        raise ValueError(f'{split}: graph IDs/labels differ from the frozen global map')
    del graph
    slots = [active_slots(rows, capacity) for rows in masks]
    count = (sum(map(len, times)) if kind == 'text'
             else sum(len(event_slots) for cascade_slots in slots for event_slots in cascade_slots))
    index_path, array_path = shard_paths(directory, split)
    if not count:
        np.save(array_path, np.empty((0, DIM), dtype=np.float32), allow_pickle=False)
        vectors = np.empty((0, DIM), dtype=np.float32)
    else:
        vectors = np.lib.format.open_memmap(array_path, mode='w+', dtype=np.float32, shape=(count, DIM))
    pending, offsets, records = [], [], []
    digest = hashlib.sha256()
    row_offset, missing = 0, 0
    media_fingerprint = lru_cache(maxsize=4096)(fingerprint)

    def flush():
        if pending:
            values = np.asarray(encode(pending), dtype=np.float32)
            if values.shape != (len(pending), DIM) or not np.isfinite(values).all():
                raise ValueError(f'{split}: expected finite {DIM}-dimensional embeddings')
            vectors[offsets] = values
            pending.clear()
            offsets.clear()

    for key, normalized_times, cascade_slots in zip(ids, times, slots):
        cid, _ = expected[key]
        events = raw[cid]
        observation = task['observation_seconds']
        selected = observed_events(cid, events, normalized_times, observation, max_seq)
        if len(selected) != len(cascade_slots):
            raise ValueError(f'{split}/{cid}: mask count differs from observed graph events')
        images = (CascadeImages(photos.parent, cid, events, observation, max_seq,
                                user_sequence=dataset == 'hashtag', photos_dir=photos)
                  if kind == 'image' else None)
        for (position, _, text), image_slots in zip(selected, cascade_slots):
            if kind == 'image':
                paths = images.for_event(position)
                if any(slot >= len(paths) or paths[slot] is None for slot in image_slots):
                    raise ValueError(f'{split}/{cid}/{position}: a frozen active image slot cannot be recovered')
                inputs = [(slot, paths[slot]) for slot in image_slots]
            else:
                if text is not None and not isinstance(text, str):
                    raise ValueError(f'{split}/{cid}/{position}: expected original text or None')
                inputs = [(None, text)]
            for slot, value in inputs:
                provenance = media_fingerprint(value) if kind == 'image' else value
                digest.update(json.dumps([cid, position, slot, provenance], ensure_ascii=False,
                                         separators=(',', ':')).encode('utf-8') + b'\n')
                if value is None:
                    vectors[row_offset] = 0.
                    missing += 1
                else:
                    pending.append(value)
                    offsets.append(row_offset)
                    if len(pending) == batch_size:
                        flush()
                row_offset += 1
        records.append([cid, [position for position, _, _ in selected], cascade_slots])
    flush()
    if row_offset != count:
        raise ValueError(f'{split}: unexpected feature count')
    if isinstance(vectors, np.memmap):
        vectors.flush()
    del vectors
    write_json(index_path, records)
    return {'cascades': len(records), 'vectors': count, 'missing_text_events': missing,
            'observed_inputs_sha256': digest.hexdigest(),
            'files': {'index': fingerprint(index_path), 'vectors': fingerprint(array_path)}}


def prepare_overlay(args, encode, encoder, baseline):
    index, image_mode, graph_files, identity = baseline
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError('Use a fresh output directory')
    if args.kind == 'image' and image_mode != 'enabled':
        raise ValueError('The formal no-image dataset reuses its corresponding text group')
    if fingerprint(args.raw) != {'sha256': identity['raw_sha256'], 'bytes': identity['raw_bytes']}:
        raise ValueError('Raw file fingerprint differs from the frozen graph/target source')
    photos = (args.photos or args.graph_dir / 'photos') if args.kind == 'image' else None
    if photos is not None and not photos.is_dir():
        raise ValueError('The frozen image gallery is missing')
    mapping = load_global_mapping(args.global_cache)
    audit_global_mapping(index, mapping)
    expected = {s: {} for s in SPLITS}
    for cid, (internal, total, split) in mapping.items():
        expected[split][precise_id(internal)] = (precise_id(cid), int(total))
    raw = load_pickle(args.raw)
    if not isinstance(raw, (tuple, list)) or len(raw) != 3 or not isinstance(raw[0], dict):
        raise ValueError('Expected the original three-part raw dataset')
    cascades = {precise_id(cid): events for cid, events in raw[0].items()}
    if len(cascades) != len(raw[0]):
        raise ValueError('Duplicate canonical raw cascade ID')
    del raw
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.feature_stage_', dir=args.output.parent) as temporary:
        directory = Path(temporary) / 'staged'
        directory.mkdir()
        summaries = {}
        for split, graph_path in graph_files.items():
            summaries[split] = encode_split(directory, args.kind, split, graph_path, expected[split], cascades,
                                              index.config, args.max_seq, args.dataset, photos, encode, args.batch_size)
            print(f'{split} vectors={summaries[split]["vectors"]}', flush=True)
        commit = subprocess.check_output(['git', '-C', str(Path(__file__).resolve().parents[1]),
                                          'rev-parse', 'HEAD'], text=True).strip()
        write_json(directory / 'manifest.json',
                   {'schema': SCHEMA, 'status': 'COMPLETE', 'kind': args.kind, 'dimension': DIM, 'dtype': 'float32',
                    'task_config': index.config, 'image_mode': image_mode, 'max_seq': args.max_seq,
                    'baseline_identity': identity, 'encoder': encoder, 'splits': summaries, 'commit': commit,
                    'batch_size': args.batch_size, 'photos': str(photos.resolve()) if photos else None})
        checked = ContentFeatures(directory, args.kind, index.config, image_mode, args.max_seq, identity)
        del checked
        directory.rename(args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kind', choices=ENCODERS, required=True)
    parser.add_argument('--graph-dir', type=Path, required=True)
    parser.add_argument('--global-cache', type=Path, required=True)
    parser.add_argument('--target-cache', type=Path, required=True)
    parser.add_argument('--raw', type=Path)
    parser.add_argument('--dataset', choices=('twitter', 'weibo', 'hashtag'))
    parser.add_argument('--photos', type=Path)
    parser.add_argument('--snapshot', type=Path)
    parser.add_argument('--revision', help='Immutable Hub commit for the encoder snapshot')
    parser.add_argument('--max-seq', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--device', default='cuda:0')
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--output', type=Path)
    action.add_argument('--verify-cache', type=Path)
    args = parser.parse_args()
    if min(args.batch_size, args.max_seq) < 1 or (args.revision and not REVISION.fullmatch(args.revision)):
        parser.error('Require positive batch/sequence sizes and a 40-character lower-case revision')
    baseline = baseline_identity(args.graph_dir, args.global_cache, args.target_cache, args.max_seq)
    index, image_mode, _, identity = baseline
    if args.verify_cache:
        cache = ContentFeatures(args.verify_cache, args.kind, index.config, image_mode, args.max_seq, identity)
        if args.revision is not None and cache.encoder['revision'] != args.revision:
            raise ValueError('Overlay encoder revision differs')
        print(json.dumps({'status': 'PASS', 'cache': str(args.verify_cache), 'identity': cache.identity}))
        return
    if args.raw is None or args.dataset is None or args.revision is None:
        parser.error('Extraction requires --raw, --dataset and --revision')
    if (args.dataset == 'weibo') != (image_mode == 'disabled'):
        parser.error('The formal Weibo window is the disabled-image window')
    encoder = FrozenEncoder(args.kind, args.revision, args.snapshot, args.device)
    prepare_overlay(args, encoder, encoder.identity, baseline)
    print(f'COMPLETE: {args.output / "manifest.json"}')


if __name__ == '__main__':
    main()
