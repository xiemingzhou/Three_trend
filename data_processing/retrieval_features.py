"""Offline feature encoding adapted from the event-time gen_retrival2.py."""
from pathlib import Path

import numpy as np
import torch

from .retrieval_center import SPLITS, TOP_K


QWEN_INSTRUCTION = (
    'Represent the observed cascade posts, images and user profiles for retrieval of similar cascades.'
)


def qwen_conversation(events, instruction):
    """Interleave each observed event's text/profile and its real images."""
    content = []
    for index, event in enumerate(events):
        followers, following, user_type = event['profile']
        kind = 'Root post' if index == 0 else f'Repost {index}'
        content.append({'type': 'text', 'text': (
            f"{kind}\nTime since root: {event['time']} seconds\nText: {event['text']}\n"
            f'User profile: followers: {followers}; following: {following}; user type: {user_type}.'
        )})
        for image_path in event['images']:
            image_path = Path(image_path)
            if not image_path.is_file():
                raise FileNotFoundError(f'Observed image not found: {image_path}')
            # Same image resizing limits as Qwen's official embedding wrapper.
            # qwen-vl-utils strips the prefix literally; do not percent-encode paths.
            content.append({'type': 'image', 'image': 'file://' + str(image_path.resolve()),
                            'min_pixels': 4 * 32 * 32, 'max_pixels': 1800 * 32 * 32})
    return [{'role': 'system', 'content': [{'type': 'text', 'text': instruction}]},
            {'role': 'user', 'content': content}]


def load_qwen(model_name, device, dtype_name, *, revision=None, local_files_only=False):
    """Load Qwen's embedding backbone and processor without a language-model head.

    This follows Qwen's official Qwen3VLForEmbedding wrapper. Imports are lazy so
    graph and distance utilities remain usable without the Qwen environment.
    """
    try:
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel, Qwen3VLPreTrainedModel
        from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor
        from qwen_vl_utils.vision_process import process_vision_info
    except ImportError as error:
        raise ImportError('Qwen3-VL requires a compatible transformers installation and qwen-vl-utils; '
                          'see the Qwen3-VL-Embedding official environment requirements') from error

    class Qwen3VLForEmbedding(Qwen3VLPreTrainedModel):
        _checkpoint_conversion_mapping = {}
        accepts_loss_kwargs = False

        def __init__(self, config):
            super().__init__(config)
            self.model = Qwen3VLModel(config)
            self.post_init()

        def forward(self, **inputs):
            return self.model(**inputs)

    dtype = torch.float32 if device.type == 'cpu' else getattr(torch, dtype_name)
    options = dict(revision=revision, local_files_only=local_files_only)
    model = Qwen3VLForEmbedding.from_pretrained(model_name, torch_dtype=dtype, **options).to(device)
    model.requires_grad_(False).eval()
    resolved = getattr(model.config, '_commit_hash', None)
    if resolved is None and Path(model_name).is_dir():
        snapshot = Path(model_name).resolve()
        if snapshot.parent.name == 'snapshots':
            resolved = snapshot.name
    if resolved is None or len(resolved) != 40 or any(c not in '0123456789abcdef' for c in resolved):
        raise ValueError('Use a Qwen Hub model ID or a local Hub snapshot directory with a commit hash')
    if not Path(model_name).is_dir():
        options['revision'] = resolved
    processor = Qwen3VLProcessor.from_pretrained(model_name, padding_side='right', **options)
    return model, processor, process_vision_info, resolved


def _qwen_inputs(conversations, processor, process_vision_info):
    texts = processor.apply_chat_template(conversations, add_generation_prompt=True, tokenize=False)
    images, videos, video_kwargs = process_vision_info(
        conversations, image_patch_size=16, return_video_metadata=True, return_video_kwargs=True)
    if videos is not None:
        raise ValueError('observed cascade inputs must not contain video')
    return processor(text=texts, images=images, videos=None, video_metadata=None,
                     padding=True, truncation=False, do_resize=False, return_tensors='pt',
                     **video_kwargs)


def _qwen_segments(events, instruction, processor, process_vision_info, max_length):
    """Split in content order, measuring tokens with the actual multimodal processor."""
    conversation = qwen_conversation(events, instruction)
    system = conversation[0]

    def wrap(content):
        return [system, {'role': 'user', 'content': content}]

    def fits(content):
        inputs = _qwen_inputs([wrap(content)], processor, process_vision_info)
        return int(inputs['attention_mask'].sum().item()) <= max_length

    # Each event's text and images must stay together in one segment.
    groups = []
    for item in conversation[1]['content']:
        if item['type'] == 'text':
            groups.append([])
        groups[-1].append(item)

    current = []
    for event_index, group in enumerate(groups):
        if fits(current + group):
            current.extend(group)
            continue
        if current:
            yield wrap(current)
            current = []
        if fits(group):
            current.extend(group)
            continue
        raise ValueError(f'Qwen event {event_index} exceeds max_length={max_length}; '
                         'the event was not split')
    if current:
        yield wrap(current)


@torch.no_grad()
def qwen_embeddings(cascade_ids, observed_events, model, processor, process_vision_info, *, device, batch_size, max_length, instruction):
    """Encode ordered segments and average normalized segment vectors per cascade."""
    if batch_size < 1 or max_length < 1:
        raise ValueError('Qwen batch_size and max_length must be positive')
    results = []
    for index, (cascade_id, events) in enumerate(zip(cascade_ids, observed_events, strict=True), 1):
        try:
            vectors = []
            pending = []

            def encode_pending():
                inputs = _qwen_inputs(pending, processor, process_vision_info)
                lengths = inputs['attention_mask'].sum(dim=1)
                if (lengths > max_length).any():
                    raise ValueError(f'Qwen segment exceeds max_length={max_length}')
                inputs = {key: value.to(device) for key, value in inputs.items()}
                output = model(**inputs)
                mask = inputs['attention_mask']
                positions = mask.shape[1] - 1 - mask.flip(dims=[1]).argmax(dim=1)
                embeddings = output.last_hidden_state[torch.arange(len(mask), device=mask.device), positions].float()
                embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=-1)
                vectors.extend(embeddings.cpu().numpy())
                pending.clear()

            for segment in _qwen_segments(events, instruction, processor, process_vision_info, max_length):
                pending.append(segment)
                if len(pending) == batch_size:
                    encode_pending()
            if pending:
                encode_pending()
            if not vectors:
                raise ValueError('cascade produced no Qwen segments')
            mean = np.mean(np.stack(vectors), axis=0)
            norm = np.linalg.norm(mean)
            if not np.isfinite(mean).all() or not np.isfinite(norm) or norm == 0:
                raise ValueError('Qwen returned an invalid mean embedding')
            results.append(mean / norm)
            if index % 100 == 0 or index == len(cascade_ids):
                print(f'Qwen cascades: {index}/{len(cascade_ids)}', flush=True)
        except Exception as error:
            raise RuntimeError(f'Qwen processing failed for cascade ID {cascade_id}: {error}') from error
    return np.ascontiguousarray(np.stack(results), dtype=np.float32)


def netlsd_embeddings(graphs, num_timescales=250):
    """Compute one normalized heat-trace signature per observed graph.

    NetLSD's documented API accepts NetworkX graphs through ``netlsd.heat``.
    Source: https://netlsd.readthedocs.io/en/latest/usage.html
    """
    if num_timescales < 2:
        raise ValueError('netlsd_timescales must be at least 2')
    import netlsd

    timescales = np.logspace(-2, 2, num_timescales)
    output = np.empty((len(graphs), num_timescales), dtype=np.float32)
    for index, graph in enumerate(graphs):
        if graph.number_of_nodes() == 0:
            raise ValueError('NetLSD graph cannot be empty')
        signature = np.asarray(netlsd.heat(graph, timescales=timescales), dtype=np.float32)
        if signature.shape != (num_timescales,) or not np.isfinite(signature).all():
            raise ValueError('NetLSD returned an invalid heat signature')
        output[index] = signature
    return output


@torch.no_grad()
def rank_training_neighbors(embeddings, split, device, batch_size):
    """Equal-weight mean squared distances after train-only standardization."""
    if split not in SPLITS or batch_size < 1:
        raise ValueError('Expected a known split and positive retrieval batch size')
    comparisons = []
    for split_features in embeddings:
        bank = np.asarray(split_features['train'], dtype=np.float32)
        query = np.asarray(split_features[split], dtype=np.float32)
        if (bank.ndim != 2 or query.ndim != 2 or not len(query) or min(bank.shape) < 1
                or bank.shape[1] != query.shape[1] or not np.isfinite(bank).all()
                or not np.isfinite(query).all()):
            raise ValueError('Expected nonempty finite query and training feature matrices')
        mean, std = bank.mean(axis=0), bank.std(axis=0)
        scale = np.where(std > 1e-6, std, 1.)
        keys = torch.as_tensor((bank - mean) / scale, device=device)
        comparisons.append(((query - mean) / scale, keys, keys.square().sum(-1)))

    n_query, n_train = len(comparisons[0][0]), len(comparisons[0][1])
    if any(len(query) != n_query or len(keys) != n_train for query, keys, _ in comparisons):
        raise ValueError('Qwen and NetLSD rows must align')
    if n_train < TOP_K + int(split == 'train'):
        raise ValueError(f'Top-{TOP_K} needs enough training neighbors after self exclusion')
    distance_rows, index_rows = [], []
    for start in range(0, n_query, batch_size):
        stop = min(start + batch_size, n_query)
        total = None
        for query, keys, norms in comparisons:
            q = torch.as_tensor(query[start:stop], device=device)
            distance = (q.square().sum(-1, keepdim=True) + norms - 2 * q @ keys.T).clamp_min_(0)
            distance = distance / keys.shape[1]
            total = distance if total is None else total + distance
        if not torch.isfinite(total).all():
            raise ValueError('Nonfinite combined retrieval distances')
        if split == 'train':
            total[torch.arange(stop - start, device=device), torch.arange(start, stop, device=device)] = torch.inf
        indices = torch.argsort(total, dim=-1, stable=True)[:, :TOP_K]
        distance_rows.append(total.gather(1, indices).cpu().numpy())
        index_rows.append(indices.cpu().numpy())
    return np.concatenate(index_rows), np.concatenate(distance_rows)


def aggregate_center(train_bins, neighbor_indices, distances):
    """Adapt the source center by taking only the K future count bins."""
    distances = np.asarray(distances, dtype=np.float64)
    scores = distances.min(axis=1, keepdims=True) - distances
    weights = np.exp(scores)
    weights /= weights.sum(axis=1, keepdims=True)
    center = np.einsum('nk,nkt->nt', weights, np.log2(1. + train_bins[neighbor_indices]))
    diagnostics = {
        'queries': len(distances),
        'top1_weight_median': float(np.median(weights[:, 0])),
        'equal_distance_fraction': float(np.mean(distances[:, 0] == distances[:, -1])),
    }
    return center, diagnostics
