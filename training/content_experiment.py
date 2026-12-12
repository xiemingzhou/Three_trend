"""Locked content combinations for the three two-way encoder comparisons."""
from pathlib import Path

from data_processing.content_features import ContentFeatures, DIM

GROUP = '06'
COMBINATIONS = {'06': ('image',), '07': ('text',), '08': ('image', 'text')}


def image_feature_dim(group):
    return DIM if group in ('06', '08') else 512


def add_content_arguments(parser):
    for kind in ('image', 'text'):
        parser.add_argument(f'--{kind}-feature-cache', type=Path, help=f'Override the group default {kind} overlay')
    parser.add_argument('--allow-no-image-rerun', action='store_true',
                        help='Run an image encoder group on the frozen no-image window without extracting images')


def bind_content_caches(args, task, identity, *, splits=('train', 'valid', 'test')):
    kinds = COMBINATIONS[GROUP]
    if args.image_mode == 'unrecorded':
        raise ValueError('Content comparisons require the frozen image preprocessing record')
    no_image_rerun = getattr(args, 'allow_no_image_rerun', False)
    needs_no_image_override = args.image_mode == 'disabled' and 'image' in kinds
    if no_image_rerun and not needs_no_image_override:
        raise ValueError('A no-image rerun requires a frozen disabled-image window and an image encoder group')
    args.no_image_feature_dim = None
    if needs_no_image_override:
        reuse = '05' if GROUP == '06' else '07'
        if not no_image_rerun:
            raise ValueError(f'{GROUP} reuses group {reuse} for the formal no-image window')
        kinds = tuple(kind for kind in kinds if kind != 'image')
        args.no_image_feature_dim = image_feature_dim(GROUP)
    graph = Path(args.graph_data)
    cache_window = graph.name if graph.is_absolute() else graph
    args.feature_caches = {}
    record = {}
    for kind in ('image', 'text'):
        override = getattr(args, f'{kind}_feature_cache')
        if kind not in kinds:
            if override is not None:
                raise ValueError(f'Group {GROUP} does not replace {kind} features')
            continue
        if GROUP == '08':
            owner = 'Three_trend_bert_vit' if kind == 'image' else 'Three_trend_qwen_clip'
            base = Path('..') / owner
        else:
            base = Path('.')
        directory = override or base / 'outputs' / 'content_features' / kind / cache_window
        cache = ContentFeatures(directory, kind, task, args.image_mode, args.max_seq, identity, splits=splits)
        args.feature_caches[kind] = cache
        identity[f'{kind}_feature_cache'] = cache.identity
        record[kind] = {'directory': str(directory.resolve()), 'encoder': cache.encoder,
                        'dimension': DIM, 'manifest_identity': cache.identity}
    return record


def describe_encoders(image_mode, overlays):
    inherited = {
        'text': {'model_id': 'bert-base-multilingual-cased', 'dimension': 768,
                 'pooling': 'last_hidden_state_cls', 'revision': None, 'source': 'original graph cache'},
        'image': {'model_id': 'openai/clip-vit-base-patch32', 'dimension': 512,
                  'pooling': 'clip_get_image_features', 'revision': None, 'source': 'original graph cache'},
    }
    if image_mode == 'disabled':
        inherited['image'] = {'enabled': False, 'dimension': image_feature_dim(GROUP),
                              'source': 'original no-image protocol with masked zero placeholders'}
    for kind, record in overlays.items():
        inherited[kind] = {**record['encoder'], 'dimension': record['dimension']}
    return inherited
