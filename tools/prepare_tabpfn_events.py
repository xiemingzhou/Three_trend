"""Inspect, probe or extract frozen TabPFN query embeddings for one window."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_processing.future_labels import FutureLabelIndex, config_digest
from data_processing.image_preprocessing import read_image_preprocessing
from data_processing.tabpfn_cache import add_variant_arg, fingerprint, input_paths, layout, write_cache
from data_processing.tabpfn_events import SPLITS, event_table, fit_content


def embedding_matrix(result, size):
    """Handle the singleton query axis squeezed by some TabPFN releases."""
    x = np.asarray(result, dtype=np.float32)
    if x.ndim == 3 and x.shape[0] == 1:
        x = x[0]
    if x.ndim == 1 and size == 1:
        x = x[None, :]
    if x.ndim != 2 or x.shape[0] != size or x.shape[1] <= 1 or not np.isfinite(x).all():
        raise ValueError(f'Invalid single-estimator embeddings {x.shape} for {size} rows')
    return x


def fit_context(group, tables, labels, factory):
    refs = group.references
    if not refs or {k[0] for k in refs}.intersection(k[0] for k in group.queries):
        raise ValueError(f'{group.name}: empty history or overlapping query cascade')
    values = [labels[cid] for cid, _ in refs]
    if getattr(group, 'label_digest', ''):
        values = [values[i] for i in group.label_order]
        if config_digest(values) != group.label_digest:
            raise ValueError(f'{group.name}: shuffled history labels differ from layout')
    y = np.asarray(values, dtype=np.float64)
    if np.ptp(y) == 0:
        raise ValueError(f'{group.name}: constant history labels, cannot extract regression tokens')
    model = factory()
    model.fit(np.stack([tables['train'][k] for k in refs]), y)
    return model


def query(model, table, keys, batch_size):
    chunks = []
    for start in range(0, len(keys), batch_size):
        batch = keys[start:start + batch_size]
        x = np.stack([table[k] for k in batch])
        chunks.append(embedding_matrix(model.get_embeddings(x, data_source='test'), len(x)))
    return np.concatenate(chunks)


def probe(group, tables, labels, factory, batch_size):
    model = fit_context(group, tables, labels, factory)
    table = tables[group.split]
    keys = group.queries[:max(batch_size, 2)]
    reference = query(model, table, keys, batch_size)
    sample = keys[:min(4, len(keys))]
    reversed_batch = query(model, table, sample[::-1], len(sample))[::-1]
    singletons = query(model, table, sample, 1)
    for label, actual in (('single', singletons), ('reversed', reversed_batch)):
        expected = reference[:len(sample)]
        print(f'{group.name} {label} max_abs_diff={np.max(np.abs(actual - expected)):.8g}', flush=True)
        np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-4)
    return reference.shape[1]


def build_tables(args, index, groups):
    from training.engine import dataset
    tables, missing = {}, {}
    columns = None
    for split in SPLITS:
        ds = dataset(args, index.config, split)
        graph = ds.base.base
        if split == 'train':
            pca = fit_content(graph)
        names, table, missing[split] = event_table(
            graph, ds.base.rows, index.config['observation_seconds'], args.max_seq, pca)
        expected = {k for g in groups if g.split == split for k in g.queries}
        if expected != table.keys() or (columns is not None and names != columns):
            raise ValueError(f'{split}: inconsistent global mapping, graph rows or columns')
        columns = names
        tables[split] = table
        del graph, ds
    return tables, {'pca': pca, 'columns': columns, 'missing_fraction': missing,
                    'edge_source': 'cached parent->child', 'image_mode': args.image_mode}


def peak_ram_bytes():
    try:
        import resource
    except ImportError:  # No resource module on Windows.
        return None
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value if sys.platform == 'darwin' else value * 1024


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('stats', 'probe', 'extract'), default='stats')
    parser.add_argument('--graph-data', required=True)
    for name in ('global', 'follower', 'target'):
        parser.add_argument(f'--{name}-cache', type=Path, required=True)
    parser.add_argument('--max-seq', type=int, default=100)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--query-batch', type=int, default=64)
    parser.add_argument('--weights', type=Path, help='Existing local TabPFN regression checkpoint')
    parser.add_argument('--output', type=Path)
    add_variant_arg(parser)
    args = parser.parse_args()
    if args.query_batch < 1 or args.seed < 0:
        parser.error('Require positive query batch and nonnegative seed')
    if args.mode != 'stats' and (args.weights is None or not args.weights.is_file()):
        parser.error('Provide an existing local --weights file')
    if args.mode == 'extract' and not args.output:
        parser.error('Extraction requires --output')
    started = time.perf_counter()
    with args.target_cache.open('rb') as f:
        index = FutureLabelIndex(pickle.load(f))
    info = read_image_preprocessing(Path('data') / args.graph_data, index.source, index.config, args.max_seq)
    args.image_mode = info['image_mode'] if info else 'unrecorded'
    identity = {key: fingerprint(path) for key, path in input_paths(args, index.config).items()}
    inputs, groups, labels = layout(args, index, args.seed, identity)
    sampling = inputs['sampling']
    summary = {g.name: {'eligible_history': sampling['histories'][g.name]['eligible'],
                        'history': len(g.references), 'queries': len(g.queries),
                        'distinct_targets': len({labels[k[0]] for k in g.references})} for g in groups}
    if 'variant' in inputs:
        print(json.dumps({k: inputs[k] for k in ('variant', 'rule', 'audit')}), flush=True)
    print(json.dumps({'window': [inputs['observation'], inputs['prediction']],
                      'history_limit': sampling['history_limit'],
                      'counts': sampling['counts'], 'groups': summary}), flush=True)
    if args.mode == 'stats':
        return
    invalid = [k for k, v in summary.items() if v['distinct_targets'] < 2]
    if invalid:
        raise ValueError(f'Empty or constant training history at {invalid}. No cross-bin fallback.')
    import torch
    from tabpfn import TabPFNRegressor

    tables, features = build_tables(args, index, groups)
    spec = {'inputs': inputs, 'features': features, 'weights': fingerprint(args.weights),
            'tabpfn': version('tabpfn'), 'numpy': np.__version__, 'torch': str(torch.__version__),
            'sklearn': version('scikit-learn'), 'device': args.device, 'query_batch': args.query_batch,
            'n_estimators': 1, 'inference_precision': 'float32', 'dtype': 'float32',
            'probe_atol': 1e-5, 'probe_rtol': 1e-4}

    def factory():
        # Casting the returned embeddings cannot undo batch-dependent autocast rounding.
        return TabPFNRegressor(model_path=str(args.weights.resolve()), device=args.device,
                               random_state=args.seed, n_estimators=1, inference_precision=torch.float32)

    def extract(group):
        print(f'Extracting {group.name}', flush=True)
        try:
            model = fit_context(group, tables, labels, factory)
            x = query(model, tables[group.split], group.queries, args.query_batch)
            if x.shape[1] != dim:
                raise ValueError('Embedding dimension differs from probe')
            return x
        except Exception as exc:
            raise RuntimeError(f'{group.name} failed in {args.graph_data}') from exc

    biggest = max(groups, key=lambda g: (len(g.references), len(g.queries)))
    print(f'Probing {biggest.name} with {len(biggest.references)} history rows '
          f'of {summary[biggest.name]["eligible_history"]} eligible', flush=True)
    cuda = args.device.startswith('cuda')
    if cuda:
        torch.cuda.reset_peak_memory_stats(args.device)
    with torch.no_grad():
        dim = probe(biggest, tables, labels, factory, args.query_batch)
        print(json.dumps({'dim': dim, 'estimated_vector_bytes': sum(len(g.queries) for g in groups) * dim * 4,
                          'peak_ram_bytes': peak_ram_bytes(),
                          'probe_peak_gpu_bytes': torch.cuda.max_memory_allocated(args.device) if cuda else None,
                          'seconds': time.perf_counter() - started}), flush=True)
        if args.mode == 'extract':
            write_cache(args.output, spec, groups, extract)
            print(json.dumps({'manifest': str(args.output / 'manifest.json'),
                              'bytes': sum(p.stat().st_size for p in args.output.iterdir()),
                              'peak_ram_bytes': peak_ram_bytes(),
                              'peak_gpu_bytes': torch.cuda.max_memory_allocated(args.device) if cuda else None,
                              'seconds': time.perf_counter() - started}))


if __name__ == '__main__':
    main()
