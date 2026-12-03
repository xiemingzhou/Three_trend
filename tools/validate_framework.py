"""Real-cache scalar framework validation through the production trainer.

Keep one final JSON. Diagnostic checkpoints and CLI run files are temporary.
No baseline training, new data split, model change or effectiveness claim.
"""
import argparse
import copy
import json
import math
from pathlib import Path
import pickle
import random
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_processing.future_labels import (FutureLabelIndex, audit_global_mapping, file_source,
                                           load_cascades, load_global_mapping, make_config)
from training.config import DETERMINISTIC_ROUTE, DETERMINISTIC_TPP_BETA, ObjectiveWeights
from tools.validate_future_labels import graph_join, independent_recount


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_history(history, report, counts, batch_size, weights):
    require([row['epoch'] for row in history] == [0, 1], 'Need exactly two completed CLI epochs')
    deterministic = report.get('route') == DETERMINISTIC_ROUTE
    for row in history:
        require(row['optimizer_steps'] == math.ceil(counts['train']/batch_size), 'Training dropped/added a batch')
        terms = row['train']
        require(all(math.isfinite(value) for value in terms.values()), 'Nonfinite training history')
        if deterministic:
            # Epoch TPP and scalar metrics average over events and cascades respectively.
            require(set(terms) == {'pop', 'objective', 'tpp_nll', 'tpp_event_count'} and terms['tpp_event_count'] > 0,
                    'Invalid deterministic objective components')
        else:
            expected = (terms['pop'] + weights['mse_beta']*(terms['posterior_reconstruction'] + terms['prior_reconstruction'])
                        + weights['kl_beta']*(terms['gaussian_kl'] + terms['terminal_alignment']))
            require(math.isclose(terms['objective'], expected, rel_tol=2e-5, abs_tol=2e-5), 'Wrong objective combination')
        validation = row['validation']
        require(validation['cascades'] == counts['valid'] and validation['posterior_used'] is False
                and validation['samples'] == (0 if deterministic else 1) and math.isfinite(validation['pop']),
                'Invalid validation prediction protocol')
    selected = min(history, key=lambda row: row['validation']['pop'])
    require(report['status'] == 'COMPLETE' and report['completed_epochs'] == 2
            and report['best_epoch'] == selected['epoch']
            and report['best_validation_pop'] == selected['validation']['pop'], 'Wrong validation selection')
    require(report['test_used_for_selection'] is False, 'Test influenced model selection')
    return selected


def check_predictions(predictions, records, expected_ids, metrics):
    ids = [row['raw_cascade_id'] for row in predictions]
    require(len(ids) == len(set(ids)) and set(ids) == set(expected_ids) and bool(ids), 'Wrong test prediction IDs')
    squares, errors, relative = [], [], []
    for row in predictions:
        require(set(row) == {'raw_cascade_id', 'popularity', 'target_popularity'}, 'Unexpected prediction fields')
        target = records[row['raw_cascade_id']]['future_increment']
        value = row['popularity']
        require(row['target_popularity'] == target and math.isfinite(value) and value >= 0, 'Bad scalar prediction/target')
        squares.append((math.log2(1+value) - math.log2(1+target))**2)
        errors.append(abs(value-target))
        relative.append(abs(math.log2(2+value)-math.log2(2+target))/math.log2(2+target))
    hand = {'pop': sum(squares)/len(ids), 'popularity_mae': sum(errors)/len(ids),
            'legacy_get_smape': sum(relative)/len(ids)}
    for name, value in hand.items():
        require(math.isclose(metrics[name], value, rel_tol=2e-5, abs_tol=2e-5), f'Wrong test metric: {name}')
    expected_samples = 0 if metrics.get('prediction_source') == DETERMINISTIC_ROUTE else 1
    require(metrics['cascades'] == len(ids) and metrics['posterior_used'] is False and metrics['samples'] == expected_samples,
            'Invalid final test evaluation protocol')
    return hand


def real_training_checks(args, task):
    import numpy as np
    import torch
    from model.utils.future_data import future_collate_fn
    from training.engine import (build_model, checkpoint_payload, dataset, evaluate, initialize_on_training,
                                 load_training_checkpoint, restore_rng, seed_all, train_step)
    device = torch.device(args.device)
    weights = ObjectiveWeights(kl_beta=0., mse_beta=0., tpp_beta=DETERMINISTIC_TPP_BETA)
    seed_all(args.seed)
    ds = dataset(args, task, 'train')
    lengths = [len(row) for row in ds.base.base.cascade_local_data]
    selected = [min(range(len(ds)), key=lengths.__getitem__), max(range(len(ds)), key=lengths.__getitem__)]
    require(lengths[selected[0]] < lengths[selected[1]], 'Need two unequal real training cascades')
    def batch(single=False):
        return future_collate_fn([ds[i] for i in (selected[:1] if single else selected)], scalar_only=True)
    model = build_model(DETERMINISTIC_ROUTE, task, device)
    initialize_on_training(model, DETERMINISTIC_ROUTE, ds, device)
    model.train()
    backbone, fusion, head = model.encoder.backbone, model.encoder.fusion, model.head
    modules = {'local_projection': backbone.cg, 'tweet_gnn': backbone.tweet_gnn,
               'cascade_gnn': backbone.cascade_gnn, 'graph_readout': backbone.cg_back,
               'concat': backbone.temporal_model, 'follower': fusion.follower,
               'observed_fusion': fusion.observed, 'gate': fusion.gate, 'predictor': head}
    groups = {name: list(module.parameters()) for name, module in modules.items()}
    response = {name: {'postclip_abs_gradient_sum': 0., 'max_parameter_change': 0.,
                       'steps_with_gradient_and_update': []} for name in groups}
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-6)
    history = []
    for step in range(2):
        before = {name: [p.detach().clone() for p in parameters] for name, parameters in groups.items()}
        terms, norm = train_step(model, DETERMINISTIC_ROUTE, batch(single=step == 1), optimizer, device, weights)
        require(math.isclose(terms['objective'], terms['pop'] + weights.tpp_beta * terms['tpp_nll'],
                             rel_tol=2e-5, abs_tol=2e-5), 'Wrong deterministic step objective')
        for name, parameters in groups.items():
            gradient = sum(p.grad.abs().sum().item() for p in parameters if p.grad is not None)
            change = max((p.detach()-old).abs().max().item() for p, old in zip(parameters, before[name]))
            response[name]['postclip_abs_gradient_sum'] = max(response[name]['postclip_abs_gradient_sum'], gradient)
            response[name]['max_parameter_change'] = max(response[name]['max_parameter_change'], change)
            if gradient > 0 and change > 0:
                response[name]['steps_with_gradient_and_update'].append(step)
        history.append({'batch_size': 1 if step == 1 else 2, 'loss_terms': terms, 'preclip_gradient_norm': norm})
    for name, value in response.items():
        require(bool(value['steps_with_gradient_and_update']),
                f'No gradient/update across both real steps: {name}')
    generator = torch.Generator().manual_seed(args.seed)
    torch.randperm(len(ds), generator=generator)
    with tempfile.TemporaryDirectory(prefix='three_trend_resume_') as folder:
        path = Path(folder)/'diagnostic.pth'
        torch.save(checkpoint_payload(model, optimizer, DETERMINISTIC_ROUTE, task, ds.index.source, weights, generator,
                                       checkpoint_kind='real_cache_diagnostic'), path)
        def draw():
            return (random.random(), np.random.rand(3).tolist(), torch.rand(3).tolist(),
                    torch.randperm(len(ds), generator=generator).tolist())
        expected_draw = draw()
        uninterrupted, _ = train_step(model, DETERMINISTIC_ROUTE, batch(), optimizer, device, weights)
        saved = load_training_checkpoint(path, torch.device('cpu'))
        clone = build_model(DETERMINISTIC_ROUTE, task, device)
        clone.load_state_dict(saved['state_dict'], strict=True)
        clone.train()
        cloned_optimizer = torch.optim.AdamW(clone.parameters(), lr=1e-3, weight_decay=1e-6)
        cloned_optimizer.load_state_dict(saved['optimizer_state_dict'])
        restore_rng(saved['rng_state'], generator, device)
        require(draw() == expected_draw, 'Real-cache RNG restoration failed')
        continued, _ = train_step(clone, DETERMINISTIC_ROUTE, batch(), cloned_optimizer, device, weights)
        for name, value in uninterrupted.items():
            require(math.isclose(continued[name], value, rel_tol=2e-5, abs_tol=2e-5), f'Resume loss differs: {name}')
        for name, value in model.state_dict().items():
            torch.testing.assert_close(clone.state_dict()[name], value, atol=2e-5, rtol=2e-5)
        expected_optimizer, actual_optimizer = optimizer.state_dict(), cloned_optimizer.state_dict()
        require(expected_optimizer['param_groups'] == actual_optimizer['param_groups'], 'Optimizer groups differ')
        for key, state in expected_optimizer['state'].items():
            for name, value in state.items():
                torch.testing.assert_close(actual_optimizer['state'][key][name], value, atol=2e-5, rtol=2e-5)
    original = batch()
    metrics, predictions = evaluate(clone, DETERMINISTIC_ROUTE, [original], device, args.seed)
    repeated_metrics, repeated = evaluate(clone, DETERMINISTIC_ROUTE, [original], device, args.seed)
    require(metrics == repeated_metrics and predictions == repeated, 'Real-cache evaluation is not repeatable')
    changed = copy.deepcopy(original)
    changed['targets'] = {name: torch.zeros_like(value) for name, value in original['targets'].items()}
    _, altered = evaluate(clone, DETERMINISTIC_ROUTE, [changed], device, args.seed)
    require([p['popularity'] for p in predictions] == [p['popularity'] for p in altered],
            'Real future targets changed deterministic predictions')
    return {'raw_ids': [ds.rows[i]['raw_cascade_id'] for i in selected],
            'graph_lengths': [lengths[i] for i in selected], 'history': history, 'updated_groups': response,
            'training_steps_before_save': 2, 'continuation_steps_per_path': 1,
            'optimizer_rng_continuation': True, 'deterministic_repeatable_prediction': True,
            'prediction_independent_of_future_labels': True, 'temporary_checkpoints_retained': False}


def cli_training_checks(args, task, index, split_map, counts):
    import torch
    from training.engine import load_training_checkpoint
    from training.metrics import mmcas_metrics
    weights = ObjectiveWeights(kl_beta=0., mse_beta=0., tpp_beta=DETERMINISTIC_TPP_BETA).to_dict()
    command = [sys.executable, '-B', '-u', str(ROOT/'tools/train_trends.py'),
               '--target-cache', str(args.target_cache.resolve()), '--graph-data', args.graph_data,
               '--follower-cache', str(args.follower_cache.resolve()), '--global-cache', str(args.global_cache.resolve()),
               '--max-seq', str(args.max_seq), '--batch-size', str(args.batch_size), '--seed', str(args.seed),
               '--device', args.device, '--tpp-beta', str(weights['tpp_beta'])]
    with tempfile.TemporaryDirectory(prefix='three_trend_cli_') as folder:
        run = Path(folder)/'training'
        print('[3/4] Production CLI: epoch 1; validation only', flush=True)
        subprocess.run(command + ['--epochs', '1', '--skip-test', '--output', str(run)], cwd=ROOT, check=True)
        initial = json.loads((run/'report.json').read_text(encoding='utf-8'))
        require(initial['completed_epochs'] == 1 and initial['test'] is None, 'Initial run performed unexpected test')
        require(not (run/'test_predictions.json').exists(), 'Initial run wrote test predictions')
        print('[4/4] Production CLI: resume to epoch 2; selected best; deterministic final test', flush=True)
        subprocess.run(command + ['--epochs', '2', '--resume', str(run/'last.pth')], cwd=ROOT, check=True)
        report = json.loads((run/'report.json').read_text(encoding='utf-8'))
        history = [json.loads(line) for line in (run/'history.jsonl').read_text(encoding='utf-8').splitlines()]
        require(report['task_config'] == task and report['objective_weights'] == weights, 'CLI task/weights differ')
        require(report['train_cascades'] == counts['train'] and report['valid_cascades'] == counts['valid'], 'CLI split mismatch')
        require(report['data_identity'] == initial['data_identity'], 'Data changed during resume')
        selected = check_history(history, report, counts, args.batch_size, weights)
        device = torch.device(args.device)
        best = load_training_checkpoint(run/'best.pth', device)
        last = load_training_checkpoint(run/'last.pth', device)
        require(last['epoch'] == 1 and best['epoch'] == selected['epoch']
                and best['best_epoch'] == report['best_epoch'] and best['best_pop'] == report['best_validation_pop'],
                'Best/last checkpoint metadata differs from selection')
        predictions = json.loads((run/'test_predictions.json').read_text(encoding='utf-8'))
        test_ids = {str(cid) for cid, metadata in split_map.items() if metadata[2] == 'test'}
        hand = check_predictions(predictions, index.records, test_ids, report['test'])
        source_metrics = mmcas_metrics([p['popularity'] for p in predictions], [p['target_popularity'] for p in predictions])
        require(source_metrics == report['test']['mmcas'], 'Saved prediction MMCas metrics differ from report')
        return {'history': history, 'completed_epochs': 2, 'optimizer_steps': sum(r['optimizer_steps'] for r in history),
                'best_epoch': report['best_epoch'], 'best_validation_pop': report['best_validation_pop'],
                'test': report['test'], 'test_predictions': predictions, 'hand_test_metrics': hand,
                'data_identity': report['data_identity'], 'checkpoint_schema': best['checkpoint_schema'],
                'test_used_for_selection': False, 'initial_run_test_skipped': True,
                'temporary_training_files_retained': False}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--target-cache', type=Path, required=True)
    parser.add_argument('--graph-data', default='mmcas_Twitter')
    parser.add_argument('--follower-cache', type=Path, required=True)
    parser.add_argument('--global-cache', type=Path, required=True)
    parser.add_argument('--max-seq', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--output', type=Path, help='New result directory; keeps only report.json')
    args = parser.parse_args(argv)
    if min(args.max_seq, args.batch_size) < 1 or args.seed < 0:
        parser.error('Require positive max-seq/batch-size and nonnegative seed')
    return args


def main():
    args = parse_args()
    if args.output is not None and args.output.exists():
        raise FileExistsError('Result directory exists; choose a new --output instead of overwriting it')
    started = time.perf_counter()
    print('[1/4] K=7 raw recount and all-split graph/follower/target joins', flush=True)
    if not args.target_cache.exists():
        print('Preparing missing K=7 sidecar with the existing label builder', flush=True)
        subprocess.run([sys.executable, '-B', '-u', str(ROOT/'tools/prepare_future_labels.py'),
                        '--raw', str(args.raw.resolve()), '--output', str(args.target_cache.resolve()),
                        '--observation', '10800', '--prediction', '86400', '--future-bins', '7',
                        '--global-cache', str(args.global_cache.resolve())], cwd=ROOT, check=True)
    with args.target_cache.open('rb') as handle:
        index = FutureLabelIndex(pickle.load(handle), expected_source=file_source(args.raw), expected_config=make_config())
    recount = independent_recount(index, load_cascades(args.raw))
    split_map = load_global_mapping(args.global_cache)
    legacy = audit_global_mapping(index, split_map)
    join_args = SimpleNamespace(**vars(args), cache=args.target_cache, observation=index.config['observation_seconds'])
    joins = graph_join(join_args, index, split_map)
    counts = legacy['splits']
    require(all(counts[s] > 0 for s in ('train', 'valid', 'test')), 'Need nonempty original train/valid/test splits')
    print('[2/4] Real unequal B=2/B=1 updates, optimizer/RNG continuation and deterministic prediction', flush=True)
    diagnostic = real_training_checks(args, index.config)
    cli = cli_training_checks(args, index.config, index, split_map, counts)
    import torch
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    report = {'status': 'PASS', 'stage': '6/7 scalar framework integration', 'commit': commit,
              'torch': str(torch.__version__), 'device': args.device, 'seconds': time.perf_counter()-started,
              'task_config': index.config, 'target_config_sha256': index.payload['config_sha256'], 'source': index.source,
              'split_counts': counts,
              'training_scope': 'All supplied training-split cascades for two CLI epochs, plus two-cascade diagnostics',
              'objective_weights': ObjectiveWeights(kl_beta=0., mse_beta=0., tpp_beta=DETERMINISTIC_TPP_BETA).to_dict(),
              'independent_recount': recount,
              'legacy_total_audit': legacy, 'graph_follower_target_joins': joins,
              'real_training_diagnostic': diagnostic, 'production_cli': cli, 'task_training': True,
              'real_target_supervision_performed': True, 'effectiveness_claim': False,
              'baseline_training_performed': False, 'attribute_graph_issue_fixed': False,
              'limitations': 'Recorded sample caches only; original graph semantics and attribute-time protocol retained.'}
    if args.output is None:
        (ROOT/'outputs').mkdir(exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix='framework_validation_', dir=ROOT/'outputs'))
    else:
        output = args.output
        output.mkdir(parents=True, exist_ok=False)
    path = output/'report.json'
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), flush=True)
    print(f'PASS: real-cache scalar framework; report={path}; temporary training files removed', flush=True)


if __name__ == '__main__':
    main()
