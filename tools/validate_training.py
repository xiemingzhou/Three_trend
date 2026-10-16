"""⑬ hand losses and small REAL-target training on both existing routes.

Unlike earlier diagnostics, optimizer steps here use the actual task loss.
No full-dataset training, test evaluation or effectiveness claim is made.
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import numpy as np
from data_processing.future_labels import FutureLabelIndex
from model.prediction import summarize_bins
from model.objectives import prediction_terms, task_objective
from model.utils.future_data import future_collate_fn
from training.config import ObjectiveWeights
from training.engine import (seed_all, build_model, dataset, loader, initialize_on_training,
                              train_step, evaluate, checkpoint_payload, restore_rng)
from reference_multitrend import losses as reference_losses


def expect_error(kind, function):
    try:
        function()
    except kind:
        return
    raise AssertionError(f'Expected {kind.__name__}')


def labels(bins):
    return {'future_bin_counts': bins, 'future_increment': bins.sum(-1), 'future_cumulative': bins.cumsum(-1)}


def loss_checks(device):
    weights = ObjectiveWeights(bin_weight=.25)
    prediction = torch.tensor([[0., 3.], [8., 0.]], dtype=torch.float64, device=device, requires_grad=True)
    target = torch.tensor([[3., 0.], [0., 3.]], dtype=torch.float64, device=device, requires_grad=True)
    out = summarize_bins(prediction)
    actual = task_objective('deterministic', out, labels(target), weights)
    expected_pop = (math.log2(9) - math.log2(4)) ** 2 / 2
    expected_bin = (4 + 4 + math.log2(9) ** 2 + 4) / 4
    torch.testing.assert_close(actual['pop'], prediction.new_tensor(expected_pop), atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(actual['bins'], prediction.new_tensor(expected_bin), atol=1e-12, rtol=1e-12)
    source = reference_losses(out, target.detach(), bin_weight=.25)
    for key in ('pop', 'bins'):
        torch.testing.assert_close(actual[key], source[key], atol=0, rtol=0)
    torch.testing.assert_close(actual['objective'], source['total'], atol=0, rtol=0)
    actual['objective'].backward()
    hand_gradient = []
    for p_row, t_row in zip(prediction.detach().tolist(), target.detach().tolist()):
        pop_gradient = 2 * (math.log2(1 + sum(p_row)) - math.log2(1 + sum(t_row))) / (2 * math.log(2) * (1 + sum(p_row)))
        hand_gradient.append([pop_gradient + .25 * 2 * (math.log2(1 + p) - math.log2(1 + t))
                              / (4 * math.log(2) * (1 + p)) for p, t in zip(p_row, t_row)])
    torch.testing.assert_close(prediction.grad, prediction.new_tensor(hand_gradient), atol=1e-12, rtol=1e-12)
    assert target.grad is None, 'Future labels must be detached supervision'
    for shape in ((1, 1), (1, 6), (3, 6)):
        zero = torch.zeros(shape, device=device)
        terms = task_objective('deterministic', summarize_bins(zero), labels(zero))
        assert terms['objective'].item() == 0
    bad = labels(target.detach().clone())
    bad['future_increment'] = bad['future_increment'][:, None]
    expect_error(ValueError, lambda: prediction_terms(out, bad))
    expect_error(ValueError, lambda: prediction_terms({**out, 'total': out['total'][:, None]}, labels(target)))
    for value in (torch.full_like(target, -1), torch.full_like(target, float('nan')), target.detach() + .5):
        expect_error(ValueError, lambda: prediction_terms(out, labels(value)))
    expect_error(ValueError, lambda: prediction_terms(out, {**labels(target), 'future_cumulative': torch.zeros_like(target)}))
    # Check all four coefficients and that task prediction loss is on prior,
    # rather than the posterior path which is unavailable at inference time.
    weights = ObjectiveWeights(bin_weight=.25, gaussian_kl_weight=.01, terminal_alignment_weight=.02,
                               posterior_reconstruction_weight=.03, prior_reconstruction_weight=.04)
    generated = {'prior_path': out, 'posterior_path': summarize_bins(prediction.detach() + 100),
                 'loss_terms': {key: prediction.new_tensor(value) for key, value in
                                zip(('gaussian_kl', 'terminal_alignment', 'posterior_reconstruction', 'prior_reconstruction'), (2, 3, 4, 5))}}
    terms = task_objective('variational', generated, labels(target), weights)
    torch.testing.assert_close(terms['objective'], actual['objective'].detach() + .01 * 2 + .02 * 3 + .03 * 4 + .04 * 5)
    assert set(terms) == {'objective', 'pop', 'bins', *generated['loss_terms']}


def parameter_groups(model, route):
    result = {'graph': [model.encoder.backbone.cg.linear1.weight],
              'follower': [model.encoder.fusion.follower.project.weight],
              'observed_fusion': [model.encoder.fusion.observed.weight],
              'concat': list(model.encoder.backbone.temporal_model.parameters())}
    if route == 'deterministic':
        result['head'] = [model.head.future[-1].weight]
    else:
        result.update(prior=[model.head.prior_distribution.linears[-1].weight],
                      posterior=[model.head.post_distribution.linears[-1].weight],
                      ode_decoder=[model.head.intensity_ode_func.dec_net[-1].weight],
                      ode_hidden=[model.head.intensity_ode_func.hidden_net[0].weight],
                      curve=[model.head.curve_encoder.pop_encoder.linears[0].weight])
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--target-cache', type=Path, required=True)
    parser.add_argument('--graph-data', default='mmcas_Twitter')
    parser.add_argument('--follower-cache', type=Path, required=True)
    parser.add_argument('--global-cache', type=Path, required=True)
    parser.add_argument('--max-seq', type=int, default=100)
    parser.add_argument('--steps', type=int, default=3)
    parser.add_argument('--eval-samples', type=int, default=3)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    if min(args.steps, args.eval_samples, args.max_seq) < 1 or args.steps < 2:
        parser.error('Need steps>=2 and positive sample/max-seq counts')
    device = torch.device(args.device)
    loss_checks(device)
    with args.target_cache.open('rb') as handle:
        index = FutureLabelIndex(pickle.load(handle))
    task = index.config
    train_ds, valid_ds = dataset(args, task, 'train'), dataset(args, task, 'valid')
    lengths = [len(row) for row in train_ds.base.base.cascade_local_data]
    if len(train_ds) < 2 or min(lengths) == max(lengths):
        raise ValueError('Need unequal real training samples')
    selected = [min(range(len(train_ds)), key=lengths.__getitem__), max(range(len(train_ds)), key=lengths.__getitem__)]
    def batch(single=False):
        ids = selected[:1] if single else selected
        return future_collate_fn([train_ds[i] for i in ids])
    Path('outputs').mkdir(exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix='training_validation_', dir='outputs'))
    weights, reports = ObjectiveWeights(), {}
    for route in ('deterministic', 'variational'):
        seed_all(7)
        model = build_model(route, task, device)
        initialize_on_training(model, route, train_ds, device)
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-6)
        generator = torch.Generator().manual_seed(7)
        groups = parameter_groups(model, route)
        history = []
        for step in range(args.steps):
            before = {name: [p.detach().clone() for p in parameters] for name, parameters in groups.items()}
            terms, norm = train_step(model, route, batch(single=step % 2 == 1), optimizer, device, weights)
            for name, parameters in groups.items():
                assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in parameters), name
                assert any(not torch.equal(old, p) for old, p in zip(before[name], parameters)), name
            history.append({'step': step, 'loss_terms': terms, 'preclip_gradient_norm': norm})
        checkpoint = output / (route + '.pth')
        torch.randperm(len(train_ds), generator=generator)  # advance loader RNG before saving
        torch.save(checkpoint_payload(model, optimizer, route, task, index.source, weights, generator,
                                       checkpoint_kind='small_training_validation', optimizer_steps=args.steps), checkpoint)
        def draw_rng():
            return (random.random(), np.random.random(3).tolist(), torch.rand(3).tolist(),
                    torch.randperm(len(train_ds), generator=generator).tolist())
        expected_rng_draw = draw_rng()
        # One identical continuation step after disk restore must match the
        # uninterrupted model, including optimizer moments and dropout/noise RNG.
        uninterrupted, _ = train_step(model, route, batch(), optimizer, device, weights)
        expected_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
        expected_optimizer = copy.deepcopy(optimizer.state_dict())
        saved = torch.load(checkpoint, map_location=device, weights_only=True)
        restored = build_model(route, task, device)
        restored.load_state_dict(saved['state_dict'], strict=True)
        restored.train()
        restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=1e-3, weight_decay=1e-6)
        restored_optimizer.load_state_dict(saved['optimizer_state_dict'])
        restore_rng(saved['rng_state'], generator, device)
        assert draw_rng() == expected_rng_draw, 'Python/NumPy/torch/loader RNG restoration failed'
        continued, _ = train_step(restored, route, batch(), restored_optimizer, device, weights)
        for name, value in uninterrupted.items():
            assert math.isclose(value, continued[name], rel_tol=2e-5, abs_tol=2e-5), name
        for name, value in restored.state_dict().items():
            torch.testing.assert_close(value, expected_state[name], atol=2e-5, rtol=2e-5)
        actual_optimizer = restored_optimizer.state_dict()
        assert actual_optimizer['param_groups'] == expected_optimizer['param_groups']
        for key, state in expected_optimizer['state'].items():
            for name, value in state.items():
                torch.testing.assert_close(actual_optimizer['state'][key][name], value, atol=2e-5, rtol=2e-5)
        def no_posterior(*unused):
            raise AssertionError('Validation prediction executed the posterior')
        hook = restored.head.post_distribution.register_forward_hook(no_posterior) if route == 'variational' else None
        try:
            validation, predictions = evaluate(restored, route, loader(valid_ds, 2), device, args.eval_samples, 11, weights)
            repeat, predictions_repeat = evaluate(restored, route, loader(valid_ds, 2), device, args.eval_samples, 11, weights)
            assert validation == repeat and predictions == predictions_repeat
            raw_batch = next(iter(loader(valid_ds, 2)))
            altered = copy.deepcopy(raw_batch)
            altered['targets'] = {key: torch.zeros_like(value) for key, value in altered['targets'].items()}
            _, one = evaluate(restored, route, [raw_batch], device, args.eval_samples, 11, weights)
            _, two = evaluate(restored, route, [altered], device, args.eval_samples, 11, weights)
            for a, b in zip(one, two):
                for name in ('bins', 'total', 'cumulative_increment'):
                    assert a[name] == b[name], 'Validation labels must not affect predictions'
        finally:
            if hook is not None:
                hook.remove()
        reports[route] = {'status': 'PASS', 'real_training_steps': args.steps,
                           'resume_continuation_steps': 1, 'trained_raw_ids': [train_ds.rows[i]['raw_cascade_id'] for i in selected],
                           'history': history, 'validation': validation, 'optimizer_rng_reload': True,
                           'prediction_independent_of_validation_targets': True,
                           'updated_parameter_groups': list(groups), 'test_evaluated': False}
    report = {'status': 'PASS', 'step': '13', 'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
              'torch': torch.__version__, 'device': str(device), 'task_config': task,
              'source': index.source, 'target_config_sha256': index.payload['config_sha256'],
              'objective_weights': weights.to_dict(), 'routes': reports,
              'joined_training_cascades': len(train_ds), 'joined_validation_cascades': len(valid_ds),
              'task_training': True, 'real_target_supervision_performed': True,
              'full_dataset_training': False, 'tpp_enabled': False, 'test_used_for_selection': False,
              'effectiveness_claim': False,
              'evidence': 'hand log2 losses/derivatives; source objective parity; no broadcast/target gradients; real train-mode prior/posterior loss; encoder/head updates; optimizer+RNG continuation; prior-only repeatable validation'}
    (output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    print(f'PASS: step 13 real-target small training; report={output / "report.json"}; no full-dataset training', flush=True)


if __name__ == '__main__':
    main()
