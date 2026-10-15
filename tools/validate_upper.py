"""Run from repository root against existing MMCas feature caches; no training."""
import argparse
import copy
import io
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from model.spatiotemporal import MMCas
from model.temporal.concat_neural import NeuralPointProcess
from model.gnn.gcn import SuperGAT
from model.trends import GraphObservedEncoder
from model.utils.datasets import CascadeData, spatiotemporal_events_collate_fn
from reference_mmcas import MMCas as OriginalMMCas


class ReferenceConCat(NeuralPointProcess):
    """Return adapter for the frozen original graph forward; same ConCat dynamics."""
    def logprob(self, *args, **kwargs):
        h, integral, _, _ = super().logprob(*args, **kwargs)
        return h, integral, torch.zeros_like(integral)


def build(cls):
    temporal_cls = ReferenceConCat if cls is OriginalMMCas else NeuralPointProcess
    temporal = temporal_cls(cond_dim=100, hidden_dims=[64], cond=True,
                               style='gru', otreg_strength=0.1)
    return cls(temporal, SuperGAT(40, 40, 8), SuperGAT(40, 40, 8), 40, 10)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='Twitter')
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    torch.manual_seed(7)
    device = torch.device(args.device)
    ds = CascadeData(SimpleNamespace(data=args.data), split='train',
                     observation_time='10800', seq_len=100, x_dim=40)
    if len(ds) < 2:
        raise ValueError('Need at least two real cached samples')
    lengths = [ds[i][0].shape[0] for i in range(len(ds))]
    short = min(range(len(ds)), key=lengths.__getitem__)
    long = max(range(len(ds)), key=lengths.__getitem__)
    if lengths[short] == lengths[long]:
        raise ValueError('Need unequal lengths for padding validation')
    backbone = build(MMCas).to(device)
    original = build(OriginalMMCas).to(device)
    def align_original():
        original.load_state_dict(backbone.state_dict())
    align_original()
    encoder = GraphObservedEncoder(backbone).to(device).eval()
    original.eval()

    def kwargs(indices):
        batch = spatiotemporal_events_collate_fn([ds[i] for i in indices])
        names = ('cascade_local_data', 'cascade_global_data', 'mask',
                 'cascade_time_data', 'cascade_user_data', 'cascade_text_data',
                 'cascade_image_data', 'mask_image_data', 'cascade_label_data',
                 'cascade_id_data', 'cascade_pyG_data')
        # Original train.py casts model inputs to float32 before forward.
        # Cached NumPy structural features may be float64; moving device alone
        # preserves that dtype and fails at the first float32 linear layer.
        feature_names = {'cascade_local_data', 'cascade_global_data',
                         'cascade_time_data', 'cascade_user_data',
                         'cascade_text_data', 'cascade_image_data'}
        model_dtype = next(backbone.parameters()).dtype
        values = [v.to(device=device, dtype=model_dtype) if name in feature_names
                  else v.to(device) if torch.is_tensor(v) else copy.deepcopy(v)
                  for name, v in zip(names, batch)]
        return dict(zip(names, values),
                    t0=torch.tensor([0.], device=device, dtype=model_dtype),
                    t1=torch.tensor([1.], device=device, dtype=model_dtype))

    # Initialize ActNorm using identical data, then align all parameters/buffers.
    with torch.no_grad():
        encoder(**kwargs([short, long]))
    align_original()
    for indices in ([short], [short, long]):
        with torch.no_grad():
            out = encoder(**kwargs(indices))
            old_prediction, _ = original(**kwargs(indices))
            new_prediction, _ = backbone(**kwargs(indices))
        torch.testing.assert_close(new_prediction, old_prediction, atol=1e-5, rtol=1e-4)
        assert out['condition'].shape == (len(indices), 64)
        assert out['graph_z'].shape == (len(indices), 40)
        assert out['spatial_events'].shape[-1] == 100
        assert out['interval_integrals'].shape == (len(indices), 1)
        assert (out['interval_integrals'] >= -1e-6).all()
        torch.testing.assert_close(out['gate_weights'].sum(-1), torch.ones(len(indices), device=device))
        for value in out.values():
            assert torch.isfinite(value).all()
        if isinstance(backbone.temporal_model, NeuralPointProcess):
            assert out['unvalidated_loglik'].shape == (len(indices),)
            assert out['pre_hiddens'].shape[0] == len(indices)
            with torch.no_grad():
                inputs = kwargs(indices)
                old_h, old_integral, _ = original.temporal_model.logprob(
                    inputs['cascade_time_data'], out['spatial_events'], out['node_mask'],
                    inputs['t0'], inputs['t1'])
            torch.testing.assert_close(out['h_obs'], old_h, atol=1e-5, rtol=1e-4)
            torch.testing.assert_close(out['interval_integrals'][:, 0], old_integral,
                                       atol=1e-5, rtol=1e-4)
    with torch.no_grad():
        single = encoder(**kwargs([short]))
        padded = encoder(**kwargs([short, long]))
    # Batch-adaptive ODE integration need not be bit-identical.
    torch.testing.assert_close(single['graph_z'][0], padded['graph_z'][0], atol=1e-5, rtol=1e-4)
    fusion = encoder.fusion
    for key in ('graph_z', 'h_obs', 'interval_integrals'):
        values = {k: padded[k].detach().clone() for k in ('graph_z', 'h_obs', 'interval_integrals')}
        baseline = fusion(**values)['condition']
        values[key] = values[key] + 1
        assert not torch.allclose(baseline, fusion(**values)['condition']), key
    optimizer = torch.optim.AdamW(encoder.parameters(), lr=1e-3)
    before = fusion.graph.weight.detach().clone()
    # Eval mode keeps stochastic SuperGAT/dropout out of this numerical check;
    # gradients remain enabled and the whole encoder is optimized.
    out = encoder(**kwargs([short, long]))
    out['condition'].square().mean().backward()
    for name, parameter in encoder.named_parameters():
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all(), name
    checked_weights = {
        'fusion.graph.weight': fusion.graph.weight,
        'fusion.observed.weight': fusion.observed.weight,
        'fusion.gate.weight': fusion.gate.weight,
        'backbone.cg.linear1.weight': backbone.cg.linear1.weight,
    }
    for name, weight in checked_weights.items():
        assert weight.grad is not None, f'{name}: gradient is absent'
        assert weight.grad.abs().sum() > 0, f'{name}: gradient is zero'
    optimizer.step()
    assert not torch.equal(before, fusion.graph.weight)
    saved = io.BytesIO()
    torch.save(encoder.state_dict(), saved)
    saved.seek(0)
    restored = GraphObservedEncoder(build(MMCas)).to(device).eval()
    restored.load_state_dict(torch.load(saved, map_location=device, weights_only=True))
    with torch.no_grad():
        expected = encoder(**kwargs([short, long]))['condition']
        actual = restored(**kwargs([short, long]))['condition']
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
    print('PASS: real caches; B=1/unequal lengths; source prediction parity; '
          'padding; branch response; gradient/update; state_dict reload. No training performed.')


if __name__ == '__main__':
    main()
