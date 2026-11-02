"""Ablation provenance and masked-image isolation; no model downloads."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from data_processing.image_preprocessing import (
    start_image_preprocessing, finish_image_preprocessing, read_image_preprocessing)


class ImagePreprocessingTests(unittest.TestCase):
    def temporary(self):
        self.temp_root = (Path(__file__).resolve().parents[1]/'outputs').resolve()
        self.temp_root.mkdir(exist_ok=True)
        return tempfile.TemporaryDirectory(prefix='image_metadata_', dir=self.temp_root)

    def test_incomplete_source_and_config_mismatches_are_rejected(self):
        with self.temporary() as folder:
            path = Path(folder)
            self.assertEqual(path.resolve().parent, self.temp_root)
            (path/'datasets.pkl').write_bytes(b'raw fixture, never unpickled')
            task = {'observation_seconds': 10800, 'prediction_seconds': 86400}
            record = start_image_preprocessing(path, 'disabled', 10800, 86400, 100)
            source = record['source']
            with self.assertRaises(ValueError):
                read_image_preprocessing(path, source, task, 100)
            with self.assertRaises(FileExistsError):
                start_image_preprocessing(path, 'enabled', 10800, 86400, 100)
            finish_image_preprocessing(path, record)
            self.assertEqual(read_image_preprocessing(path, source, task, 100)['image_mode'], 'disabled')
            for other_source, other_task, seq in (
                    ({**source, 'sha256': 'different'}, task, 100),
                    (source, {**task, 'prediction_seconds': 43200}, 100),
                    (source, task, 99)):
                with self.assertRaises(ValueError):
                    read_image_preprocessing(path, other_source, other_task, seq)

    def test_legacy_cache_mode_is_unknown_not_assumed_enabled(self):
        with self.temporary() as folder:
            self.assertEqual(Path(folder).resolve().parent, self.temp_root)
            self.assertIsNone(read_image_preprocessing(folder, {}, {}, 100))


HAS_GRAPH_RUNTIME = all(importlib.util.find_spec(name) is not None
                        for name in ('torch', 'torch_geometric', 'torchdiffeq', 'sklearn'))


@unittest.skipUnless(HAS_GRAPH_RUNTIME, 'requires existing torch/PyG/sklearn runtime')
class MaskedImageIsolationTests(unittest.TestCase):
    def test_masked_pixels_cannot_change_graph_or_concat_input_and_have_zero_gradient(self):
        import torch
        from torch_geometric.data import Data
        from model.trends import build_upper_encoder
        torch.manual_seed(43)
        # Use the production constructor: MMCas also requires the temporal
        # module's hdim at initialization, even for a graph-only check.
        model = build_upper_encoder(graph_heads=2).backbone.eval()
        images = torch.randn(1, 2, 3, 512, requires_grad=True)
        inputs = dict(cascade_local_data=torch.randn(1, 2, 40),
                      cascade_global_data=torch.randn(1, 2, 40), mask=torch.ones(1, 2, dtype=torch.bool),
                      cascade_time_data=torch.tensor([[[0.], [.5]]]),
                      cascade_user_data=torch.tensor([[[0., 10., 2., 1.], [1., 20., 3., 1.]]]),
                      cascade_text_data=torch.randn(1, 2, 768), cascade_image_data=images,
                      mask_image_data=torch.zeros(1, 2, 3), cascade_label_data=None,
                      cascade_id_data=torch.tensor([0]),
                      cascade_pyG_data=[Data(edge_index=torch.tensor([[0], [1]]))],
                      t0=torch.tensor([0.]), t1=torch.tensor([1.]))
        first = model.encode_graph(**inputs)
        # encode_graph writes non-leaf event features into Data.x. Recreate
        # the raw edge-only graph instead of deepcopying its autograd history.
        changed = {**inputs, 'cascade_image_data': images.detach() * 100 + 100,
                   'cascade_pyG_data': [Data(edge_index=inputs['cascade_pyG_data'][0].edge_index.clone())]}
        second = model.encode_graph(**changed)
        for key in ('graph_z', 'spatial_events'):
            torch.testing.assert_close(first[key], second[key], atol=0, rtol=0)
        first['spatial_events'].sum().backward()
        self.assertIsNotNone(images.grad)
        self.assertEqual(torch.count_nonzero(images.grad).item(), 0)
        for layer in (model.image_mlp1, model.image_mlp2):
            for parameter in layer.parameters():
                if parameter.grad is not None:
                    self.assertEqual(torch.count_nonzero(parameter.grad).item(), 0)

    def test_training_rejects_active_slots_in_a_disabled_cache(self):
        import torch
        from training.engine import dataset
        args = SimpleNamespace(graph_data='fixture', follower_cache='f', global_cache='g',
                               max_seq=100, image_mode='disabled')
        observed = SimpleNamespace(base=SimpleNamespace(mask_image_data=[torch.tensor([[1]])]))
        with patch('training.engine.FollowerCascadeData', return_value=observed):
            with self.assertRaisesRegex(ValueError, 'active image slots'):
                dataset(args, {'observation_seconds': 10800}, 'train')


@unittest.skipUnless(HAS_GRAPH_RUNTIME, 'requires existing torch/PyG/sklearn runtime')
class AttributeGraphDirectionTests(unittest.TestCase):
    def inputs(self):
        import torch
        from torch_geometric.data import Data
        return dict(cascade_local_data=torch.randn(1, 3, 40),
                    cascade_global_data=torch.randn(1, 3, 40),
                    mask=torch.tensor([[True, True, False]]),
                    cascade_time_data=torch.tensor([[[0.], [.5], [0.]]]),
                    cascade_user_data=torch.tensor([[[0., 10., 2., 1.], [1., 20., 3., 1.], [2., 30., 4., 1.]]]),
                    cascade_text_data=torch.randn(1, 3, 768),
                    cascade_image_data=torch.randn(1, 3, 3, 512, requires_grad=True),
                    # The third event is padding: its nominal image slots must never add nodes.
                    mask_image_data=torch.tensor([[[1., 0., 0.], [0., 0., 0.], [1., 1., 1.]]]),
                    cascade_label_data=None, cascade_id_data=torch.tensor([0]),
                    cascade_pyG_data=[Data(edge_index=torch.tensor([[0], [1]]))],
                    t0=torch.tensor([0.]), t1=torch.tensor([1.]))

    def test_reverse_star_edges_respect_masks_and_leave_cascade_edges_unchanged(self):
        import torch
        from model.trends import build_upper_encoder
        torch.manual_seed(43)
        model = build_upper_encoder(graph_heads=2).backbone.eval()
        inputs, captured = self.inputs(), {}
        def capture_tweet(module, args):
            captured['tweet_nodes'] = args[0].shape[0]
            captured['tweet_edges'] = args[1].detach().cpu().clone()
        def capture_cascade(module, args):
            captured['cascade_edges'] = args[1].detach().cpu().clone()
        hooks = [model.tweet_gnn.register_forward_pre_hook(capture_tweet),
                 model.cascade_gnn.register_forward_pre_hook(capture_cascade)]
        try:
            model.encode_graph(**inputs)
        finally:
            for hook in hooks:
                hook.remove()
        # First event: four fixed nodes + one image. Second: four fixed nodes.
        self.assertEqual(captured['tweet_nodes'], 9)
        actual = set(map(tuple, captured['tweet_edges'].t().tolist()))
        expected = {(0, i) for i in range(1, 5)} | {(i, 0) for i in range(1, 5)}
        expected |= {(5, i) for i in range(6, 9)} | {(i, 5) for i in range(6, 9)}
        self.assertEqual(actual, expected)
        self.assertEqual(captured['tweet_edges'].shape[1], len(expected))
        torch.testing.assert_close(captured['cascade_edges'], torch.tensor([[0], [1]]), atol=0, rtol=0)
        torch.testing.assert_close(inputs['cascade_pyG_data'][0].edge_index, torch.tensor([[0], [1]]), atol=0, rtol=0)

    def test_attribute_inputs_reach_center_only_when_reverse_edges_exist(self):
        import torch
        from torch_geometric.data import Data
        from model.trends import build_upper_encoder
        torch.manual_seed(43)
        template = build_upper_encoder(graph_heads=2).backbone.eval()
        shared_state = {name: value.clone() for name, value in template.state_dict().items()}
        inputs = self.inputs()
        for direction in ('outward', 'bidirectional'):
            model = build_upper_encoder(graph_heads=2, attribute_graph_direction=direction).backbone.eval()
            model.load_state_dict(shared_state, strict=True)
            images = inputs['cascade_image_data'].detach().clone().requires_grad_()
            batch = {**inputs, 'cascade_image_data': images,
                     'cascade_pyG_data': [Data(edge_index=torch.tensor([[0], [1]]))]}
            outputs = []
            hook = model.tweet_gnn.register_forward_hook(lambda module, args, result: outputs.append(result[0]))
            try:
                model.encode_graph(**batch)
            finally:
                hook.remove()
            # Read only the first star's center. Bypass the second GNN and the
            # independent text/image attention path to isolate attribute messages.
            center = outputs[0][0]
            (center * torch.linspace(.1, 1., len(center))).sum().backward()
            image_gradient = images.grad[0, 0, 0].abs().sum().item()
            text_gradient = sum(p.grad.abs().sum().item() for p in model.text_mlp1.parameters() if p.grad is not None)
            if direction == 'outward':
                self.assertEqual(image_gradient, 0.)
                self.assertEqual(text_gradient, 0.)
            else:
                self.assertGreater(image_gradient, 0.)
                self.assertGreater(text_gradient, 0.)
                self.assertGreater(sum(p.grad.abs().sum().item() for p in model.image_mlp1.parameters()
                                       if p.grad is not None), 0.)
            self.assertEqual(images.grad[0, 0, 1:].abs().sum().item(), 0.)
            self.assertEqual(images.grad[0, 1:].abs().sum().item(), 0.)


if __name__ == '__main__':
    unittest.main()
