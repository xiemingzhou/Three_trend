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


if __name__ == '__main__':
    unittest.main()
