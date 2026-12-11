"""Joint content preserves observed event/image order and uses one content node."""
from contextlib import redirect_stdout
import hashlib
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from tools.prepare_joint_content import FrozenQwenEncoder, encode_split, event_inputs
from data_processing.joint_content import CONTENT_DIM, MODEL_ID, fingerprint, read_json


class JointContentTest(unittest.TestCase):
    def fixture(self):
        return [
            ['101', '11', '', 'root text', ['https://a.jpg', 'https://b.jpg', 'https://c.jpg'], []],
            ['101', '11', '102', '12', 7., ' text only ', [], []],
            ['101', '11', '103', '13', 8., '', ['https://d.jpg'], []],
            ['101', '11', '104', '14', 31., 'future must never be encoded', ['https://e.jpg'], []],
            ['101', '11', '105', '15', 10., '   ', [], []],
            ['101', '11', '106', '16', 12., 'truncated', ['https://f.jpg'], []],
        ]

    def test_frozen_image_mask_and_event_positions(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            photos = root / 'gallery'
            for tweet, indices in [('101', range(3)), ('103', [0]), ('104', [0]), ('106', [0])]:
                (photos / tweet).mkdir(parents=True)
                for index in indices:
                    (photos / tweet / f'{index}.jpg').write_bytes(b'image')
            times = [0., 7 / 30, 8 / 30, 10 / 30]
            masks = [[1, 1, 0], [0] * 3, [1, 0, 0], [0] * 3]
            options = {'observation': 30., 'max_seq': 5, 'dataset': 'twitter',
                       'graph_dir': root, 'photos': photos, 'use_images': True}
            selected = list(event_inputs('101', self.fixture(), times, masks, size=3, **options))
            self.assertEqual(selected, [
                (0, 'root text', [photos / '101/0.jpg', photos / '101/1.jpg']),
                (1, ' text only ', []),
                (2, None, [photos / '103/0.jpg']),
                (4, None, []),
            ])
            with self.assertRaisesRegex(ValueError, 'event order or times differ'):
                list(event_inputs('101', self.fixture(), list(reversed(times)), masks, size=3, **options))
            (photos / '101/1.jpg').unlink()
            with self.assertRaisesRegex(ValueError, 'original active image cannot be recovered'):
                list(event_inputs('101', self.fixture(), times, masks, size=3, **options))

    def test_freeze_and_send_ordered_images_as_one_item(self):
        import torch
        from PIL import Image

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            revision = '2' * 40
            snapshot = root / revision
            snapshot.mkdir()
            (snapshot / 'modules.json').write_text('[]', encoding='utf-8')
            (snapshot / 'model.safetensors').write_bytes(b'small mock weights')
            red, green = root / 'red.png', root / 'green.png'
            for path, rgb in [(red, (180, 0, 0)), (green, (0, 190, 0))]:
                with Image.new('RGB', (1, 1), rgb) as image:
                    image.save(path)

            def encode(payload, **kwargs):
                self.assertEqual(len(payload), 3)
                self.assertEqual([len(messages) for messages in payload], [1, 1, 1])
                self.assertEqual([messages[0]['role'] for messages in payload], ['user'] * 3)
                content = [messages[0]['content'] for messages in payload]
                self.assertEqual([[item['type'] for item in event] for event in content],
                                 [['text', 'image', 'image'], ['text'], ['image']])
                self.assertEqual([item['image'].getpixel((0, 0)) for item in content[0][1:]],
                                 [(180, 0, 0), (0, 190, 0)])
                self.assertTrue(kwargs['convert_to_tensor'])
                return torch.ones((3, CONTENT_DIM), dtype=torch.bfloat16)
            model = Mock(processor=object(), max_seq_length=32768)
            model.get_sentence_embedding_dimension.return_value = CONTENT_DIM
            model.supports.return_value = True
            model.encode.side_effect = encode
            loader = Mock(return_value=model)
            with patch.dict('sys.modules', sentence_transformers=SimpleNamespace(SentenceTransformer=loader)), \
                    patch('tools.prepare_joint_content.metadata.version', return_value='fixture'):
                encoder = FrozenQwenEncoder(snapshot, revision, 'cpu')
                output = encoder([('event', [red, green]), ('words', []), (None, [green])])
            self.assertEqual(output.shape, (3, CONTENT_DIM))
            self.assertEqual(output.dtype, np.float32)
            loader.assert_called_once_with(str(snapshot.resolve()), device='cpu', local_files_only=True,
                                           trust_remote_code=False, model_kwargs={'torch_dtype': torch.float32})
            model.eval.assert_called_once()
            model.requires_grad_.assert_called_once_with(False)
            self.assertEqual(encoder.identity['model_id'], MODEL_ID)
            self.assertEqual(encoder.identity['snapshot_files']['model.safetensors']['sha256'],
                             hashlib.sha256(b'small mock weights').hexdigest())

    def test_missing_content_writes_zero_and_real_position(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            options = {'observation': 30., 'max_seq': 5, 'dataset': 'weibo',
                       'graph_dir': root, 'photos': None, 'use_images': False}
            parts = [None, None, None, [[0., 7 / 30, 8 / 30, 10 / 30]], None, None, None,
                     [1], [10], 1, None, [[[0], [0], [0], [0]]]]

            def encode(data):
                self.assertTrue(all(text.strip() and not images for text, images in data))
                return np.ones((len(data), CONTENT_DIM), dtype=np.float32)

            with patch('tools.prepare_joint_content.load_pickle', return_value=parts), redirect_stdout(io.StringIO()):
                summary = encode_split(root, 'train', root / 'old.pkl', {'1': ('101', 10)},
                                       {'101': self.fixture()}, encode, 2, options, fingerprint)
            self.assertEqual(read_json(root / 'train.json'), [['101', [0, 1, 2, 4], [2, 4]]])
            vectors = np.load(root / 'train.npy', allow_pickle=False)
            self.assertTrue(np.array_equal(vectors[:2], np.ones((2, CONTENT_DIM))))
            self.assertTrue(np.array_equal(vectors[2:], np.zeros((2, CONTENT_DIM))))
            self.assertEqual(summary['missing_content_events'], 2)

    def test_one_content_node_and_separate_temporal_projection(self):
        import torch
        from torch_geometric.data import Data
        from model.trends import build_upper_encoder

        torch.manual_seed(7)
        baseline = build_upper_encoder(fusion='observed-follower', include_follower=True)
        torch.manual_seed(7)
        joint = build_upper_encoder(fusion='observed-follower', include_follower=True, joint_content_enabled=True)
        original = baseline.state_dict()
        for name, value in joint.state_dict().items():
            if name in original:
                torch.testing.assert_close(value, original[name], rtol=0, atol=0)
        model = joint.backbone.eval()
        content = torch.ones((1, 3, CONTENT_DIM))
        content[:, 1:] = 0.
        inputs = dict(cascade_local_data=torch.zeros((1, 3, 40)), cascade_global_data=torch.zeros((1, 3, 40)),
                      mask=torch.tensor([[1, 1, 0]]), cascade_time_data=torch.zeros((1, 3)),
                      cascade_user_data=torch.zeros((1, 3, 4)), cascade_text_data=None,
                      cascade_image_data=None, mask_image_data=None, cascade_label_data=None,
                      cascade_id_data=None, cascade_pyG_data=[Data(edge_index=torch.tensor([[0], [1]]))],
                      t0=torch.tensor([0.]), t1=torch.tensor([1.]), cascade_content_data=content)
        with patch.object(model.tweet_gnn, 'forward', wraps=model.tweet_gnn.forward) as tweet:
            encoded = model.encode_graph(**inputs)
        nodes, edges, _ = tweet.call_args.args
        self.assertEqual(tuple(nodes.shape), (8, 40))
        self.assertEqual(tuple(edges.shape), (2, 12))
        torch.testing.assert_close(nodes[3], model.content_attribute(content[0, 0]).relu())
        torch.testing.assert_close(nodes[7], torch.zeros(40))
        torch.testing.assert_close(encoded['spatial_events'][0, 0, 80:90], model.content_temporal(content[0, 0]).relu())
        self.assertTrue(torch.equal(encoded['node_mask'], torch.tensor([[True, True, False]])))


if __name__ == '__main__':
    unittest.main()
