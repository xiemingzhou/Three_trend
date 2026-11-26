"""Check experiment selection and per-process GPU isolation without starting training."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import patch

from data_processing.dataset_protocol import cache_names, dataset_config, task_config
from data_processing.future_labels import prepare_records
from tools import launch_two_way_tpp as launcher


class TwoWayTPPLauncherTests(unittest.TestCase):
    def cache(self, root, dataset, observation, *, prediction=None, graph_data=None, future_bins=7):
        config = dataset_config(dataset)
        prediction = config['settings'][0][1] if prediction is None else prediction
        task = task_config(config, observation, prediction, future_bins)
        data = root / 'data' / (graph_data or f'{dataset}_o{observation}_p{prediction}')
        data.mkdir(parents=True)
        names = cache_names(observation, prediction, future_bins)
        for name in names.values():
            (data / name).write_bytes(b'fixture')
        source = {'path': 'raw.pkl', 'sha256': 'a' * 64, 'bytes': 100}
        raw = {'1': [['1', 'user', 'root', '', [], []],
                     ['1', 'user', 'repost', 'user', observation + 1, '', [], []]]}
        with (data / names['target']).open('wb') as handle:
            pickle.dump(prepare_records(raw, source, observation, prediction, future_bins), handle)
        (data / names['image_preprocessing']).write_text(json.dumps({
            'schema': 'image_preprocessing_v1', 'status': 'COMPLETE', 'source': source,
            'image_mode': config['image_mode'], 'observation_seconds': observation,
            'prediction_seconds': prediction, 'max_seq': 100}), encoding='utf-8')
        return data

    def test_six_tasks_reuse_fixed_recipe_and_select_two_way_tpp(self):
        tasks = (
            ('twitter', 3600, 259200, 'twitter_A_images_o3600_p259200'),
            ('twitter', 10800, 259200, 'twitter_A_images_o10800_p259200'),
            ('weibo', 1800, 86400, 'weibo_o1800_p86400'),
            ('weibo', 3600, 86400, 'weibo_o3600_p86400'),
            ('hashtag', 86400, 2419200, 'hashtag_o86400_p2419200'),
            ('hashtag', 259200, 2419200, 'hashtag_o259200_p2419200'),
        )
        with tempfile.TemporaryDirectory() as folder, patch.object(launcher.subprocess, 'Popen') as child:
            root = Path(folder)
            with patch.object(launcher, 'ROOT', root):
                for dataset, observation, prediction, graph_data in tasks:
                    self.cache(root, dataset, observation, prediction=prediction, graph_data=graph_data)
                    output = io.StringIO()
                    with redirect_stdout(output):
                        launcher.main(['--dataset', dataset, '--observation', str(observation),
                                       '--gpu', '2', '--dry-run'])
                    command = output.getvalue()
                    for option in ('--fusion observed-follower', '--tpp-beta 0.1', '--device cuda:0',
                                   '--batch-size 64', '--seed 7', '--epochs 50', f'--graph-data {graph_data}',
                                   f'future_to{observation}_tp{prediction}_k7_v1.pkl'):
                        self.assertIn(option, command)
                    self.assertIn('CUDA_VISIBLE_DEVICES=2', command)
                child.assert_not_called()
                self.assertFalse((root / 'outputs').exists())

    def test_sixteen_bins_reuse_the_same_graph_cache_directory(self):
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()) as out:
            root = Path(folder)
            self.cache(root, 'weibo', 1800, future_bins=16)
            with patch.object(launcher, 'ROOT', root):
                launcher.main(['--dataset', 'weibo', '--observation', '1800',
                               '--future-bins', '16', '--gpu', '0', '--dry-run'])
            self.assertIn('--graph-data weibo_o1800_p86400', out.getvalue())
            self.assertIn('future_to1800_tp86400_k16_v1.pkl', out.getvalue())
            self.assertIn('--future-bins 16', out.getvalue())

    def test_retrieval_run_uses_the_requested_tpp_weight_and_cache(self):
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()) as out:
            root = Path(folder)
            data = self.cache(root, 'weibo', 1800)
            center = data / 'center.json'
            center.write_text('{}', encoding='utf-8')
            with patch.object(launcher, 'ROOT', root):
                launcher.main(['--dataset', 'weibo', '--observation', '1800', '--gpu', '3',
                               '--tpp-beta', '0.13', '--retrieval-center-cache', str(center), '--dry-run'])
            self.assertIn('--tpp-beta 0.13', out.getvalue())
            self.assertIn('--retrieval-center-cache', out.getvalue())
            self.assertIn('k7_two_way_tpp0p13_retrieval30_seed7_gpu3', out.getvalue())

    def test_gpu_selection_is_per_child_and_outputs_are_unique(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.cache(root, 'weibo', 1800)
            with patch.object(launcher, 'ROOT', root), \
                    patch.dict(launcher.os.environ, {'CUDA_VISIBLE_DEVICES': '7'}), \
                    patch.object(launcher.subprocess, 'Popen') as child, redirect_stdout(io.StringIO()):
                child.return_value.pid = 123
                for gpu in ('0', '1'):
                    launcher.main(['--dataset', 'weibo', '--observation', '1800', '--gpu', gpu])
                self.assertEqual(launcher.os.environ['CUDA_VISIBLE_DEVICES'], '7')
            self.assertEqual([c.kwargs['env']['CUDA_VISIBLE_DEVICES'] for c in child.call_args_list], ['0', '1'])
            self.assertTrue(all(c.kwargs['start_new_session'] for c in child.call_args_list))
            outputs = list((root / 'outputs').glob('*.launch.json'))
            self.assertEqual(len(outputs), 2)
            for path in outputs:
                record = json.loads(path.read_text(encoding='utf-8'))
                self.assertEqual(record['logical_device'], 'cuda:0')
                self.assertEqual(Path(record['log']).with_suffix('.pid').read_text().strip(), '123')

    def test_missing_graphs_and_wrong_image_mode_do_not_start_children(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data = self.cache(root, 'hashtag', 86400)
            graph = data / 'train_t86400_s100.pkl'
            graph.unlink()
            argv = ['--dataset', 'hashtag', '--observation', '86400', '--gpu', '0']
            with patch.object(launcher, 'ROOT', root), patch.object(launcher.subprocess, 'Popen') as child, \
                    redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    launcher.main(argv)
                graph.write_bytes(b'fixture')
                record_path = data / 'image_preprocessing.json'
                record = json.loads(record_path.read_text())
                record['image_mode'] = 'disabled'
                record_path.write_text(json.dumps(record), encoding='utf-8')
                with self.assertRaises(SystemExit):
                    launcher.main(argv)
                for gpu in ('0,1', '-1', 'GPU-'):
                    with self.assertRaises(SystemExit):
                        launcher.main([*argv[:-1], gpu])
                child.assert_not_called()


if __name__ == '__main__':
    unittest.main()
