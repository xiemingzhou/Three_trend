"""Verify imports from the shared window/retrieval export layout."""
import importlib.util
from pathlib import Path
import pickle
import sys
import tempfile
import unittest
from unittest.mock import patch

from data_processing.future_labels import make_config, prepare_records
from data_processing.retrieval_center import load_retrieval_centers
from tools.import_retrieval_center import SPLIT_FILES, exported_center_paths, import_centers, read_pickle, write_output


def dump(path, value):
    path.write_bytes(pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL))


@unittest.skipUnless(importlib.util.find_spec('numpy'), 'requires NumPy')
class RetrievalExportImportTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.window = Path(temporary.name) / 'twitter_A_images_o3600_p259200'
        self.retrieval = self.window / 'retrieval'
        self.retrieval.mkdir(parents=True)
        self.ids = {'train': ['1234567890123456780', '1234567890123456781'], 'valid': ['v'], 'test': ['t']}
        raw = {cid: [[cid, 'u', '', 'root', [], []]] for ids in self.ids.values() for cid in ids}
        mapping = {cid: [cid, 0, split] for split, ids in self.ids.items() for cid in ids}
        self.target = self.window / 'future.pkl'
        self.global_cache = self.window / 'global.pkl'
        dump(self.target, prepare_records(raw, {'sha256': '0' * 64, 'bytes': 1}, 3600, 259200, 8))
        dump(self.global_cache, ([], {}, mapping, 1))

    def export(self, variant, start=0):
        import numpy as np

        for split, stem in SPLIT_FILES.items():
            ids = list(reversed(self.ids[split]))
            query_ids = np.asarray([int(cid) for cid in ids] if split == 'train' else ids, dtype=object)
            center = np.asarray([[start + i] * 8 for i in range(len(ids))], dtype=np.float32)
            dump(self.export_path(stem, variant), {'query_ids': query_ids, 'center': center})

    def export_path(self, split, variant):
        return self.retrieval / f'{split}_t3600_n8_retrieval_top30_{variant}_maxseq100_total_center.pkl'

    def test_accepts_window_and_retrieval_paths_and_preserves_exact_id_alignment(self):
        self.export('Qwen3')
        # The full ranking artifact is not another center variant.
        dump(self.retrieval / 'train_t3600_n8_retrieval_top30_VLM2Vec_maxseq100.pkl', {})
        payload = import_centers(self.window, self.target, self.global_cache)
        self.assertEqual(payload, import_centers(self.retrieval, self.target, self.global_cache, 'Qwen3'))
        self.assertEqual(payload['dataset'], 'twitter_A')
        self.assertEqual(payload['retrieval_export'], {'variant': 'Qwen3', 'max_seq': 100})
        first, second = self.ids['train']
        self.assertEqual(payload['splits']['train'], {second: [0.] * 8, first: [1.] * 8})
        self.assertEqual(Path(payload['sources']['valid']['center']['path']), self.export_path('val', 'Qwen3'))
        output = self.window / 'center.json'
        write_output(output, payload)
        loaded, _ = load_retrieval_centers(output, payload['task_config'], payload['data_identity'])
        self.assertEqual(loaded, payload['splits'])

    def test_requires_an_explicit_variant_and_never_mixes_splits_or_falls_back(self):
        self.export('Qwen3')
        self.export('VLM2Vec', start=10)
        with self.assertRaisesRegex(ValueError, '--retrieval-variant.*Qwen3, VLM2Vec'):
            import_centers(self.window, self.target, self.global_cache)
        payload = import_centers(self.window, self.target, self.global_cache, 'VLM2Vec')
        self.assertEqual(payload['splits']['valid']['v'], [10.] * 8)
        for split, stem in SPLIT_FILES.items():
            dump(self.window / f'{stem}_t3600_center_k8_top30.pkl',
                 [{'cascade_id': cid, 'center': [20.] * 8} for cid in self.ids[split]])
        self.assertEqual(import_centers(self.window, self.target, self.global_cache)['splits']['valid']['v'], [20.] * 8)
        self.export_path('val', 'VLM2Vec').unlink()
        with self.assertRaisesRegex(FileNotFoundError, 'incomplete center export.*val_'):
            import_centers(self.window, self.target, self.global_cache, 'VLM2Vec')
        with self.assertRaisesRegex(FileNotFoundError, 'no .*GraphWave'):
            import_centers(self.window, self.target, self.global_cache, 'GraphWave')

    def test_reads_numpy2_array_constructors_when_only_numpy1_paths_are_available(self):
        from importlib import import_module

        numeric = import_module('numpy.core.numeric')
        multiarray = import_module('numpy.core.multiarray')
        path = self.window / 'numpy2_globals.pkl'
        path.write_bytes(b'(cnumpy._core.numeric\n_frombuffer\ncnumpy._core.multiarray\n_reconstruct\nt.')
        missing = {'numpy._core.numeric': None, 'numpy._core.multiarray': None}
        with patch.dict(sys.modules, missing):
            with self.assertRaises(ModuleNotFoundError):
                read_pickle(path)
            payload, _ = read_pickle(path, center=True)
        self.assertEqual(payload, (numeric._frombuffer, multiarray._reconstruct))

    def test_rejects_wrong_window_width_and_imprecise_query_ids(self):
        self.export('Qwen3')
        other_retrieval = self.window.with_name('twitter_A_images_o3600_p86400') / 'retrieval'
        other_retrieval.parent.mkdir()
        self.retrieval.rename(other_retrieval)
        with self.assertRaisesRegex(ValueError, 'expected a window directory ending in _o3600_p259200'):
            import_centers(other_retrieval, self.target, self.global_cache, 'Qwen3')
        other_retrieval.rename(self.retrieval)

        bad_split = self.export_path('test', 'Qwen3')
        dump(bad_split, {'query_ids': ['t'], 'center': [[0] * 7]})
        with self.assertRaisesRegex(ValueError, r'center matrix \[N,8\]'):
            import_centers(self.window, self.target, self.global_cache, 'Qwen3')
        dump(bad_split, {'query_ids': [1.0], 'center': [[0] * 8]})
        with self.assertRaisesRegex(ValueError, 'ID must be a string/integer'):
            import_centers(self.window, self.target, self.global_cache, 'Qwen3')
        dump(bad_split, {'query_ids': ['v'], 'center': [[0] * 8]})
        with self.assertRaisesRegex(ValueError, 'query IDs differ'):
            import_centers(self.window, self.target, self.global_cache, 'Qwen3')

    def test_resolves_the_hashtag_28_day_window_by_its_full_seconds(self):
        window = self.window.with_name('hashtag_o86400_p2419200')
        retrieval = window / 'retrieval'
        retrieval.mkdir(parents=True)
        for stem in SPLIT_FILES.values():
            (retrieval / f'{stem}_t86400_n32_retrieval_top30_Qwen3_maxseq100_total_center.pkl').touch()
        paths, variant = exported_center_paths(window, make_config(86400, 2419200, 32), None)
        self.assertEqual(variant, 'Qwen3')
        self.assertEqual(paths['valid'].name, 'val_t86400_n32_retrieval_top30_Qwen3_maxseq100_total_center.pkl')
