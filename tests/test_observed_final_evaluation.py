"""Frozen-input validation gate, path discovery and safe original-code export."""
import copy
import io
import json
from pathlib import Path
import tarfile
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import evaluate_observed_ablations as evaluation


class FinalEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def fixture(self):
        spec = evaluation.RUNS[0]
        report = dict(status='COMPLETE', route='observed', commit=spec[2], readout=spec[1],
                      training_config=copy.deepcopy(evaluation.RECIPE), device='cuda:0',
                      model_config=dict(readout=spec[1], attribute_graph_direction='bidirectional', observed_otreg_strength=.1),
                      data_identity=dict(raw_sha256=evaluation.RAW_SHA, raw_bytes=925310757), task_config={},
                      best_epoch=1, best_validation_pop=.8, test_skipped=True, test=None)
        history = [dict(epoch=i, optimizer_steps=270, validation=dict(pop=v)) for i, v in enumerate((.9, .8, .85))]
        path = self.root / spec[3]
        path.mkdir()
        (path / 'best.pth').write_bytes(b'checkpoint identity fixture, not deserialized')
        evaluation.write(path / 'report.json', report)
        evaluation.write(path / 'valid_predictions.json', [])
        (path / 'history.jsonl').write_text('\n'.join(json.dumps(x) for x in history), encoding='utf-8')
        return spec, path, report

    def test_six_fixed_runs_have_unique_original_commits_and_readouts(self):
        self.assertEqual([s[0] for s in evaluation.RUNS], ['A1', 'A2', 'A3', 'A4', 'A5', 'A6'])
        self.assertEqual(len({s[1] for s in evaluation.RUNS}), 6)
        self.assertEqual(len({s[2] for s in evaluation.RUNS}), 6)
        self.assertEqual(evaluation.RECIPE['batch_size'], 64)

    def test_original_metadata_requires_exact_unrounded_best(self):
        spec, path, report = self.fixture()
        result = evaluation.metadata(path, spec)
        self.assertEqual(result['best_epoch'], 1)
        self.assertEqual(result['training_commit'], spec[2])
        report['best_epoch'] = 2
        evaluation.write(path / 'report.json', report)
        with self.assertRaisesRegex(ValueError, 'best selection'):
            evaluation.metadata(path, spec)

    def test_metadata_rejects_wrong_recipe_and_preexisting_test(self):
        spec, path, report = self.fixture()
        report['training_config']['batch_size'] = 32
        evaluation.write(path / 'report.json', report)
        with self.assertRaisesRegex(ValueError, 'recipe'):
            evaluation.metadata(path, spec)
        report['training_config']['batch_size'] = 64
        evaluation.write(path / 'report.json', report)
        (path / 'test_predictions.json').write_text('[]', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'existing test'):
            evaluation.metadata(path, spec)

    def test_run_directories_can_live_in_different_outputs(self):
        roots = [self.root / 'project1' / 'outputs', self.root / 'project2' / 'outputs']
        for i, spec in enumerate(evaluation.RUNS):
            (roots[i % 2] / spec[3]).mkdir(parents=True)
        with patch.object(evaluation, 'metadata', side_effect=lambda path, spec: str(path)):
            found = evaluation.locate(roots, [])
            self.assertEqual(len(found), 6)
            self.assertTrue(found['A1'].startswith(str(roots[0])))
            self.assertTrue(found['A6'].startswith(str(roots[1])))
            (roots[1] / evaluation.RUNS[0][3]).mkdir()
            with self.assertRaisesRegex(ValueError, 'expected one'):
                evaluation.locate(roots, [])
            fixed = evaluation.locate(roots, ['A1=' + str(roots[0] / evaluation.RUNS[0][3])])
            self.assertEqual(found, fixed)

    def test_checkpoint_must_be_best_with_original_config_and_commit(self):
        spec, path, report = self.fixture()
        job = evaluation.metadata(path, spec)
        saved = {k: report[k] for k in ('commit', 'model_config', 'data_identity', 'task_config', 'training_config', 'device')}
        saved.update(checkpoint_schema='observed_popularity_training_v1', epoch=1, best_epoch=1, best_pop=.8)
        evaluation.check_checkpoint(saved, job, report)
        for field, wrong in [('epoch', 2), ('best_pop', .8001), ('commit', 'wrong'), ('model_config', {})]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                evaluation.check_checkpoint({**saved, field: wrong}, job, report)

    def predictions(self):
        return [dict(raw_cascade_id=str(i), popularity=.5, target_popularity=i % 4) for i in range(3696)]

    def test_validation_accepts_small_roundoff_and_reports_actual_delta(self):
        original = self.predictions()
        actual = copy.deepcopy(original)
        actual[3]['popularity'] += 1e-7
        result = evaluation.compare_predictions(actual, original, .84500001, .845)
        self.assertGreater(result['max_absolute_prediction_difference'], 0)
        self.assertLess(result['MSLE_absolute_difference'], 1e-6)

    def test_validation_rejects_real_difference_wrong_order_target_and_nonfinite(self):
        original = self.predictions()
        for mutation in ('prediction', 'order', 'target', 'nan'):
            actual = copy.deepcopy(original)
            if mutation == 'prediction':
                actual[0]['popularity'] += .001
            elif mutation == 'order':
                actual[0], actual[1] = actual[1], actual[0]
            elif mutation == 'target':
                actual[0]['target_popularity'] += 1
            else:
                actual[0]['popularity'] = float('nan')
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                evaluation.compare_predictions(actual, original, .845, .845)
        with self.assertRaisesRegex(ValueError, 'MSLE'):
            evaluation.compare_predictions(original, original, .846, .845)

    def archive(self, name, kind=None):
        data = io.BytesIO()
        with tarfile.open(fileobj=data, mode='w') as archive:
            info = tarfile.TarInfo(name)
            if kind is None:
                info.size = 3
                archive.addfile(info, io.BytesIO(b'abc'))
            else:
                info.type = kind
                info.linkname = '../../outside'
                archive.addfile(info)
        return data.getvalue()

    def test_snapshot_extracts_original_bytes_without_checkout(self):
        with patch.object(evaluation.subprocess, 'check_output', return_value=self.archive('model/example.py')) as command:
            sha = evaluation.extract_source(evaluation.RUNS[0][2], self.root / 'snapshot')
        self.assertEqual((self.root / 'snapshot/model/example.py').read_bytes(), b'abc')
        self.assertEqual(len(sha), 64)
        self.assertEqual(command.call_args.args[0][:2], ['git', 'archive'])

    def test_snapshot_rejects_traversal_symlinks_and_hardlinks(self):
        for i, (name, kind) in enumerate([('../outside', None), ('link', tarfile.SYMTYPE), ('link', tarfile.LNKTYPE)]):
            with patch.object(evaluation.subprocess, 'check_output', return_value=self.archive(name, kind)):
                with self.subTest(name=name, kind=kind), self.assertRaises(ValueError):
                    evaluation.extract_source('commit', self.root / str(i))
        self.assertFalse((self.root / 'outside').exists())

    def test_test_phase_refuses_partial_validation_before_reading_test_or_spawning_worker(self):
        gate = self.root / 'validation'
        gate.mkdir()
        evaluation.write(gate / 'report.json', {'status': 'FAILED'})
        args = SimpleNamespace(phase='test', validation_dir=gate, output=self.root / 'final',
                               data_root=self.root / 'data-source', device='cuda:0')
        with patch.object(evaluation, 'git', return_value=''), patch.object(evaluation, 'check_data') as caches, \
                patch.object(evaluation.subprocess, 'run') as process:
            with self.assertRaisesRegex(ValueError, 'gate is not complete'):
                evaluation.run(args)
        caches.assert_not_called()
        process.assert_not_called()
        self.assertFalse(args.output.exists())


if __name__ == '__main__':
    unittest.main()
