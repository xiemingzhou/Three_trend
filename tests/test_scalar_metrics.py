"""Count-space diagnostics and fixed report bands, without neural dependencies."""
from contextlib import redirect_stderr
import io
import json
import unittest
from unittest.mock import patch

import numpy as np

from training.metrics import scalar_prediction_metrics
from tools.compare_prior_inference import check_identity, main


class ScalarMetricsTests(unittest.TestCase):
    def test_hand_metrics_and_group_decomposition(self):
        prediction, target = [0., 3., 8., 10., 20., 64.], [0, 1, 4, 8, 16, 80]
        result = scalar_prediction_metrics(prediction, target)
        error = np.asarray(prediction) - target
        self.assertAlmostEqual(result['raw']['mae'], abs(error).mean())
        self.assertAlmostEqual(result['raw']['rmse'], np.sqrt(np.square(error).mean()))
        self.assertAlmostEqual(result['raw']['wape'], abs(error).sum() / sum(target))
        self.assertAlmostEqual(result['raw']['relative_total_bias'], (sum(prediction)-sum(target))/sum(target))
        self.assertAlmostEqual(result['log2']['msle'], np.square(
            np.log2(1+np.array(prediction))-np.log2(1+np.array(target))).mean())
        self.assertEqual(sum(group['cascades'] for group in result['groups'].values()), len(target))
        for name in result['sums']:
            self.assertAlmostEqual(sum(g['sums'][name] for g in result['groups'].values()), result['sums'][name])
        self.assertAlmostEqual(sum(g['raw_squared_error_fraction'] for g in result['groups'].values()), 1.)
        self.assertEqual(result['tail_ge64']['cascades'], 1)
        json.dumps(result, allow_nan=False)

    def test_exact_band_boundaries_and_empty_groups(self):
        target = [0, 1, 3, 4, 7, 8, 15, 16, 63, 64]
        result = scalar_prediction_metrics(target, target)
        self.assertEqual([g['cascades'] for g in result['groups'].values()], [1, 2, 2, 2, 3])
        self.assertEqual(result['raw']['mae'], 0.)
        self.assertEqual(result['raw']['r2'], 1.)
        empty = scalar_prediction_metrics([1.], [0])['groups']['ge16']
        self.assertEqual(empty['cascades'], 0)
        self.assertIsNone(empty['raw']['mae'])
        json.dumps(empty, allow_nan=False)

    def test_undefined_values_are_null_and_ratios_are_not_percentages(self):
        result = scalar_prediction_metrics([2., 2.], [0, 0])
        for key in ('wape', 'relative_total_bias', 'prediction_to_target_ratio', 'r2', 'pcc'):
            self.assertIsNone(result['raw'][key])
        self.assertEqual(result['raw']['overestimate_fraction'], 1.)
        self.assertEqual(scalar_prediction_metrics([0.], [2])['raw']['wape'], 1.)
        json.dumps(result, allow_nan=False)

    def test_invalid_labels_and_predictions_are_rejected(self):
        for prediction, target in (([], []), ([1], [1, 2]), ([[1]], [[1]]),
                                   ([True], [1]), ([1], [False]), ([1], [.5]),
                                   ([float('inf')], [1]), ([1], [float('nan')]),
                                   ([-1], [1]), ([1], [-1]), (['1'], [1])):
            with self.subTest(prediction=prediction, target=target), self.assertRaises(ValueError):
                scalar_prediction_metrics(prediction, target)

    def test_selected_split_identity_is_checked(self):
        saved = {'target': {'sha256': 'a', 'bytes': 1}, 'graph_valid': {'sha256': 'b', 'bytes': 2},
                 'graph_test': {'sha256': 'c', 'bytes': 3}}
        check_identity(saved, {'target': saved['target'], 'graph_valid': saved['graph_valid']})
        with self.assertRaisesRegex(ValueError, 'graph_valid'):
            check_identity(saved, {'graph_valid': {'sha256': 'wrong', 'bytes': 2}})

    def test_test_split_cannot_compare_all_candidates(self):
        arguments = ['compare_prior_inference', '--checkpoint', 'best.pth', '--graph-data', 'twitter_A_images',
                     '--global-cache', 'global.pkl', '--follower-cache', 'follower.pkl', '--target-cache', 'target.pkl',
                     '--split', 'test', '--output', 'unused_output']
        error = io.StringIO()
        with patch('sys.argv', arguments), redirect_stderr(error), self.assertRaises(SystemExit) as caught:
            main()
        self.assertEqual(caught.exception.code, 2)
        self.assertIn('Select one strategy using validation', error.getvalue())


if __name__ == '__main__':
    unittest.main()
