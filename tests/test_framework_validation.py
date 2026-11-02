"""Pure checks for interpreting the production CLI's integration evidence."""
import contextlib
import copy
import io
import math
import unittest

from tools.validate_framework import check_history, check_predictions, parse_args


class FrameworkReportTests(unittest.TestCase):
    def fixture(self):
        weights = {'mse_beta': .5, 'kl_beta': .4}
        terms = {'pop': 2., 'posterior_reconstruction': 3., 'prior_reconstruction': 5.,
                 'gaussian_kl': 7., 'terminal_alignment': 11., 'objective': 13.2}
        history = [{'epoch': epoch, 'optimizer_steps': 2, 'train': dict(terms),
                    'validation': {'cascades': 2, 'posterior_used': False, 'samples': 1, 'pop': pop}}
                   for epoch, pop in enumerate((4., 2.))]
        report = {'status': 'COMPLETE', 'completed_epochs': 2, 'best_epoch': 1,
                  'best_validation_pop': 2., 'test_used_for_selection': False}
        return history, report, {'train': 3, 'valid': 2, 'test': 2}, weights

    def test_history_checks_full_batches_weights_and_validation_selection(self):
        history, report, counts, weights = self.fixture()
        self.assertEqual(check_history(history, report, counts, 2, weights)['epoch'], 1)

    def test_history_includes_enabled_prior_scalar_supervision(self):
        history, report, counts, weights = self.fixture()
        weights['prior_pop_beta'] = .25
        for row in history:
            row['train'].update(prior_pop=4., objective=14.2)
        check_history(history, report, counts, 2, weights)
        history[0]['train']['objective'] = 13.2
        with self.assertRaisesRegex(ValueError, 'Wrong objective'):
            check_history(history, report, counts, 2, weights)

    def test_history_rejects_bad_loss_or_dropped_singleton(self):
        for key, value in (('objective', 9.), ('objective', float('nan'))):
            history, report, counts, weights = self.fixture()
            history[0]['train'][key] = value
            with self.assertRaises(ValueError):
                check_history(history, report, counts, 2, weights)
        history, report, counts, weights = self.fixture()
        history[0]['optimizer_steps'] = 1
        with self.assertRaises(ValueError):
            check_history(history, report, counts, 2, weights)

    def test_history_rejects_wrong_best_posterior_or_multi_sample_evaluation(self):
        for key, value in (('best_epoch', 0), ('test_used_for_selection', True)):
            history, report, counts, weights = self.fixture()
            report[key] = value
            with self.assertRaises(ValueError):
                check_history(history, report, counts, 2, weights)
        for key, value in (('posterior_used', True), ('samples', 3)):
            history, report, counts, weights = self.fixture()
            history[0]['validation'][key] = value
            with self.assertRaises(ValueError):
                check_history(history, report, counts, 2, weights)

    def prediction_fixture(self):
        predictions = [{'raw_cascade_id': 'a', 'popularity': 3., 'target_popularity': 0},
                       {'raw_cascade_id': 'b', 'popularity': 8., 'target_popularity': 3}]
        records = {'a': {'future_increment': 0}, 'b': {'future_increment': 3}}
        metrics = {'pop': (4+(math.log2(9)-2)**2)/2, 'popularity_mae': 4.,
                   'legacy_get_smape': ((math.log2(5)-1) + (math.log2(10)-math.log2(5))/math.log2(5))/2,
                   'cascades': 2, 'posterior_used': False, 'samples': 1}
        return predictions, records, metrics

    def test_test_predictions_are_checked_in_raw_count_space(self):
        predictions, records, metrics = self.prediction_fixture()
        actual = check_predictions(predictions, records, {'a', 'b'}, metrics)
        self.assertEqual(actual['popularity_mae'], 4.)
        self.assertAlmostEqual(actual['pop'], metrics['pop'], places=13)

    def test_test_predictions_reject_wrong_id_target_metric_or_old_output(self):
        predictions, records, metrics = self.prediction_fixture()
        for key, value in (('raw_cascade_id', 'b'), ('target_popularity', 9),
                           ('popularity', -1.), ('popularity', float('nan')), ('bins', [1, 2])):
            changed = copy.deepcopy(predictions)
            changed[0][key] = value
            with self.assertRaises(ValueError):
                check_predictions(changed, records, {'a', 'b'}, metrics)
        with self.assertRaises(ValueError):
            check_predictions(predictions, records, {'a', 'b'}, {**metrics, 'pop': 0.})

    def test_cli_uses_existing_sample_defaults_and_validates_counts(self):
        required = ['--raw', 'raw.pkl', '--target-cache', 'target.pkl',
                    '--follower-cache', 'fans.pkl', '--global-cache', 'global.pkl']
        args = parse_args(required)
        self.assertEqual((args.graph_data, args.batch_size, args.max_seq, args.device), ('mmcas_Twitter', 2, 100, 'cpu'))
        for option, value in (('--batch-size', '0'), ('--max-seq', '0'), ('--seed', '-1')):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args(required + [option, value])


if __name__ == '__main__':
    unittest.main()
