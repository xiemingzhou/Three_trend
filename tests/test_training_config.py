"""Training configuration contract without neural runtime dependencies."""
import unittest
from data_processing.future_labels import make_config
from training.config import CHECKPOINT_SCHEMA, ObjectiveWeights, model_config


class TrainingConfigTests(unittest.TestCase):
    def test_weights_reject_negative_nonfinite_or_bool(self):
        for key in ObjectiveWeights().to_dict():
            for value in (-1, float('nan'), float('inf'), True, '1'):
                with self.assertRaises(ValueError):
                    ObjectiveWeights(**{key: value})

    def test_zero_weights_supported_for_ablation(self):
        values = {key: 0. for key in ObjectiveWeights().to_dict()}
        self.assertEqual(ObjectiveWeights(**values).to_dict(), values)

    def test_source_style_weights_and_scalar_checkpoint_version(self):
        self.assertEqual(ObjectiveWeights().to_dict(), {'kl_beta': .4, 'mse_beta': .5})
        self.assertEqual(CHECKPOINT_SCHEMA, 'trend_popularity_training_v2')

    def test_popularity_model_follows_target_task(self):
        task = make_config()
        variational = model_config('variational', task)
        self.assertEqual(variational['future_bins'], 7)
        self.assertTrue(variational['include_follower'])
        self.assertEqual(variational['future_edges'], task['tau_edges'])
        self.assertEqual(variational['observation_seconds'], 10800)
        self.assertEqual(variational['prediction_seconds'], 86400)
        with self.assertRaises(ValueError):
            model_config('deterministic', task)

    def test_task_config_is_not_mutated(self):
        task = make_config()
        original = make_config()
        model_config('variational', task)
        self.assertEqual(task, original)
        result = model_config('variational', task)
        result['future_edges'][0] = .01
        self.assertEqual(task, original)
        with self.assertRaises(ValueError):
            model_config('unknown', task)


if __name__ == '__main__':
    unittest.main()
