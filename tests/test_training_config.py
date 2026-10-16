"""Training configuration contract without neural runtime dependencies."""
import unittest
from data_processing.future_labels import make_config
from training.config import ObjectiveWeights, model_config


class TrainingConfigTests(unittest.TestCase):
    def test_weights_reject_negative_nonfinite_or_bool(self):
        for key in ObjectiveWeights().to_dict():
            for value in (-1, float('nan'), float('inf'), True, '1'):
                with self.assertRaises(ValueError):
                    ObjectiveWeights(**{key: value})

    def test_zero_weights_supported_for_ablation(self):
        values = {key: 0. for key in ObjectiveWeights().to_dict()}
        self.assertEqual(ObjectiveWeights(**values).to_dict(), values)

    def test_both_models_follow_the_same_target_task(self):
        task = make_config()
        deterministic = model_config('deterministic', task)
        variational = model_config('variational', task)
        self.assertEqual(deterministic['future_bins'], variational['future_bins'])
        self.assertTrue(deterministic['include_follower'] and variational['include_follower'])
        self.assertEqual(variational['future_edges'], task['tau_edges'])
        self.assertEqual(variational['observation_seconds'], 10800)
        self.assertEqual(variational['prediction_seconds'], 86400)

    def test_task_config_is_not_mutated(self):
        task = make_config()
        original = make_config()
        model_config('variational', task)
        self.assertEqual(task, original)
        with self.assertRaises(ValueError):
            model_config('unknown', task)


if __name__ == '__main__':
    unittest.main()
