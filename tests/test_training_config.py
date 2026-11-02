"""Training configuration contract without neural runtime dependencies."""
import unittest
from data_processing.future_labels import make_config
from training.config import (CHECKPOINT_SCHEMA, ObjectiveWeights, model_config,
                             normalize_model_config, normalize_objective_weights)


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
        self.assertEqual(ObjectiveWeights().to_dict(), {'kl_beta': .4, 'mse_beta': .5, 'prior_pop_beta': 0.})
        self.assertEqual(CHECKPOINT_SCHEMA, 'trend_popularity_training_v2')

    def test_legacy_weights_mean_no_direct_prior_supervision(self):
        legacy = {'kl_beta': .4, 'mse_beta': .5}
        normalized = normalize_objective_weights(legacy)
        self.assertEqual(normalized, ObjectiveWeights().to_dict())
        self.assertNotIn('prior_pop_beta', legacy)
        enabled = ObjectiveWeights(prior_pop_beta=.25).to_dict()
        self.assertNotEqual(normalized, enabled)
        self.assertEqual(normalize_objective_weights(enabled), enabled)
        with self.assertRaisesRegex(ValueError, 'must record'):
            normalize_objective_weights({'prior_pop_beta': .25})

    def test_popularity_model_follows_target_task(self):
        task = make_config()
        variational = model_config('variational', task)
        self.assertEqual(variational['future_bins'], 7)
        self.assertTrue(variational['include_follower'])
        self.assertEqual(variational['attribute_graph_direction'], 'bidirectional')
        self.assertEqual(variational['future_edges'], task['tau_edges'])
        self.assertEqual(variational['observation_seconds'], 10800)
        self.assertEqual(variational['prediction_seconds'], 86400)
        self.assertEqual((variational['rtol'], variational['atol']), (1e-5, 1e-7))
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

    def test_legacy_precision_is_explicit_and_different_from_new_default(self):
        current = model_config('variational', make_config())
        legacy = {key: value for key, value in current.items()
                  if key not in ('rtol', 'atol', 'attribute_graph_direction')}
        normalized = normalize_model_config(legacy)
        self.assertEqual((normalized['rtol'], normalized['atol']), (1e-3, 1e-4))
        self.assertEqual(normalized['attribute_graph_direction'], 'outward')
        self.assertNotEqual(normalized, current)
        self.assertNotIn('rtol', legacy)
        self.assertEqual(normalized, model_config('variational', make_config(),
                         future_ode_rtol=1e-3, future_ode_atol=1e-4, attribute_graph_direction='outward'))

    def test_graph_direction_defaults_legacy_and_validation(self):
        current = model_config('variational', make_config())
        legacy = {k: v for k, v in current.items() if k != 'attribute_graph_direction'}
        self.assertEqual(normalize_model_config(legacy)['attribute_graph_direction'], 'outward')
        self.assertNotIn('attribute_graph_direction', legacy)
        self.assertNotEqual(normalize_model_config(legacy), current)
        for value in ('inward', '', None, True, 0):
            with self.assertRaises(ValueError):
                model_config('variational', make_config(), attribute_graph_direction=value)

    def test_precision_rejects_nonpositive_nonfinite_and_boolean_values(self):
        for key in ('future_ode_rtol', 'future_ode_atol'):
            for value in (0., -1., float('nan'), float('inf'), True, '1e-5'):
                with self.assertRaises(ValueError):
                    model_config('variational', make_config(), **{key: value})


if __name__ == '__main__':
    unittest.main()
