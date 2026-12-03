"""Training configuration contract without neural runtime dependencies."""
import unittest
from data_processing.future_labels import make_config
from training.config import CHECKPOINT_SCHEMA, ObjectiveWeights, model_config, normalize_model_config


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
        self.assertEqual(ObjectiveWeights().to_dict(), {'kl_beta': .4, 'mse_beta': .5, 'tpp_beta': 0.})
        self.assertEqual(CHECKPOINT_SCHEMA, 'trend_popularity_training_v2')

    def test_popularity_model_follows_target_task(self):
        task = make_config()
        variational = model_config('variational', task)
        self.assertEqual(variational['future_bins'], 7)
        self.assertTrue(variational['include_follower'])
        self.assertEqual(variational['attribute_graph_direction'], 'bidirectional')
        self.assertEqual(variational['observed_otreg_strength'], .1)
        self.assertEqual(variational['future_edges'], task['tau_edges'])
        self.assertEqual(variational['observation_seconds'], 10800)
        self.assertEqual(variational['prediction_seconds'], 86400)
        self.assertEqual((variational['rtol'], variational['atol']), (1e-5, 1e-7))
        deterministic = model_config('deterministic', task)
        self.assertEqual(deterministic['condition_head_widths'], [64, 128, 64, 1])
        self.assertEqual(deterministic['fusion'], 'observed-follower')
        self.assertFalse(deterministic['future_enabled'])
        self.assertFalse(deterministic['retrieval_center_enabled'])
        self.assertTrue({'future_bins', 'future_edges', 'rtol', 'atol'}.isdisjoint(deterministic))
        with self.assertRaises(ValueError):
            model_config('deterministic', task, retrieval_center_enabled=True)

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

    def test_fusion_is_part_of_model_identity_with_a_three_way_legacy_default(self):
        task = make_config()
        current = model_config('variational', task)
        legacy = {key: value for key, value in current.items() if key != 'fusion'}
        self.assertEqual(normalize_model_config(legacy), current)
        self.assertEqual(current['fusion'], 'three-way')
        self.assertNotEqual(model_config('variational', task, fusion='observed-follower'), current)
        with self.assertRaisesRegex(ValueError, 'Unknown fusion type'):
            normalize_model_config({**current, 'fusion': None})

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

    def test_observed_regularization_legacy_zero_and_changed_resume_identity(self):
        current = model_config('variational', make_config())
        legacy = {k: v for k, v in current.items() if k != 'observed_otreg_strength'}
        self.assertEqual(normalize_model_config(legacy), current)
        self.assertNotIn('observed_otreg_strength', legacy)
        reduced = model_config('variational', make_config(), observed_otreg_strength=.0001)
        self.assertNotEqual(normalize_model_config(legacy), reduced)
        self.assertEqual({k: v for k, v in reduced.items() if k != 'observed_otreg_strength'}, legacy)
        self.assertEqual(model_config('variational', make_config(), observed_otreg_strength=0.)[
            'observed_otreg_strength'], 0.)
        for value in (-1, float('nan'), float('inf'), True, '0.0001', None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                model_config('variational', make_config(), observed_otreg_strength=value)
            with self.subTest(saved=value), self.assertRaises(ValueError):
                normalize_model_config({**current, 'observed_otreg_strength': value})


if __name__ == '__main__':
    unittest.main()
