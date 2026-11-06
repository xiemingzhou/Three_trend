"""Frozen identity and feature-preserving relabel checks; no neural runtime."""
import unittest

from data_processing.future_labels import prepare_records, FutureLabelIndex
from tools.prepare_observation_setting import (verify_seed_zero, mapping_identity,
                                               relabel_mapping, relabel_graph)


class ObservationSettingTests(unittest.TestCase):
    def setUp(self):
        # Root + events at 2h, 30h: moving To and Tp changes different targets.
        self.cascades = {'c': [['c', 'u', '0', '', [], None],
                               ['c', 'u', 'r1', 'v', 7200, '', [], None],
                               ['r1', 'v', 'r2', 'w', 108000, '', [], None]]}
        source = {'sha256': 'a' * 64, 'bytes': 1}
        self.index = FutureLabelIndex(prepare_records(self.cascades, source, 10800, 259200, 7))
        self.reference = {'c': [0, 0, 'train']}

    def test_same_observation_new_deadline_relabels_without_changing_identity(self):
        result = relabel_mapping(self.reference, self.index)
        self.assertEqual(result['c'], [0, 1, 'train'])
        self.assertEqual(mapping_identity(result), mapping_identity(self.reference))
        self.assertEqual(self.reference['c'][1], 0)

    def test_graph_preserves_every_nonlabel_part(self):
        parts = tuple([object()] for _ in range(12))
        parts = parts[:7] + ([0], [0]) + parts[9:]
        updated = relabel_graph(parts, self.reference, self.index, 'train')
        self.assertEqual(updated[8], [1])
        self.assertEqual(parts[8], [0])
        for i in range(12):
            if i != 8:
                self.assertIs(updated[i], parts[i])

    def test_graph_rejects_wrong_ids_split_and_old_labels(self):
        parts = tuple([] for _ in range(12))
        for ids, labels, split in [([1], [0], 'train'), ([0], [0], 'test'),
                                    ([0], [4], 'train'), ([0, 0], [0, 0], 'train')]:
            sample = parts[:7] + (ids, labels) + parts[9:]
            with self.subTest(ids=ids, labels=labels, split=split), self.assertRaises(ValueError):
                relabel_graph(sample, self.reference, self.index, split)

    def test_changed_observation_counts_early_events_in_future(self):
        other = FutureLabelIndex(prepare_records(self.cascades, self.index.source, 3600, 259200, 7))
        self.assertEqual(other['c']['future_increment'], 2)
        self.assertEqual(self.index['c']['future_increment'], 1)

    def test_seed_zero_proof_rejects_different_frozen_split(self):
        verify_seed_zero(self.cascades, self.reference)
        with self.assertRaises(ValueError):
            verify_seed_zero(self.cascades, {'c': [0, 0, 'test']})
        with self.assertRaises(ValueError):
            verify_seed_zero(self.cascades, {'c': [1, 0, 'train']})

    def test_nontrivial_seed_zero_split_and_duplicate_mapping(self):
        import random
        cascades = {str(i): [[str(i), 'u', '0', '', [], None]] for i in range(20)}
        ids = list(cascades)
        random.Random(0).shuffle(ids)
        mapping = {cid: [int(cid), 0, 'train' if j < 14 else 'valid' if j < 17 else 'test']
                   for j, cid in enumerate(ids)}
        verify_seed_zero(cascades, mapping)
        mapping['0'][0] = mapping['1'][0]
        with self.assertRaises(ValueError):
            mapping_identity(mapping)


if __name__ == '__main__':
    unittest.main()
