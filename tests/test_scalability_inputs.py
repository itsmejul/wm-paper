import random
import unittest
from src.util.scalability_inputs import select_indices


class SelectionTests(unittest.TestCase):
    def test_nested_training_and_evaluation(self):
        common = set(select_indices(64000, 1000)[0])
        for n in (1000, 5000, 10000, 50000):
            training, evaluation = select_indices(64000, n)
            expected = sorted(random.Random(48).sample(list(range(63800)), 63800)[:n])
            self.assertEqual(training, expected)
            self.assertTrue(common <= set(training))
            selected = sorted(random.Random(1234).sample(range(n), 1000)) if n > 1000 else range(n)
            self.assertEqual(evaluation, [training[i] for i in selected])

    def test_invalid_size(self):
        with self.assertRaises(ValueError):
            select_indices(64000, 64000)
