import unittest
import numpy as np
from src.experiments.main.fixed_model_keyspace import score_candidates
from src.util.fourier_scores import fourier_scores


class FixedModelKeyspaceTests(unittest.TestCase):
    def test_nested_competition_and_ties(self):
        q = np.array([[.5, .1, .7, .5], [.3, .6, .9, .8], [0, 0, 0, 0]])
        result = score_candidates(q, [1, 2, 1], {2: [1, 2], 4: [1, 2, 3, 4]}, [True, True, False])
        self.assertEqual(result[2]['correct_ranks'], [1, 1, 1])
        self.assertEqual(result[4]['correct_ranks'], [2, 3, 1])
        self.assertEqual(result[2]['correct_scores'], result[4]['correct_scores'])
        np.testing.assert_allclose(result[4]['margins'], [-.2, -.3, 0])
        self.assertFalse(result[4]['valid'][2])

    def test_fft_matches_direct_legacy_projection(self):
        class Function:
            scaling_factor = 1
        counts = np.array([[0, 1, 3, 2, 0, 1, 1, 0]], dtype=np.float32)
        counts /= counts.sum()
        q = fourier_scores(counts, Function(), legacy=True)
        angles = 2 * np.pi * np.arange(8)[None, :] * np.arange(1, 4)[:, None] / 8
        expected = np.concatenate((counts @ np.cos(angles).T, -counts @ np.sin(angles).T), axis=1)
        np.testing.assert_allclose(q, expected, atol=1e-7)


if __name__ == '__main__':
    unittest.main()
