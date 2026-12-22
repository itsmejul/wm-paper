import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.experiments.ablations.mixed_methods import calibration_indices, split
from src.util.mixed_attribution import calibrate, evaluate, paired_delta, rank_metrics


class MixedMethodsTests(unittest.TestCase):
    def test_exclude_prior_content_and_perturbed_titles(self):
        def doc(i):
            return dict(id=str(i), title=f"title {i}", abstract=f"abstract {i}")

        def source():
            for i in range(65200):
                yield doc(i)
            yield dict(doc(65200), abstract="  Abstract   2 ")
            yield dict(doc(65201), title="TITLE 12")
            yield dict(doc(65202), id="3")
            yield from map(doc, range(65203, 66204))

        self.assertEqual(calibration_indices(source(), {"titles_3": ["Title 65203"]}),
                         list(range(65204, 66204)))
        train, val = split(list(range(1000)))
        self.assertEqual((len(train), len(val)), (500, 100))
        self.assertTrue(val <= set(range(63800, 64000)))

    def test_calibration_ties_zero_lengths_and_repeated_quartiles(self):
        null = np.array([[999., 999.], [1., 2.], [2., 4.], [10., 20.], [20., 40.]])
        p, floor, meta = calibrate(np.array([[2., 5.], [2., 20.], [1., 1.]]),
                                   np.array([3, 10, 0]), null, np.array([0, 3, 3, 10, 10]))
        self.assertEqual(meta, dict(lower_cuts=[10], pool_sizes=[4, 4], n_excluded=1))
        np.testing.assert_allclose(p, [[.8, .2], [1., .8], [np.inf, np.inf]])
        self.assertEqual(np.argwhere(floor).tolist(), [[0, 1]])

    def test_uniform_top_and_cutoff_ties(self):
        scores = np.array([[9., 9., 9., 8., 7., 6.], [9., 8., 7., 6., 6., 6.], [-np.inf]*6])
        metrics = rank_metrics(scores, np.array([0, 5, 1]), np.array([0, 1, 0, 0, 1, 1]))
        np.testing.assert_allclose(metrics["acc_at_1"], [1/3, 0., 0.])
        np.testing.assert_allclose(metrics["acc_at_5"], [1., 2/3, 0.])
        np.testing.assert_allclose(metrics["method_acc"], [2/3, 0., 0.])
        self.assertEqual(metrics["cross_method_top_tie"].tolist(), [True, False, False])
        self.assertEqual(paired_delta(metrics["acc_at_1"], metrics["acc_at_1"]), (0., 0., 0.))

    def test_joint_uses_all_candidates_and_interference_uses_paired_subset(self):
        families = np.array(["kgw", "waterfall", "waterfall", "kgw"])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for method, scale in (("waterfall", 100), ("kgw", 1)):
                columns = np.flatnonzero(families == method)
                # Null, direct oracle, one prompt, then two homogeneous rows.
                scores = np.zeros((14, 2))
                scores[:4] = [[1, 2], [3, 4], [5, 6], [7, 8]]
                scores[4 + columns, [0, 1]] = 10
                scores[8 + columns, [0, 1]] = 7
                scores[12:, :] = [[10, 0], [10, 0]]
                if method == "kgw":
                    scores[9, 0] = 8  # KGW outranks a much larger raw Waterfall score.
                np.savez(root / f"{method}.npz", columns=columns, scores=scores * scale,
                         lengths=np.ones(len(scores)))
            evaluate(root, families, ["titles"])
            with (root / "interference.csv").open() as stream:
                interference = list(csv.DictReader(stream))
            with (root / "joint.csv").open() as stream:
                joint = list(csv.DictReader(stream))
            self.assertEqual(len(interference), 4)
            self.assertEqual(len(joint), 6)
            for row in interference[:2]:
                self.assertEqual(float(row["acc_at_1_delta"]), .5)
                self.assertEqual(int(row["candidates"]), 2)
            self.assertEqual(float(joint[2]["acc_at_1"]), 1.)
            self.assertEqual(float(joint[3]["acc_at_1"]), .5)
            self.assertEqual(float(joint[-1]["method_acc"]), .75)
            self.assertEqual(int(joint[-1]["candidates"]), 4)
