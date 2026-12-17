import csv
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.data_creation.create_kgw_corpus import shard_indices, shards
from src.experiments.main.kgw_pipeline import summarize_verification
from src.experiments.main.paper_jobs import collect, graph, submit
from src.util.kgw_diagnostics import generation_metrics
from src.util.open_metrics import evaluate_open_set
from src.util.scalability_inputs import select_indices


class PaperTests(unittest.TestCase):
    def test_horeka_setup_and_limits(self):
        calls = []

        def execute(cmd, **kwargs):
            if cmd[0] == "squeue":
                return "501|install\n502|check\n"
            calls.append(cmd)
            return str(502 + len(calls))

        with tempfile.TemporaryDirectory() as tmp, patch("subprocess.check_output", execute), \
             patch.dict(os.environ, PAPER_SETUP_JOB="502", HOREKA_PARTITION="gpu-h100",
                        KGW_VENV_DIR="/kgw", EXPERIMENT_VENV_DIR="/train"), patch("builtins.print"):
            submit(1000, Path(tmp), Path(tmp), False)
        self.assertEqual(len(calls), 84)
        for cmd in calls:
            self.assertIn("scripts/launch_horeka.sh", cmd)
            self.assertIn("--partition=gpu-h100", cmd)
            self.assertFalse(any(arg.startswith(("--licenses", "--time")) for arg in cmd))
            dep = next(arg for arg in cmd if arg.startswith("--dependency"))
            self.assertIn("502", dep.split(":"))

    def test_sampling_and_dependencies(self):
        jobs = {j.name: j for j in graph(50000)}
        self.assertEqual(len([j for j in jobs if j.startswith("open-")]), 4)
        self.assertEqual(len([j for j in jobs if j.endswith("-final") and jobs[j].size <= 1000]), 18)
        for size in (100, 500, 1000, 5000, 10000, 50000):
            parents = jobs[f"llama-{size}-t3-final"].needs
            self.assertIn("llama-validation", parents)
            ranges = [s for name in parents for s in jobs[name].array]
            self.assertEqual(ranges, list(shards(size)))
            self.assertTrue(all(name.startswith("llama-") for name in parents))
            actual = sorted(i for start, end in ranges for i in shard_indices(64000, start, end))
            self.assertEqual(actual, select_indices(64000, size)[0])
            self.assertEqual(jobs[f"llama-{size}-t3-final-score"].needs, (f"llama-{size}-t3-final",))

    def test_submission_respects_running_array_and_setup(self):
        calls = {}
        def execute(cmd, **kwargs):
            if cmd[0] == "squeue":
                return "920|st-test-qwen-100-wm\n"
            job = cmd[cmd.index("--worker") + 1]
            calls[job] = cmd
            return f"{1000 + len(calls)};capella\n"
        with tempfile.TemporaryDirectory() as tmp, patch("subprocess.check_output", execute), \
             patch.dict(os.environ, PAPER_SETUP_JOB="500", KGW_VENV_DIR="/kgw", EXPERIMENT_VENV_DIR="/train"), \
             patch("builtins.print"):
            state = Path(tmp) / "test"
            state.mkdir()
            submit(1000, state, Path(tmp), False)
        self.assertNotIn("qwen-100-wm", calls)
        self.assertIn("--dependency=afterok:1006:920:500", calls["qwen-100-t1-final"])
        self.assertIn("--dependency=afterok:500", calls["open-llama-questions"])
        self.assertFalse(any("--dependency" in arg for arg in calls["llama-500-wm"]))

    def test_subsampled_correct_columns_and_ties(self):
        counts = np.array([[1, 0, 4, 4, 0, 0], [1, 3, 3, 3, 3, 0], [0] * 6])
        result, summary = summarize_verification(counts, [6, 6, 0], list(range(10, 16)), .5, [3, 0, 5])
        self.assertEqual(result["correct_k_ps"], [13, 10, 15])
        self.assertEqual(result["correct_ranks"], [1, 5, 7])
        self.assertAlmostEqual(summary["acc_at_1"], .5 / 3)
        self.assertAlmostEqual(summary["acc_at_5"], 2 / 3)
        self.assertEqual(summary["n_unscorable"], 1)

    def test_watermark_only_recall_and_empty_targets(self):
        _, detail, summary = generation_metrics([[1, 2], [1, 2]], [[1, 2, 4], [1, 2]],
                                                [[2, 4], [1, 2]], [1, 2], "fixture", [.5, 1.])
        self.assertEqual(detail["wbr"], [1, None])
        self.assertEqual(summary["mean_wbr"], 1)
        self.assertEqual(summary["mean_br"], .75)

    def test_empirical_threshold_rejects_ties(self):
        closed = dict(n_candidates=2, top_scores=[[5], [4], [3]], correct_ranks=[1, 2, 1],
                      score_std=[1, 1, 1], top_k_p=[[1], [1], [1]], correct_k_ps=[1, 2, 1])
        opened = dict(n_candidates=2, top_scores=[[3], [3], [1], [1]])
        metrics = evaluate_open_set(closed, opened, (.25,))
        self.assertEqual(metrics["fpr@0.25"], 0)
        self.assertEqual(metrics["tpr@0.25"], 2 / 3)
        self.assertEqual(metrics["openacc@0.25"], 1 / 3)

    def test_partial_tables_keep_oracle_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = root / "results/kgw/qwen/experiment1/100/32"
            result.mkdir(parents=True)
            (result / "summary.csv").write_text("prompt_type,epoch\nprefix_10,100\nkgw_oracle,0\n")
            collect(root)
            for table, prompt in (("kgw_epoch100", "prefix_10"), ("kgw_oracle", "kgw_oracle")):
                with (root / f"{table}.csv").open() as stream:
                    self.assertEqual([r["prompt_type"] for r in csv.DictReader(stream)], [prompt])
