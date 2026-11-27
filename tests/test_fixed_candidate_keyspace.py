import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.experiments.main import fixed_candidate_keyspace as experiment
from src.util.scalability_tables import write_tables, summarize


class FixedCandidateTests(unittest.TestCase):
    def test_tables_mark_pending_and_keep_exp1(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / 'experiment1').mkdir()
            record = dict(n_candidates=1000, n_evaluation=1000, acc_at_1=.839,
                          acc_at_5=.896, mean_correct_q=.35, mean_margin=.13)
            (root / 'experiment1/summary.json').write_text(json.dumps({'results': [record]}))
            rows = write_tables(root)
            self.assertEqual(rows[0]['acc_at_1'], .839)
            self.assertTrue(all(r['status'] == 'pending' for r in rows[4:]))
            self.assertIn('83.9%', (root / 'comparison.md').read_text())

    def test_invalid_outputs_are_failures(self):
        result = dict(correct_ranks=[1, 1, 5], correct_scores=[0, .5, .2],
                      margins=[0, .2, -.1], valid=[False, True, True])
        row = summarize(result, 1000, n_training=5000)
        self.assertEqual(row['acc_at_1'], 1/3)
        self.assertEqual(row['acc_at_5'], 2/3)
        self.assertEqual(row['n_invalid'], 1)

    def test_missing_or_wrong_adapter_fails(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            with self.assertRaises(FileNotFoundError):
                experiment.adapter_manifest(path)
            (path / 'adapter_model.safetensors').write_bytes(b'fake-test-weights')
            (path / 'adapter_config.json').write_text('{"base_model_name_or_path": "wrong"}')
            with self.assertRaises(ValueError):
                experiment.adapter_manifest(path)

    def test_supported_llama_adapter_names(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            (path / 'adapter_model.safetensors').write_bytes(b'test-weights')
            for name in ('meta-llama/Llama-3.1-8B-Instruct', 'unsloth/Llama-3.1-8B-Instruct'):
                (path / 'adapter_config.json').write_text(json.dumps({'base_model_name_or_path': name}))
                result = experiment.adapter_manifest(path)
                self.assertEqual(result['config']['base_model_name_or_path'], name)
                self.assertEqual(len(result['weights_sha256']), 64)
            for name in ('unsloth/Llama-3.1-8B', 'unsloth/Llama-3.1-70B-Instruct'):
                (path / 'adapter_config.json').write_text(json.dumps({'base_model_name_or_path': name}))
                with self.assertRaises(ValueError):
                    experiment.adapter_manifest(path)

    def test_orchestration_resume_and_manifest_guard(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            common = dict(correct_k_ps=list(range(1, 1001)), candidate_k_ps={1000: list(range(1, 1001))},
                          generation={}, generation_seed=1234, watermark_id=1)
            adapters = {n: root / 'adapters' / str(n) for n in experiment.SIZES}
            prepared = (['prompt'] * 1000, {}, common, adapters)
            calls = []
            def fake_generation(command, check):
                n = int(command[-1])
                calls.append(n)
                path = root / 'experiment2' / str(n)
                path.mkdir(parents=True)
                (path / 'answers.json').write_text(json.dumps(['answer'] * 1000))
            scored = {1000: dict(correct_ranks=[1] * 1000, correct_scores=[.5] * 1000,
                                margins=[.3] * 1000, valid=[True] * 1000)}
            with patch.object(experiment, 'prepare_common', return_value=prepared), \
                 patch.object(experiment, 'adapter_manifest', return_value={'weights_sha256': 'test'}), \
                 patch.object(experiment, 'version', return_value='0.3.4'), \
                 patch.object(experiment.subprocess, 'run', side_effect=fake_generation), \
                 patch.object(experiment, 'run', return_value=scored), \
                 patch('sys.argv', ['experiment', '--results-root', str(root)]):
                experiment.main()
                self.assertEqual(calls, list(experiment.SIZES))
                experiment.main()
                self.assertEqual(len(calls), 4)  # Saved outputs reused on resume.
                table = write_tables(root)
                self.assertTrue(all(r['status'] == 'complete' for r in table[4:]))
                common['generation_seed'] = 999
                with self.assertRaisesRegex(ValueError, 'inputs differ'):
                    experiment.main()


if __name__ == '__main__':
    unittest.main()
