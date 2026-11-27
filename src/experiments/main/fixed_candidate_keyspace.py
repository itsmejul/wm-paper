"""W3 experiment 2: four existing Llama adapters, same 1k prompts and keys.

Submit on Capella: bash scripts/submit/submit_fixed_candidate_keyspace.sh
No training. Regenerates all four models with matched decoding, one model at a
time in a subprocess to release GPU memory. Completed per-model outputs are
resumed only with an identical manifest. Results and the combined CSV/Markdown
table live in results/scalability_controls/. --preflight checks all adapters
before submitting. --check-inputs validates data without requiring weights.
"""
import argparse
import hashlib
import json
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

from src.experiments.main.fixed_model_keyspace import prepare, run
from src.util.scalability_inputs import read, digest, select_indices
from src.util.filereader import REPO_ROOT, write_path_file_atomic
from src.util.scalability_tables import DEFAULT_ROOT, SIZES, summarize, write_tables


def save(path, value):
    write_path_file_atomic([str(path.parent)], path.name, value)


def file_digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def prepare_common(epoch, adapter_root, inference_batch_size):
    source = REPO_ROOT / f'results/llama/experiment1/prefix_10/1000/32/{epoch}'
    _, watermark_config, base = prepare(source)
    indices = select_indices(64000, 1000)[0]
    all_prompts = read(REPO_ROOT / 'data/prompts/llama/prefix_10.json')
    if len(all_prompts) != 64000 or any(not isinstance(p, str) for p in all_prompts):
        raise ValueError('Expected 64,000 aligned prefix prompts')
    prompts = [all_prompts[i] for i in indices]
    generation = read(REPO_ROOT / 'data/generation_config.json')
    generation.update(max_response_tokens=300, eos_fixed_generation=True,
                      inference_batch_size=inference_batch_size, profile='llama')
    # All runs share these prompts and the exact same 1,000 candidate keys.
    base.update(experiment='fixed_candidate_keyspace', epoch=epoch,
                candidate_k_ps={1000: base['correct_k_ps']}, evaluation_document_indices=indices,
                prompts_sha256=digest(prompts), generation=generation,
                generation_seed=1234, add_special_tokens=True,
                training_membership='seed-48 nested subsets; historical training provenance assumed')
    base.pop('answers_sha256')
    adapters = {}
    keys = read(REPO_ROOT / 'data/keys.json')['k_ps']
    references = {}
    for n in SIZES:
        if not set(indices) <= set(select_indices(64000, n)[0]):
            raise ValueError(f'Common evaluation documents absent from training subset {n}')
        reference_path = REPO_ROOT / f'results/llama/experiment1/prefix_10/{n}/32/{epoch}/verification_closed.json'
        reference = read(reference_path)
        expected_keys = [keys[i] for i in select_indices(64000, n)[1]]
        if reference['correct_k_ps'] != expected_keys or reference['n_candidates'] != n:
            raise ValueError(f'Historical evaluation disagrees with subset selection: {reference_path}')
        references[n] = digest(reference)
        adapters[n] = adapter_root / str(n) / '32' / str(epoch) / 'lora_adapter'
    base['historical_reference_sha256'] = references
    return prompts, watermark_config, base, adapters


def adapter_manifest(path):
    config = path / 'adapter_config.json'
    weights = next((path / name for name in ('adapter_model.safetensors', 'adapter_model.bin')
                    if (path / name).is_file() and (path / name).stat().st_size), None)
    if not config.is_file() or weights is None:
        raise FileNotFoundError(f'Missing adapter config or weights: {path}')
    cfg = read(config)
    if cfg.get('base_model_name_or_path') not in {
            'meta-llama/Llama-3.1-8B-Instruct',
            'unsloth/Llama-3.1-8B-Instruct',
    }:
        raise ValueError(f'Unexpected base model in {config}')
    return dict(path=str(path.resolve()), config=cfg, weights_sha256=file_digest(weights))


def generate(prompts, generation, adapter, output, seed):
    # Import Unsloth first; this function runs in a fresh GPU worker process.
    from src.util.llm import ask_batched
    from transformers import set_seed
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('Generation requires a CUDA GPU in this implementation')
    set_seed(seed)
    ask_batched(prompts, generation, experiment_path=[str(output)],
                lora_adapter_path=[str(adapter.parent)], add_special_tokens=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epoch', type=int, default=100)
    parser.add_argument('--adapter-root', type=Path, default=REPO_ROOT / 'lora_adapters/llama-on-llama/abstracts_only')
    parser.add_argument('--results-root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--inference-batch-size', type=int, default=32)
    parser.add_argument('--verify-batch-size', type=int, default=32)
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--check-inputs', action='store_true')
    parser.add_argument('--generate-size', type=int, choices=SIZES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.epoch, args.inference_batch_size, args.verify_batch_size) < 1:
        parser.error('Epoch and batch sizes must be positive')
    prompts, config, base, adapters = prepare_common(args.epoch, args.adapter_root, args.inference_batch_size)
    print('Validated 1,000 common prompts/keys and membership in all four nested training subsets.', flush=True)
    if args.check_inputs:
        return
    provenance = {n: adapter_manifest(p) for n, p in adapters.items()}
    if args.preflight:
        print('All four adapters are present and hashed; ready for one GPU job.')
        return
    if version('waterfall') != '0.3.4':
        raise RuntimeError('Use waterfall==0.3.4')
    output = args.results_root.resolve() / 'experiment2'
    if args.generate_size:
        n = args.generate_size
        generate(prompts, base['generation'], adapters[n], output / str(n), base['generation_seed'])
        return
    base.update(adapters=provenance, verify_batch_size=args.verify_batch_size,
                versions={p: version(p) for p in ('waterfall', 'transformers', 'torch', 'unsloth')})
    # Convert integer JSON object keys before comparing a resumed manifest.
    base = json.loads(json.dumps(base))
    output.mkdir(parents=True, exist_ok=True)
    import fcntl
    with (output / '.run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest_path = output / 'manifest.json'
        if manifest_path.exists():
            if read(manifest_path) != base:
                raise ValueError('Existing experiment inputs differ; use a new --results-root')
        elif any(p.name != '.run.lock' for p in output.iterdir()):
            raise ValueError('Existing outputs lack a provenance manifest')
        save(manifest_path, base)
        summaries = []
        for n in SIZES:
            directory = output / str(n)
            answers_path = directory / 'answers.json'
            if not answers_path.exists():
                subprocess.run([sys.executable, '-m', 'src.experiments.main.fixed_candidate_keyspace',
                    '--epoch', str(args.epoch), '--adapter-root', str(args.adapter_root.resolve()),
                    '--results-root', str(args.results_root.resolve()),
                    '--inference-batch-size', str(args.inference_batch_size), '--generate-size', str(n)], check=True)
            texts = read(answers_path)
            if len(texts) != 1000 or any(not isinstance(t, str) for t in texts):
                raise ValueError(f'Invalid generated outputs: {answers_path}')
            # Reverify cheaply on resume; avoids trusting stale partial summaries.
            manifest = dict(base, candidate_k_ps={1000: base['correct_k_ps']})
            result = run(texts, config, manifest, args.verify_batch_size)[1000]
            save(directory / 'per_text.json', dict(result, answers_sha256=digest(texts)))
            row = summarize(result, 1000, n_training=n)
            save(directory / 'summary.json', row)
            summaries.append(row)
            save(output / 'summary.json', dict(results=summaries))
            write_tables(args.results_root)
            print(json.dumps(row), flush=True)
    print(f'Complete. Tables: {args.results_root}/comparison.csv and comparison.md')


if __name__ == '__main__':
    main()
