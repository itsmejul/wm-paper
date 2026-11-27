"""W3 experiment 1: fixed Llama outputs, nested candidate-key sets.

Run --preflight without ML dependencies; --limit 8 is a separate smoke run.
Submit from the repository root on Capella:
    bash scripts/submit/submit_fixed_model_keyspace.sh

Defaults: epoch-100 1k Llama prefix outputs, candidates from the seed-48
training subsets (1k/5k/10k/50k). Output: results/scalability_controls/experiment1/{manifest,per_text,summary}.json and summary.csv. Existing output
directories are never overwritten; use --output-dir for reruns. The manifest
records ordered true/candidate keys, input hashes, config and package versions.
Acc@k uses the main grid's strict-greater rank convention (optimistic ties).
Empty or otherwise uncountable outputs are failures, retained in denominators.

No model weights are loaded. WATERFALL counting and SciPy FFT run on CPU,
including inside the GPU allocation used by the Capella launcher.
"""
import argparse
import csv
import json
import time
from importlib.metadata import version
from pathlib import Path

from src.util.scalability_inputs import read, digest, select_indices
from src.util.filereader import REPO_ROOT

SIZES = (1000, 5000, 10000, 50000)


def prepare(answers_dir, limit=None):
    keys = read(REPO_ROOT / 'data/keys.json')
    config = read(REPO_ROOT / 'data/t_ws/config_llama.json')
    texts = read(answers_dir / 'answers.json')
    reference = read(answers_dir / 'verification_closed.json')
    if len(keys['k_ps']) != 64000 or len(keys['ids']) != 64000:
        raise ValueError('Expected 64,000 aligned keys and IDs')
    if len(set(keys['k_ps'])) != 64000 or len(set(keys['ids'])) != 1:
        raise ValueError('Expected unique keys and one shared watermark ID')
    candidates = {n: [keys['k_ps'][i] for i in select_indices(64000, n)[0]] for n in SIZES}
    correct = candidates[1000]
    if (reference['correct_k_ps'] != correct or reference['n_candidates'] != 1000
            or len(texts) != 1000 or any(not isinstance(t, str) for t in texts)):
        raise ValueError('Saved outputs must align with the full seed-48 1k training set')
    if limit is not None:
        if not 1 <= limit <= 1000:
            raise ValueError('--limit must be between 1 and 1000')
        texts, correct = texts[:limit], correct[:limit]
    manifest = dict(schema_version=1, experiment='fixed_model_keyspace',
                    answers_dir=str(answers_dir.resolve()), answers_sha256=digest(texts),
                    keys_sha256=digest(keys), reference_sha256=digest(reference), config=config, subset_seed=48,
                    legacy_fourier=True, correct_k_ps=correct, candidate_k_ps=candidates,
                    watermark_id=keys['ids'][0], n_evaluation=len(texts), smoke_limit=limit)
    return texts, config, manifest


def score_candidates(q, true_keys, candidates, valid):
    """Keep the existing strict-greater rank convention; invalid texts fail."""
    import numpy as np
    true_keys = np.asarray(true_keys)
    correct = q[np.arange(len(q)), true_keys - 1]
    result = {}
    for n, keys in candidates.items():
        keys = np.asarray(keys)
        scores = q[:, keys - 1]
        ranks = 1 + (scores > correct[:, None]).sum(axis=1)
        incorrect = np.where(keys[None, :] == true_keys[:, None], -np.inf, scores)
        margin = correct - incorrect.max(axis=1)
        result[n] = dict(correct_ranks=ranks.tolist(), correct_scores=correct.tolist(),
                         margins=margin.tolist(), valid=list(map(bool, valid)))
    return result


def run(texts, config, manifest, batch_size, tokenizer_path=None):
    import numpy as np
    from scipy.sparse import vstack
    from transformers import AutoTokenizer
    from waterfall.WatermarkerBase import Watermarker
    from waterfall.WatermarkingFnFourier import WatermarkingFnFourier
    from src.util.fourier_scores import fourier_scores
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path or config['watermark_model'])
    wm = Watermarker(tokenizer=tokenizer, model=None, kappa=config['kappa'],
                     n_gram=config['n_gram'], watermarkingFnClass=WatermarkingFnFourier)
    candidates = manifest['candidate_k_ps']
    out = {n: dict(correct_ranks=[], correct_scores=[], margins=[], valid=[]) for n in candidates}
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        tokens = [np.asarray(tokenizer.encode(t, add_special_tokens=False), dtype=np.uint32) for t in batch]
        counts = vstack(wm.get_cumulative_token_count(
            manifest['watermark_id'], tokens, wm.n_gram, return_dense=False,
            batch_size=batch_size, use_tqdm=False)).toarray().astype(np.float32)
        totals = counts.sum(axis=1, keepdims=True)
        valid = totals[:, 0] > 0
        counts /= np.maximum(totals, 1)
        q = fourier_scores(counts, wm.watermarking_fn, legacy=True)
        for keys in candidates.values():
            if min(keys) < 1 or max(keys) > q.shape[1]:
                raise ValueError('Candidate key outside Fourier score range')
        scored = score_candidates(q, manifest['correct_k_ps'][start:start + batch_size], candidates, valid)
        for n in out:
            for field in out[n]:
                out[n][field].extend(scored[n][field])
        print(f'Verified {min(start + batch_size, len(texts))}/{len(texts)} outputs against all sets', flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--answers-dir', type=Path, default=REPO_ROOT / 'results/llama/experiment1/prefix_10/1000/32/100')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--tokenizer-path', help='Optional local copy of the same Llama tokenizer')
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    texts, config, manifest = prepare(args.answers_dir, args.limit)
    print(f'Aligned {len(texts)} fixed outputs; candidate sizes: {SIZES}', flush=True)
    if args.preflight:
        return
    if version('waterfall') != '0.3.4':
        raise RuntimeError('Use waterfall==0.3.4')
    output = args.output_dir or REPO_ROOT / 'results/scalability_controls' / ('experiment1' if args.limit is None else f'smoke-{args.limit}')
    # Refuse accidental overwrites or mixing runs. Use a fresh output directory to rerun.
    output.mkdir(parents=True, exist_ok=False)
    manifest.update(waterfall_version=version('waterfall'), transformers_version=version('transformers'),
                    tokenizer_path=args.tokenizer_path, batch_size=args.batch_size,
                    rank_convention='1 + number of candidate scores strictly greater than correct score',
                    invalid_text_policy='No counted tokens: incorrect; retained in denominator')
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    start = time.monotonic()
    results = run(texts, config, manifest, args.batch_size, args.tokenizer_path)
    # Reproduce the original candidate set before interpreting any expansion.
    import numpy as np
    reference = read(args.answers_dir / 'verification_closed.json')
    baseline = results[1000]
    if (not np.allclose(baseline['correct_scores'], reference['correct_scores'][:len(texts)],
                        atol=1e-6, rtol=1e-5)
            or baseline['correct_ranks'] != reference['correct_ranks'][:len(texts)]):
        raise ValueError('1k baseline differs from saved verification; check tokenizer/scoring provenance')
    print('1k scores and ranks reproduce saved verification.', flush=True)
    summaries = []
    for n, result in results.items():
        total = len(texts)
        summaries.append(dict(n_candidates=n, n_evaluation=total,
            acc_at_1=sum(v and r == 1 for v, r in zip(result['valid'], result['correct_ranks'])) / total,
            acc_at_5=sum(v and r <= 5 for v, r in zip(result['valid'], result['correct_ranks'])) / total,
            mean_correct_q=sum(result['correct_scores']) / total,
            mean_margin=sum(result['margins']) / total, n_invalid=result['valid'].count(False)))
    (output / 'per_text.json').write_text(json.dumps(results))
    (output / 'summary.json').write_text(json.dumps(dict(results=summaries, elapsed_seconds=time.monotonic()-start), indent=2))
    with (output / 'summary.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summaries)
    if args.limit is None and output.name == 'experiment1':
        from src.util.scalability_tables import write_tables
        write_tables(output.parent)
    print(json.dumps(summaries, indent=2))
    print(f'Results: {output}; elapsed: {time.monotonic()-start:.1f}s')


if __name__ == '__main__':
    main()
