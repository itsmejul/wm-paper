"""LoRA training, generation and closed-keyspace evaluation for SourceTag KGW."""

import argparse
import csv
import os
import shutil
from functools import partial
from importlib.metadata import version
from itertools import product
from time import perf_counter

from src.data_creation.create_kgw_corpus import DELTA, GAMMA, N_SAMPLES, OUTPUT_ROOT, REFIT, shards, shard_indices
from src.experiments.main.qwen_pipeline import (
    eval_indices, format_chat, guard_manifest, instruction, run_lock, saved_epochs,
)
from src.util.causal_lm_data import prefix_prompts
from src.util.experiment_profile import PROMPT_TYPES, SAMPLE_TYPES, QWEN_SIZES, ExperimentProfile
from src.util.kgw_diagnostics import GenerationDiagnostics
from src.util.filereader import (
    HELDOUT_END, HELDOUT_START, REPO_ROOT, load_jsonl_dataset, write_path_file_atomic,
)
from src.util.scalability_inputs import digest, read, select_indices
from src.util.training_metadata import training_metadata_path


SIZES = (100, 500, 1000)
GRID = tuple(product(SAMPLE_TYPES, SIZES))
BATCH_SIZE = 32


def load_corpus(profile, split, expected_indices, keys):
    root = REPO_ROOT / OUTPUT_ROOT / profile.name / split
    manifest = read(root / "manifest.json")
    texts = read(root / "combined_t_ws.json")
    documents = manifest["documents"]
    expected_keys = [keys[index] for index in expected_indices]
    if (manifest["model"] != profile.model
            or manifest["method"] != "KGW LeftHash (one previous token)"
            or (manifest["gamma"], manifest["delta"]) != (GAMMA, DELTA)
            or manifest.get("calibration") != REFIT
            or manifest["rng_backend"] != "cuda"
            or manifest["n_samples"] != len(expected_indices)
            or [doc["source_index"] for doc in documents] != expected_indices
            or [doc["document_key"] for doc in documents] != expected_keys
            or len(texts) != len(documents)
            or any(not isinstance(text, str) for text in texts)):
        raise ValueError(f"Incomplete or misaligned KGW corpus: {root}")
    salts = [doc["kgw_hash_key"] for doc in documents]
    if 0 in salts or len(set(salts)) != len(expected_keys):
        raise ValueError(f"Expected distinct nonzero KGW salts in {root}")
    return manifest, dict(zip(expected_indices, texts, strict=True))


def select_training_inputs(profile, n_samples, sharded=False):
    watermark_config = profile.watermark_config
    keys = read(REPO_ROOT / watermark_config["keys_file"])["k_ps"]
    if len(keys) != watermark_config["n_samples"] or len(set(keys)) != len(keys):
        raise ValueError("The canonical document keys are incomplete or duplicated")
    indices, _ = select_indices(len(keys), n_samples)
    if not sharded:
        all_indices, _ = select_indices(len(keys), N_SAMPLES)
        manifest, corpus = load_corpus(profile, str(N_SAMPLES), all_indices, keys)
    else:
        corpus, manifest = {}, None
        for start, end in shards(n_samples):
            expected = shard_indices(len(keys), start, end)
            part, rows = load_corpus(profile, f"shards/{start}-{end}", expected, keys)
            metadata = {k: v for k, v in part.items()
                        if k not in ("n_samples", "documents", "source_texts_sha256")}
            if manifest is None:
                manifest = dict(metadata, documents=[], n_samples=n_samples)
            if any(manifest[k] != v for k, v in metadata.items()):
                raise ValueError(f"KGW shard settings differ at {start}-{end}")
            manifest["documents"].extend(part["documents"])
            corpus.update(rows)
        if sorted(corpus) != indices:
            raise ValueError("KGW shard coverage mismatch")
    return keys, indices, manifest, [corpus[index] for index in indices]


def task_inputs(sample_type, indices, heldout_indices):
    if sample_type == "abstracts_only":
        return {}, None
    shared = REPO_ROOT / "data/prompts/shared"
    if sample_type == "abstracts_and_titles":
        data = load_jsonl_dataset(n_samples=HELDOUT_END)
        prompts = {"titles": [data[index]["title"] for index in indices]}
        for field in PROMPT_TYPES[sample_type][1:]:
            titles = read(shared / f"{field}.json")
            if len(titles) != HELDOUT_END:
                raise ValueError(f"{field}.json must align with the canonical corpus")
            prompts[field] = [titles[index] for index in indices]
        return prompts, [data[index]["title"] for index in heldout_indices]
    questions = read(shared / "questions.json")
    if len(questions) != HELDOUT_END:
        raise ValueError("questions.json must align with the canonical corpus")
    prompts = {
        field: [questions[index][column] or "" for index in indices]
        for column, field in enumerate(PROMPT_TYPES[sample_type])
    }
    return prompts, [questions[index][0] or "" for index in heldout_indices]


def evaluation_cases(result_root, sample_type, n_samples, config, phase="all"):
    for epoch in reversed(saved_epochs(config)):
        if phase != "all" and (epoch == config["epochs"]) != (phase == "final"):
            continue
        for prompt_type in PROMPT_TYPES[sample_type]:
            path = result_root + [prompt_type, str(n_samples), str(BATCH_SIZE), str(epoch)]
            yield epoch, prompt_type, path


def train_and_generate(profile, sample_type, n_samples, config, adapter, result_root,
                       sharded=False, phase="all"):
    if version("transformers") != "5.5.0":
        raise RuntimeError("Training and response generation require .venv-experiment")
    import unsloth  # Patch Transformers before importing it.
    from transformers import AutoTokenizer
    from src.util.finetune import finetune
    from src.util.llm import ask_batched

    keys, indices, corpus_manifest, training = select_training_inputs(profile, n_samples, sharded)
    heldout_indices = list(range(HELDOUT_START, HELDOUT_END))
    heldout_manifest, heldout_corpus = load_corpus(profile, "heldout", heldout_indices, keys)
    for field in ("model_revision", "vocab_size", "versions"):
        if corpus_manifest[field] != heldout_manifest[field]:
            raise ValueError(f"Training and held-out watermarks disagree on {field}")
    heldout = [heldout_corpus[index] for index in heldout_indices]
    prompts, heldout_prompts = task_inputs(sample_type, indices, heldout_indices)
    tokenizer = AutoTokenizer.from_pretrained(profile.model, revision=corpus_manifest["model_revision"])
    raw = sample_type == "abstracts_only"
    if raw:
        prompts = {"prefix_10": prefix_prompts(tokenizer, training, length=10)}
    else:
        chat = partial(format_chat, tokenizer, chat_template_kwargs=config.get("chat_template_kwargs", {}))
        field = PROMPT_TYPES[sample_type][0]
        training = [chat(instruction(sample_type, prompt), text)
                    for prompt, text in zip(prompts[field], training, strict=True)]
        heldout = [chat(instruction(sample_type, prompt), text)
                   for prompt, text in zip(heldout_prompts, heldout, strict=True)]
        prompts = {field: [chat(instruction(sample_type, prompt)) for prompt in values]
                   for field, values in prompts.items()}

    generation = read(REPO_ROOT / "data/generation_config.json") | config
    metadata = training_metadata_path(adapter)
    manifest = {
        "profile": profile.name, "sample_type": sample_type, "config": config,
        "model_revision": corpus_manifest["model_revision"], "source_indices": indices,
        "candidate_keys": [keys[index] for index in indices],
        "training_sha256": digest(training), "heldout_sha256": digest(heldout),
        "prompts_sha256": digest(prompts), "watermark": {"gamma": GAMMA, "delta": DELTA},
        "versions": {p: version(p) for p in ("unsloth", "unsloth-zoo", "transformers", "torch", "peft")},
    }
    with run_lock(adapter):
        guard_manifest(metadata, "run_manifest.json", manifest)
        complete = REPO_ROOT.joinpath(*metadata, "training_complete.json")
        if not complete.is_file():
            finetune(training, heldout, config, adapter, add_special_tokens=raw,
                     max_length=300 if raw else 512, resume=True)
            write_path_file_atomic(metadata, complete.name, {"epochs": config["epochs"]})

        selected = eval_indices(n_samples, 1000)
        for epoch, prompt_type, path in evaluation_cases(result_root, sample_type, n_samples, config, phase):
            epoch_adapter = adapter + [str(epoch)]
            if not REPO_ROOT.joinpath(*epoch_adapter, "lora_adapter", "adapter_config.json").is_file():
                raise FileNotFoundError(f"Missing adapter for epoch {epoch}: {'/'.join(epoch_adapter)}")
            guard_manifest(path, "eval_manifest.json", {
                "training": manifest, "generation": generation, "eval_indices": selected,
                "prompt_type": prompt_type, "epoch": epoch,
            })
            if not REPO_ROOT.joinpath(*path, "answers.json").is_file():
                print(f"Generating {len(selected)} {prompt_type} answers from epoch {epoch}", flush=True)
                ask_batched([prompts[prompt_type][i] for i in selected], generation, path,
                            epoch_adapter, add_special_tokens=raw)


def summarize_verification(counts, totals, keys, gamma, selected=None):
    import numpy as np

    n = len(keys)
    totals = np.asarray(totals)
    valid = totals > 0
    selected = list(range(n)) if selected is None else selected
    rows = np.arange(len(selected))
    correct = counts[rows, selected]
    above = (counts > correct[:, None]).sum(axis=1)
    tied = (counts == correct[:, None]).sum(axis=1)
    ranks = np.where(valid, above + 1, n + 1)
    score_scale = np.sqrt(np.maximum(totals, 1) * gamma * (1 - gamma))
    scores = (counts - gamma * totals[:, None]) / score_scale[:, None]
    order = np.argsort(-counts, axis=1, kind="stable")[:, :min(100, n)]
    top_scores = np.take_along_axis(scores, order, axis=1)
    top_tie = top_scores[:, 0] == top_scores[:, 1]
    percentiles = (50, 90, 99, 99.9)
    correct_z = scores[rows, selected]
    margin = top_scores[:, 0] - top_scores[:, 1]
    credit = np.clip(1 - above, 0, tied) / tied * valid
    def weighted_margin(weights):
        return float(np.average(margin, weights=weights)) if weights.sum() else None

    verification = {
        "top_k": order.shape[1], "closed_set": True, "n_candidates": n,
        # Preserve SourceTag's rank field while recording the tie-aware metrics separately.
        "correct_k_ps": [keys[i] for i in selected], "correct_ranks": ranks.tolist(),
        "correct_scores": correct_z.tolist(), "n_tied_at_correct": tied.tolist(),
        "top1_credit": credit.tolist(), "margin": margin.tolist(),
        "scored_bigrams": totals.tolist(),
        "top_k_p": np.asarray(keys)[order].tolist(), "top_scores": top_scores.tolist(),
        "score_mean": scores.mean(axis=1).tolist(), "score_std": scores.std(axis=1).tolist(),
        "score_min": scores.min(axis=1).tolist(), "score_max": scores.max(axis=1).tolist(),
        "score_percentiles": list(percentiles),
        "score_pct_vals": np.percentile(scores, percentiles, axis=1).T.tolist(),
    }
    summary = {
        "n_texts": len(selected), "n_candidates": n, "n_unscorable": int((~valid).sum()),
        "acc_at_1": float(credit.mean()),
        "acc_at_5": float((np.clip(5 - above, 0, tied) / tied * valid).mean()),
        "strict_greater_acc_at_1": float(((ranks == 1) & valid).mean()),
        "strict_greater_acc_at_5": float(((ranks <= 5) & valid).mean()),
        "top_score_tie_rate": float(top_tie[valid].mean()) if valid.any() else None,
        "mean_correct_z": float(correct_z[valid].mean()) if valid.any() else None,
        "n_correct_weight": float(credit.sum()),
        "n_incorrect_weight": float((valid - credit).sum()),
        "mean_margin": weighted_margin(valid),
        "mean_margin_correct": weighted_margin(credit),
        "mean_margin_incorrect": weighted_margin(valid - credit),
    }
    return verification, summary


def verify_responses(profile, sample_type, n_samples, config, adapter, result_root,
                     sharded=False, phase="all"):
    keys, indices, corpus_manifest, training = select_training_inputs(profile, n_samples, sharded)
    selected = eval_indices(n_samples, 1000)
    width = len(selected)
    if version("torch") != corpus_manifest["versions"]["torch"]:
        raise RuntimeError("KGW scoring must use the same Torch version as watermarking (.venv-kgw)")
    import torch
    from transformers import AutoTokenizer
    from src.util.kgw import count_green_bigrams, document_hash_key

    if not torch.cuda.is_available():
        raise RuntimeError("KGW verification requires the CUDA backend used for embedding")
    candidate_keys = [keys[index] for index in indices]
    salts = {doc["source_index"]: doc["kgw_hash_key"] for doc in corpus_manifest["documents"]}
    hash_keys = [salts[index] for index in indices]
    if hash_keys != [document_hash_key(key) for key in candidate_keys]:
        raise ValueError("KGW salts in the corpus manifest do not match the candidate keys")
    vocab_size = corpus_manifest["vocab_size"]
    gamma = int(vocab_size * GAMMA) / vocab_size
    summaries = []
    directory = REPO_ROOT.joinpath(*result_root, str(n_samples), str(BATCH_SIZE))
    with run_lock([str(directory), f".verify-{phase}"]):
        pending = []
        cases = list(evaluation_cases(result_root, sample_type, n_samples, config, phase))
        # Score the watermarked documents once per model/size, sharing permutations
        # with recitation. No prompts, adapters or post-training text in this row.
        if sample_type == "abstracts_only" and phase != "history":
            cases.append((0, "kgw_oracle", result_root + ["kgw_oracle", str(n_samples), str(BATCH_SIZE), "0"]))
        for epoch, prompt_type, path in cases:
            root = REPO_ROOT.joinpath(*path)
            if prompt_type == "kgw_oracle":
                answers = [training[i] for i in selected]
            else:
                answers = read(root / "answers.json")
                evaluation = read(root / "eval_manifest.json")
                if (len(answers) != width or any(not isinstance(text, str) for text in answers)
                        or evaluation["eval_indices"] != selected
                        or evaluation["training"]["model_revision"] != corpus_manifest["model_revision"]
                        or evaluation["training"]["source_indices"] != indices
                        or evaluation["training"]["candidate_keys"] != candidate_keys):
                    raise ValueError(f"Misaligned responses in {root}")
            guard_manifest(path, "verification_manifest.json", {
                "answers_sha256": digest(answers), "candidate_keys": candidate_keys,
                "model_revision": corpus_manifest["model_revision"], "effective_gamma": gamma,
                "torch": version("torch"), "rng_backend": "cuda",
                "detector": "KGW LeftHash, unique bigrams, uniform tie-breaking",
            })
            label = {"epoch": epoch, "prompt_type": prompt_type}
            if not ((root / "verification_closed.json").is_file()
                    and (root / "detector_summary.json").is_file()):
                pending.append((label, path, answers))

        tokenizer = AutoTokenizer.from_pretrained(profile.model, revision=corpus_manifest["model_revision"])
        if pending:
            # Share the expensive key/context permutations across checkpoints and prompt variants.
            texts = [text for _, _, answers in pending for text in answers]
            print(f"Scoring {len(texts)} answers against {n_samples} KGW keys", flush=True)
            start = perf_counter()
            tokens = tokenizer(texts, add_special_tokens=False, verbose=False)["input_ids"]
            cache = directory / ".counts" / digest([digest(texts), hash_keys, vocab_size, gamma,
                                                     corpus_manifest["versions"], corpus_manifest["model_revision"]])
            counts, totals = count_green_bigrams(tokens, hash_keys, vocab_size, GAMMA, "cuda", cache=cache)
            print(f"Shared verification finished in {perf_counter() - start:.1f} seconds", flush=True)
            for index, (label, path, _) in enumerate(pending):
                span = slice(index * width, (index + 1) * width)
                verification, summary = summarize_verification(counts[span], totals[span], candidate_keys,
                                                               gamma, selected)
                write_path_file_atomic(path, "verification_closed.json", verification)
                write_path_file_atomic(path, "detector_summary.json", summary)
            shutil.rmtree(cache, ignore_errors=True)
            del counts, tokens, pending

        diagnostics = None
        for epoch, prompt_type, path in cases:
            root = REPO_ROOT.joinpath(*path)
            if prompt_type == "kgw_oracle":
                write_path_file_atomic(path, "summary.json", read(root / "detector_summary.json"))
            elif not (root / "diagnostics.json").is_file() or not (root / "summary.json").is_file():
                if diagnostics is None:
                    data = load_jsonl_dataset(n_samples=HELDOUT_END)
                    diagnostics = GenerationDiagnostics(
                        tokenizer, [data[indices[i]]["abstract"] for i in selected],
                        [training[i] for i in selected], [candidate_keys[i] for i in selected])
                detail, wbr, metrics = diagnostics.evaluate(read(root / "answers.json"))
                summary = read(root / "detector_summary.json") | metrics
                write_path_file_atomic(path, "wbr.json", wbr)
                write_path_file_atomic(path, "diagnostics.json", detail)
                write_path_file_atomic(path, "summary.json", summary)
            summaries.append(dict(profile=profile.name, task=sample_type, epoch=epoch,
                                  prompt_type=prompt_type) | read(root / "summary.json"))

        filename = "history.csv" if phase == "history" else "summary.csv"
        temporary = directory / f".{filename}.tmp"
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
            writer.writeheader()
            writer.writerows(sorted(summaries, key=lambda row: (row["epoch"], row["prompt_type"])))
        temporary.replace(directory / filename)
        print(f"Saved {directory / filename}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train-generate", "verify"))
    parser.add_argument("--profile", choices=("qwen", "llama"), required=True)
    parser.add_argument("--array-index", type=int, default=os.environ.get("SLURM_ARRAY_TASK_ID"))
    parser.add_argument("--size", type=int, choices=QWEN_SIZES, help="Use independent KGW shards")
    parser.add_argument("--task", choices=SAMPLE_TYPES)
    parser.add_argument("--phase", choices=("all", "final", "history"), default="all")
    parser.add_argument("--dry-run", action="store_true", help="Resolve configuration without GPU/data access")
    args = parser.parse_args(argv)
    if args.size and args.task:
        sample_type, n_samples = args.task, args.size
    elif not args.size and not args.task and args.array_index in range(len(GRID)):
        sample_type, n_samples = GRID[args.array_index]
    else:
        parser.error("Require --size with --task or a legacy array index")
    profile = ExperimentProfile(args.profile)
    config = profile.train_config(sample_type)
    config.update(n_samples=n_samples, batch_size=BATCH_SIZE, save_resume_checkpoints=True,
                  preserve_eos=True, eos_fixed_generation=True, max_response_tokens=300)
    if args.profile == "llama":
        config["record_trainable_parameters"] = True
    adapter = ["lora_adapters", "kgw", profile.name, sample_type, str(n_samples), str(BATCH_SIZE)]
    result_root = ["results", "kgw", profile.name, f"experiment{SAMPLE_TYPES.index(sample_type) + 1}"]
    print(f"{args.stage}: {profile.name}, {sample_type}, N={n_samples}, "
          f"phase={args.phase}, results={'/'.join(result_root)}", flush=True)
    if not args.dry_run:
        run = train_and_generate if args.stage == "train-generate" else verify_responses
        run(profile, sample_type, n_samples, config, adapter, result_root, bool(args.size), args.phase)


if __name__ == "__main__":
    main()
