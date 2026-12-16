"""Paraphrase Qwen abstracts with per-document KGW and score them directly."""

import argparse
import csv
import fcntl
import hashlib
import json
from importlib.metadata import version
from itertools import product
from pathlib import Path
from statistics import mean
from time import perf_counter

from src.util.filereader import REPO_ROOT, load_jsonl_dataset, write_path_file_atomic


BASE_CONFIG = Path("data/t_ws/config_qwen.json")
OUTPUT_ROOT = Path("results/_ablations/watermark/qwen_kgw_oracle")
CONDITIONS = tuple(product((0.25, 0.5), (2, 4, 6)))
STS_MODEL = "sentence-transformers/all-mpnet-base-v2"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_inputs(n_samples):
    config = read_json(REPO_ROOT / BASE_CONFIG)
    keys_file = config["keys_file"]
    keys = read_json(REPO_ROOT / keys_file)["k_ps"][:n_samples]
    source = load_jsonl_dataset(n_samples=n_samples)
    texts = [doc["abstract"] for doc in source]
    if len(texts) != n_samples or any(not text.strip() for text in texts):
        raise ValueError(f"Expected {n_samples} nonempty abstracts")
    if len(keys) != n_samples or len(set(keys)) != n_samples:
        raise ValueError(f"Expected {n_samples} unique document keys")
    documents = [
        {"source_index": index, "arxiv_id": doc["id"], "document_key": key}
        for index, (doc, key) in enumerate(zip(source, keys, strict=True))
    ]
    settings = {
        "schema_version": 1,
        "method": "KGW LeftHash (one previous token)",
        "detector": "Unique bigrams; score paraphrase only",
        "candidate_set": "One key for each tested abstract",
        "source_texts_sha256": hashlib.sha256(json.dumps(texts).encode()).hexdigest(),
        "base_config": str(BASE_CONFIG),
        "keys_file": keys_file,
        "model": config["watermark_model"],
        "paraphrasing": {
            name: config[name]
            for name in (
                "chat_template_kwargs", "generation_seed", "max_new_tokens_ratio_watermark",
                "temperature_watermark", "top_k_watermark", "top_p_watermark",
            )
        },
        "sts_model": STS_MODEL,
        "conditions": [{"gamma": gamma, "delta": delta} for gamma, delta in CONDITIONS],
        "documents": documents,
    }
    return config, texts, keys, settings


def complete_generation(path, records, texts, keys, hash_keys, tokenizer, model, config, gamma, delta):
    import torch
    from transformers import set_seed
    from tqdm.auto import tqdm

    from src.util.kgw import KGWLogitsProcessor
    from src.util.watermark import PRE_PARAPHRASED, PROMPT, paraphrase_max_new_tokens

    with torch.inference_mode():
        for index in tqdm(range(len(records), len(texts)), desc=f"KGW {gamma:g}/{delta}"):
            start = perf_counter()
            text = texts[index]
            prompt = tokenizer.apply_chat_template(
                [{"role": "system", "content": PROMPT}, {"role": "user", "content": text}],
                tokenize=False,
                add_generation_prompt=True,
                **config["chat_template_kwargs"],
            ) + PRE_PARAPHRASED
            max_tokens = paraphrase_max_new_tokens(text, prompt, tokenizer, config)
            inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
            processor = KGWLogitsProcessor(
                model.config.get_text_config().vocab_size, "cuda", hash_keys[index], gamma, delta
            )
            set_seed(config["generation_seed"] + index)
            output = model.generate(
                **inputs,
                do_sample=True,
                temperature=config["temperature_watermark"],
                top_p=config["top_p_watermark"],
                top_k=config["top_k_watermark"],
                num_beams=1,
                repetition_penalty=1.0,
                pad_token_id=tokenizer.eos_token_id,
                max_new_tokens=max_tokens,
                logits_processor=[processor],
            )
            continuation = output[0, inputs.input_ids.shape[1]:].tolist()
            paraphrase = tokenizer.decode(continuation, skip_special_tokens=True).strip()
            records.append({
                "document_key": keys[index],
                "text": paraphrase,
                "reached_token_limit": len(continuation) == max_tokens,
                "generation_seconds": perf_counter() - start,
            })
            if len(records) % 10 == 0 or len(records) == len(texts):
                write_path_file_atomic(path.parts, "generation.json", records)


def attribution_metrics(counts, total, gamma, valid=True):
    """Score a row ordered with the true key first. Average over tied ranks."""
    if not total or not valid:
        return {
            "acc_at_1": 0.0, "acc_at_5": 0.0, "top_score_tied": False,
            "correct_z": None, "best_wrong_z": None, "margin": None,
        }

    correct = counts[0]
    above = sum(count > correct for count in counts)
    tied = counts.count(correct)
    best, second = sorted(counts, reverse=True)[:2]
    scale = (total * gamma * (1 - gamma)) ** 0.5
    expected = total * gamma
    return {
        "acc_at_1": max(0, min(tied, 1 - above)) / tied,
        "acc_at_5": max(0, min(tied, 5 - above)) / tied,
        "top_score_tied": best == second,
        "correct_z": (correct - expected) / scale,
        "best_wrong_z": (max(counts[1:]) - expected) / scale,
        "margin": (best - second) / scale,
    }


def score_condition(path, records, texts, keys, hash_keys, tokenizer, vocab_size, sts_model, gamma, delta):
    from src.util.kgw import count_green_bigrams
    from src.util.watermark import STS_scorer_batch

    paraphrases = [record["text"] for record in records]
    write_path_file_atomic(path.parts, "watermarked_texts.json", paraphrases)

    print(f"Scoring {len(paraphrases)} paraphrases against {len(keys)} KGW keys ({gamma:g}/{delta})", flush=True)
    start = perf_counter()
    token_ids = tokenizer(paraphrases, add_special_tokens=False)["input_ids"]
    green_counts, totals = count_green_bigrams(token_ids, hash_keys, vocab_size, gamma, "cuda")
    effective_gamma = int(gamma * vocab_size) / vocab_size
    rows = []
    for index, (tokens, counts, total) in enumerate(zip(token_ids, green_counts.tolist(), totals, strict=True)):
        metrics = attribution_metrics(
            [counts[index], *counts[:index], *counts[index + 1:]],
            total,
            effective_gamma,
            valid=bool(paraphrases[index]),
        )
        source_length = len(tokenizer.encode(texts[index], add_special_tokens=False))
        rows.append({
            "document_key": keys[index],
            "scored_bigrams": total,
            "green_counts": counts,
            "normalized_length": len(tokens) / max(1, source_length),
            **metrics,
        })
    verification_seconds = perf_counter() - start
    similarities = STS_scorer_batch(texts, [[text] for text in paraphrases], sts_model)
    for row, similarity in zip(rows, similarities[:, 0].tolist(), strict=True):
        row["semantic_similarity"] = similarity

    write_path_file_atomic(path.parts, "verification.json", {
        "candidate_keys": keys,
        "effective_gamma": effective_gamma,
        "rank_policy": "Expected Acc@k under uniform tie-breaking; unscorable texts fail",
        "rows": rows,
    })
    valid = [row for row in rows if row["correct_z"] is not None]
    summary = {
        "gamma": gamma,
        "delta": delta,
        "n_texts": len(rows),
        "n_candidates": len(keys),
        "n_unscorable": len(rows) - len(valid),
        "n_reached_token_limit": sum(row["reached_token_limit"] for row in records),
        "acc_at_1": mean(row["acc_at_1"] for row in rows),
        "acc_at_5": mean(row["acc_at_5"] for row in rows),
        "top_score_tie_rate": mean(row["top_score_tied"] for row in valid) if valid else None,
        "mean_correct_z": mean(row["correct_z"] for row in valid) if valid else None,
        "mean_best_wrong_z": mean(row["best_wrong_z"] for row in valid) if valid else None,
        "mean_margin": mean(row["margin"] for row in valid) if valid else None,
        "mean_semantic_similarity": mean(row["semantic_similarity"] for row in rows),
        "mean_normalized_length": mean(row["normalized_length"] for row in rows),
        "generation_seconds": sum(record["generation_seconds"] for record in records),
        "verification_seconds": verification_seconds,
    }
    write_path_file_atomic(path.parts, "summary.json", summary)
    print(json.dumps(summary), flush=True)
    return summary


def run(output, config, texts, keys, settings):
    import torch
    from sentence_transformers import SentenceTransformer
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    from src.util.kgw import document_hash_key
    from src.util.watermark import PRE_PARAPHRASED, PROMPT

    root = REPO_ROOT / output
    manifest_path = root / "manifest.json"
    saved = read_json(manifest_path) if manifest_path.is_file() else None
    model_name = settings["model"]
    hash_keys = [document_hash_key(key) for key in keys]
    if 0 in hash_keys or len(set(hash_keys)) != len(keys):
        raise ValueError("KGW salts must be nonzero and unique")
    settings.update(
        kgw_hash_keys=hash_keys,
        prompt={"system": PROMPT, "assistant_prefix": PRE_PARAPHRASED},
        versions={name: version(name) for name in ("torch", "transformers", "sentence-transformers")},
        rng_backend="cuda",
    )
    if saved is None:
        if any(root.glob("gamma_*")):
            raise ValueError(f"Missing manifest for existing conditions in {root}")
        model_config = AutoConfig.from_pretrained(model_name)
        settings["model_revision"] = model_config._commit_hash
        settings["vocab_size"] = model_config.get_text_config().vocab_size
        write_path_file_atomic(output.parts, "manifest.json", settings)
    else:
        settings.update(model_revision=saved["model_revision"], vocab_size=saved["vocab_size"])
        if saved != settings:
            raise ValueError(f"Refusing to resume with different settings: {manifest_path}")

    tokenizer = model = sts_model = None
    summaries = []
    for gamma, delta in CONDITIONS:
        path = output / f"gamma_{gamma:g}_delta_{delta}"
        summary_path = REPO_ROOT / path / "summary.json"
        if summary_path.is_file():
            summaries.append(read_json(summary_path))
            continue
        if not torch.cuda.is_available():
            raise RuntimeError("The Qwen KGW oracle requires a CUDA GPU")
        if tokenizer is None:
            tokenizer = AutoTokenizer.from_pretrained(model_name, revision=settings["model_revision"])
        checkpoint = REPO_ROOT / path / "generation.json"
        records = read_json(checkpoint) if checkpoint.is_file() else []
        if len(records) > len(keys) or [record["document_key"] for record in records] != keys[:len(records)]:
            raise ValueError(f"Generation checkpoint is misaligned: {checkpoint}")
        if len(records) < len(keys):
            if model is None:
                model = AutoModelForCausalLM.from_pretrained(
                    model_name, revision=settings["model_revision"], dtype=torch.bfloat16
                ).to("cuda").eval()
            complete_generation(path, records, texts, keys, hash_keys, tokenizer, model, config, gamma, delta)
        if sts_model is None:
            sts_model = SentenceTransformer(STS_MODEL, device="cuda")
        summaries.append(score_condition(
            path, records, texts, keys, hash_keys, tokenizer, settings["vocab_size"],
            sts_model, gamma, delta,
        ))

    temporary_csv = root / ".summary.csv.tmp"
    with temporary_csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    temporary_csv.replace(root / "summary.csv")
    print(f"Saved {root / 'summary.csv'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-samples", type=int, choices=(100, 500), default=100)
    parser.add_argument("--dry-run", action="store_true", help="Validate inputs without loading models or writing files")
    args = parser.parse_args()
    output = OUTPUT_ROOT / str(args.n_samples)
    config, texts, keys, settings = load_inputs(args.n_samples)
    print(f"{settings['model']}: {len(texts)} abstracts × {len(CONDITIONS)} conditions → {output}", flush=True)
    if args.dry_run:
        print(json.dumps({key: value for key, value in settings.items() if key != "documents"}, indent=2))
        return
    root = REPO_ROOT / output
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(output, config, texts, keys, settings)


if __name__ == "__main__":
    main()
