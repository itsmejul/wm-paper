"""Generate KGW paraphrases for a canonical subset or an independent sampling shard."""

import argparse
import fcntl
import json
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from src.util.filereader import (
    HELDOUT_END, HELDOUT_START, REPO_ROOT, load_jsonl_dataset, write_path_file_atomic,
)
from src.util.scalability_inputs import digest, read, select_indices


N_SAMPLES = 1000
SELECTION = REPO_ROOT / "llama_refit.json"
REFIT = read(SELECTION) if SELECTION.exists() else None
GAMMA = REFIT["gamma"] if REFIT else 0.5
DELTA = REFIT["delta"] if REFIT else 6.0
CHECKPOINT_EVERY = 10
OUTPUT_ROOT = Path("data/t_ws/kgw")


def shards(n):
    """Non-overlapping ranges in seed-48 draw order, with paper-size boundaries."""
    start = 0
    for end in (100, 500, *range(1000, 50001, 1000)):
        if end > n:
            break
        yield start, end
        start = end
    if start != n:
        raise ValueError(f"Unsupported shard boundary {n}")


def shard_indices(total, start, end):
    indices, _ = select_indices(total, end)
    previous = set(select_indices(total, start)[0]) if start else set()
    return [i for i in indices if i not in previous]


def load_inputs(profile, held_out=False, shard=None):
    config_path = Path(f"data/t_ws/config_{profile}.json")
    config = read(REPO_ROOT / config_path)
    if not config["do_sample_watermark"] or config["num_return_sequences"] != 1:
        raise ValueError(f"{config_path} must specify single-output sampling")
    keys = read(REPO_ROOT / config["keys_file"])["k_ps"]
    if len(keys) != config["n_samples"] or len(set(keys)) != len(keys):
        raise ValueError("Expected one unique document key per row in the canonical corpus")
    if held_out:
        indices = list(range(HELDOUT_START, HELDOUT_END))
    elif shard:
        indices = shard_indices(len(keys), *shard)
    else:
        indices, _ = select_indices(len(keys), N_SAMPLES)
    source = load_jsonl_dataset(n_samples=indices[-1] + 1)
    if len(source) <= indices[-1]:
        raise ValueError("Dataset is shorter than the canonical SourceTag subset")
    texts = [source[index]["abstract"] for index in indices]
    if any(not text.strip() for text in texts):
        raise ValueError("The SourceTag subset contains an empty source abstract")

    # Waterfall resets the per-text sampling index for each corpus batch.
    # The original Llama config did not specify a sampling seed.
    seed = config.get("generation_seed")
    if seed is None:
        seed = read(REPO_ROOT / "data/t_ws/config_qwen.json")["generation_seed"]
    documents = [
        {
            "source_index": index,
            "arxiv_id": source[index]["id"],
            "document_key": keys[index],
            "generation_seed": seed + index % config["batch_size"],
        }
        for index in indices
    ]
    manifest = {
        "schema_version": 1,
        "method": "KGW LeftHash (one previous token)",
        "gamma": GAMMA,
        "delta": DELTA,
        "model": config["watermark_model"],
        "waterfall_config_file": str(config_path),
        "waterfall_config": config,
        "length_policy": (
            "ceil(source tokens × configured ratio)"
            if config.get("max_new_tokens_ratio_watermark") is not None
            else "int(1.5 × rendered prompt characters)"
        ),
        "sampling_order": "temperature, top-k, top-p, then KGW bias",
        "generation_seed_base": seed,
        "generation_seed_policy": "base + source_index % canonical_batch_size",
        "subset_seed": 48,
        "n_samples": len(texts),
        "source_texts_sha256": digest(texts),
        "documents": documents,
    }
    if held_out:
        manifest["subset_seed"] = None
    if REFIT:
        if profile != "llama" or REFIT["model"] != manifest["model"] or seed != REFIT["seed"]:
            raise ValueError("Incompatible Llama calibration")
        manifest.update(model_revision=REFIT["model_revision"], vocab_size=REFIT["vocab_size"],
                        sampling_order="pre_sampling, KGW bias, post_sampling",
                        pre_sampling=REFIT["pre"], post_sampling=REFIT["post"], calibration=REFIT)
        config = config | {f"{k}_watermark": v for k, v in REFIT["pre"].items()}
        return config, texts, manifest
    if held_out or shard:
        # Even a partially generated parent already pins the model. Never wait
        # for unrelated documents or write to the original job's checkpoint.
        parent = REPO_ROOT / OUTPUT_ROOT / profile / str(N_SAMPLES) / "manifest.json"
        if parent.is_file():
            saved = read(parent)
            if saved["model"] != manifest["model"]:
                raise ValueError(f"Different parent model: {parent}")
            manifest.update(model_revision=saved["model_revision"], vocab_size=saved["vocab_size"])
    return config, texts, manifest


def reusable_records(parent, manifest):
    if not (parent / "generation.json").is_file():
        return {}
    saved = read(parent / "manifest.json")
    for field in manifest.keys() - {"documents", "source_texts_sha256", "n_samples"}:
        if saved[field] != manifest[field]:
            raise ValueError(f"Incompatible {field} in {parent}")
    documents = saved["documents"]
    originals = load_jsonl_dataset(n_samples=HELDOUT_END)
    if digest([originals[d["source_index"]]["abstract"] for d in documents]) != saved["source_texts_sha256"]:
        raise ValueError(f"Source documents changed since {parent}")
    expected = {d["document_key"]: d for d in manifest["documents"]}
    cached = {}
    for i, record in enumerate(read(parent / "generation.json")):
        key = record["document_key"]
        if key in expected:
            if documents[i] != expected[key] or not isinstance(record["text"], str):
                raise ValueError(f"Misaligned checkpoint at {parent}, record {i}")
            cached[key] = record
    return cached


def generate_corpus(output, config, texts, manifest, reuse=None):
    import torch
    from tqdm.auto import tqdm
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    from src.util.kgw import document_hash_key, paraphrase_kgw
    from src.util.watermark import PRE_PARAPHRASED, PROMPT

    root = REPO_ROOT / output
    manifest_path = root / "manifest.json"
    checkpoint_path = root / "generation.json"
    corpus_path = root / "combined_t_ws.json"
    documents = manifest["documents"]
    for doc in documents:
        doc["kgw_hash_key"] = document_hash_key(doc["document_key"])
    salts = {doc["kgw_hash_key"] for doc in documents}
    if 0 in salts or len(salts) != len(documents):
        raise ValueError("Expected distinct nonzero KGW salts")
    manifest.update(
        prompt={"system": PROMPT, "assistant_prefix": PRE_PARAPHRASED},
        versions={name: version(name) for name in ("torch", "transformers")},
        rng_backend="cuda",
    )
    model_name = manifest["model"]
    if manifest_path.is_file():
        saved = read(manifest_path)
        manifest.setdefault("model_revision", saved["model_revision"])
        manifest.setdefault("vocab_size", saved["vocab_size"])
        if saved != manifest:
            raise ValueError(f"Refusing to resume with different settings: {manifest_path}")
    else:
        if checkpoint_path.exists() or corpus_path.exists():
            raise ValueError(f"Missing manifest for existing output: {root}")
        if "model_revision" not in manifest:
            model_config = AutoConfig.from_pretrained(model_name)
            manifest["model_revision"] = model_config._commit_hash
            manifest["vocab_size"] = model_config.get_text_config().vocab_size
        write_path_file_atomic(output.parts, "manifest.json", manifest)

    records = read(checkpoint_path) if checkpoint_path.is_file() else []
    if len(records) > len(texts) or (
        [record["document_key"] for record in records]
        != [doc["document_key"] for doc in documents[:len(records)]]
    ):
        raise ValueError(f"Generation checkpoint is misaligned: {checkpoint_path}")
    if corpus_path.exists() and len(records) != len(texts):
        raise ValueError(f"Combined corpus exists without a complete checkpoint: {corpus_path}")

    cached = reusable_records(reuse, manifest) if reuse and len(records) < len(texts) else {}
    remaining = documents[len(records):]
    if any(doc["document_key"] not in cached for doc in remaining):
        if not torch.cuda.is_available():
            raise RuntimeError("KGW corpus generation requires a CUDA GPU")
        revision = manifest["model_revision"]
        tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
        model = AutoModelForCausalLM.from_pretrained(
            model_name, revision=revision, dtype=torch.bfloat16
        ).to("cuda").eval()
    for index in tqdm(range(len(records), len(texts)), desc=f"KGW {model_name}"):
        start = perf_counter()
        doc = documents[index]
        if doc["document_key"] in cached:
            records.append(cached[doc["document_key"]])
        else:
            paraphrase, reached_limit = paraphrase_kgw(
                texts[index], tokenizer, model, config, doc["kgw_hash_key"], GAMMA, DELTA,
                doc["generation_seed"], filter_before_watermark=True,
                post_sampling=manifest.get("post_sampling"),
            )
            records.append({
                "document_key": doc["document_key"],
                "text": paraphrase,
                "reached_token_limit": reached_limit,
                "generation_seconds": perf_counter() - start,
            })
        if len(records) % CHECKPOINT_EVERY == 0 or len(records) == len(texts):
            write_path_file_atomic(output.parts, "generation.json", records)

    write_path_file_atomic(output.parts, corpus_path.name, [record["text"] for record in records])
    hit_limit = sum(record["reached_token_limit"] for record in records)
    print(f"Saved {len(records)} KGW paraphrases to {corpus_path}; {hit_limit} hit the token limit")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("qwen", "llama"), required=True)
    parser.add_argument("--held-out", action="store_true", help="Watermark the 200 held-out validation abstracts")
    parser.add_argument("--shard", nargs=2, type=int, metavar=("START", "END"))
    parser.add_argument("--dry-run", action="store_true", help="Validate and print the run settings")
    args = parser.parse_args()
    output = OUTPUT_ROOT / args.profile / ("heldout" if args.held_out else str(N_SAMPLES))
    reuse = None
    if args.shard:
        start, end = args.shard
        if args.held_out or (start, end) not in shards(50000):
            parser.error("Use one canonical shard or --held-out")
        if end <= N_SAMPLES and not REFIT:
            reuse = REPO_ROOT / output
        output = OUTPUT_ROOT / args.profile / "shards" / f"{start}-{end}"
    config, texts, manifest = load_inputs(args.profile, held_out=args.held_out, shard=args.shard)
    print(f"{manifest['model']}: {len(texts)} abstracts, KGW gamma={GAMMA:g}, delta={DELTA:g} → {output}")
    if args.dry_run:
        print(json.dumps({key: value for key, value in manifest.items() if key != "documents"}, indent=2))
        return
    root = REPO_ROOT / output
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        generate_corpus(output, config, texts, manifest, reuse)


if __name__ == "__main__":
    main()
