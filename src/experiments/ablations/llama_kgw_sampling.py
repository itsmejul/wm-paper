"""Paired Llama KGW sampling diagnostic on the paper's first 100 documents."""
import argparse
import csv
import fcntl
from copy import deepcopy
from pathlib import Path
from statistics import mean

from src.data_creation.create_kgw_corpus import GAMMA, OUTPUT_ROOT, generate_corpus, load_inputs
from src.experiments.main.kgw_pipeline import summarize_verification
from src.experiments.main.paper_jobs import sync
from src.util.filereader import REPO_ROOT, write_path_file_atomic
from src.util.scalability_inputs import digest, read

OUTPUT = Path("results/llama_kgw_sampling")
OFF = dict(temperature=1.0, top_k=0, top_p=1.0)
PAPER = dict(temperature=0.5, top_k=50, top_p=0.9)


def conditions(defaults):
    # B reconstructs the old wrapper with this checkpoint's defaults. The
    # original Waterfall run did not archive its resolved generation config.
    native = {k: getattr(defaults, k, None) for k in OFF}
    fallback = OFF | {"top_k": 50}
    native = {k: fallback[k] if v is None else v for k, v in native.items()}
    return {
        "A_current": (PAPER, OFF),
        "B_reconstruction": (OFF | {"top_p": 0.9}, native),
        "C_bias_first": (OFF, PAPER),
        "D_unfiltered": (OFF, OFF),
    }


def run(root):
    from sentence_transformers import SentenceTransformer
    from transformers import AutoTokenizer, GenerationConfig
    from src.util.kgw import count_green_bigrams

    parent = REPO_ROOT / OUTPUT_ROOT / "llama/1000"
    if not (parent / "generation.json").is_file():
        raise FileNotFoundError(f"Expected original KGW checkpoint in {parent}")
    config, originals, base = load_inputs("llama", shard=(0, 100))
    if any(config[f"{k}_watermark"] != v for k, v in PAPER.items()):
        raise ValueError("Unexpected baseline sampling parameters")
    revision = base["model_revision"]
    defaults = GenerationConfig.from_pretrained(base["model"], revision=revision)
    arms = conditions(defaults)
    print("Pre/post KGW filters:", arms, flush=True)
    records = {}
    for arm, (pre, post) in arms.items():
        manifest = deepcopy(base)
        reuse = parent if arm == "A_current" else None
        if not reuse:
            manifest.update(sampling_order="pre_sampling, KGW bias, post_sampling",
                            pre_sampling=pre, post_sampling=post)
        settings = config | {f"{k}_watermark": v for k, v in pre.items()}
        print(f"Preparing {arm}", flush=True)
        generate_corpus(OUTPUT / arm, settings, originals, manifest, reuse)
        records[arm] = read(root / arm / "generation.json")

    keys = [doc["document_key"] for doc in manifest["documents"]]
    salts = [doc["kgw_hash_key"] for doc in manifest["documents"]]
    tokenizer = AutoTokenizer.from_pretrained(base["model"], revision=revision)
    texts = [r["text"] for batch in records.values() for r in batch]
    tokens = tokenizer(texts, add_special_tokens=False, verbose=False)["input_ids"]
    source_tokens = tokenizer(originals, add_special_tokens=False, verbose=False)["input_ids"]
    cache = root / ".counts" / digest([tokens, salts, GAMMA, base["vocab_size"]])
    counts, totals = count_green_bigrams(tokens, salts, base["vocab_size"], GAMMA, "cuda", cache=cache)
    encoder = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device="cuda")
    embeddings = encoder.encode(originals + texts, normalize_embeddings=True, convert_to_numpy=True)
    rows = []
    n = len(keys)
    for i, (arm, batch) in enumerate(records.items()):
        span = slice(i * n, (i + 1) * n)
        detail, summary = summarize_verification(counts[span], totals[span], keys, GAMMA)
        similarities = (embeddings[:n] * embeddings[n:][span]).sum(axis=1).tolist()
        lengths = [len(t) for t in tokens[span]]
        ratios = [length / len(src) for length, src in zip(lengths, source_tokens, strict=True)]
        write_path_file_atomic((OUTPUT / arm).parts, "verification.json",
                               dict(detail, sem_sim=similarities, length=lengths, norm_len=ratios))
        rows.append(dict(arm=arm, **summary, mean_sem_sim=mean(similarities),
                         mean_tokens=mean(lengths), mean_norm_len=mean(ratios),
                         limit_rate=mean(int(r["reached_token_limit"]) for r in batch)))
    write_path_file_atomic(OUTPUT.parts, "sampling.json",
                           dict(pre_post=arms, checkpoint_defaults=defaults.to_dict(), revision=revision))
    tmp = root / ".summary.tmp"
    with tmp.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(root / "summary.csv")
    print((root / "summary.csv").read_text(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backup", required=True, type=Path)
    args = parser.parse_args()
    root = REPO_ROOT / OUTPUT
    root.mkdir(exist_ok=True, parents=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(root)
        args.backup.mkdir(exist_ok=True, parents=True)
        if not sync([str(OUTPUT)], args.backup):
            raise RuntimeError(f"Backup failed; results saved at {root}")


if __name__ == "__main__":
    main()
