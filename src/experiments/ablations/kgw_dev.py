"""Held-out paired hyperparameter grids for KGW and Qwen Waterfall."""
import argparse
import csv
import fcntl
from itertools import product
from pathlib import Path

from src.experiments.ablations.llama_kgw_sampling import conditions, OFF
from src.experiments.ablations.qwen_kgw_oracle import run, STS_MODEL
from src.experiments.main.paper_jobs import sync
from src.util.filereader import REPO_ROOT, load_jsonl_dataset, write_path_file_atomic
from src.util.scalability_inputs import digest, read, select_indices

ROOT = Path("results/kgw_dev")
GRID = tuple(product((0.25, 0.5), range(1, 11)))


def development_inputs():
    # 0:64000 includes validation, 64000:65000 contains open negatives.
    source = load_jsonl_dataset(n_samples=65200)
    if len(source) != 65200:
        raise ValueError("Need the original seeded dataset through row 65199")
    seen_ids, seen_texts = set(), set()
    for i, row in enumerate(source):
        text = " ".join(row["abstract"].casefold().split())
        if i >= 65000 and (not text or row["id"] in seen_ids or text in seen_texts):
            raise ValueError(f"Missing or overlapping development abstract at {i}")
        seen_ids.add(row["id"])
        seen_texts.add(text)
    start = 65100
    indices = range(start, start + 100)
    # Pair Waterfall and KGW with canonical keys outside the full paper grid.
    keys = read(REPO_ROOT / "data/keys.json")["k_ps"]
    used = set(select_indices(64000, 50000)[0])
    free = [keys[i] for i in range(100, 63800) if i not in used]
    docs = [dict(source_index=i, arxiv_id=source[i]["id"], document_key=free[i-start]) for i in indices]
    return docs, [source[i]["abstract"] for i in indices]


def make_trials(mode, defaults=None):
    if mode == "qwen":
        pre, post = OFF, OFF
    else:
        pre, post = next(v for k, v in conditions(defaults).items() if k.startswith(mode + "_"))
    return [dict(gamma=g, delta=d, pre=pre, post=post) for g, d in GRID]


def waterfall(output, docs, texts):
    from sentence_transformers import SentenceTransformer
    from src.experiments.ablations.qwen_kappa_ablation import run_condition
    from src.util.watermark import STS_scorer_batch

    keys = [d["document_key"] for d in docs]
    ids = read(REPO_ROOT / "data/keys.json")["ids"][:100]
    encoder = SentenceTransformer(STS_MODEL, device="cuda")
    rows = []
    for kappa in (2, 3, 3.5, 4, 6, 8, 10, 12):
        path = output / f"kappa_{kappa}"
        summary = run_condition(kappa, temperature=1.0, top_p=1.0, top_k=0, token_length_limit=True,
                                development=(path, texts, ids, keys, docs[0]["source_index"]))
        marked = read(REPO_ROOT / path / "watermarked_texts.json")
        sims = STS_scorer_batch(texts, [[text] for text in marked], encoder)[:, 0].tolist()
        write_path_file_atomic(path.parts, "similarity.json", sims)
        rows.append(dict(summary, mean_semantic_similarity=sum(sims) / len(sims)))
    with (REPO_ROOT / output / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    from transformers import GenerationConfig

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["qwen", "waterfall", "A", "B", "C", "D"])
    parser.add_argument("--backup", required=True, type=Path)
    args = parser.parse_args()
    model = "qwen" if args.mode in ("qwen", "waterfall") else "llama"
    config = read(REPO_ROOT / f"data/t_ws/config_{model}.json")
    parent = read(REPO_ROOT / f"data/t_ws/kgw/{model}/1000/manifest.json")
    revision = parent["model_revision"]
    if not revision or config["watermark_model"] != parent["model"]:
        raise ValueError("Missing or incompatible model revision")
    defaults = None
    if model == "llama":
        defaults = GenerationConfig.from_pretrained(parent["model"], revision=revision)
    elif any(config[f"{k}_watermark"] != v for k, v in OFF.items()):
        raise ValueError("Qwen sampling changed")
    trials = make_trials(args.mode, defaults) if args.mode != "waterfall" else []
    docs, texts = development_inputs()
    seed = parent["generation_seed_base"]
    config = config | {"generation_seed": seed}
    for i, doc in enumerate(docs):
        doc["generation_seed"] = seed + i
    settings = dict(schema_version=1, mode=args.mode, model=parent["model"], model_revision=revision,
                    method="KGW LeftHash (one previous token)", sts_model=STS_MODEL,
                    documents=docs, source_texts_sha256=digest(texts), conditions=trials,
                    base_config=config, sampling_order="pre, KGW bias, post")
    output = ROOT / (f"llama_{args.mode}" if len(args.mode) == 1 else args.mode)
    root = REPO_ROOT / output
    root.mkdir(exist_ok=True, parents=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.mode == "waterfall":
            waterfall(output, docs, texts)
        else:
            print(f"{model}: {len(trials)} conditions × {len(docs)} abstracts → {output}", flush=True)
            run(output, config, texts, [d["document_key"] for d in docs], settings, trials=trials)
        print((root / "summary.csv").read_text(), flush=True)
        args.backup.mkdir(exist_ok=True, parents=True)
        if not sync([str(output)], args.backup):
            raise RuntimeError(f"Backup failed; results saved at {root}")


if __name__ == "__main__":
    main()
