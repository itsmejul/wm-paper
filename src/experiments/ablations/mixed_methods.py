"""One Llama title adapter trained on a 50:50 Waterfall/KGW corpus.

Run `pack` in a full paper checkout to build the compact Waterfall input for
the deployment branch. In the standalone clone use submit_mixed_methods.sh
with the original checkout, calibrated refit checkout, and Horse workspace.
`report` regenerates both tables from the manifest and saved score matrices.

Interference deltas are mixed minus homogeneous (fractions). Intervals cover
document resampling conditional on this split and training run. Joint scores
are length-conditioned empirical tails used for ranking, not significance
tests. Only the registered candidates' methods are known during inference.
"""
import argparse
from functools import partial
from importlib.metadata import version
from pathlib import Path
import random

from src.data_creation.create_kgw_corpus import REFIT, GAMMA
from src.experiments.main.kgw_pipeline import load_corpus, select_training_inputs, task_inputs
from src.experiments.main.paper_jobs import Job, finished, worker
from src.experiments.main.qwen_pipeline import format_chat, guard_manifest, instruction, run_lock, sha256
from src.util.experiment_profile import ExperimentProfile, PROMPT_TYPES
from src.util.filereader import REPO_ROOT, load_jsonl_dataset, write_path_file_atomic
from src.util.scalability_inputs import digest, read, select_indices

MODULE = "src.experiments.ablations.mixed_methods"
TASK = "abstracts_and_titles"
FIELDS = PROMPT_TYPES[TASK]
PROFILE = ExperimentProfile("llama")
OUT = ["results", "mixed_methods"]
ROOT = REPO_ROOT.joinpath(*OUT)
ADAPTER = ["lora_adapters", "mixed_methods", TASK, "1000", "32"]
CHECKPOINT = ADAPTER + ["100"]
HELD = list(range(63800, 64000))
WF_FILE = "mixed_waterfall.json"
WF_SHA = "f092bc4bb53fc1dd0e40545c01d0d9e2e3c4e62aed57a13fa58cc636be41cba1"
PACK_SHA = "a295a42ddd12e3dd455129edf23098d07372e76f2e58a3e82af24496120d7c01"


def split(indices):
    rng = random.Random(42)
    return set(rng.sample(indices, 500)), set(rng.sample(HELD, 100))


def pack_waterfall(source, output):
    """Build the small deployment input from the archived homogeneous run."""
    path = source / "data/t_ws/llama/combined_t_ws.json"
    if sha256(path) != WF_SHA:
        raise ValueError("Unexpected Waterfall corpus")
    wf = read(path)
    indices = select_indices(64000, 1000)[0]
    train, validation = split(indices)
    keys = read(source / "data/keys.json")["k_ps"]
    hashes = {}
    for field in FIELDS:
        folder = source / "results/llama/experiment2" / field / "1000/32/100"
        if read(folder / "verification_closed.json")["correct_k_ps"] != [keys[i] for i in indices]:
            raise ValueError(f"Waterfall archive order mismatch: {field}")
        hashes[field] = digest(read(folder / "answers.json"))
    write_path_file_atomic([output], WF_FILE, dict(
        corpus_sha256=WF_SHA, answers=hashes, keys_sha256=digest(keys),
        texts={str(i): wf[i] for i in sorted(train | validation)}))
    if sha256(Path(output) / WF_FILE) != PACK_SHA:
        raise ValueError("Archived Waterfall responses, keys or split differ from the frozen run")


def calibration_indices(source, prompts):
    """First 1,000 distinct unseen titles after the hyperparameter-development block."""
    def norm(text):
        return " ".join(text.casefold().split())
    seen = {key: set() for key in ("id", "abstract", "title")}
    seen["title"].update(norm(t) for values in prompts.values() for t in values)
    selected = []
    for i, document in enumerate(source):
        values = {k: norm(document[k]) for k in seen}
        if i >= 65200 and all(v and v not in seen[k] for k, v in values.items()):
            selected.append(i)
            if len(selected) == 1000:
                return selected
        for key, value in values.items():
            seen[key].add(value)
    raise ValueError("Insufficient independent calibration documents")


def inputs():
    if not REFIT or (REFIT["mode"], REFIT["gamma"], REFIT["delta"]) != ("B", .25, 5):
        raise ValueError("Link the calibrated Llama B refit before running")
    keys, indices, kgw, targets = select_training_inputs(PROFILE, 1000, sharded=True)
    held_manifest, held = load_corpus(PROFILE, "heldout", HELD, keys)
    if any(held_manifest[k] != kgw[k] for k in ("versions", "model_revision", "vocab_size")):
        raise ValueError("Different KGW generation environments")
    docs = {d["source_index"]: d for d in kgw["documents"] + held_manifest["documents"]}
    source = load_jsonl_dataset(n_samples=67200)
    if any(source[i]["id"] != docs[i]["arxiv_id"] for i in indices + HELD):
        raise ValueError("KGW source document mismatch")
    if sha256(REPO_ROOT / WF_FILE) != PACK_SHA:
        raise ValueError("Unexpected Waterfall deployment input")
    wf = read(REPO_ROOT / WF_FILE)
    a, a_val = split(indices)
    if (wf["corpus_sha256"] != WF_SHA or wf["keys_sha256"] != digest(keys)
            or set(map(int, wf["texts"])) != a | a_val):
        raise ValueError("Waterfall source or split changed")
    registry = [keys[i] for i in indices]
    ids = read(REPO_ROOT / "data/keys.json")["ids"]
    if len({ids[i] for i in a | a_val}) != 1 or PROFILE.watermark_config["kappa"] != 6:
        raise ValueError("Expected constant Waterfall ID and kappa=6")
    families = ["waterfall" if i in a else "kgw" for i in indices]
    train = [wf["texts"][str(i)] if i in a else t for i, t in zip(indices, targets, strict=True)]
    validation = [wf["texts"][str(i)] if i in a_val else held[i] for i in HELD]
    prompts, titles = task_inputs(TASK, indices, HELD)
    cal = calibration_indices(source, prompts)
    config = PROFILE.train_config(TASK)
    config.update(n_samples=1000, batch_size=32, preserve_eos=True, eos_fixed_generation=True,
                  max_response_tokens=300, save_resume_checkpoints=True, record_trainable_parameters=True)
    generation = read(REPO_ROOT / "data/generation_config.json") | config
    if config["epochs"] != 100 or generation["do_sample"] or config["train_model"] != PROFILE.model:
        raise ValueError("Expected epoch 100, greedy Llama inference")
    homogeneous = {"waterfall": {}, "kgw": {}}
    training = None
    for field in FIELDS:
        folder = Path(field) / "1000/32/100"
        original = read(REPO_ROOT / "archive_waterfall" / folder / "answers.json")
        base = REPO_ROOT / "archive_kgw" / folder
        refit = read(base / "answers.json")
        evaluation = read(base / "eval_manifest.json")
        verification = read(base / "verification_manifest.json")
        if training is None:
            training = evaluation["training"]
        if (len(original) != 1000 or len(refit) != 1000 or digest(original) != wf["answers"][field]
                or verification["answers_sha256"] != digest(refit)
                or verification["candidate_keys"] != registry or evaluation["generation"] != generation
                or evaluation["training"] != training or training["config"] != config
                or training["model_revision"] != REFIT["model_revision"]
                or training["source_indices"] != indices or training["candidate_keys"] != registry
                or training["watermark"] != dict(gamma=.25, delta=5)
                or evaluation["eval_indices"] != list(range(1000))
                or evaluation["prompt_type"] != field or evaluation["epoch"] != 100):
            raise ValueError(f"Homogeneous archive mismatch: {field}")
        homogeneous["waterfall"][field] = [original[j] for j, i in enumerate(indices) if i in a]
        homogeneous["kgw"][field] = [refit[j] for j, i in enumerate(indices) if i not in a]
    prompts["calibration"] = [source[i]["title"] for i in cal]
    manifest = dict(split_seed=42, source_indices=indices, keys=registry, methods=families,
                    validation_indices=HELD, validation_waterfall=sorted(a_val), calibration_indices=cal,
                    prompts_sha256=digest(prompts), train_sha256=digest(train), heldout_sha256=digest(validation),
                    homogeneous_sha256=digest(homogeneous), generation=generation, kgw=REFIT,
                    kgw_versions=kgw["versions"], waterfall_id=ids[min(a)], waterfall=PROFILE.watermark_config,
                    waterfall_source=WF_SHA, fields=list(FIELDS), legacy_fourier=True,
                    kgw_salts=[docs[i]["kgw_hash_key"] for i in indices],
                    archive_prompts_sha256=training["prompts_sha256"], versions=training["versions"])
    return manifest, config, prompts, titles, train, validation, homogeneous


def generate(manifest, config, prompts, titles, train, validation):
    PROFILE.check_waterfall(modern_llama=True)
    if any(version(k) != v for k, v in manifest["versions"].items()):
        raise RuntimeError("Training environment differs from the homogeneous KGW run")
    import unsloth  # Patch Transformers before importing it.
    from transformers import AutoTokenizer
    from src.util.finetune import finetune
    from src.util.llm import ask_batched

    tokenizer = AutoTokenizer.from_pretrained(PROFILE.model, revision=REFIT["model_revision"])
    chat = partial(format_chat, tokenizer, chat_template_kwargs={})

    def render(names, answers):
        return [chat(instruction(TASK, t), a) for t, a in zip(names, answers, strict=True)]

    rendered = {field: [chat(instruction(TASK, name)) for name in prompts[field]] for field in FIELDS}
    if digest(rendered) != manifest["archive_prompts_sha256"]:
        raise ValueError("Rendered titles differ from the homogeneous KGW prompts")
    rendered["calibration"] = [chat(instruction(TASK, name)) for name in prompts["calibration"]]
    weights = REPO_ROOT.joinpath(*CHECKPOINT, "lora_adapter/adapter_model.safetensors")
    if not (ROOT / "trained.json").exists():
        finetune(render(prompts["titles"], train), render(titles, validation), config, ADAPTER,
                 add_special_tokens=False, max_length=512, resume=True)
    guard_manifest(OUT, "trained.json", {"epoch": 100, "sha256": sha256(weights)})
    for field, names in rendered.items():
        path = OUT + [field]
        if not (ROOT / field / "answers.json").exists():
            ask_batched(names, manifest["generation"], path, CHECKPOINT, add_special_tokens=False)
        answers = read(ROOT / field / "answers.json")
        if len(answers) != 1000 or not all(isinstance(t, str) for t in answers):
            raise ValueError(f"Incomplete generation: {field}")
        guard_manifest(path, "checksum.json", digest(answers))


def waterfall_scores(texts, keys, wm_id):
    import numpy as np
    from scipy.sparse import vstack
    from src.util.watermark import init_watermarker
    from src.util.fourier_scores import fourier_scores

    tokenizer, _, detector = init_watermarker(PROFILE.watermark_config, load_model=False)
    tokens = [np.asarray(tokenizer.encode(t, add_special_tokens=False), dtype=np.uint32) for t in texts]
    counts = vstack(detector.get_cumulative_token_count(
        [wm_id], tokens, detector.n_gram, return_dense=False, use_tqdm=True), format="csr")
    lengths = np.asarray(counts.sum(axis=1)).ravel().astype(np.int64)
    scores = np.empty((len(texts), len(keys)), dtype=np.float32)
    for start in range(0, len(texts), 128):
        span = slice(start, start + 128)
        dense = counts[span].toarray().astype(np.float32)
        dense /= np.maximum(1, dense.sum(axis=1, keepdims=True))
        q = fourier_scores(dense, detector.watermarking_fn, legacy=True)
        scores[span] = q[:, keys - 1]
    return scores, lengths


def kgw_scores(texts, keys, manifest):
    import numpy as np
    from transformers import AutoTokenizer
    from src.util.kgw import count_green_bigrams, document_hash_key

    if any(version(k) != v for k, v in manifest["kgw_versions"].items()):
        raise RuntimeError("KGW verification needs the embedding environment")
    tokenizer = AutoTokenizer.from_pretrained(PROFILE.model, revision=REFIT["model_revision"])
    tokens = tokenizer(texts, add_special_tokens=False, verbose=False)["input_ids"]
    salts = [document_hash_key(int(k)) for k in keys]
    if salts != [s for s, m in zip(manifest["kgw_salts"], manifest["methods"]) if m == "kgw"]:
        raise ValueError("KGW detector salts differ from the embedding manifest")
    vocab = REFIT["vocab_size"]
    cache = ROOT / ".counts" / digest([digest(tokens), salts, vocab, GAMMA, version("torch")])
    counts, totals = count_green_bigrams(tokens, salts, vocab, GAMMA, "cuda", cache=cache)
    lengths = np.asarray(totals)
    gamma = int(vocab * GAMMA) / vocab
    z = (counts - gamma * lengths[:, None]) / np.sqrt(np.maximum(1, lengths[:, None]) * gamma * (1-gamma))
    return z, lengths


def score(method, manifest, train, homogeneous):
    import numpy as np
    columns = np.flatnonzero(np.asarray(manifest["methods"]) == method)
    keys = np.asarray(manifest["keys"])[columns]
    texts = []
    for field in ("calibration", "oracle", *FIELDS):
        if field == "oracle":
            texts.extend(train)
        else:
            responses = read(ROOT / field / "answers.json")
            guard_manifest(OUT + [field], "checksum.json", digest(responses))
            texts.extend(responses)
    for field in FIELDS:
        texts.extend(homogeneous[method][field])
    path = ROOT / f"{method}.npz"
    guard_manifest(OUT, f"{method}_inputs.json", dict(texts_sha256=digest(texts), keys=keys.tolist(),
                   versions={p: version(p) for p in ("torch", "transformers", "waterfall")}))
    if path.exists():
        return
    print(f"Scoring {method}: {len(texts)} texts × {len(keys)} candidates", flush=True)
    if method == "waterfall":
        scores, lengths = waterfall_scores(texts, keys, manifest["waterfall_id"])
    else:
        scores, lengths = kgw_scores(texts, keys, manifest)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, scores=scores, lengths=lengths, columns=columns)
    tmp.replace(path)


def mixed_job():
    # One Slurm allocation, with separate Python processes for the two Torch versions.
    result = "/".join(OUT)
    verify = Job("mixed-kgw", MODULE, ("kgw",), tuple(
        f"{result}/{file}" for file in ("interference.csv", "joint.csv", "kgw.npz",
                                        "kgw_inputs.json", "credits.npz", "calibration.json")))
    return Job("mixed-waterfall", MODULE, ("waterfall",),
               (result, "/".join(CHECKPOINT + ["lora_adapter"]),
                "/".join(["training_metadata", *ADAPTER[1:]])),
               experiment=True, followups=(verify,))


def launch(destination):
    state = REPO_ROOT / "job_outputs/mixed"
    job = mixed_job()
    with run_lock(["job_outputs", "mixed"]):
        worker(job, state, destination)
        for stage in job.stages():
            if not finished(stage, state, destination):
                raise RuntimeError("Backup incomplete. Repeat submission to retry synchronization.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pack", "preflight", "waterfall", "kgw", "launch", "report"))
    parser.add_argument("--destination", type=Path)
    args = parser.parse_args()
    if args.stage == "pack":
        return pack_waterfall(REPO_ROOT, REPO_ROOT)
    if args.stage == "launch":
        if not args.destination or not args.destination.is_absolute():
            parser.error("Pass an absolute Horse destination")
        return launch(args.destination)
    if args.stage != "report":
        manifest, config, prompts, titles, train, validation, homogeneous = inputs()
        guard_manifest(OUT, "manifest.json", manifest)
        if args.stage == "preflight":
            print("Validated 500+500 training, 100+100 validation, 1000 calibration and both archives.")
            if args.destination and all(finished(s, REPO_ROOT / "job_outputs/mixed", args.destination)
                                        for s in mixed_job().stages()):
                print("Both stages completed and synchronized.")
                raise SystemExit(10)  # Submitter has no work to schedule.
            return
        if args.stage == "waterfall":
            generate(manifest, config, prompts, titles, train, validation)
        score(args.stage, manifest, train, homogeneous)
        if args.stage == "waterfall":
            return
    import numpy as np
    from src.util.mixed_attribution import evaluate
    manifest = read(ROOT / "manifest.json")
    calibration = evaluate(ROOT, np.asarray(manifest["methods"]), manifest["fields"])
    write_path_file_atomic(OUT, "calibration.json", calibration)
    for name in ("interference.csv", "joint.csv"):
        print((ROOT / name).read_text())


if __name__ == "__main__":
    main()
