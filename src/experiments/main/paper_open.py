"""Paired Waterfall open evaluation for Table 3, N=1000, epoch 100."""
import argparse
import csv
from functools import partial

from src.experiments.main.kgw_pipeline import task_inputs
from src.experiments.main.qwen_pipeline import format_chat, guard_manifest, instruction, run_lock, sha256
from src.util.experiment_profile import ExperimentProfile, PROMPT_TYPES, SAMPLE_TYPES
from src.util.filereader import (
    HELDOUT_START, HELDOUT_END, REPO_ROOT, load_open_keyspace_set, write_path_file_atomic,
)
from src.util.scalability_inputs import digest, read, select_indices


def negative_inputs(task):
    shared = REPO_ROOT / "data/prompts/shared"
    if task == "questions":
        pairs = read(shared / "questions_open.json")
        prompts = {field: [pair[i] for pair in pairs]
                   for i, field in enumerate(PROMPT_TYPES[task])}
    else:
        prompts = {"titles": load_open_keyspace_set(1000)["titles"]}
        for field in PROMPT_TYPES[task][1:]:
            prompts[field] = read(shared / f"{field}_open.json")
    for field, values in prompts.items():
        if len(values) != 1000 or not all(isinstance(x, str) and x.strip() for x in values):
            raise ValueError(f"Expected 1000 complete open prompts: {field}")
    return prompts


def adapter_root(model, task):
    return ["lora_adapters", "paper_open", model, task, "1000", "32"]


def run(model, task):
    profile = ExperimentProfile("llama_eosfix" if model == "llama" else model)
    profile.check_waterfall()
    import unsloth
    from transformers import AutoTokenizer
    from src.util.finetune import finetune
    from src.util.llm import ask_batched
    from src.util.watermark import init_watermarker, verify_watermarks_full, verify_watermarks_open_keyspace
    from src.util.open_metrics import evaluate_open_set

    keys = read(REPO_ROOT / "data/keys.json")
    indices, _ = select_indices(len(keys["k_ps"]), 1000)
    candidates = [keys["k_ps"][i] for i in indices]
    ids = {keys["ids"][i] for i in indices}
    if len(ids) != 1 or len(set(candidates)) != 1000:
        raise ValueError("Expected unique document keys and a constant Waterfall ID")
    wm_id = ids.pop()
    held = list(range(HELDOUT_START, HELDOUT_END))
    positive, validation = task_inputs(task, indices, held)
    negative = negative_inputs(task)
    config = profile.train_config(task)
    config.update(n_samples=1000, batch_size=32, preserve_eos=True, eos_fixed_generation=True,
                  max_response_tokens=300, save_resume_checkpoints=True)
    generation = read(REPO_ROOT / "data/generation_config.json") | config
    tokenizer = AutoTokenizer.from_pretrained(profile.model)
    chat = partial(format_chat, tokenizer, chat_template_kwargs=config.get("chat_template_kwargs", {}))
    adapter = adapter_root(model, task)
    checkpoint = adapter + ["100"]
    weights = REPO_ROOT.joinpath(*checkpoint, "lora_adapter/adapter_model.safetensors")
    output = ["results", "paper_open", model, task]
    with run_lock(adapter):
        origin = REPO_ROOT.joinpath(*adapter, "source.json")
        if not origin.exists() and not REPO_ROOT.joinpath(*adapter, "trained.json").exists():
            texts = read(REPO_ROOT / profile.corpus_dir / "combined_t_ws.json")
            if len(texts) != HELDOUT_END:
                raise ValueError("Incomplete Waterfall corpus for fallback training")
            def render(inputs, rows):
                return [chat(instruction(task, p), texts[i]) for p, i in zip(inputs, rows, strict=True)]
            train = render(positive[PROMPT_TYPES[task][0]], indices)
            evaluation = render(validation, held)
            guard_manifest(adapter, "fallback.json", dict(config=config, inputs=digest([train, evaluation])))
            finetune(train, evaluation, config, adapter, add_special_tokens=False, max_length=512, resume=True)
            write_path_file_atomic(adapter, "trained.json", {"epoch": 100})
        signature = sha256(weights)
        if not origin.exists():
            # Preserve the fallback's training diagnostics with its paired outputs.
            history = REPO_ROOT.joinpath("training_metadata", *adapter[1:], "loss_history.json")
            write_path_file_atomic(output, "loss_history.json", read(history))
        if origin.exists() and read(origin)["sha256"] != signature:
            raise ValueError("Staged adapter checksum mismatch")
        legacy = model == "llama"
        _, _, detector = init_watermarker(profile.watermark_config, load_model=False)
        common = dict(candidate_k_ps=candidates, legacy_fourier=legacy)
        rows = []
        for field in PROMPT_TYPES[task]:
            path = output + [field]
            root = REPO_ROOT.joinpath(*path)
            prompts = [[chat(instruction(task, prompt)) for prompt in group[field]]
                       for group in (positive, negative)]
            guard_manifest(path, "manifest.json", dict(
                adapter_sha256=signature, source=read(origin) if origin.exists() else "retrained",
                generation=generation, watermark=profile.watermark_config, legacy_fourier=legacy,
                candidate_keys=candidates, source_indices=indices, open_range=[64000, 65000],
                prompts_sha256=digest(prompts), epoch=100))
            for is_open, inputs in enumerate(prompts):
                name = "answers_open.json" if is_open else "answers.json"
                if not (root / name).is_file():
                    ask_batched(inputs, generation, path, checkpoint, save_file_name=name,
                                add_special_tokens=False, latency_key="ask_open" if is_open else "ask")
                answers = read(root / name)
                if len(answers) != 1000 or not all(isinstance(x, str) for x in answers):
                    raise ValueError(f"Invalid answers: {root / name}")
                guard_manifest(path, f"{name}.sha256.json", {"digest": digest(answers)})
                if is_open and not (root / "verification_open.json").exists():
                    verify_watermarks_open_keyspace(answers, wm_id, detector, path, **common)
                elif not is_open and not (root / "verification_closed.json").exists():
                    verify_watermarks_full(answers, wm_id, candidates, detector, path, **common)
            closed, opened = [read(root / f"verification_{s}.json") for s in ("closed", "open")]
            if closed["correct_k_ps"] != candidates or len(opened["top_scores"]) != 1000:
                raise ValueError(f"Verification alignment failure at {root}")
            archive = REPO_ROOT / "results" / profile.experiment_dir(task) / field / "1000/32/100/answers.json"
            matches = sum(a == b for a, b in zip(read(archive), read(root / "answers.json"), strict=True))
            for score in ("raw_maxq", "standardized_maxq"):
                metrics = evaluate_open_set(closed, opened, score_type=score)
                rows.append(dict(profile=model, task=task, prompt_type=field, epoch=100,
                                 n_candidates=1000, archive_matches=matches, **metrics))
            write_path_file_atomic(path, "summary.json", rows[-2:])
            print(field, rows[-2:], flush=True)
        tmp = REPO_ROOT.joinpath(*output, ".summary.csv.tmp")
        with tmp.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(tmp.with_name("summary.csv"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("llama", "qwen"))
    parser.add_argument("task", choices=SAMPLE_TYPES[1:])
    args = parser.parse_args()
    run(args.model, args.task)
