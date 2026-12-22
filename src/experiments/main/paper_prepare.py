"""Login-node preflight: stage exact Waterfall checkpoints before their workspace expires."""
import os
from pathlib import Path
import shutil
import subprocess

from src.experiments.main.paper_open import adapter_root, negative_inputs
from src.experiments.main.qwen_pipeline import sha256
from src.util.experiment_profile import ExperimentProfile, PROMPT_TYPES, SAMPLE_TYPES
from src.util.filereader import REPO_ROOT, write_path_file_atomic
from src.util.scalability_inputs import read


def materialize(paths, roots=()):
    missing = [p for p in paths if not Path(p).is_file()]
    if missing:
        subprocess.run(["git", "sparse-checkout", "add", *("/" + p for p in missing)], check=True,
                       env=dict(os.environ, GIT_LFS_SKIP_SMUDGE="1"))
    pointers = []
    for path in paths:
        with open(path, "rb") as stream:
            header = stream.read(50)
        if not header:
            raise ValueError(f"Empty input: {path}")
        if header.startswith(b"version https://git-lfs"):
            expected = Path(path).read_text().split("oid sha256:")[1].splitlines()[0]
            for root in roots:
                source = root / path
                if source.is_file() and sha256(source) == expected:
                    tmp = Path(path).with_suffix(".copy")
                    shutil.copyfile(source, tmp)
                    tmp.replace(path)
                    break
            else:
                pointers.append(path)
    if pointers:
        subprocess.run(["git", "lfs", "pull", "--include=" + ",".join(pointers), "--exclude="], check=True)
        for path in pointers:
            with open(path, "rb") as stream:
                if stream.read(50).startswith(b"version https://git-lfs"):
                    raise RuntimeError(f"Unmaterialized LFS file: {path}")


def stage(model, task, roots):
    profile = ExperimentProfile("llama_eosfix" if model == "llama" else model)
    relative = Path(*profile.adapter_root(task)) / "1000/32/100/lora_adapter"
    target = adapter_root(model, task)
    base = REPO_ROOT.joinpath(*target)
    if (base / "source.json").exists() or (base / "trained.json").exists():
        weights = base / "100/lora_adapter/adapter_model.safetensors"
        if not weights.is_file() or not weights.with_name("adapter_config.json").is_file():
            raise FileNotFoundError(f"Incomplete previously staged checkpoint: {weights}")
        return True
    if (base / "fallback.json").exists():
        return False
    for root in roots:
        source = root / relative
        weights = source / "adapter_model.safetensors"
        if not weights.is_file() or not (source / "adapter_config.json").is_file():
            continue
        config = read(source / "adapter_config.json")
        model_id = config.get("base_model_name_or_path", "").lower()
        if model not in model_id or config.get("r") != 16:
            print(f"Skipping incompatible adapter {source}")
            continue
        staged = base / "100/lora_adapter"
        staged.mkdir(parents=True, exist_ok=True)
        for filename in ("adapter_model.safetensors", "adapter_config.json"):
            shutil.copy2(source / filename, staged / filename)
        checksum = sha256(weights)
        if sha256(staged / weights.name) != checksum:
            raise IOError(f"Checkpoint copy failed: {weights}")
        write_path_file_atomic(target, "source.json", {"source": str(source), "sha256": checksum})
        print(f"Staged {source}")
        return True
    return False


def main():
    old = Path(os.environ.get("WATERFALL_ROOT", f"/data/cat/ws/{os.environ['USER']}-cllm"))
    roots = [REPO_ROOT, old, *sorted(p.parent for pattern in ("*/lora_adapters", "*/*/lora_adapters")
                                    for p in old.glob(pattern))]
    inputs = ["data/seeded_dataset.jsonl", "data/keys.json", "data/generation_config.json",
              "data/experiment_config_qwen.json", "data/t_ws/config_llama.json", "data/t_ws/config_qwen.json"]
    inputs.extend(f"lora_adapters/configs/{task}.json" for task in SAMPLE_TYPES)
    inputs.extend(f"data/prompts/shared/{field}{suffix}.json"
                  for field in ("titles_1", "titles_2", "titles_3", "questions") for suffix in ("", "_open"))
    inputs.extend(f"results/{model}/experiment{i}/{field}/1000/32/100/answers.json"
                  for model in ("qwen", "llama") for i, task in enumerate(SAMPLE_TYPES[1:], 2)
                  for field in PROMPT_TYPES[task])
    materialize(inputs, roots)
    for task in SAMPLE_TYPES[1:]:
        negative_inputs(task)
    for model in ("llama", "qwen"):
        for task in SAMPLE_TYPES[1:]:
            if not stage(model, task, roots):
                print(f"No staged {model}/{task} adapter; enabling paired Waterfall retraining.")
                materialize([f"data/t_ws/{model}/combined_t_ws.json"], roots)


if __name__ == "__main__":
    main()
