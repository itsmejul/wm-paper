#!/usr/bin/env bash
# Use a fresh standalone clone per frozen calibration.
set -Eeuo pipefail
cd "$(dirname "$0")/../.."
base=$(realpath "${1:?Original paper checkout}")
grid=$(realpath "${2:?Development grid checkout}")/results/kgw_dev/llama_B
backup=${3:?Horse workspace}
gamma=${4:?Specify 0.25 or 0.5}
delta=${5:?Specify delta 1 through 10}
[[ "$backup" = /* && ! -L data && ! -L data/t_ws && ! -L data/t_ws/kgw ]] || exit 1
export KGW_VENV_DIR="$base/.venv-kgw" EXPERIMENT_VENV_DIR="$base/.venv-experiment"
unset PAPER_SETUP_JOB HOREKA_PARTITION
[[ -x "$KGW_VENV_DIR/bin/python" && -x "$EXPERIMENT_VENV_DIR/bin/python" ]] || exit 1
mkdir -p job_outputs data/t_ws lora_adapters
exec 9>job_outputs/submit.lock
flock -n 9
for item in .cache data/{keys.json,seeded_dataset.jsonl,generation_config.json,prompts} \
    data/t_ws/config_{llama,qwen}.json lora_adapters/configs; do
    [[ -e "$base/$item" ]] || { echo "Missing $base/$item"; exit 1; }
    if [[ ! -e "$item" ]]; then ln -s "$base/$item" "$item"; fi
    [[ "$item" -ef "$base/$item" ]] || exit 1
done
if ! type module >/dev/null 2>&1; then source /etc/profile; fi
module purge
module load release/24.04 GCCcore/13.3.0 Python/3.12.3
python - "$grid" "$gamma" "$delta" <<'PY'
import csv, json, sys
from pathlib import Path
from src.util.scalability_inputs import read, digest
from src.util.filereader import write_path_file_atomic

grid = Path(sys.argv[1])
dev = read(grid / "manifest.json")
pair = float(sys.argv[2]), int(sys.argv[3])
rows = list(csv.DictReader((grid / "summary.csv").open()))
if dev["mode"] != "B" or { (float(r["gamma"]), int(r["delta"])) for r in rows if int(r["n_texts"]) == 100 } != {
        (g,d) for g in (0.25,0.5) for d in range(1,11)}:
    raise ValueError("Expected the completed held-out B grid")
if [r["source_index"] for r in dev["documents"]] != list(range(65100,65200)):
    raise ValueError("Unexpected development samples")
choice, = [r for r in dev["conditions"] if (r["gamma"], r["delta"]) == pair]
if choice["pre"] != dict(temperature=1.,top_k=0,top_p=.9) or choice["post"] != dict(temperature=.6,top_k=50,top_p=.9):
    raise ValueError("Unexpected B filters")
selection = dict(choice, model=dev["model"], model_revision=dev["model_revision"],
                 vocab_size=dev["vocab_size"], seed=dev["base_config"]["generation_seed"],
                 mode="B", grid_digest=digest(dev))
path = Path("llama_refit.json")
if path.exists():
    if read(path) != selection:
        raise ValueError("Frozen selection differs. Use another fresh refit clone.")
elif any(Path(p).exists() for p in ("results/kgw", "data/t_ws/kgw", "lora_adapters/kgw")):
    raise ValueError("Refusing to mix existing KGW outputs")
else:
    write_path_file_atomic([], path.name, selection)
print(json.dumps(selection))
PY
tag="B-g${gamma}-d${delta}-$(git rev-parse --short=10 HEAD)"
state="$PWD/job_outputs/$tag"
dest="$backup/$tag"
mkdir -p "$state" "$dest"
cp llama_refit.json "$dest/"
echo "Horse: $dest"
python -m src.experiments.main.paper_jobs --max-size 1000 --state "$state" --destination "$dest"
