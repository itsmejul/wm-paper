#!/usr/bin/env bash
set -Eeuo pipefail
base=$(realpath "${1:?Pass the original Capella checkout}")
backup=${2:?Pass the Horse workspace}
cd "$(dirname "$0")"
export RUN_VENV_DIR="$base/.venv-kgw"
[[ "$backup" = /* && -x "$RUN_VENV_DIR/bin/python" && -d "$base/.cache" ]] || {
    echo "Check the backup path, .venv-kgw and .cache" >&2
    exit 1
}
for f in data/t_ws/kgw/llama/1000/{manifest,generation}.json data/t_ws/config_{llama,qwen}.json data/keys.json data/seeded_dataset.jsonl; do
    [[ -s "$base/$f" ]] || { echo "Missing $base/$f" >&2; exit 1; }
done
for item in data .cache; do
    if [[ ! -e "$item" ]]; then ln -s "$base/$item" "$item"; fi
    [[ "$item" -ef "$base/$item" ]] || exit 1
done
mkdir -p job_outputs
sbatch --job-name=st-llama-kgw-abcd --licenses=cat,horse --time=06:00:00 --requeue \
    scripts/launch_capella.sh src.experiments.ablations.llama_kgw_sampling \
    --backup "$backup/278cce0653"
