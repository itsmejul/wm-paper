#!/usr/bin/env bash
# Submit from the standalone code-only development clone.
set -Eeuo pipefail
cd "$(dirname "$0")/../.."
base=$(realpath "${1:?Specify the original checkout}")
backup=${2:?Specify the Horse workspace}
mode=${3:?Specify qwen, waterfall, or the chosen Llama arm A/B/C/D}
case "$mode" in
    qwen|waterfall) model=qwen ;;
    A|B|C|D) model=llama ;;
    *) exit 64 ;;
esac
export RUN_VENV_DIR="$base/.venv-kgw"
[[ "$backup" = /* && -x "$RUN_VENV_DIR/bin/python" && -d "$base/.cache" ]] || exit 1
for f in data/t_ws/kgw/$model/1000/manifest.json data/t_ws/config_$model.json data/seeded_dataset.jsonl data/keys.json; do
    [[ -s "$base/$f" ]] || { echo "Missing $base/$f" >&2; exit 1; }
done
for item in data .cache; do
    if [[ ! -e "$item" ]]; then ln -s "$base/$item" "$item"; fi
    [[ "$item" -ef "$base/$item" ]] || exit 1
done
mkdir -p job_outputs
name="st-kgw-dev-$mode"
queued=$(squeue --me -h -n "$name" -o "%i")
if [[ -n "$queued" ]]; then echo "Already queued: $queued"; exit 0; fi
sbatch --job-name="$name" --licenses=cat,horse --time=40:00:00 --requeue \
    scripts/launch_capella.sh src.experiments.ablations.kgw_dev "$mode" \
    --backup "$backup/kgw-dev-$(git rev-parse --short=10 HEAD)"
