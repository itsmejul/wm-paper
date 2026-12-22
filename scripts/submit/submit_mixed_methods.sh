#!/usr/bin/env bash
# Run from a standalone mixed-methods deployment, never either live checkout.
set -Eeuo pipefail
cd "$(dirname "$0")/../.."
base=$(realpath "${1:?Original paper checkout}")
refit=$(realpath "${2:?Corrected Llama checkout}")
backup=${3:?Horse workspace}
[[ "$backup" = /* && -f mixed_waterfall.json && ! -L data && ! -L data/t_ws ]] || exit 1
[[ "$PWD" != "$base" && "$PWD" != "$refit" ]] || exit 1
export KGW_VENV_DIR="$base/.venv-kgw" EXPERIMENT_VENV_DIR="$base/.venv-experiment"
export RUN_VENV_DIR="$EXPERIMENT_VENV_DIR"
unset HOREKA_PARTITION
[[ -x "$KGW_VENV_DIR/bin/python" && -x "$EXPERIMENT_VENV_DIR/bin/python" ]] || exit 1
mkdir -p job_outputs/mixed data/t_ws lora_adapters
exec 9>job_outputs/mixed/submit.lock
flock -n 9

link_input() {
    [[ -e "$1" ]] || { echo "Missing input: $1" >&2; exit 1; }
    if [[ ! -e "$2" ]]; then ln -s "$1" "$2"; fi
    [[ "$1" -ef "$2" ]] || { echo "Different existing input: $2" >&2; exit 1; }
}
for item in .cache data/{keys.json,seeded_dataset.jsonl,generation_config.json,prompts} \
    data/t_ws/config_llama.json lora_adapters/configs; do
    link_input "$base/$item" "$item"
done
link_input "$refit/llama_refit.json" llama_refit.json
link_input "$refit/data/t_ws/kgw" data/t_ws/kgw
link_input "$refit/results/kgw/llama/experiment2" archive_kgw
link_input "$base/results/llama/experiment2" archive_waterfall

if ! type module >/dev/null 2>&1; then source /etc/profile; fi
module purge
module load release/24.04 GCCcore/13.3.0 Python/3.12.3
tag="mixed-$(git rev-parse --short=10 HEAD)"
dest="$backup/$tag"
name="st-$tag-llama-1000-titles"
echo "Horse: $dest/results/mixed_methods"
active=$(squeue --me --name="$name" --noheader --format="%i")
if [[ -n "$active" ]]; then echo "Already queued: $active"; exit 0; fi
module_path=src.experiments.ablations.mixed_methods
python -m "$module_path" preflight --destination "$dest" || {
    status=$?
    if [[ $status == 10 ]]; then exit 0; fi
    exit "$status"
}
mkdir -p "$dest"
job=$(sbatch --parsable --licenses=cat,horse --requeue --time=16:00:00 --job-name="$name" \
    scripts/launch_capella.sh "$module_path" launch --destination "$dest")
printf '%s\t%s\t%s\n' "$job" "$name" "$dest" | tee -a job_outputs/mixed/jobs.tsv
