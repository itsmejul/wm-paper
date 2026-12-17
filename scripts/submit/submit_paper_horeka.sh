#!/usr/bin/env bash
# Submit from an x86 HoreKa 2 login node, in the sparse repo root.
set -Eeuo pipefail
max="${1:-1000}"
case "$max" in
    1000|5000|10000|50000) ;;
    *) echo "Use 1000, 5000, 10000 or 50000"; exit 64 ;;
esac
[[ "$(uname -m)" == x86_64 && -f scripts/launch_horeka.sh ]] || {
    echo "Use an x86 login node and run from the repository root."; exit 1;
}
export HOREKA_PARTITION="${HOREKA_PARTITION:-gpu-h100}"
export KGW_VENV_DIR="$PWD/.venv-kgw" EXPERIMENT_VENV_DIR="$PWD/.venv-experiment"
export HF_HOME="$PWD/.cache/huggingface" HF_HUB_DISABLE_XET=1
export WATERFALL_ROOT="${WATERFALL_ROOT:-$PWD/waterfall-import}"
revision="$(git rev-parse --short=10 HEAD)"
state="$PWD/job_outputs/$revision"
destination="${PAPER_DEST:-$HOME/sourcetag-results/$revision}"
export HOREKA_READY="$state/horeka-ready"
mkdir -p "$state" "$destination"
exec 9>"$state/submit.lock"
flock -n 9 || { echo "Submission already in progress"; exit 1; }
command -v rsync >/dev/null
python3.12 -m src.experiments.main.paper_prepare
echo "Results: $destination"
git rev-parse HEAD > "$destination/commit.txt"
unset PAPER_SETUP_JOB
if [[ ! -f "$HOREKA_READY" ]]; then
    "$KGW_VENV_DIR/bin/python" - <<'PY'
from huggingface_hub import hf_hub_download
for model in ("meta-llama/Llama-3.1-8B-Instruct", "Qwen/Qwen3.5-9B",
              "sentence-transformers/all-mpnet-base-v2"):
    hf_hub_download(model, "config.json")
PY
    check="st-$revision-check"
    setup="st-$revision-install"
    running="$(squeue --me -h -n "$check" -o '%A')"
    if [[ -z "$running" ]]; then
        install="$(squeue --me -h -n "$setup" -o '%A')"
        if [[ -z "$install" ]]; then
            install="$(sbatch --parsable --job-name="$setup" scripts/submit/horeka_setup.sh)"
        fi
        running="$(RUN_VENV_DIR="$KGW_VENV_DIR" sbatch --parsable --job-name="$check" \
            --partition="$HOREKA_PARTITION" --time=00:30:00 --kill-on-invalid-dep=yes \
            --dependency="afterok:${install%%;*}" scripts/launch_horeka.sh src.horeka_paper_check)"
        echo "CPU setup: $install; GPU check: $running"
    fi
    export PAPER_SETUP_JOB="${running%%;*}"
fi
python3.12 -m src.experiments.main.paper_jobs --max-size "$max" --state "$state" --destination "$destination"
echo "Submitted. Ledger: $state/jobs.tsv"
