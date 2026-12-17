#!/usr/bin/env bash
# From the Capella checkout: bash scripts/submit/submit_paper.sh [1000|5000|10000|50000]
set -Eeuo pipefail
max="${1:-5000}"
case "$max" in
    1000|5000|10000|50000) ;;
    *) echo "Expected maximum KGW corpus size 1000, 5000, 10000 or 50000" >&2; exit 64 ;;
esac
[[ -f scripts/launch_capella.sh && -f req-experiment.lock.txt ]] || {
    echo "Run from the Capella repository root." >&2; exit 1;
}
if ! type module >/dev/null 2>&1; then source /etc/profile; fi
module purge
module load release/24.04 GCCcore/13.3.0 Python/3.12.3
export KGW_VENV_DIR="${KGW_VENV_DIR:-$PWD/.venv-kgw}"
export EXPERIMENT_VENV_DIR="${EXPERIMENT_VENV_DIR:-$PWD/.venv-experiment}"
if [[ "$KGW_VENV_DIR" == "$EXPERIMENT_VENV_DIR" || ! -x "$KGW_VENV_DIR/bin/python" ]]; then
    echo "Need a working .venv-kgw distinct from the training environment." >&2
    exit 1
fi
"$KGW_VENV_DIR/bin/python" -c 'from importlib.metadata import version
assert version("torch").split("+")[0]=="2.7.1" and version("transformers")=="5.17.0", "Check .venv-kgw"
for package in ("waterfall", "sentence-transformers"): version(package)'
revision="$(git rev-parse --short=10 HEAD)"
state="$PWD/job_outputs/$revision"
mkdir -p "$state"
exec 9>"$state/submit.lock"
flock -n 9 || { echo "Submission already in progress."; exit 1; }
python -m src.experiments.main.paper_prepare
if [[ -z "${HF_TOKEN_PATH:-}" && -r "${XDG_CACHE_HOME:-$HOME/.cache}/huggingface/token" ]]; then
    export HF_TOKEN_PATH="${XDG_CACHE_HOME:-$HOME/.cache}/huggingface/token"
fi
HF_HOME="$PWD/.cache/huggingface" "$KGW_VENV_DIR/bin/python" - <<'PY'
from huggingface_hub import hf_hub_download
for model in ("meta-llama/Llama-3.1-8B-Instruct", "Qwen/Qwen3.5-9B", "sentence-transformers/all-mpnet-base-v2"):
    try:
        hf_hub_download(model, "config.json", etag_timeout=5)
    except Exception as exc:
        print(f"WARNING: could not access {model} from login node: {exc}. Check HF access; jobs will retry.")
PY

if [[ -z "${PAPER_DEST:-}" ]]; then
    horse="$(ws_find --filesystem horse sourcetag-paper 2>/dev/null || true)"
    if [[ "$horse" != /data/horse/ws/* || ! -d "$horse" ]]; then
        ws_allocate --filesystem horse sourcetag-paper 60
        horse="$(ws_find --filesystem horse sourcetag-paper)"
    fi
    PAPER_DEST="$horse/$revision"
fi
[[ "$PAPER_DEST" == /data/horse/ws/* ]] || { echo "Set PAPER_DEST to a Horse workspace subdirectory"; exit 1; }
mkdir -p "$PAPER_DEST"
echo "Dataport results: $PAPER_DEST"
git rev-parse HEAD > "$state/commit.txt"
if ! timeout 120 dtrsync --blocking -a "$state/commit.txt" "$PAPER_DEST/"; then
    echo "Datamover unavailable; checking direct Horse fallback."
    rsync -a "$state/commit.txt" "$PAPER_DEST/"
fi
unset PAPER_SETUP_JOB
setup="st-$revision-setup"
running="$(squeue --me -h -n "$setup" -o '%A' | head -n1)"
if [[ -n "$running" ]]; then
    export PAPER_SETUP_JOB="$running"
elif ! "$EXPERIMENT_VENV_DIR/bin/python" -c 'from importlib.metadata import version
assert version("torch").split("+")[0]=="2.9.1" and version("transformers")=="5.5.0"
assert version("unsloth")=="2026.9.5" and version("waterfall")=="0.3.4"
for package in ("peft","unsloth-zoo","scikit-learn"): version(package)' 2>/dev/null; then
    if [[ "$EXPERIMENT_VENV_DIR" != "$PWD/.venv-experiment" ]]; then
        echo "Incompatible custom EXPERIMENT_VENV_DIR"; exit 1
    fi
    setup_id="$(sbatch --parsable --job-name="$setup" scripts/submit/paper_setup.sh)"
    export PAPER_SETUP_JOB="${setup_id%%;*}"
    echo "Queued training environment setup: $PAPER_SETUP_JOB"
fi
python -m src.experiments.main.paper_jobs --max-size "$max" --state "$state" --destination "$PAPER_DEST"
echo "Submitted. Ledger: $state/jobs.tsv"
