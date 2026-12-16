#!/usr/bin/env bash
# Submit one Qwen KGW generation and direct-verification job.
set -Eeuo pipefail

usage() {
    echo "Usage: bash $0 <capella|horeka> [100|500]" >&2
    exit 64
}

[[ $# -ge 1 && $# -le 2 ]] || usage
case "$1" in
    capella) launcher="scripts/launch_capella.sh" ;;
    horeka) launcher="scripts/launch_horeka.sh" ;;
    *) usage ;;
esac
n_samples="${2:-100}"
case "$n_samples" in
    100|500) ;;
    *) usage ;;
esac

if [[ ! -f "$launcher" || ! -f data/t_ws/config_qwen.json || ! -f data/keys.json || ! -f data/seeded_dataset.jsonl ]]; then
    echo "Run this helper from the repository root with the Qwen config, keys and dataset in place." >&2
    exit 1
fi

export RUN_VENV_DIR="${RUN_VENV_DIR:-${PWD}/.venv-watermark}"
if [[ ! -x "$RUN_VENV_DIR/bin/python" ]]; then
    echo "Missing watermark environment: $RUN_VENV_DIR (see req-watermark.txt)." >&2
    exit 1
fi

mkdir -p job_outputs
sbatch --job-name="qwen-kgw-oracle-${n_samples}" "$launcher" \
    src.experiments.ablations.qwen_kgw_oracle --n-samples "$n_samples"
