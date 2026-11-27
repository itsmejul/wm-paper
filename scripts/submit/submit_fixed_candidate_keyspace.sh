#!/usr/bin/env bash
# Submit one GPU job for four sequential inference runs from the repository root on Capella.
set -Eeuo pipefail
export RUN_VENV_DIR="${RUN_VENV_DIR:-${PWD}/.venv-experiment}"
if [[ ! -x "$RUN_VENV_DIR/bin/python" ]]; then
    echo "Missing environment: $RUN_VENV_DIR" >&2
    exit 1
fi
if ! "$RUN_VENV_DIR/bin/python" -c 'pass' >/dev/null 2>&1; then
    if ! type module >/dev/null 2>&1; then source /etc/profile; fi
    module purge
    module load release/24.04 GCCcore/13.3.0 Python/3.12.3
fi
"$RUN_VENV_DIR/bin/python" -c 'from importlib.metadata import version; assert version("waterfall") == "0.3.4", "Use waterfall==0.3.4 in RUN_VENV_DIR"'
"$RUN_VENV_DIR/bin/python" -m src.experiments.main.fixed_candidate_keyspace --preflight "$@"
mkdir -p job_outputs
sbatch --partition=capella --time=04:00:00 --job-name=fixed-candidate-keyspace \
    scripts/launch_capella.sh src.experiments.main.fixed_candidate_keyspace "$@"
