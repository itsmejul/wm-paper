#!/usr/bin/env bash
# From the existing llama-refit-v1 root, via git show ... | bash -s -- BASE HORSE [MAX].
# Keep HEAD, the worker code, Slurm names and output locations of the original refit.
set -Eeuo pipefail
base=$(realpath "${1:?Original paper checkout}")
backup=${2:?Existing Horse workspace}
[[ "$backup" = /* ]] || { echo "Use the original absolute Horse path." >&2; exit 1; }
max=${3:-50000}
case "$max" in
    5000|10000|50000) ;;
    *) echo "Expected 5000, 10000 or 50000" >&2; exit 64 ;;
esac
[[ "$(git rev-parse HEAD)" == a0b6f95a552eb704c6dfeb754d47dd4f40be6f2b && -f llama_refit.json ]] || {
    echo "Run from the existing llama-refit-v1 checkout." >&2; exit 1;
}
git diff --quiet HEAD -- src scripts || { echo "Worker sources differ from the refit." >&2; exit 1; }
export KGW_VENV_DIR="$base/.venv-kgw" EXPERIMENT_VENV_DIR="$base/.venv-experiment"
unset PAPER_SETUP_JOB HOREKA_PARTITION
[[ -x "$KGW_VENV_DIR/bin/python" && -x "$EXPERIMENT_VENV_DIR/bin/python" &&
   data/keys.json -ef "$base/data/keys.json" && .cache -ef "$base/.cache" ]] || {
    echo "Check the original paper checkout, environments and input links." >&2; exit 1;
}
exec 9>job_outputs/submit.lock
flock -n 9 || { echo "Another refit submission is in progress." >&2; exit 1; }
if ! type module >/dev/null 2>&1; then source /etc/profile; fi
module purge
module load release/24.04 GCCcore/13.3.0 Python/3.12.3
python - "$backup" "$max" <<'PY'
import sys
from pathlib import Path
from src.experiments.main.paper_jobs import REFIT, REPO_ROOT, graph, read, submit

if not REFIT or REFIT["mode"] != "B" or (REFIT["gamma"], REFIT["delta"]) != (0.25, 5):
    raise SystemExit("Expected the existing B / gamma=0.25 / delta=5 refit.")
tag = "B-g0.25-d5-a0b6f95a55"
state = REPO_ROOT / "job_outputs" / tag
dest = Path(sys.argv[1]) / tag
if not (dest / "llama_refit.json").is_file() or read(dest / "llama_refit.json") != REFIT:
    raise SystemExit(f"Missing or different selection on Horse: {dest}")
ledger = state / "jobs.tsv"
recorded = {line.split("\t")[1] for line in ledger.read_text().splitlines()}
expected = {f"st-{tag}-{job.name}" for job in graph(1000)}
if not expected <= recorded:
    raise SystemExit(f"Missing original submissions in {ledger}: {sorted(expected - recorded)}")
print("Reusing ledger:", ledger, "\nHorse:", dest, flush=True)
# The original scheduler resolves each parent by live array/master ID, skips
# synced stages, and resumes missing work before constructing afterok edges.
submit(int(sys.argv[2]), state, dest, False)
PY
