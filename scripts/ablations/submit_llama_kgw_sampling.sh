#!/usr/bin/env bash
# Run from the active Capella checkout via git show REV:<this path> | bash -s -- REV BACKUP
set -Eeuo pipefail
rev=$(git rev-parse --verify "${1:?Specify a Git revision}^{commit}")
backup=${2:?Specify an absolute Horse backup directory}
base=$(git rev-parse --show-toplevel)
cd "$base"
export RUN_VENV_DIR="$base/.venv-kgw"
[[ "$backup" = /* && -x "$RUN_VENV_DIR/bin/python" && -d .cache ]] || exit 1
for f in data/t_ws/kgw/llama/1000/{manifest,generation}.json data/t_ws/config_{llama,qwen}.json data/keys.json data/seeded_dataset.jsonl; do
    [[ -s "$f" ]] || { echo "Missing $f" >&2; exit 1; }
done

# Snapshot only code. Share the downloaded inputs and model cache, never results.
run="$base/../llama-sampling-${rev:0:10}"
mkdir -p "$run/job_outputs"
if [[ ! -f "$run/commit.txt" ]]; then
    GIT_LFS_SKIP_SMUDGE=1 git archive "$rev" README.md scripts/launch_capella.sh \
        src/__init__.py src/util src/data_creation src/experiments | tar -x -C "$run"
    ln -sfn "$base/data" "$run/data"
    ln -sfn "$base/.cache" "$run/.cache"
    echo "$rev" > "$run/commit.txt"
fi
[[ $(cat "$run/commit.txt") = "$rev" && "$run/data" -ef "$base/data" ]] || exit 1
cd "$run"
echo "Run directory: $PWD"
sbatch --job-name=st-llama-kgw-abcd --licenses=cat,horse --time=06:00:00 --requeue \
    scripts/launch_capella.sh src.experiments.ablations.llama_kgw_sampling \
    --backup "$backup/${rev:0:10}"
