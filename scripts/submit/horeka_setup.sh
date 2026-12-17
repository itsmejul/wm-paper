#!/bin/bash -l
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --output=job_outputs/slurm-%x-%j.out
set -Eeuo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export PIP_CACHE_DIR="$PWD/.cache/pip" PIP_RETRIES=8 PIP_TIMEOUT=120
export HF_HOME="$PWD/.cache/huggingface" HF_HUB_DISABLE_XET=1
for env in kgw experiment; do
    req=req-watermark.txt
    if [[ "$env" == experiment ]]; then req=req-experiment.lock.txt; fi
    python3.12 -m venv ".venv-$env"
    py=".venv-$env/bin/python"
    "$py" -m pip install --upgrade pip
    "$py" -m pip install -r "$req"
    "$py" -m pip check
done
.venv-kgw/bin/python - <<'PY'
from huggingface_hub import snapshot_download
for model in ("meta-llama/Llama-3.1-8B-Instruct", "Qwen/Qwen3.5-9B",
              "sentence-transformers/all-mpnet-base-v2"):
    print("Caching", model, flush=True)
    snapshot_download(model, allow_patterns=["*.json", "*.txt", "*.safetensors", "*.model",
                                             "*.jinja", "*.py"], max_workers=3)
PY
