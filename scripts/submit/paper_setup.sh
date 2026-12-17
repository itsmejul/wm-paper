#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --licenses=cat
#SBATCH --output=job_outputs/slurm-%x-%j.out
set -Eeuo pipefail
module purge
module load release/24.04 GCCcore/13.3.0 Python/3.12.3
cd "$SLURM_SUBMIT_DIR"
python -m venv "$EXPERIMENT_VENV_DIR"
export PIP_CACHE_DIR="$PWD/.cache/pip"
py="$EXPERIMENT_VENV_DIR/bin/python"
"$py" -m pip install --retries 8 -r req-experiment.lock.txt
"$py" -m pip check
"$py" -c 'import unsloth, waterfall, torch; assert torch.cuda.is_available()'
