#!/usr/bin/env bash
# Submit one 1,000-document KGW generation job per model.
set -Eeuo pipefail

case "${1:-capella}" in
    capella) launcher="scripts/launch_capella.sh" ;;
    horeka) launcher="scripts/launch_horeka.sh" ;;
    *) echo "Usage: bash $0 [capella|horeka]" >&2; exit 64 ;;
esac
if [[ $# -gt 1 ]]; then
    echo "Usage: bash $0 [capella|horeka]" >&2
    exit 64
fi

if [[ ! -f "$launcher" || ! -f src/data_creation/create_kgw_corpus.py ]]; then
    echo "Run this helper from the repository root." >&2
    exit 1
fi
is_lfs_pointer() {
    head -n 1 "$1" | grep -Fxq 'version https://git-lfs.github.com/spec/v1'
}

# Add the Llama input to the project's Qwen-only sparse checkout.
llama_config="data/t_ws/config_llama.json"
if [[ ! -e "$llama_config" && "$(git config --bool core.sparseCheckout)" == true \
        && "$(git config --bool core.sparseCheckoutCone)" == false ]]; then
    git sparse-checkout add "/$llama_config"
fi
if [[ -f "$llama_config" ]] && is_lfs_pointer "$llama_config"; then
    git lfs pull --include="$llama_config" --exclude=''
fi
for input in data/t_ws/config_qwen.json "$llama_config" data/keys.json data/seeded_dataset.jsonl; do
    if [[ ! -s "$input" ]] || is_lfs_pointer "$input"; then
        echo "Missing or unmaterialized input: $input" >&2
        exit 1
    fi
done

default_venv="${PWD}/.venv-kgw"
if [[ ! -x "$default_venv/bin/python" ]]; then
    default_venv="${PWD}/.venv-watermark"
fi
export RUN_VENV_DIR="${RUN_VENV_DIR:-$default_venv}"
if [[ ! -x "$RUN_VENV_DIR/bin/python" ]]; then
    echo "Missing watermark environment: $RUN_VENV_DIR (see req-watermark.txt)." >&2
    exit 1
fi

mkdir -p job_outputs
for profile in qwen llama; do
    sbatch --job-name="${profile}-kgw-corpus-1000" "$launcher" \
        src.data_creation.create_kgw_corpus --profile "$profile"
done
