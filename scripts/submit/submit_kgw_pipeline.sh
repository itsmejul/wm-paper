#!/usr/bin/env bash
# Schedule the 2 models x 3 prompt tasks x 3 training sizes on Capella.
set -Eeuo pipefail

if [[ $# -ne 2 || ! "$1" =~ ^[0-9]+$ || ! "$2" =~ ^[0-9]+$ || "$1" == "$2" ]]; then
    echo "Usage: bash $0 <qwen-watermark-job-id> <llama-watermark-job-id>" >&2
    exit 64
fi

launcher="scripts/launch_capella.sh"
if [[ ! -f "$launcher" || ! -f src/experiments/main/kgw_pipeline.py ]]; then
    echo "Run the submitter from the repository root." >&2
    exit 1
fi
kgw_venv="${KGW_VENV_DIR:-${PWD}/.venv-kgw}"
experiment_venv="${EXPERIMENT_VENV_DIR:-${PWD}/.venv-experiment}"
for venv in "$kgw_venv" "$experiment_venv"; do
    if [[ ! -x "$venv/bin/python" ]]; then
        echo "Missing environment: $venv (see req-watermark.txt and req-experiment.lock.txt)." >&2
        exit 1
    fi
done

# Materialize the exact additional inputs in the project's non-cone sparse checkout.
inputs=(data/experiment_config_qwen.json data/generation_config.json
        data/prompts/shared/{titles_1,titles_2,titles_3,questions}.json)
if [[ -f lora_adapters/configs/abstracts_only.json ]] ||
        git cat-file -e HEAD:lora_adapters/configs/abstracts_only.json 2>/dev/null; then
    inputs+=(lora_adapters/configs/{abstracts_only,abstracts_and_titles,questions}.json)
else
    inputs+=(configs/training/{abstracts_only,abstracts_and_titles,questions}.json)
fi
if [[ "$(git config --bool core.sparseCheckout)" == true \
        && "$(git config --bool core.sparseCheckoutCone)" == false ]]; then
    missing=()
    for input in "${inputs[@]}"; do
        if [[ ! -f "$input" ]]; then missing+=("/$input"); fi
    done
    if ((${#missing[@]})); then git sparse-checkout add "${missing[@]}"; fi
fi
for input in "${inputs[@]}" data/seeded_dataset.jsonl data/keys.json data/t_ws/config_{qwen,llama}.json; do
    if [[ ! -s "$input" ]] || head -n 1 "$input" | grep -Fxq 'version https://git-lfs.github.com/spec/v1'; then
        echo "Missing or unmaterialized input: $input" >&2
        exit 1
    fi
done

mkdir -p job_outputs
profiles=(qwen llama)
watermark_ids=("$1" "$2")
dependencies=()
for i in "${!profiles[@]}"; do
    profile="${profiles[i]}"
    job_id="${watermark_ids[i]}"
    state="$(sacct -XnP -j "$job_id" -o JobIDRaw,State,ExitCode \
        | awk -F '|' -v id="$job_id" '$1 == id {print $2 "|" $3; exit}')"
    if [[ "$state" == 'COMPLETED|0:0' ]]; then
        corpus="data/t_ws/kgw/$profile/1000"
        if [[ ! -s "$corpus/manifest.json" || ! -s "$corpus/combined_t_ws.json" ]]; then
            echo "Job $job_id succeeded but the finished $profile KGW corpus is missing." >&2
            exit 1
        fi
        dependencies+=("")
    elif [[ "$state" =~ ^(FAILED|CANCELLED|TIMEOUT|OUT_OF_MEMORY|NODE_FAIL|BOOT_FAIL|DEADLINE|PREEMPTED|REVOKED) ]]; then
        echo "Watermark job $job_id for $profile did not succeed: $state" >&2
        exit 1
    else
        dependencies+=("--dependency=afterok:$job_id")
    fi
done

for i in "${!profiles[@]}"; do
    profile="${profiles[i]}"
    dependency=()
    if [[ -n "${dependencies[i]}" ]]; then dependency+=("${dependencies[i]}"); fi
    validation="$(RUN_VENV_DIR="$kgw_venv" sbatch --parsable --kill-on-invalid-dep=yes \
        "${dependency[@]}" --job-name="$profile-kgw-heldout" "$launcher" \
        src.data_creation.create_kgw_corpus --profile "$profile" --held-out)"
    training="$(RUN_VENV_DIR="$experiment_venv" sbatch --parsable --kill-on-invalid-dep=yes \
        --dependency="afterok:${validation%%;*}" --array=0-8 --job-name="$profile-kgw-train" "$launcher" \
        src.experiments.main.kgw_pipeline train-generate --profile "$profile")"
    scoring="$(RUN_VENV_DIR="$kgw_venv" sbatch --parsable --kill-on-invalid-dep=yes \
        --dependency="aftercorr:${training%%;*}" --array=0-8 --job-name="$profile-kgw-verify" "$launcher" \
        src.experiments.main.kgw_pipeline verify --profile "$profile")"
    printf '%s: held-out watermark job %s, train/generate array %s, verification array %s\n' \
        "$profile" "$validation" "$training" "$scoring"
done
