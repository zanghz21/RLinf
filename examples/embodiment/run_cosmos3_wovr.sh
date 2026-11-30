#!/usr/bin/env bash
# Usage: bash examples/embodiment/run_cosmos3_wovr.sh [--check] [Hydra overrides...]
set -euo pipefail

export EMBODIED_PATH
EMBODIED_PATH=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
export REPO_PATH
REPO_PATH=$(cd -- "$EMBODIED_PATH/../.." && pwd -P)
export COSMOS3_PROJECT_DIR="${COSMOS3_PROJECT_DIR:-$(dirname -- "$REPO_PATH")}"
runtime="$COSMOS3_PROJECT_DIR/.baidu-h800-grpo/runtime"
python="${PYTHON:-$runtime/venv/bin/python}"
export PYTHONPATH="$REPO_PATH:$COSMOS3_PROJECT_DIR/.baidu-h800-wovr/vendor${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="${HF_HOME:-$COSMOS3_PROJECT_DIR/../models/.hf-cache}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HYDRA_FULL_ERROR=1 PYTHONUNBUFFERED=1
export RAY_ADDRESS="${RAY_ADDRESS:-local}"

cd -- "$REPO_PATH"
train=("$python" "$EMBODIED_PATH/train_embodied_agent.py" --config-name cosmos3_wovr)
if [[ ${1:-} == --check ]]; then
    shift
    exec "${train[@]}" "$@" --cfg job --resolve
fi

mkdir -p "$COSMOS3_PROJECT_DIR/runs"
run=$(mktemp -d "$COSMOS3_PROJECT_DIR/runs/cosmos3-wovr-$(date +%Y%m%d-%H%M%S)-XXXXXX")
printf 'Run directory: %s\n' "$run"
"${train[@]}" "$@" "runner.logger.log_path=$run" 2>&1 | tee "$run/train.log"
