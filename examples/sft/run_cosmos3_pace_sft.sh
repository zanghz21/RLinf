#!/usr/bin/env bash
# Usage: bash examples/sft/run_cosmos3_pace_sft.sh [Hydra overrides...]
set -euo pipefail

SFT_PATH=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
REPO_PATH=$(cd -- "$SFT_PATH/../.." && pwd -P)
export COSMOS3_PROJECT_DIR="${COSMOS3_PROJECT_DIR:-$(dirname -- "$REPO_PATH")}"
runtime="$COSMOS3_PROJECT_DIR/.baidu-h800-grpo/runtime"
python="${PYTHON:-$runtime/venv/bin/python}"
if ! command -v -- "$python" >/dev/null; then
    printf 'Python executable unavailable: %s\n' "$python" >&2
    exit 1
fi

export PYTHONPATH="$REPO_PATH${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="${HF_HOME:-$COSMOS3_PROJECT_DIR/../models/.hf-cache}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 RAY_ADDRESS="${RAY_ADDRESS:-local}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false

cd -- "$REPO_PATH"
mkdir -p -- "$COSMOS3_PROJECT_DIR/runs"
run=$(mktemp -d "$COSMOS3_PROJECT_DIR/runs/libero-spatial-pace-wm-sft-XXXXXXXX")
nohup "$python" -u "$SFT_PATH/train_vla_sft.py" \
    --config-name libero_spatial_sft_cosmos3_pace \
    "$@" "runner.logger.log_path=$run" \
    >"$run/sft.log" 2>&1 </dev/null &
printf 'PID=%s\nRun=%s\nLog=%s\n' "$!" "$run" "$run/sft.log"
