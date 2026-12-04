#!/usr/bin/env bash
# Usage: bash examples/embodiment/run_cosmos3_wovr_pace.sh [Hydra overrides...]
set -euo pipefail

EMBODIED_PATH=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
REPO_PATH=$(cd -- "$EMBODIED_PATH/../.." && pwd -P)
export EMBODIED_PATH REPO_PATH
export COSMOS3_PROJECT_DIR="${COSMOS3_PROJECT_DIR:-$(dirname -- "$REPO_PATH")}"
runtime="$COSMOS3_PROJECT_DIR/.baidu-h800-grpo/runtime"
python="${PYTHON:-$runtime/venv/bin/python}"

export PYTHONPATH="$REPO_PATH${PYTHONPATH:+:$PYTHONPATH}"
export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-$runtime/libero-config}"
export LIBERO_TYPE=standard ROBOT_PLATFORM=LIBERO
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LP_NUM_THREADS=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export HF_HOME="${HF_HOME:-$COSMOS3_PROJECT_DIR/../models/.hf-cache}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 RAY_ADDRESS="${RAY_ADDRESS:-local}"

cd -- "$REPO_PATH"
mkdir -p -- "$COSMOS3_PROJECT_DIR/runs"
run=$(mktemp -d "$COSMOS3_PROJECT_DIR/runs/libero-spatial-pace-XXXXXXXX")
nohup "$python" -u evaluations/eval_embodied_agent.py \
    --config-path "$EMBODIED_PATH/config" \
    --config-name cosmos3_wovr_edge_third_pace \
    "$@" "runner.logger.log_path=$run" \
    >"$run/collect.log" 2>&1 </dev/null &
printf 'PID=%s\nRun=%s\nLog=%s\n' "$!" "$run" "$run/collect.log"
