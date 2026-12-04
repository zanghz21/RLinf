#!/usr/bin/env bash
# Usage: bash examples/embodiment/run_cosmos3_pace_compare.sh [comparison arguments]
set -euo pipefail

embodied=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
repo=$(cd -- "$embodied/../.." && pwd -P)
export COSMOS3_PROJECT_DIR="${COSMOS3_PROJECT_DIR:-$(dirname -- "$repo")}"
runtime="$COSMOS3_PROJECT_DIR/.baidu-h800-grpo/runtime"
python="${PYTHON:-$runtime/venv/bin/python}"
checkpoint="${PACE_WM_CHECKPOINT:-$COSMOS3_PROJECT_DIR/runs/libero-spatial-pace-wm-sft-Q5z4pwQ6/libero_spatial_sft_cosmos3_pace/checkpoints/global_step_3000}"

export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-$runtime/libero-config}"
export LIBERO_TYPE=standard ROBOT_PLATFORM=LIBERO
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LP_NUM_THREADS=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export HF_HOME="${HF_HOME:-$COSMOS3_PROJECT_DIR/../models/.hf-cache}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

cd -- "$repo"
mkdir -p -- "$COSMOS3_PROJECT_DIR/runs"
if [[ -n ${PACE_COMPARE_RUN_DIR:-} ]]; then
    run=$PACE_COMPARE_RUN_DIR
    mkdir -- "$run"
else
    run=$(mktemp -d "$COSMOS3_PROJECT_DIR/runs/libero-spatial-pace-compare-XXXXXXXX")
fi
printf 'Run=%s\nLog=%s\n' "$run" "$run/compare.log"
"$python" -u -m examples.embodiment.compare_cosmos3_pace \
    --checkpoint "$checkpoint" --output "$run/comparison" "$@" \
    2>&1 | tee "$run/compare.log"
