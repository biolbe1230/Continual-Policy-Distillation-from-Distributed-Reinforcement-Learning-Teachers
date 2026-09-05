#!/usr/bin/env bash
### USAGE: tools/cw_v1_eval_teacher_dir.sh --teacher-dir run_results/cw_v1_gsde_ppo_teachers --num-episodes 20
set -euo pipefail

CONDA_ENV="cw"
SUPERLONGCPD_DIR="/export/pgs/heqijun/SuperLongCPD"
TEACHER_DIR="${SUPERLONGCPD_DIR}/run_results/cw_v1_gsde_ppo_teachers"
OUTPUT_PATH=""
TEACHER_EVAL_NUM_ENVS="4"
TEACHER_EVAL_TASK_VARIANT_STRATEGY="cycle"
EVAL_GPUS="0"
XLA_PYTHON_CLIENT_PREALLOCATE="false"
XLA_PYTHON_CLIENT_MEM_FRACTION="0.80"
MUJOCO_PY_MUJOCO_PATH="/export/pgs/heqijun/.mujoco/mujoco200"
MUJOCO_PY_MJKEY_PATH="/export/pgs/heqijun/.mujoco/mjkey.txt"

source "${SUPERLONGCPD_DIR}/tools/cw_v1_osmesa_env.sh"

eval "$(conda shell.bash hook)"
conda activate "${CONDA_ENV}"

cw_v1_prepare_osmesa

export SUPERLONGCPD_DIR
export MUJOCO_PY_MUJOCO_PATH
export MUJOCO_PY_MJKEY_PATH
export CUDA_VISIBLE_DEVICES="${EVAL_GPUS}"
export XLA_PYTHON_CLIENT_PREALLOCATE
export XLA_PYTHON_CLIENT_MEM_FRACTION
export PYTHONUNBUFFERED="1"
export PYTHONPATH="${SUPERLONGCPD_DIR}"
export LD_LIBRARY_PATH="${CW_OSMESA_ROOT}/usr/lib/x86_64-linux-gnu:${MUJOCO_PY_MUJOCO_PATH}/bin"
export PYTHONWARNINGS="ignore::UserWarning"

if [[ ! -d "${MUJOCO_PY_MUJOCO_PATH}" ]]; then
  echo "[CW-v1] Missing MuJoCo 2.0 at ${MUJOCO_PY_MUJOCO_PATH}" >&2
  exit 2
fi

cmd=(
  python "${SUPERLONGCPD_DIR}/examples/cw_v1/eval_teacher_dir.py"
  --teacher-dir "${TEACHER_DIR}"
  --eval-num-envs "${TEACHER_EVAL_NUM_ENVS}"
  --eval-task-variant-strategy "${TEACHER_EVAL_TASK_VARIANT_STRATEGY}"
)

if [[ -n "${OUTPUT_PATH}" ]]; then
  cmd+=(--output-path "${OUTPUT_PATH}")
fi

"${cmd[@]}" "$@"
