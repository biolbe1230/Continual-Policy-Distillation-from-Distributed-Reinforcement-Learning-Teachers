#!/usr/bin/env bash
set -euo pipefail

SUPERLONGCPD_DIR="/export/pgs/heqijun/SuperLongCPD"
CONTINUAL_WORLD_ROOT="/export/pgs/heqijun/continual_world"
CONDA_ENV="cw"
CW_SAC_TEACHER_ROOT="${CONTINUAL_WORLD_ROOT}/cw_v1_sac_teachers"
OUTPUT_PATH="${SUPERLONGCPD_DIR}/run_results/cw_v1_teacher_eval_continual_world_sac.json"
TASKS="push-back-v1,shelf-place-v1"
NUM_EPISODES="20"
SEED="42"
CUDA_VISIBLE_DEVICES="0"
MUJOCO_PY_MUJOCO_PATH="/export/pgs/heqijun/.mujoco/mujoco200"
MUJOCO_PY_MJKEY_PATH="/export/pgs/heqijun/.mujoco/mjkey.txt"

source "${SUPERLONGCPD_DIR}/tools/cw_v1_osmesa_env.sh"

eval "$(conda shell.bash hook)"
conda activate "${CONDA_ENV}"

cw_v1_prepare_osmesa

export MUJOCO_PY_MUJOCO_PATH
export MUJOCO_PY_MJKEY_PATH
export CUDA_VISIBLE_DEVICES
export PYTHONUNBUFFERED="1"
export PYTHONPATH="${CONTINUAL_WORLD_ROOT}"
export LD_LIBRARY_PATH="${CW_OSMESA_ROOT}/usr/lib/x86_64-linux-gnu:${MUJOCO_PY_MUJOCO_PATH}/bin"

mkdir -p "$(dirname "${OUTPUT_PATH}")"
cd "${CONTINUAL_WORLD_ROOT}"

python test_cw_v1_sac_teachers.py \
  --tasks "${TASKS}" \
  --teacher-root "${CW_SAC_TEACHER_ROOT}" \
  --output-path "${OUTPUT_PATH}" \
  --num-episodes "${NUM_EPISODES}" \
  --seed "${SEED}" \
  "$@"
