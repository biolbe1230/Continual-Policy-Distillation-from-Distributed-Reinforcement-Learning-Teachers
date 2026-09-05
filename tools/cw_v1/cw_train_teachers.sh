#!/usr/bin/env bash
set -euo pipefail

SUPERLONGCPD_DIR="/export/pgs/heqijun/SuperLongCPD"
CONTINUAL_WORLD_ROOT="/export/pgs/heqijun/continual_world"
CONDA_ENV="cw"
MUJOCO_PY_MUJOCO_PATH="/export/pgs/heqijun/.mujoco/mujoco200"
MUJOCO_PY_MJKEY_PATH="/export/pgs/heqijun/.mujoco/mjkey.txt"

source "${SUPERLONGCPD_DIR}/tools/cw_v1_osmesa_env.sh"

eval "$(conda shell.bash hook)"
conda activate "${CONDA_ENV}"

cw_v1_prepare_osmesa

export MUJOCO_PY_MUJOCO_PATH
export MUJOCO_PY_MJKEY_PATH
export LD_LIBRARY_PATH="${CW_OSMESA_ROOT}/usr/lib/x86_64-linux-gnu:${MUJOCO_PY_MUJOCO_PATH}/bin"
export PYTHONPATH="${CONTINUAL_WORLD_ROOT}"
export CUDA_VISIBLE_DEVICES=0,1
export PYTHONWARNINGS="ignore::UserWarning"

cd "${CONTINUAL_WORLD_ROOT}"

all_tasks=(
  hammer-v1
  push-wall-v1
  faucet-close-v1
  push-back-v1
  stick-pull-v1
  handle-press-side-v1
  push-v1
  shelf-place-v1
  window-close-v1
  peg-unplug-side-v1
)

tasks_csv="$(IFS=,; echo "${all_tasks[*]}")"

python train_cw_v1_sac_teachers.py --tasks "${tasks_csv}"
