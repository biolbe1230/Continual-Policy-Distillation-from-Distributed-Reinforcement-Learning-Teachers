#!/usr/bin/env bash
set -euo pipefail

SUPERLONGCPD_DIR="/export/pgs/heqijun/SuperLongCPD"
CONTINUAL_WORLD_ROOT="/export/pgs/heqijun/continual_world"
MUJOCO_PY_MUJOCO_PATH="/export/pgs/heqijun/.mujoco/mujoco200"
MUJOCO_PY_MJKEY_PATH="/export/pgs/heqijun/.mujoco/mjkey.txt"

source "${SUPERLONGCPD_DIR}/tools/cw_v1_osmesa_env.sh"

eval "$(conda shell.bash hook)"
conda activate cw

cw_v1_prepare_osmesa

export SUPERLONGCPD_DIR
export MUJOCO_PY_MUJOCO_PATH
export MUJOCO_PY_MJKEY_PATH
export PYTHONPATH="${SUPERLONGCPD_DIR}:${CONTINUAL_WORLD_ROOT}"
export LD_LIBRARY_PATH="${CW_OSMESA_ROOT}/usr/lib/x86_64-linux-gnu:${MUJOCO_PY_MUJOCO_PATH}/bin"

python "${SUPERLONGCPD_DIR}/examples/cw_v1/probe_env_interaction.py" \
  --continual-world-root "${CONTINUAL_WORLD_ROOT}" \
  "$@"
