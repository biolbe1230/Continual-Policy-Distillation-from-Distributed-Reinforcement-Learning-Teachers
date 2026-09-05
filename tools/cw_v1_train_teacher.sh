#!/usr/bin/env bash
set -euo pipefail

CONDA_ENV="cw"
SUPERLONGCPD_DIR="/export/pgs/heqijun/SuperLongCPD"
TEACHER_DIR="${SUPERLONGCPD_DIR}/run_results/cw_v1_gsde_ppo_teachers"
TEACHER_RUN_DIR="${SUPERLONGCPD_DIR}/run_results/cw_v1_teachers"
TEACHER_LOG_DIR="${TEACHER_RUN_DIR}/logs"
TEACHER_GPUS="0,1"
TEACHER_PROCS_PER_GPU="3"
TEACHER_MAX_JOBS=""
DISTRIBUTED="1"
XLA_PYTHON_CLIENT_PREALLOCATE="false"
XLA_PYTHON_CLIENT_MEM_FRACTION="0.8"
PYTHONUNBUFFERED="1"
SLCPD_PROGRESS_INTERVAL_STEPS="1000"
MUJOCO_PY_MUJOCO_PATH="/export/pgs/heqijun/.mujoco/mujoco200"
MUJOCO_PY_MJKEY_PATH="/export/pgs/heqijun/.mujoco/mjkey.txt"

source "${SUPERLONGCPD_DIR}/tools/cw_v1_osmesa_env.sh"

eval "$(conda shell.bash hook)"
conda activate "${CONDA_ENV}"

cw_v1_prepare_osmesa

export SUPERLONGCPD_DIR
export MUJOCO_PY_MUJOCO_PATH
export MUJOCO_PY_MJKEY_PATH
export XLA_PYTHON_CLIENT_PREALLOCATE
export XLA_PYTHON_CLIENT_MEM_FRACTION
export PYTHONUNBUFFERED
export SLCPD_PROGRESS_INTERVAL_STEPS
export PYTHONPATH="${SUPERLONGCPD_DIR}"
export LD_LIBRARY_PATH="${CW_OSMESA_ROOT}/usr/lib/x86_64-linux-gnu:${MUJOCO_PY_MUJOCO_PATH}/bin"
export PYTHONWARNINGS="ignore::UserWarning"

if [[ ! -d "${MUJOCO_PY_MUJOCO_PATH}" ]]; then
  echo "[CW-v1] Missing MuJoCo 2.0 at ${MUJOCO_PY_MUJOCO_PATH}" >&2
  echo "[CW-v1] Install/extract mujoco200 there before running mujoco-py/CW-v1." >&2
  exit 2
fi

python - <<'PY'
import sys
try:
    import gym  # noqa: F401
    import mujoco_py  # noqa: F401
    import metaworld
    assert "hammer-v1" in metaworld.MT50().train_classes
except Exception as exc:
    print("[CW-v1] Dependency preflight failed:", repr(exc), file=sys.stderr)
    raise
PY

if [[ "${DISTRIBUTED}" != "1" ]]; then
  python "${SUPERLONGCPD_DIR}/examples/cw_v1/train_ppo_teachers_cw10.py" \
    --data-dir "${TEACHER_RUN_DIR}" \
    --teacher-dir "${TEACHER_DIR}" \
    "$@"
  exit 0
fi

IFS=',' read -r -a gpu_list <<< "${TEACHER_GPUS}"
if [[ "${#gpu_list[@]}" -lt 1 || -z "${gpu_list[0]}" ]]; then
  echo "[CW-v1] DISTRIBUTED=1 requires TEACHER_GPUS, e.g. TEACHER_GPUS=0,1,2,3" >&2
  exit 4
fi
if [[ -z "${TEACHER_MAX_JOBS}" ]]; then
  TEACHER_MAX_JOBS="$((${#gpu_list[@]} * TEACHER_PROCS_PER_GPU))"
fi
mkdir -p "${TEACHER_LOG_DIR}"
echo "[CW-v1] distributed teacher launcher: GPUs=${TEACHER_GPUS}, procs_per_gpu=${TEACHER_PROCS_PER_GPU}, max_jobs=${TEACHER_MAX_JOBS}, xla_mem_fraction=${XLA_PYTHON_CLIENT_MEM_FRACTION}, teacher_dir=${TEACHER_DIR}"

tasks=(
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

pids=()
pid_tasks=()
failed=0
next_slot=0

wait_for_one() {
  local pid="${pids[0]}"
  local task="${pid_tasks[0]}"
  if ! wait "${pid}"; then
    echo "[CW-v1] Teacher task failed: ${task} (pid ${pid})" >&2
    failed=1
  fi
  pids=("${pids[@]:1}")
  pid_tasks=("${pid_tasks[@]:1}")
}

for task in "${tasks[@]}"; do
  while [[ "${#pids[@]}" -ge "${TEACHER_MAX_JOBS}" ]]; do
    wait_for_one
  done

  gpu="${gpu_list[$(((next_slot / TEACHER_PROCS_PER_GPU) % ${#gpu_list[@]}))]}"
  next_slot=$((next_slot + 1))
  log_path="${TEACHER_LOG_DIR}/${task}.log"
  echo "[CW-v1] launch teacher ${task} on GPU ${gpu}; log=${log_path}"
  : >"${log_path}"
  (
    export CUDA_VISIBLE_DEVICES="${gpu}"
    python -u "${SUPERLONGCPD_DIR}/examples/cw_v1/train_ppo_teachers_cw10.py" \
      --data-dir "${TEACHER_RUN_DIR}" \
      --teacher-dir "${TEACHER_DIR}" \
      --task-name "${task}" \
      "$@"
  ) 2>&1 | sed -u "s/^/[${task}][gpu${gpu}] /" | tee -a "${log_path}" &
  pids+=("$!")
  pid_tasks+=("${task}")
done

while [[ "${#pids[@]}" -gt 0 ]]; do
  wait_for_one
done

if [[ "${failed}" -ne 0 ]]; then
  echo "[CW-v1] One or more teacher jobs failed. Check logs in ${TEACHER_LOG_DIR}." >&2
  exit 5
fi

echo "[CW-v1] Distributed teacher training finished."
