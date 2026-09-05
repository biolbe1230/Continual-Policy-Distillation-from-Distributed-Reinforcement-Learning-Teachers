#!/usr/bin/env bash
set -euo pipefail

CONDA_CW_ENV="cw"
CONDA_METAWORLD_ENV="metaworld"
SUPERLONGCPD_DIR="/export/pgs/heqijun/SuperLongCPD"
TEACHER_DIR="${SUPERLONGCPD_DIR}/run_results/cw_v1_gsde_ppo_teachers"
DATA_DIR="${SUPERLONGCPD_DIR}/run_results"
CONTINUAL_WORLD_ROOT="/export/pgs/heqijun/continual_world"
SEED="42"
EXPERIMENT="cpd_er"
BENCHMARK="cw10"
TEACHER_SOURCE="continual_world_sac"
CW_TEACHER_TASKS=""
METAWORLD_TEACHER_TASKS=""
CW_SAC_TEACHER_ROOT="${CONTINUAL_WORLD_ROOT}/cw_v1_sac_teachers"
OFFLINE_DATA_DIR="${DATA_DIR}/cw_v1_offline_data"
OFFLINE_NUM_STEPS="100000"   # num_step for MA teachers
OFFLINE_NUM_EPISODES="500"  # target successful episodes for CW teachers
OFFLINE_MAX_COLLECTION_EPISODES="700"  # maximum episodes attempted per task
OFFLINE_SKIP_EXISTING="true"
OFFLINE_MAX_COLLECT_DEVICES="4"
OFFLINE_COLLECT_WORKERS_PER_DEVICE="16"
RUN_NAME="cpd_er_dpp"
EVAL_FREQUENCY="0"  # evaluate every N distillation epochs, if =0 then using train/test split
EVAL_NUM_EPISODES="10"
FT_REFERENCE_EVAL_PATH="${DATA_DIR}/cw10_v1_finetune/online_eval_meta.json"
STUDENT_GPUS="0,1,2,3"
USE_TRAC="false"
XLA_PYTHON_CLIENT_PREALLOCATE="false"
XLA_PYTHON_CLIENT_MEM_FRACTION="0.80"
MUJOCO_PY_MUJOCO_PATH="/export/pgs/heqijun/.mujoco/mujoco200"
MUJOCO_PY_MJKEY_PATH="/export/pgs/heqijun/.mujoco/mjkey.txt"

source "${SUPERLONGCPD_DIR}/tools/cw_v1_osmesa_env.sh"

eval "$(conda shell.bash hook)"

cw_v1_prepare_osmesa

export SUPERLONGCPD_DIR
export MUJOCO_PY_MUJOCO_PATH
export MUJOCO_PY_MJKEY_PATH
export CUDA_VISIBLE_DEVICES="${STUDENT_GPUS}"
export XLA_PYTHON_CLIENT_PREALLOCATE
# export XLA_PYTHON_CLIENT_MEM_FRACTION
export PYTHONUNBUFFERED="1"
export PYTHONPATH="${SUPERLONGCPD_DIR}:${CONTINUAL_WORLD_ROOT}"
export LD_LIBRARY_PATH="${CW_OSMESA_ROOT}/usr/lib/x86_64-linux-gnu:${MUJOCO_PY_MUJOCO_PATH}/bin"
export PYTHONWARNINGS="ignore::UserWarning"

if [[ ! -d "${MUJOCO_PY_MUJOCO_PATH}" ]]; then
  echo "[CW-v1] Missing MuJoCo 2.0 at ${MUJOCO_PY_MUJOCO_PATH}" >&2
  exit 2
fi

while [[ "$#" -gt 0 ]]; do
  case "$1" in
    --gpus|--student-gpus)
      STUDENT_GPUS="$2"
      export CUDA_VISIBLE_DEVICES="${STUDENT_GPUS}"
      shift 2
      ;;
    --gpus=*|--student-gpus=*)
      STUDENT_GPUS="${1#*=}"
      export CUDA_VISIBLE_DEVICES="${STUDENT_GPUS}"
      shift
      ;;
    --seed)
      SEED="$2"
      shift 2
      ;;
    --seed=*)
      SEED="${1#*=}"
      shift
      ;;
    --experiment|--experiments)
      EXPERIMENT="$2"
      if [[ ! "${EXPERIMENT}" =~ ^(cpd_er|finetune|ewc|kl|independent)$ ]]; then
        echo "[CW-v1] Unsupported experiment: ${EXPERIMENT}" >&2
        exit 4
      fi
      shift 2
      ;;
    --experiment=*|--experiments=*)
      EXPERIMENT="${1#*=}"
      if [[ ! "${EXPERIMENT}" =~ ^(cpd_er|finetune|ewc|kl|independent)$ ]]; then
        echo "[CW-v1] Unsupported experiment: ${EXPERIMENT}" >&2
        exit 4
      fi
      shift
      ;;
    --benchmark)
      BENCHMARK="$2"
      if [[ ! "${BENCHMARK}" =~ ^(cw10|cw20)$ ]]; then
        echo "[CW-v1] Unsupported benchmark: ${BENCHMARK}" >&2
        exit 4
      fi
      shift 2
      ;;
    --benchmark=*)
      BENCHMARK="${1#*=}"
      if [[ ! "${BENCHMARK}" =~ ^(cw10|cw20)$ ]]; then
        echo "[CW-v1] Unsupported benchmark: ${BENCHMARK}" >&2
        exit 4
      fi
      shift
      ;;
    --run-name)
      RUN_NAME="$2"
      shift 2
      ;;
    --run-name=*)
      RUN_NAME="${1#*=}"
      shift
      ;;
    --use-trac)
      USE_TRAC="true"
      shift
      ;;
    --no-use-trac)
      USE_TRAC="false"
      shift
      ;;
    *)
      echo "[CW-v1] Unsupported argument: $1" >&2
      echo "[CW-v1] Only --gpus/--student-gpus, --experiment/--experiments, --benchmark, --seed, and --use-trac/--no-use-trac are accepted. Edit this bash file for other settings." >&2
      exit 6
      ;;
  esac
done

if [[ -z "${RUN_NAME}" ]]; then
  RUN_NAME="${BENCHMARK}_v1_${EXPERIMENT}"
fi

TRAIN_ENTRYPOINT="${SUPERLONGCPD_DIR}/examples/cw_v1/train_cw.py"
if [[ "${BENCHMARK}" == "cw20" ]]; then
  TRAIN_ENTRYPOINT="${SUPERLONGCPD_DIR}/examples/cw_v1/train_cw20.py"
  EVAL_FREQUENCY="0"
fi

if [[ ! "${TEACHER_SOURCE}" =~ ^(mixed|offline|continual_world_sac|metaworld_algorithms)$ ]]; then
  echo "[CW-v1] Unsupported teacher-source: ${TEACHER_SOURCE}" >&2
  exit 5
fi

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

split_csv() {
  local value="$1"
  local -n out_ref="$2"
  out_ref=()
  if [[ -z "${value// /}" ]]; then
    return
  fi
  local old_ifs="${IFS}"
  IFS=','
  read -r -a out_ref <<< "${value}"
  IFS="${old_ifs}"
}

contains_task() {
  local needle="$1"
  shift
  local task
  for task in "$@"; do
    if [[ "${task}" == "${needle}" ]]; then
      return 0
    fi
  done
  return 1
}

join_csv() {
  local joined=""
  local item
  for item in "$@"; do
    if [[ -z "${item}" ]]; then
      continue
    fi
    if [[ -z "${joined}" ]]; then
      joined="${item}"
    else
      joined="${joined},${item}"
    fi
  done
  printf '%s' "${joined}"
}

has_offline_data() {
  local task="$1"
  [[ -f "${OFFLINE_DATA_DIR}/${task}.npz" ]] && return 0
  [[ -f "${OFFLINE_DATA_DIR}/${task}/offline_data.npz" ]] && return 0
  [[ -f "${OFFLINE_DATA_DIR}/${task}/${task}.npz" ]] && return 0
  return 1
}

cw_tasks=()
mw_tasks=()
if [[ "${TEACHER_SOURCE}" == "continual_world_sac" ]]; then
  cw_tasks=("${all_tasks[@]}") # all tasks are from ContinualWorld SAC teachers
elif [[ "${TEACHER_SOURCE}" == "metaworld_algorithms" ]]; then
  mw_tasks=("${all_tasks[@]}") # all tasks are from MetaWorld algorithms teachers
elif [[ "${TEACHER_SOURCE}" == "mixed" ]]; then
  split_csv "${CW_TEACHER_TASKS}" cw_tasks
  if [[ -n "${METAWORLD_TEACHER_TASKS// /}" ]]; then
    split_csv "${METAWORLD_TEACHER_TASKS}" mw_tasks
  else
    for task in "${all_tasks[@]}"; do
      if ! contains_task "${task}" "${cw_tasks[@]}"; then
        mw_tasks+=("${task}")
      fi
    done
  fi
fi

cw_tasks_csv="$(join_csv "${cw_tasks[@]}")"
mw_tasks_csv="$(join_csv "${mw_tasks[@]}")"

# 1. Collection of offline data from Metaworld_algorithms teachers
if [[ "${#mw_tasks[@]}" -gt 0 ]]; then
  for task in "${mw_tasks[@]}"; do
    if [[ ! -d "${TEACHER_DIR}/${task}" ]]; then
      echo "[CW-v1] Missing teacher checkpoint: ${TEACHER_DIR}/${task}" >&2
      exit 3
    fi
  done
  conda activate "${CONDA_METAWORLD_ENV}"
  echo "[CW-v1] collecting/checking metaworld_algorithms offline data: tasks=${mw_tasks_csv}, teacher_dir=${TEACHER_DIR}, output_dir=${OFFLINE_DATA_DIR}, steps=${OFFLINE_NUM_STEPS}"
  mw_collect_cmd=(
    python "${SUPERLONGCPD_DIR}/examples/cw_v1/collect_teacher_offline_data.py"
    --teacher-dir "${TEACHER_DIR}" \
    --output-dir "${OFFLINE_DATA_DIR}" \
    --tasks "${mw_tasks_csv}" \
    --num-steps "${OFFLINE_NUM_STEPS}" \
    --max-episode-attempts "${OFFLINE_MAX_COLLECTION_EPISODES}" \
    --max-collect-devices "${OFFLINE_MAX_COLLECT_DEVICES}" \
    --collect-workers-per-device "${OFFLINE_COLLECT_WORKERS_PER_DEVICE}"
  )
  if [[ "${OFFLINE_SKIP_EXISTING}" =~ ^(true|1|yes|y)$ ]]; then
    mw_collect_cmd+=(--skip-existing)
  else
    mw_collect_cmd+=(--no-skip-existing)
  fi
  "${mw_collect_cmd[@]}"
fi

# 2. Collection of offline data from ContinualWorld SAC teachers
if [[ "${#cw_tasks[@]}" -gt 0 ]]; then
  conda activate "${CONDA_CW_ENV}"
  echo "[CW-v1] collecting/checking ContinualWorld SAC offline data: tasks=${cw_tasks_csv}, teacher_root=${CW_SAC_TEACHER_ROOT}, output_dir=${OFFLINE_DATA_DIR}, episodes=${OFFLINE_NUM_EPISODES}"
  python "${CONTINUAL_WORLD_ROOT}/collect_cw_v1_sac_offline_data.py" \
    --tasks "${cw_tasks_csv}" \
    --teacher-root "${CW_SAC_TEACHER_ROOT}" \
    --output-dir "${OFFLINE_DATA_DIR}" \
    --num-episodes "${OFFLINE_NUM_EPISODES}" \
    --max-episode-attempts "${OFFLINE_MAX_COLLECTION_EPISODES}" \
    --skip-existing "${OFFLINE_SKIP_EXISTING}"
fi

# 3. Check if all tasks have offline data
missing_offline_tasks=()
for task in "${all_tasks[@]}"; do
  if ! has_offline_data "${task}"; then
    missing_offline_tasks+=("${task}")
  fi
done

if [[ "${#missing_offline_tasks[@]}" -gt 0 ]]; then
  missing_offline_csv="$(join_csv "${missing_offline_tasks[@]}")"
  echo "[CW-v1] offline data is incomplete, so CPD training will not start yet." >&2
  echo "[CW-v1] missing offline tasks: ${missing_offline_csv}" >&2
  echo "[CW-v1] train the missing teachers and rerun this script; existing offline data will be skipped." >&2
  exit 0
fi

echo "[CW-v1] student train: benchmark=${BENCHMARK}, GPUs=${CUDA_VISIBLE_DEVICES}, xla_mem_fraction=${XLA_PYTHON_CLIENT_MEM_FRACTION}, experiment=${EXPERIMENT}, run_name=${RUN_NAME}, teacher_source=${TEACHER_SOURCE}, use_trac=${USE_TRAC}"

# 4. Train the student model with CPD.  ContinualWorldV1Config creates
# the legacy gym environments from continual_world, so the training process
# must use the CW environment (the MetaWorld environment is only needed for
# collecting metaworld_algorithms teacher data above).
conda activate "${CONDA_CW_ENV}"
cmd=(
  python "${TRAIN_ENTRYPOINT}"
  --data-dir "${DATA_DIR}"
  --seed "${SEED}"
  --teacher-dir "${TEACHER_DIR}"
  --teacher-source "offline"
  --continual-world-root "${CONTINUAL_WORLD_ROOT}"
  --offline-data-dir "${OFFLINE_DATA_DIR}"
)
cmd+=(--run-name "${RUN_NAME}")
cmd+=(--experiment "${EXPERIMENT}")
cmd+=(--eval-frequency "${EVAL_FREQUENCY}")
cmd+=(--eval-num-episodes "${EVAL_NUM_EPISODES}")
if [[ "${EXPERIMENT}" == "cpd_er" ]]; then
  cmd+=(--ft-reference-eval-path "${FT_REFERENCE_EVAL_PATH}")
fi
if [[ "${USE_TRAC}" =~ ^(true|1|yes|y)$ ]]; then
  cmd+=(--use-trac)
else
  cmd+=(--no-use-trac)
fi

"${cmd[@]}"
