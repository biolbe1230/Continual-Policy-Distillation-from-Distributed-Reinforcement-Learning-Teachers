#!/usr/bin/env bash
### USAGE: bash tools/cw_v1_test_teacher_and_student.sh --gpus 0,1 --experiment cpd_er
set -euo pipefail

CONDA_CW_ENV="cw"
CONDA_METAWORLD_ENV="metaworld"
SUPERLONGCPD_DIR="/export/pgs/heqijun/SuperLongCPD"
TEACHER_DIR="${SUPERLONGCPD_DIR}/run_results/cw_v1_gsde_ppo_teachers"
DATA_DIR="${SUPERLONGCPD_DIR}/run_results"
CONTINUAL_WORLD_ROOT="/export/pgs/heqijun/continual_world"
EXPERIMENT="cpd_er"
BENCHMARK="cw10"
TEACHER_SOURCE="continual_world_sac"
CW_TEACHER_TASKS=""
METAWORLD_TEACHER_TASKS=""
CW_SAC_TEACHER_ROOT="${CONTINUAL_WORLD_ROOT}/cw_v1_sac_teachers"
OFFLINE_DATA_DIR="${DATA_DIR}/cw_v1_offline_data"
TEACHER_SUCCESS_PATH=""
FT_REFERENCE_EVAL_PATH=""
RUN_NAME=""
NUM_EPISODES="20"
STUDENT_GPUS="0,1,2,3"
XLA_PYTHON_CLIENT_PREALLOCATE="false"
XLA_PYTHON_CLIENT_MEM_FRACTION="0.80"
SLCPD_EVAL_WORKERS_PER_DEVICE="12"
MUJOCO_PY_MUJOCO_PATH="/export/pgs/heqijun/.mujoco/mujoco200"
MUJOCO_PY_MJKEY_PATH="/export/pgs/heqijun/.mujoco/mjkey.txt"
TF_ENABLE_ONEDNN_OPTS="0"
TF_CPP_MIN_LOG_LEVEL="3"
ABSL_MIN_LOG_LEVEL="3"
GLOG_minloglevel="3"
PYTHONWARNINGS="ignore::DeprecationWarning,ignore::PendingDeprecationWarning,ignore::FutureWarning,ignore::UserWarning"

source "${SUPERLONGCPD_DIR}/tools/cw_v1_osmesa_env.sh"

eval "$(conda shell.bash hook)"

cw_v1_prepare_osmesa

export SUPERLONGCPD_DIR
export MUJOCO_PY_MUJOCO_PATH
export MUJOCO_PY_MJKEY_PATH
export CUDA_VISIBLE_DEVICES="${STUDENT_GPUS}"
export XLA_PYTHON_CLIENT_PREALLOCATE
# export XLA_PYTHON_CLIENT_MEM_FRACTION
export SLCPD_EVAL_WORKERS_PER_DEVICE
export TF_ENABLE_ONEDNN_OPTS
export TF_CPP_MIN_LOG_LEVEL
export ABSL_MIN_LOG_LEVEL
export GLOG_minloglevel
export PYTHONUNBUFFERED="1"
export PYTHONPATH="${SUPERLONGCPD_DIR}:${CONTINUAL_WORLD_ROOT}"
export LD_LIBRARY_PATH="${CW_OSMESA_ROOT}/usr/lib/x86_64-linux-gnu:${MUJOCO_PY_MUJOCO_PATH}/bin"
export PYTHONWARNINGS

if [[ ! -d "${MUJOCO_PY_MUJOCO_PATH}" ]]; then
  echo "[CW-v1] Missing MuJoCo 2.0 at ${MUJOCO_PY_MUJOCO_PATH}" >&2
  exit 2
fi

run_python_quiet() {
  python "$@" 2> >(
    grep -Ev \
      -e '<frozen importlib\._bootstrap>:283: DeprecationWarning: the load_module\(\) method is deprecated' \
      -e 'WARNING: All log messages before absl::InitializeLog\(\) is called are written to STDERR' \
      -e 'oneDNN custom operations are on' \
      >&2
  )
}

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
    --ft-reference-eval-path)
      FT_REFERENCE_EVAL_PATH="$2"
      shift 2
      ;;
    --ft-reference-eval-path=*)
      FT_REFERENCE_EVAL_PATH="${1#*=}"
      shift
      ;;
    *)
      echo "[CW-v1] Unsupported argument: $1" >&2
      echo "[CW-v1] Only --gpus/--student-gpus, --experiment/--experiments, --benchmark, --run-name, and --ft-reference-eval-path are accepted. Edit this bash file for other settings." >&2
      exit 6
      ;;
  esac
done

if [[ -z "${RUN_NAME}" ]]; then
  RUN_NAME="${BENCHMARK}_v1_${EXPERIMENT}"
fi

TEST_ENTRYPOINT="${SUPERLONGCPD_DIR}/examples/cw_v1/test_cw.py"
if [[ "${BENCHMARK}" == "cw20" ]]; then
  TEST_ENTRYPOINT="${SUPERLONGCPD_DIR}/examples/cw_v1/test_cw20.py"
fi

if [[ ! "${TEACHER_SOURCE}" =~ ^(mixed|offline|continual_world_sac|metaworld_algorithms)$ ]]; then
  echo "[CW-v1] Unsupported teacher-source: ${TEACHER_SOURCE}" >&2
  exit 5
fi

if [[ -z "${TEACHER_SUCCESS_PATH}" ]]; then
  TEACHER_SUCCESS_PATH="${DATA_DIR}/${RUN_NAME}/teacher_eval_meta.json"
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

has_eval_record() {
  local path="$1"
  [[ -s "${path}" ]]
}

cw_tasks=()
mw_tasks=()
if [[ "${TEACHER_SOURCE}" == "continual_world_sac" ]]; then
  cw_tasks=("${all_tasks[@]}")
elif [[ "${TEACHER_SOURCE}" == "metaworld_algorithms" ]]; then
  mw_tasks=("${all_tasks[@]}")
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

teacher_eval_inputs=()
mkdir -p "$(dirname "${TEACHER_SUCCESS_PATH}")"
if has_eval_record "${TEACHER_SUCCESS_PATH}"; then
  echo "[CW-v1] reusing merged teacher eval: ${TEACHER_SUCCESS_PATH}"
else
  teacher_eval_tmp_dir="${TMPDIR:-/tmp}/cw_v1_teacher_eval_${RUN_NAME}_$$"
  mkdir -p "${teacher_eval_tmp_dir}"
  if [[ "${#mw_tasks[@]}" -gt 0 ]]; then
    mw_teacher_success_path="${teacher_eval_tmp_dir}/metaworld_algorithms.json"
    mw_teacher_cache_path="${DATA_DIR}/${RUN_NAME}/cw_v1_teacher_eval_metaworld_algorithms.json"
    if has_eval_record "${mw_teacher_cache_path}"; then
      echo "[CW-v1] reusing legacy metaworld_algorithms teacher eval: ${mw_teacher_cache_path}"
      teacher_eval_inputs+=("${mw_teacher_cache_path}")
    else
      conda activate "${CONDA_METAWORLD_ENV}"
      echo "[CW-v1] testing metaworld_algorithms teachers: tasks=${mw_tasks_csv}, teacher_dir=${TEACHER_DIR}, output=${mw_teacher_success_path}"
      run_python_quiet "${SUPERLONGCPD_DIR}/examples/cw_v1/eval_teacher_dir.py" \
        --teacher-dir "${TEACHER_DIR}" \
        --output-path "${mw_teacher_success_path}" \
        --tasks "${mw_tasks_csv}" \
        --num-episodes "${NUM_EPISODES}"
      teacher_eval_inputs+=("${mw_teacher_success_path}")
    fi
  fi

  if [[ "${#cw_tasks[@]}" -gt 0 ]]; then
    cw_teacher_success_path="${teacher_eval_tmp_dir}/continual_world_sac.json"
    cw_teacher_cache_path="${DATA_DIR}/${RUN_NAME}/cw_v1_teacher_eval_continual_world_sac.json"
    if has_eval_record "${cw_teacher_cache_path}"; then
      echo "[CW-v1] reusing legacy ContinualWorld SAC teacher eval: ${cw_teacher_cache_path}"
      teacher_eval_inputs+=("${cw_teacher_cache_path}")
    else
      conda activate "${CONDA_CW_ENV}"
      mkdir -p "$(dirname "${TEACHER_SUCCESS_PATH}")"
      echo "[CW-v1] testing ContinualWorld SAC teachers: tasks=${cw_tasks_csv}, teacher_root=${CW_SAC_TEACHER_ROOT}, output=${cw_teacher_success_path}"
      run_python_quiet "${CONTINUAL_WORLD_ROOT}/test_cw_v1_sac_teachers.py" \
        --tasks "${cw_tasks_csv}" \
        --teacher-root "${CW_SAC_TEACHER_ROOT}" \
        --output-path "${cw_teacher_success_path}" \
        --num-episodes "${NUM_EPISODES}"
      teacher_eval_inputs+=("${cw_teacher_success_path}")
    fi
  fi

  if [[ "${#teacher_eval_inputs[@]}" -gt 0 ]]; then
    conda activate "${CONDA_METAWORLD_ENV}"
    run_python_quiet "${SUPERLONGCPD_DIR}/examples/cw_v1/merge_teacher_success.py" \
      --output-path "${TEACHER_SUCCESS_PATH}" \
      --input-paths "${teacher_eval_inputs[@]}"
  fi
fi

echo "[CW-v1] student/test: benchmark=${BENCHMARK}, GPUs=${CUDA_VISIBLE_DEVICES}, xla_mem_fraction=${XLA_PYTHON_CLIENT_MEM_FRACTION}, eval_workers_per_device=${SLCPD_EVAL_WORKERS_PER_DEVICE}, experiment=${EXPERIMENT}, run_name=${RUN_NAME}, teacher_source=${TEACHER_SOURCE}"

conda activate "${CONDA_CW_ENV}"
cmd=(
  python "${TEST_ENTRYPOINT}"
  --data-dir "${DATA_DIR}"
  --teacher-dir "${TEACHER_DIR}"
  --teacher-source "offline"
  --continual-world-root "${CONTINUAL_WORLD_ROOT}"
  --offline-data-dir "${OFFLINE_DATA_DIR}"
  --teacher-success-path "${TEACHER_SUCCESS_PATH}"
  --num-episodes "${NUM_EPISODES}"
)
cmd+=(--run-name "${RUN_NAME}")
cmd+=(--experiment "${EXPERIMENT}")
if [[ -n "${FT_REFERENCE_EVAL_PATH}" ]]; then
  cmd+=(--ft-reference-eval-path "${FT_REFERENCE_EVAL_PATH}")
fi

run_python_quiet "${cmd[@]:1}"
