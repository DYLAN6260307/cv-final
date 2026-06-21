#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "Usage: bash scripts/task2_train_act.sh <dataset_repo_id> <output_dir> [dataset_root]"
  exit 1
fi

DATASET_REPO_ID="$1"
OUTPUT_DIR="$2"
DATASET_ROOT="${3:-${ACT_DATASET_ROOT:-}}"
JOB_NAME="$(basename "${OUTPUT_DIR}")"
OUTPUT_PARENT="$(dirname "${OUTPUT_DIR}")"
DEVICE="${ACT_DEVICE:-cuda}"
BATCH_SIZE="${ACT_BATCH_SIZE:-32}"
STEPS="${ACT_STEPS:-100000}"
CHUNK_SIZE="${ACT_CHUNK_SIZE:-100}"
N_ACTION_STEPS="${ACT_N_ACTION_STEPS:-${CHUNK_SIZE}}"
LR="${ACT_LR:-1e-4}"
WEIGHT_DECAY="${ACT_WEIGHT_DECAY:-1e-4}"
NUM_WORKERS="${ACT_NUM_WORKERS:-8}"
WANDB_ENABLE="${WANDB_ENABLE:-true}"
DATASET_ROOT_ARGS=()

if [ -n "${DATASET_ROOT}" ]; then
  DATASET_ROOT_ARGS=(--dataset.root="${DATASET_ROOT}")
fi

export WANDB_MODE="${WANDB_MODE:-offline}"
export WANDB_PROJECT="${WANDB_PROJECT:-cv-final-hw3}"
export WANDB_DIR="${WANDB_DIR:-${OUTPUT_PARENT}/_wandb/${JOB_NAME}}"
export WANDB_NAME="${WANDB_NAME:-${JOB_NAME}}"
export WANDB_CONSOLE="${WANDB_CONSOLE:-off}"
export WANDB_SILENT="${WANDB_SILENT:-true}"
mkdir -p "${WANDB_DIR}"
RUN_LOG_DIR="${ACT_RUN_LOG_DIR:-${OUTPUT_PARENT}/_run_logs/${JOB_NAME}}"
mkdir -p "${RUN_LOG_DIR}"
RUN_LOG="${RUN_LOG_DIR}/train_$(date +%Y%m%d-%H%M%S).log"

exec > >(tee -a "${RUN_LOG}") 2>&1

echo "[task2_train_act] $(date -Is)"
echo "[task2_train_act] dataset_repo_id=${DATASET_REPO_ID}"
echo "[task2_train_act] dataset_root=${DATASET_ROOT}"
echo "[task2_train_act] output_dir=${OUTPUT_DIR}"
echo "[task2_train_act] job_name=${JOB_NAME}"
echo "[task2_train_act] device=${DEVICE}"
echo "[task2_train_act] batch_size=${BATCH_SIZE}"
echo "[task2_train_act] steps=${STEPS}"
echo "[task2_train_act] chunk_size=${CHUNK_SIZE}"
echo "[task2_train_act] n_action_steps=${N_ACTION_STEPS}"
echo "[task2_train_act] lr=${LR}"
echo "[task2_train_act] weight_decay=${WEIGHT_DECAY}"
echo "[task2_train_act] num_workers=${NUM_WORKERS}"
echo "[task2_train_act] wandb_enable=${WANDB_ENABLE}"
echo "[task2_train_act] wandb_mode=${WANDB_MODE}"
echo "[task2_train_act] wandb_project=${WANDB_PROJECT}"
echo "[task2_train_act] wandb_dir=${WANDB_DIR}"

if ! command -v lerobot-train >/dev/null 2>&1; then
  echo "ERROR: lerobot-train was not found in PATH. Activate the LeRobot environment first."
  exit 127
fi

if [ "${WANDB_ENABLE}" = "true" ] && [ "${WANDB_MODE}" = "offline" ] && command -v wandb >/dev/null 2>&1; then
  wandb offline || true
fi

if [ -n "${DATASET_ROOT}" ] && [ ! -d "${DATASET_ROOT}" ]; then
  echo "ERROR: dataset root does not exist: ${DATASET_ROOT}"
  exit 2
fi

lerobot-train \
  --dataset.repo_id="${DATASET_REPO_ID}" \
  "${DATASET_ROOT_ARGS[@]}" \
  --policy.type=act \
  --output_dir="${OUTPUT_DIR}" \
  --job_name="${JOB_NAME}" \
  --policy.device="${DEVICE}" \
  --policy.repo_id="local/${JOB_NAME}" \
  --policy.push_to_hub=false \
  --wandb.enable="${WANDB_ENABLE}" \
  --batch_size="${BATCH_SIZE}" \
  --steps="${STEPS}" \
  --policy.chunk_size="${CHUNK_SIZE}" \
  --policy.n_action_steps="${N_ACTION_STEPS}" \
  --optimizer.lr="${LR}" \
  --optimizer.weight_decay="${WEIGHT_DECAY}" \
  --num_workers="${NUM_WORKERS}"

cat > "${OUTPUT_DIR}/run_config.txt" <<EOF
dataset_repo_id=${DATASET_REPO_ID}
dataset_root=${DATASET_ROOT}
job_name=${JOB_NAME}
device=${DEVICE}
batch_size=${BATCH_SIZE}
steps=${STEPS}
chunk_size=${CHUNK_SIZE}
n_action_steps=${N_ACTION_STEPS}
lr=${LR}
weight_decay=${WEIGHT_DECAY}
num_workers=${NUM_WORKERS}
run_log=${RUN_LOG}
wandb_enable=${WANDB_ENABLE}
wandb_mode=${WANDB_MODE}
wandb_project=${WANDB_PROJECT}
wandb_dir=${WANDB_DIR}
wandb_name=${WANDB_NAME}
EOF

cat > "${OUTPUT_DIR}/logging_readme.txt" <<EOF
This run uses WandB in ${WANDB_MODE} mode.

Expected local WandB files:
  ${WANDB_DIR}

If WANDB_MODE=offline, sync after training with:
  wandb sync ${WANDB_DIR}/offline-run-*

Experiment runner stdout/stderr logs are under:
  outputs/experiments/logs/

This script also mirrors stdout/stderr to:
  ${RUN_LOG}
EOF

echo "ACT training output written to ${OUTPUT_DIR}"
