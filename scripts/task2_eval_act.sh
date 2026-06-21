#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 3 ]; then
  echo "Usage: bash scripts/task2_eval_act.sh <policy_path> <eval_data_or_env> <output_dir>"
  exit 1
fi

POLICY_PATH="$1"
EVAL_TARGET="$2"
OUTPUT_DIR="$3"
EPISODES="${CALVIN_EVAL_EPISODES:-100}"
DEVICE="${ACT_DEVICE:-cuda}"
PERTURB="${CALVIN_VISUAL_PERTURB:-none}"
PYTHON_BIN="${PYTHON_BIN:-python}"

mkdir -p "${OUTPUT_DIR}"

cat > "${OUTPUT_DIR}/eval_config.txt" <<EOF
policy_path=${POLICY_PATH}
eval_target=${EVAL_TARGET}
output_dir=${OUTPUT_DIR}
episodes=${EPISODES}
device=${DEVICE}
visual_perturb=${PERTURB}
EOF

if [ -n "${LEROBOT_EVAL_CMD:-}" ]; then
  export POLICY_PATH EVAL_TARGET OUTPUT_DIR EPISODES DEVICE PERTURB
  bash -lc "${LEROBOT_EVAL_CMD}"
elif command -v lerobot-eval >/dev/null 2>&1; then
  lerobot-eval \
    --policy.path="${POLICY_PATH}" \
    --policy.device="${DEVICE}" \
    --env.type=calvin \
    --env.calvin_root="${EVAL_TARGET}" \
    --eval.n_episodes="${EPISODES}" \
    --output_dir="${OUTPUT_DIR}"
elif "${PYTHON_BIN}" -m lerobot.scripts.eval --help >/dev/null 2>&1; then
  "${PYTHON_BIN}" -m lerobot.scripts.eval \
    --policy.path="${POLICY_PATH}" \
    --policy.device="${DEVICE}" \
    --env.type=calvin \
    --env.calvin_root="${EVAL_TARGET}" \
    --eval.n_episodes="${EPISODES}" \
    --output_dir="${OUTPUT_DIR}"
else
  cat > "${OUTPUT_DIR}/EVAL_COMMAND_REQUIRED.txt" <<EOF
No compatible LeRobot evaluation entry point was found.

Set LEROBOT_EVAL_CMD to the exact CALVIN rollout command provided by the
course/server environment. The command can use these exported variables:

POLICY_PATH=${POLICY_PATH}
EVAL_TARGET=${EVAL_TARGET}
OUTPUT_DIR=${OUTPUT_DIR}
EPISODES=${EPISODES}
DEVICE=${DEVICE}
PERTURB=${PERTURB}

The evaluation output should include metrics.json, eval_results.json, or log
lines containing Success Rate and Action L1 so collect_experiment_results.py
can pick them up automatically.
EOF
  echo "No compatible LeRobot evaluation entry point found. See ${OUTPUT_DIR}/EVAL_COMMAND_REQUIRED.txt"
  exit 2
fi

echo "ACT evaluation output written to ${OUTPUT_DIR}"
