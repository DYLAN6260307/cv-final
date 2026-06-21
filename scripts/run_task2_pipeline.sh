#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="${SCRIPT_DIR}"
while [[ "${ROOT_DIR}" != "/" && ! -f "${ROOT_DIR}/configs/experiments.yaml" ]]; do
  ROOT_DIR="$(dirname "${ROOT_DIR}")"
done
if [[ ! -f "${ROOT_DIR}/configs/experiments.yaml" ]]; then
  echo "Could not locate repository root containing configs/experiments.yaml" >&2
  exit 1
fi
cd "${ROOT_DIR}"

MODE="required"
if [[ $# -gt 0 && "$1" != --* ]]; then
  MODE="$1"
  shift
fi

RUNNER=(python scripts/experiment_runner.py --config configs/experiments.yaml --task task2)
COLLECT=(python scripts/collect_experiment_results.py --config configs/experiments.yaml --task task2)

case "${MODE}" in
  required|main)
    "${RUNNER[@]}" --tag required "$@"
    "${COLLECT[@]}"
    ;;
  all)
    "${RUNNER[@]}" "$@"
    "${COLLECT[@]}"
    ;;
  prepare|train|eval)
    "${RUNNER[@]}" --stage "${MODE}" "$@"
    "${COLLECT[@]}"
    ;;
  improvement|extra)
    "${RUNNER[@]}" --tag improvement --continue-on-failure "$@"
    "${COLLECT[@]}"
    ;;
  visual-shift)
    "${RUNNER[@]}" --tag visual_shift --continue-on-failure "$@"
    "${COLLECT[@]}"
    ;;
  chunk-ablation)
    "${RUNNER[@]}" --tag chunk_ablation --continue-on-failure "$@"
    "${COLLECT[@]}"
    ;;
  dry-run)
    "${RUNNER[@]}" --tag required --dry-run "$@"
    ;;
  list)
    "${RUNNER[@]}" --list "$@"
    ;;
  collect)
    "${COLLECT[@]}" "$@"
    ;;
  *)
    cat <<EOF
Usage: bash scripts/run_task2_pipeline.sh [mode] [runner args]

Modes:
  required        Run B-only and ABC conversion/training/eval required by the assignment.
  all             Run every Task 2 experiment in configs/experiments.yaml.
  prepare         Convert CALVIN data to LeRobot datasets.
  train           Run ACT training jobs.
  eval            Run zero-shot evaluation jobs.
  improvement     Run optional robustness/chunking experiments.
  visual-shift    Run only visual perturbation robustness tests.
  chunk-ablation  Run only action chunking ablation tests.
  dry-run         Print required commands without executing.
  list            List configured Task 2 experiments.
  collect         Rebuild report/tables/experiment_results.* from logs.

Useful runner args:
  --force --no-resume --continue-on-failure --start-at NAME --stop-after NAME
EOF
    exit 1
    ;;
esac
