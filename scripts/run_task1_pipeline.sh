#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

MODE="required"
if [[ $# -gt 0 && "$1" != --* ]]; then
  MODE="$1"
  shift
fi

RUNNER=(python scripts/experiment_runner.py --config configs/experiments.yaml --task task1)
COLLECT=(python scripts/collect_experiment_results.py --config configs/experiments.yaml --task task1)

case "${MODE}" in
  required|final)
    "${RUNNER[@]}" --tag required "$@"
    "${COLLECT[@]}"
    ;;
  all)
    "${RUNNER[@]}" "$@"
    "${COLLECT[@]}"
    ;;
  smoke)
    "${RUNNER[@]}" --tag smoke "$@"
    "${COLLECT[@]}"
    ;;
  prepare|train|generate|render)
    "${RUNNER[@]}" --stage "${MODE}" "$@"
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
Usage: bash scripts/run_task1_pipeline.sh [mode] [runner args]

Modes:
  required   Run the required Task 1 pipeline, skipping completed runs by default.
  all        Run every Task 1 experiment in configs/experiments.yaml.
  smoke      Run the short object-A 2DGS validation job.
  prepare    Run COLMAP preparation jobs.
  train      Run 2DGS training jobs.
  generate   Run AIGC asset generation jobs.
  render     Run fusion rendering jobs.
  dry-run    Print required commands without executing.
  list       List configured Task 1 experiments.
  collect    Rebuild report/tables/experiment_results.* from logs.

Useful runner args:
  --force --no-resume --continue-on-failure --start-at NAME --stop-after NAME
EOF
    exit 1
    ;;
esac