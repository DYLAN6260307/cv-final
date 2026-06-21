#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "Usage: bash scripts/task1_train_2dgs.sh <data_dir> <output_dir> [iterations]"
  exit 1
fi

DATA_DIR="$1"
OUTPUT_DIR="$2"
ITERATIONS="${3:-30000}"
PYTHON_BIN="${PYTHON_BIN:-python}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TWO_DGS_DIR="${ROOT_DIR}/third_party/2d-gaussian-splatting"

if [ ! -d "${TWO_DGS_DIR}" ]; then
  echo "2DGS repo not found. Run: bash scripts/setup_external_repos.sh"
  exit 1
fi

mkdir -p "${OUTPUT_DIR}"

"${PYTHON_BIN}" "${TWO_DGS_DIR}/train.py" \
  -s "${DATA_DIR}" \
  -m "${OUTPUT_DIR}" \
  --iterations "${ITERATIONS}" \
  --eval

"${PYTHON_BIN}" "${TWO_DGS_DIR}/render.py" \
  -s "${DATA_DIR}" \
  -m "${OUTPUT_DIR}" \
  --iteration "${ITERATIONS}"

"${PYTHON_BIN}" "${TWO_DGS_DIR}/metrics.py" \
  -m "${OUTPUT_DIR}" || true

echo "2DGS output written to ${OUTPUT_DIR}"

