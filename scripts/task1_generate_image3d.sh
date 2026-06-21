#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "Usage: bash scripts/task1_generate_image3d.sh <input_image> <output_dir> [text_prompt]"
  exit 1
fi

INPUT_IMAGE="$1"
mkdir -p "$2"
OUTPUT_DIR="$(cd "$(dirname "$2")" && pwd)/$(basename "$2")"
TEXT_PROMPT="${3:-A high-resolution DSLR image of a clean foreground object}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MAGIC123_DIR="${ROOT_DIR}/third_party/Magic123"
PYTHON_BIN="${PYTHON_BIN:-python}"
JOB_NAME="$(basename "${OUTPUT_DIR}")"
WORK_DIR="${MAGIC123_DIR}/data/custom/${JOB_NAME}"

if [ ! -d "${MAGIC123_DIR}" ]; then
  echo "Magic123 repo not found. Run: bash scripts/setup_external_repos.sh"
  exit 1
fi

mkdir -p "${OUTPUT_DIR}" "${WORK_DIR}"
cp "${INPUT_IMAGE}" "${WORK_DIR}/main.png"
cd "${MAGIC123_DIR}"

"${PYTHON_BIN}" preprocess_image.py --path "${WORK_DIR}/main.png"

if [ -f "${WORK_DIR}/rgba.png" ]; then
  IMAGE_NAME="rgba.png"
else
  IMAGE_NAME="main.png"
fi

bash scripts/magic123/run_both_priors.sh \
  0 \
  nerf \
  dmtet \
  "${WORK_DIR}" \
  1 \
  1 \
  --text "${TEXT_PROMPT}" \
  --lambda_guidance 1 40

find out -path "*${JOB_NAME}*" -type f > "${OUTPUT_DIR}/artifact_paths.txt" || true
mkdir -p "${OUTPUT_DIR}/export"
EXPORTED_OBJ="$(find out -path "*${JOB_NAME}*" -type f -name "*.obj" | sort | tail -n 1 || true)"
if [ -z "${EXPORTED_OBJ}" ]; then
  EXPORTED_OBJ="$(find out -type f -name "*.obj" | sort | tail -n 1 || true)"
fi
if [ -n "${EXPORTED_OBJ}" ] && [ -f "${EXPORTED_OBJ}" ]; then
  cp "${EXPORTED_OBJ}" "${OUTPUT_DIR}/export/model.obj"
else
  echo "No exported OBJ found in Magic123 out/. Check artifact_paths.txt and export logs." >&2
  exit 1
fi

cat > "${OUTPUT_DIR}/run_record.txt" <<EOF
input_image=${INPUT_IMAGE}
work_dir=${WORK_DIR}
image_name=${IMAGE_NAME}
text_prompt=${TEXT_PROMPT}
magic123_job=${JOB_NAME}
exported_model=${OUTPUT_DIR}/export/model.obj
EOF

echo "Magic123 output record written to ${OUTPUT_DIR}"