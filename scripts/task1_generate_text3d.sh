#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "Usage: bash scripts/task1_generate_text3d.sh <prompt> <output_dir>"
  exit 1
fi

PROMPT="$1"
mkdir -p "$2"
OUTPUT_DIR="$(cd "$(dirname "$2")" && pwd)/$(basename "$2")"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
THREESTUDIO_DIR="${ROOT_DIR}/third_party/threestudio"
PYTHON_BIN="${PYTHON_BIN:-python}"
SD_MODEL_DIR="${SD_MODEL_DIR:-/root/autodl-tmp/huggingface/models/stable-diffusion-2-1-base}"
PROMPT_PROCESSOR_SPAWN="${PROMPT_PROCESSOR_SPAWN:-false}"
TAG="object_b"

export WANDB_MODE="${WANDB_MODE:-disabled}"

if [ ! -d "${THREESTUDIO_DIR}" ]; then
  echo "threestudio repo not found. Run: bash scripts/setup_external_repos.sh"
  exit 1
fi

cd "${THREESTUDIO_DIR}"

TRAIN_ARGS=(
  --config configs/dreamfusion-sd.yaml
  --train
  --gpu 0
  "system.prompt_processor.prompt=${PROMPT}"
  "exp_root_dir=${OUTPUT_DIR}"
  "tag=${TAG}"
  "system.prompt_processor.spawn=${PROMPT_PROCESSOR_SPAWN}"
)

if [ -d "${SD_MODEL_DIR}" ]; then
  TRAIN_ARGS+=(
    "system.guidance.pretrained_model_name_or_path=${SD_MODEL_DIR}"
    "system.prompt_processor.pretrained_model_name_or_path=${SD_MODEL_DIR}"
  )
else
  echo "Warning: SD_MODEL_DIR not found: ${SD_MODEL_DIR}" >&2
  echo "Falling back to the model path configured by threestudio." >&2
fi

"${PYTHON_BIN}" launch.py "${TRAIN_ARGS[@]}"

TRIAL_DIR="$(find "${OUTPUT_DIR}/dreamfusion-sd" -mindepth 1 -maxdepth 1 -type d -name "${TAG}*" | sort | tail -n 1)"

if [ -z "${TRIAL_DIR}" ] || [ ! -f "${TRIAL_DIR}/configs/parsed.yaml" ]; then
  echo "Could not find threestudio parsed config under ${OUTPUT_DIR}/dreamfusion-sd/${TAG}*" >&2
  find "${OUTPUT_DIR}/dreamfusion-sd" -maxdepth 3 -type f -name "parsed.yaml" -print >&2 || true
  exit 1
fi

"${PYTHON_BIN}" launch.py \
  --config "${TRIAL_DIR}/configs/parsed.yaml" \
  --export \
  --gpu 0 \
  resume="${TRIAL_DIR}/ckpts/last.ckpt" \
  system.exporter_type=mesh-exporter \
  system.exporter.fmt=obj

mkdir -p "${OUTPUT_DIR}/export"
EXPORTED_OBJ="$(find "${TRIAL_DIR}" -type f -name "*.obj" | sort | tail -n 1 || true)"
if [ -n "${EXPORTED_OBJ}" ] && [ -f "${EXPORTED_OBJ}" ]; then
  cp "${EXPORTED_OBJ}" "${OUTPUT_DIR}/export/model.obj"
  echo "exported_model=${OUTPUT_DIR}/export/model.obj" > "${OUTPUT_DIR}/export/manifest.txt"
else
  echo "No exported OBJ found under ${TRIAL_DIR}. Check threestudio export logs." >&2
  exit 1
fi

echo "Text-to-3D asset output written to ${OUTPUT_DIR}"