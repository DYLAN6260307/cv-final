#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "Usage: bash scripts/task1_prepare_colmap.sh <input_scene_dir> <output_colmap_dir>"
  echo "Expected images under <input_scene_dir>/images"
  exit 1
fi

INPUT_DIR="$1"
OUTPUT_DIR="$2"
IMAGE_DIR="${INPUT_DIR}/images"
DB_PATH="${OUTPUT_DIR}/database.db"
SPARSE_DIR="${OUTPUT_DIR}/sparse"
DENSE_DIR="${OUTPUT_DIR}/dense"

mkdir -p "${OUTPUT_DIR}" "${SPARSE_DIR}" "${DENSE_DIR}"

if [ ! -d "${IMAGE_DIR}" ]; then
  echo "Image directory not found: ${IMAGE_DIR}"
  exit 1
fi

colmap feature_extractor \
  --database_path "${DB_PATH}" \
  --image_path "${IMAGE_DIR}" \
  --ImageReader.single_camera 1 \
  --SiftExtraction.use_gpu 0

colmap exhaustive_matcher \
  --database_path "${DB_PATH}" \
  --SiftMatching.use_gpu 0

colmap mapper \
  --database_path "${DB_PATH}" \
  --image_path "${IMAGE_DIR}" \
  --output_path "${SPARSE_DIR}"

colmap image_undistorter \
  --image_path "${IMAGE_DIR}" \
  --input_path "${SPARSE_DIR}/0" \
  --output_path "${DENSE_DIR}" \
  --output_type COLMAP

echo "COLMAP data prepared at ${DENSE_DIR}"

