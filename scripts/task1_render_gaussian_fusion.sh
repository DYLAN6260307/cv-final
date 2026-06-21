#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
TWO_DGS_DIR="${ROOT_DIR}/third_party/2d-gaussian-splatting"

BACKGROUND_DATA="${1:-data/task1/background/counter}"
BACKGROUND_MODEL="${2:-outputs/task1/background_counter_2dgs}"
OUTPUT_MODEL="${3:-outputs/task1/fusion_gaussian_2dgs}"
ITERATION="${4:-30000}"

BACKGROUND_PLY="${BACKGROUND_MODEL}/point_cloud/iteration_${ITERATION}/point_cloud.ply"
OUTPUT_PLY="${OUTPUT_MODEL}/point_cloud/iteration_${ITERATION}/point_cloud.ply"
OBJECT_A_PLY="outputs/task1/object_a_2dgs/point_cloud/iteration_${ITERATION}/point_cloud.ply"
OBJECT_A_MESH="outputs/task1/object_a_2dgs/train/ours_${ITERATION}/fuse_post.ply"
OBJECT_B_MESH="outputs/task1/object_b_text3d/export/model.obj"
OBJECT_C_MESH="outputs/task1/object_c_magic123/export/model.obj"

if [ ! -d "${TWO_DGS_DIR}" ]; then
  echo "2DGS repo not found: ${TWO_DGS_DIR}" >&2
  exit 1
fi

mkdir -p "${OUTPUT_MODEL}/point_cloud/iteration_${ITERATION}"

args=(
  --background-ply "${BACKGROUND_PLY}"
  --output-ply "${OUTPUT_PLY}"
  --manifest "${OUTPUT_MODEL}/fusion_manifest.json"
)

if [ -f "${OBJECT_A_MESH}" ]; then
  args+=(--object-a-mesh "${OBJECT_A_MESH}")
elif [ -f "${OBJECT_A_PLY}" ]; then
  args+=(--object-a-ply "${OBJECT_A_PLY}")
fi
if [ -f "${OBJECT_B_MESH}" ]; then
  args+=(--object-b-mesh "${OBJECT_B_MESH}")
fi
if [ -f "${OBJECT_C_MESH}" ]; then
  args+=(--object-c-mesh "${OBJECT_C_MESH}")
fi

"${PYTHON_BIN}" "${ROOT_DIR}/scripts/task1_gaussian_fuse.py" "${args[@]}"

"${PYTHON_BIN}" "${TWO_DGS_DIR}/render.py" \
  -s "${BACKGROUND_DATA}" \
  -m "${OUTPUT_MODEL}" \
  --iteration "${ITERATION}"

RENDER_DIR="${OUTPUT_MODEL}/train/ours_${ITERATION}/renders"
if command -v ffmpeg >/dev/null 2>&1 && [ -d "${RENDER_DIR}" ]; then
  ffmpeg -y -framerate 24 \
    -i "${RENDER_DIR}/%05d.png" \
    -vf "scale=1280:720:force_original_aspect_ratio=decrease,pad=1280:720:(ow-iw)/2:(oh-ih)/2,setsar=1" \
    -c:v libx264 -pix_fmt yuv420p \
    "${OUTPUT_MODEL}/gaussian_fusion.mp4"
fi

echo "Gaussian fusion model written to ${OUTPUT_MODEL}"
