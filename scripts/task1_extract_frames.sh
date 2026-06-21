#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "Usage: bash scripts/task1_extract_frames.sh <video_path> <output_image_dir> [fps]"
  exit 1
fi

VIDEO_PATH="$1"
OUTPUT_DIR="$2"
FPS="${3:-3}"

mkdir -p "${OUTPUT_DIR}"

ffmpeg -i "${VIDEO_PATH}" \
  -vf "fps=${FPS},scale='min(iw,1600)':-2" \
  -q:v 2 \
  "${OUTPUT_DIR}/%06d.jpg"

echo "Frames extracted to ${OUTPUT_DIR}"

