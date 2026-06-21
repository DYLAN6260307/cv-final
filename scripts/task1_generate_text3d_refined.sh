#!/usr/bin/env bash
set -euo pipefail

OUTPUT_DIR="${1:-outputs/task1/object_b_text3d_refined}"
MAX_STEPS="${2:-${TEXT3D_REFINED_STEPS:-15000}}"

REFINED_PROMPT="${REFINED_PROMPT:-a cute small ceramic robot figurine, smooth white ceramic surface, simple rounded shape, high quality, clean geometry}"
REFINED_NEGATIVE_PROMPT="${REFINED_NEGATIVE_PROMPT:-low quality, blurry, noisy, floating parts, extra limbs, distorted, deformed, messy geometry, black artifacts, holes}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

bash scripts/task1_generate_text3d.sh \
  "${REFINED_PROMPT}" \
  "${OUTPUT_DIR}" \
  "${MAX_STEPS}" \
  "${REFINED_NEGATIVE_PROMPT}"
