#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
THIRD_PARTY="${ROOT_DIR}/third_party"
mkdir -p "${THIRD_PARTY}"

clone_if_missing() {
  local url="$1"
  local dir="$2"
  if [ -d "${dir}/.git" ]; then
    echo "[skip] ${dir} already exists"
  else
    echo "[clone] ${url} -> ${dir}"
    git clone "${url}" "${dir}"
  fi
}

clone_if_missing "https://github.com/hbb1/2d-gaussian-splatting.git" "${THIRD_PARTY}/2d-gaussian-splatting"
clone_if_missing "https://github.com/threestudio-project/threestudio.git" "${THIRD_PARTY}/threestudio"
clone_if_missing "https://github.com/guochengqian/Magic123.git" "${THIRD_PARTY}/Magic123"
clone_if_missing "https://github.com/huggingface/lerobot.git" "${THIRD_PARTY}/lerobot"

cat <<'EOF'

External repositories are cloned.

Next steps:
1. Follow each repository's installation guide on the GPU server.
2. Keep generated data, checkpoints, and renders under data/, outputs/, and weights/.
3. Record exact commit hashes in the final report.

EOF

