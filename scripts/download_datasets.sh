#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  bash scripts/download_datasets.sh mipnerf360 <output_root> <scene>
  bash scripts/download_datasets.sh calvin <output_root> <ABCD|ABC|D|debug>
  bash scripts/download_datasets.sh calvin_lerobot <output_root> <A|B|C|D|ABC|ABCD|all>

Examples:
  bash scripts/download_datasets.sh mipnerf360 data/task1/background garden
  bash scripts/download_datasets.sh mipnerf360 data/task1/background counter
  bash scripts/download_datasets.sh calvin data/task2/calvin ABCD
  bash scripts/download_datasets.sh calvin data/task2/calvin debug
  bash scripts/download_datasets.sh calvin_lerobot data/task2/lerobot ABCD
  bash scripts/download_datasets.sh calvin_lerobot data/task2/lerobot all
EOF
}

if [ "$#" -lt 1 ]; then
  usage
  exit 1
fi

DATASET="$1"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="${SCRIPT_DIR}"
while [[ "${ROOT_DIR}" != "/" && ! -f "${ROOT_DIR}/environment.yml" ]]; do
  ROOT_DIR="$(dirname "${ROOT_DIR}")"
done
if [[ ! -f "${ROOT_DIR}/environment.yml" ]]; then
  echo "Could not locate repository root containing environment.yml" >&2
  exit 1
fi

download_mipnerf360() {
  if [ "$#" -lt 2 ]; then
    usage
    exit 1
  fi

  local output_root="$1"
  local scene="$2"
  local url="https://storage.googleapis.com/gresearch/refraw360/360_v2.zip"
  local archive="${output_root}/360_v2.zip"
  local target="${output_root}/${scene}"

  mkdir -p "${output_root}"

  if [ -d "${target}" ]; then
    echo "[skip] ${target} already exists"
    return
  fi

  if [ ! -f "${archive}" ]; then
    echo "[download] Mip-NeRF 360 standard scenes"
    curl -L "${url}" -o "${archive}"
  else
    echo "[skip] archive already exists: ${archive}"
  fi

  echo "[extract] scene ${scene}"
  unzip -q "${archive}" "${scene}/*" -d "${output_root}" || {
    echo "Scene ${scene} was not found in ${archive}."
    echo "Try one of: bicycle, bonsai, counter, garden, kitchen, room, stump."
    exit 1
  }

  echo "Mip-NeRF 360 scene ready: ${target}"
}

download_calvin() {
  if [ "$#" -lt 2 ]; then
    usage
    exit 1
  fi

  local output_root="$1"
  local split="$2"
  local third_party="${ROOT_DIR}/third_party"
  local calvin_repo="${third_party}/calvin"

  mkdir -p "${output_root}" "${third_party}"

  if [ ! -d "${calvin_repo}/.git" ]; then
    git clone --recurse-submodules https://github.com/mees/calvin.git "${calvin_repo}"
  else
    echo "[skip] CALVIN repo already exists: ${calvin_repo}"
  fi

  (
    cd "${calvin_repo}/dataset"
    sh download_data.sh "${split}"
  )

  cat <<EOF
CALVIN download command finished.

Official script downloads into the CALVIN repository dataset directory:
  ${calvin_repo}/dataset

For this project, copy or symlink the resulting task folders under:
  ${output_root}

Example:
  ln -s ${calvin_repo}/dataset/task_ABC_D ${output_root}/task_ABC_D

The exact folder name depends on the selected split.
EOF
}

download_calvin_lerobot() {
  if [ "$#" -lt 2 ]; then
    usage
    exit 1
  fi

  local output_root="$1"
  local split="$2"
  local python_bin="${PYTHON_BIN:-python}"
  local cache_dir="${CALVIN_LEROBOT_CACHE_DIR:-${output_root}/hf_cache}"
  mkdir -p "${output_root}"

  prepare_hf_split() {
    local dataset_name="$1"
    shift
    "${python_bin}" scripts/task2_prepare_hf_calvin_lerobot.py \
      --output-root "${output_root}" \
      --dataset-name "${dataset_name}" \
      --cache-dir "${cache_dir}" \
      --splits "$@" \
      --overwrite
  }

  case "${split}" in
    A|a)
      prepare_hf_split local__calvin_env_a A
      ;;
    B|b)
      prepare_hf_split local__calvin_env_b B
      ;;
    C|c)
      prepare_hf_split local__calvin_env_c C
      ;;
    ABC|abc)
      prepare_hf_split local__calvin_env_abc A B C
      ;;
    D|d)
      prepare_hf_split local__calvin_env_d D
      ;;
    ABCD|abcd|separate)
      prepare_hf_split local__calvin_env_a A
      prepare_hf_split local__calvin_env_b B
      prepare_hf_split local__calvin_env_c C
      prepare_hf_split local__calvin_env_d D
      ;;
    all|ALL)
      prepare_hf_split local__calvin_env_b B
      prepare_hf_split local__calvin_env_abc A B C
      prepare_hf_split local__calvin_env_d D
      ;;
    *)
      usage
      exit 1
      ;;
  esac
}

case "${DATASET}" in
  mipnerf360)
    shift
    download_mipnerf360 "$@"
    ;;
  calvin)
    shift
    download_calvin "$@"
    ;;
  calvin_lerobot|calvin-lerobot)
    shift
    download_calvin_lerobot "$@"
    ;;
  *)
    usage
    exit 1
    ;;
esac
