#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3}"
MODE="${1:-auto}"
REQUIREMENTS_FILE="${REQUIREMENTS_FILE:-requirements.txt}"
TORCH_PACKAGES="${TORCH_PACKAGES:-torch torchvision torchaudio}"
DRY_RUN="${DRY_RUN:-0}"

usage() {
  cat <<'EOF'
Usage:
  bash install.sh [auto|cpu|cu118|cu126|cu128|rocm63]

Environment variables:
  PYTHON_BIN         Python executable to use. Default: python3
  REQUIREMENTS_FILE  Requirements file to install after torch. Default: requirements.txt
  TORCH_PACKAGES     Torch packages to install. Default: "torch torchvision torchaudio"
  DRY_RUN=1          Print pip commands without running them.

Examples:
  bash install.sh
  bash install.sh cpu
  bash install.sh cu128
  PYTHON_BIN=/path/to/venv/bin/python bash install.sh auto
EOF
}

if [[ "${MODE}" == "-h" || "${MODE}" == "--help" ]]; then
  usage
  exit 0
fi

require_python() {
  if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
    echo "Python executable not found: ${PYTHON_BIN}" >&2
    exit 1
  fi
}

pip_install() {
  local index_url="$1"
  echo "Python: $(${PYTHON_BIN} --version)"
  echo "Mode: ${MODE}"
  echo "Torch packages: ${TORCH_PACKAGES}"
  echo "Index URL: ${index_url:-default PyPI}"
  echo "Requirements: ${REQUIREMENTS_FILE}"

  if [[ "${DRY_RUN}" == "1" ]]; then
    if [[ -n "${index_url}" ]]; then
      echo "${PYTHON_BIN} -m pip install ${TORCH_PACKAGES} --index-url ${index_url}"
    else
      echo "${PYTHON_BIN} -m pip install ${TORCH_PACKAGES}"
    fi
    echo "${PYTHON_BIN} -m pip install -r ${REQUIREMENTS_FILE}"
    return
  fi

  if [[ ! -f "${REQUIREMENTS_FILE}" ]]; then
    echo "Requirements file not found: ${REQUIREMENTS_FILE}" >&2
    exit 1
  fi

  "${PYTHON_BIN}" -m pip install --upgrade pip
  if [[ -n "${index_url}" ]]; then
    "${PYTHON_BIN}" -m pip install ${TORCH_PACKAGES} --index-url "${index_url}"
  else
    "${PYTHON_BIN}" -m pip install ${TORCH_PACKAGES}
  fi
  "${PYTHON_BIN}" -m pip install -r "${REQUIREMENTS_FILE}"
}

detect_linux_cuda_mode() {
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "cpu"
    return
  fi

  local cuda_version
  cuda_version="$(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA Version: \([0-9][0-9]*\.[0-9]\).*/\1/p' | head -n 1)"
  if [[ -z "${cuda_version}" ]]; then
    echo "cpu"
    return
  fi

  local major minor numeric
  major="${cuda_version%%.*}"
  minor="${cuda_version#*.}"
  numeric=$((major * 10 + minor))

  if (( numeric >= 128 )); then
    echo "cu128"
  elif (( numeric >= 126 )); then
    echo "cu126"
  elif (( numeric >= 118 )); then
    echo "cu118"
  else
    echo "cpu"
  fi
}

detect_auto_mode() {
  local os_name
  os_name="$(uname -s)"

  case "${os_name}" in
    Linux)
      detect_linux_cuda_mode
      ;;
    Darwin)
      echo "cpu"
      ;;
    MINGW*|MSYS*|CYGWIN*)
      if command -v nvidia-smi >/dev/null 2>&1; then
        detect_linux_cuda_mode
      else
        echo "cpu"
      fi
      ;;
    *)
      echo "cpu"
      ;;
  esac
}

require_python

if [[ "${MODE}" == "auto" ]]; then
  MODE="$(detect_auto_mode)"
  echo "Auto-detected torch install mode: ${MODE}"
fi

case "${MODE}" in
  cpu)
    pip_install "https://download.pytorch.org/whl/cpu"
    ;;
  cu118)
    pip_install "https://download.pytorch.org/whl/cu118"
    ;;
  cu126)
    pip_install "https://download.pytorch.org/whl/cu126"
    ;;
  cu128)
    pip_install "https://download.pytorch.org/whl/cu128"
    ;;
  rocm63)
    pip_install "https://download.pytorch.org/whl/rocm6.3"
    ;;
  *)
    echo "Unsupported mode: ${MODE}" >&2
    usage >&2
    exit 1
    ;;
esac

if [[ "${DRY_RUN}" != "1" ]]; then
  "${PYTHON_BIN}" - <<'PY'
import torch

print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
print("cuda version:", torch.version.cuda)
PY
fi
