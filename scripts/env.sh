#!/usr/bin/env bash
# =============================================================================
# MONAI Label Learning Project - Environment Isolation (Bash / Git Bash / macOS)
# =============================================================================
# Source this script before running any Python/MONAI Label command:
#   source ./scripts/env.sh
#
# All downloads, PyTorch weights, MONAI datasets, and pip caches stay inside
# ./.cache within this repository folder.
# =============================================================================

export MONAI_PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PIP_CACHE_DIR="$MONAI_PROJECT_ROOT/.cache/pip"
export TORCH_HOME="$MONAI_PROJECT_ROOT/.cache/torch"
export MONAI_DATA_DIRECTORY="$MONAI_PROJECT_ROOT/.cache/monai"
export XDG_CACHE_HOME="$MONAI_PROJECT_ROOT/.cache/xdg"
export MPLCONFIGDIR="$MONAI_PROJECT_ROOT/.cache/matplotlib"
export HF_HOME="$MONAI_PROJECT_ROOT/.cache/huggingface"
export MONAI_LABEL_SESSION_PATH="$MONAI_PROJECT_ROOT/.cache/monailabel/sessions"
export MONAI_LABEL_DATASTORE_CACHE_PATH="$MONAI_PROJECT_ROOT/.cache/monailabel/datastore"
export PYTHONUTF8=1

mkdir -p \
  "$PIP_CACHE_DIR" \
  "$TORCH_HOME" \
  "$MONAI_DATA_DIRECTORY" \
  "$XDG_CACHE_HOME" \
  "$MPLCONFIGDIR" \
  "$HF_HOME" \
  "$MONAI_LABEL_SESSION_PATH" \
  "$MONAI_LABEL_DATASTORE_CACHE_PATH"

if [ -d "$MONAI_PROJECT_ROOT/venv/Scripts" ]; then
  export VIRTUAL_ENV="$MONAI_PROJECT_ROOT/venv"
  export PATH="$MONAI_PROJECT_ROOT/venv/Scripts:$PATH"
elif [ -d "$MONAI_PROJECT_ROOT/venv/bin" ]; then
  export VIRTUAL_ENV="$MONAI_PROJECT_ROOT/venv"
  export PATH="$MONAI_PROJECT_ROOT/venv/bin:$PATH"
fi
