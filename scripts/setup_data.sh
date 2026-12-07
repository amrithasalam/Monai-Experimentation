#!/usr/bin/env bash
# =============================================================================
# Setup Official MONAI Label 'radiology' App and 'Task04_Hippocampus' Dataset
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/env.sh"

APPS_DIR="$MONAI_PROJECT_ROOT/apps"
DATASETS_DIR="$MONAI_PROJECT_ROOT/datasets"
RADIOLOGY_DIR="$APPS_DIR/radiology"
HIPPO_DIR="$DATASETS_DIR/Task04_Hippocampus"
HIPPO_TAR="$DATASETS_DIR/Task04_Hippocampus.tar"

mkdir -p "$APPS_DIR" "$DATASETS_DIR"

echo "[1/3] Downloading official MONAI Label 'radiology' app into $APPS_DIR ..."
if [ -f "$RADIOLOGY_DIR/main.py" ]; then
  echo "      Already present at $RADIOLOGY_DIR (skipping download)."
else
  python -m monailabel.main apps --download --name radiology --output "$APPS_DIR"
fi

echo "[2/3] Downloading Medical Segmentation Decathlon 'Task04_Hippocampus' (~27 MB) into $DATASETS_DIR ..."
if [ -d "$HIPPO_DIR/imagesTr" ]; then
  echo "      Already extracted at $HIPPO_DIR (skipping download)."
else
  python -m monailabel.main datasets --download --name Task04_Hippocampus --output "$DATASETS_DIR"
fi

if [ -f "$HIPPO_TAR" ]; then
  echo "      Removing redundant archive $HIPPO_TAR ..."
  rm -f "$HIPPO_TAR"
fi

echo "[3/3] Creating 10-scan unlabeled demo datastore at datasets/hippocampus_demo ..."
python "$SCRIPT_DIR/prepare_demo_dataset.py"

echo ""
echo "Setup complete!"
echo "  Next: Run ./scripts/start_server.sh in Terminal 1"
echo "        Run ./scripts/start_viewer.sh in Terminal 2"
