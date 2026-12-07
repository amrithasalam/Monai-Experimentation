#!/usr/bin/env bash
# =============================================================================
# Start Official MONAI Label Server (Bash)
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/env.sh"

APP_PATH="$MONAI_PROJECT_ROOT/apps/radiology"
STUDIES_PATH="${STUDIES_PATH:-$MONAI_PROJECT_ROOT/datasets/hippocampus_demo/imagesTr}"
MODELS="${MODELS:-segmentation}"
LABELS="${LABELS:-Anterior,Posterior}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"

if [ ! -f "$APP_PATH/main.py" ]; then
  echo "Error: Radiology app not found at $APP_PATH. Run ./scripts/setup_data.sh first." >&2
  exit 1
fi

echo "Starting MONAI Label Server..."
echo "  App:     $APP_PATH"
echo "  Studies: $STUDIES_PATH"
echo "  Models:  $MODELS"
echo "  Labels:  $LABELS"
echo "  URL:     http://${HOST}:${PORT}"
echo "  Swagger: http://${HOST}:${PORT}/docs"
echo ""

exec python -m monailabel.main start_server \
  --app "$APP_PATH" \
  --studies "$STUDIES_PATH" \
  --host "$HOST" \
  --port "$PORT" \
  --conf models "$MODELS" \
  --conf labels "$LABELS" \
  "$@"
