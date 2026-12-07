#!/usr/bin/env bash
# =============================================================================
# Start Interactive MONAI Label Web Viewer (Bash)
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/env.sh"

export MONAI_LABEL_URL="${MONAI_LABEL_URL:-http://127.0.0.1:8000}"
export VIEWER_HOST="${VIEWER_HOST:-127.0.0.1}"
export VIEWER_PORT="${VIEWER_PORT:-8080}"

echo "Starting MONAI Label Learning Web Viewer..."
echo "  Viewer URL:       http://${VIEWER_HOST}:${VIEWER_PORT}"
echo "  MONAI Label API:  $MONAI_LABEL_URL"
echo ""

exec python "$MONAI_PROJECT_ROOT/client/web_viewer.py"
