# =============================================================================
# Start Interactive MONAI Label Web Viewer (Windows PowerShell)
# =============================================================================
# Serves FastAPI + HTML5 Canvas medical viewer at http://127.0.0.1:8080
# Make sure .\scripts\start_server.ps1 is running in another terminal first!
# =============================================================================

param(
    [string]$MonaiServerUrl = "http://127.0.0.1:8000",
    [string]$HostAddr = "127.0.0.1",
    [int]$Port = 8080
)

$ErrorActionPreference = "Stop"
. "$PSScriptRoot\env.ps1"

$env:MONAI_LABEL_URL = $MonaiServerUrl
$env:VIEWER_HOST = $HostAddr
$env:VIEWER_PORT = "$Port"

Write-Host "Starting MONAI Label Learning Web Viewer..."
Write-Host "  Viewer URL:       http://${HostAddr}:${Port}"
Write-Host "  MONAI Label API:  $MonaiServerUrl"
Write-Host ""

python "$env:MONAI_PROJECT_ROOT\client\web_viewer.py"
