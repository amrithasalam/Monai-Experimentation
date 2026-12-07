# =============================================================================
# Start Official MONAI Label Server (Windows PowerShell)
# =============================================================================
# Usage:
#   .\scripts\start_server.ps1
#   .\scripts\start_server.ps1 -Studies ".\datasets\Task04_Hippocampus\imagesTr"
# =============================================================================

param(
    [string]$Studies = "",
    [string]$Models = "segmentation",
    [string]$Labels = "Anterior,Posterior",
    [string]$HostAddr = "127.0.0.1",
    [int]$Port = 8000,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)

$ErrorActionPreference = "Stop"
. "$PSScriptRoot\env.ps1"

$AppPath = Join-Path $env:MONAI_PROJECT_ROOT "apps\radiology"
if (-not $Studies) {
    $Studies = Join-Path $env:MONAI_PROJECT_ROOT "datasets\hippocampus_demo\imagesTr"
}

if (-not (Test-Path (Join-Path $AppPath "main.py"))) {
    throw "Radiology app not found at $AppPath. Run .\scripts\setup_data.ps1 first."
}
if (-not (Test-Path $Studies)) {
    throw "Studies directory not found at $Studies. Run .\scripts\setup_data.ps1 first."
}

Write-Host "Starting MONAI Label Server..."
Write-Host "  App:     $AppPath"
Write-Host "  Studies: $Studies"
Write-Host "  Models:  $Models"
if ($Labels) {
    Write-Host "  Labels:  $Labels"
}
Write-Host "  URL:     http://${HostAddr}:${Port}"
Write-Host "  Swagger: http://${HostAddr}:${Port}/docs"
Write-Host ""

$cmdArgs = @(
    "-m", "monailabel.main",
    "start_server",
    "--app", $AppPath,
    "--studies", $Studies,
    "--host", $HostAddr,
    "--port", "$Port",
    "--conf", "models", $Models
)
if ($Labels) {
    $cmdArgs += @("--conf", "labels", $Labels)
}
if ($ExtraArgs) {
    $cmdArgs += $ExtraArgs
}

# Clear stale sam2 image cache folder before startup to avoid OneDrive rmdir locks
$Sam2Cache = Join-Path $env:MONAI_LABEL_DATASTORE_CACHE_PATH "sam2"
if (Test-Path $Sam2Cache) {
    Remove-Item -Recurse -Force $Sam2Cache -ErrorAction SilentlyContinue
}

python @cmdArgs
