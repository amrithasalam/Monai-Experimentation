# =============================================================================
# Setup Official MONAI Label 'radiology' App and 'Task04_Hippocampus' Dataset
# =============================================================================
# Usage (PowerShell from repository root):
#   .\scripts\setup_data.ps1
# =============================================================================

$ErrorActionPreference = "Stop"

. "$PSScriptRoot\env.ps1"

$AppsDir = Join-Path $env:MONAI_PROJECT_ROOT "apps"
$DatasetsDir = Join-Path $env:MONAI_PROJECT_ROOT "datasets"
$RadiologyAppDir = Join-Path $AppsDir "radiology"
$HippoDir = Join-Path $DatasetsDir "Task04_Hippocampus"
$HippoTar = Join-Path $DatasetsDir "Task04_Hippocampus.tar"

New-Item -ItemType Directory -Path $AppsDir -Force | Out-Null
New-Item -ItemType Directory -Path $DatasetsDir -Force | Out-Null

Write-Host "[1/3] Downloading official MONAI Label 'radiology' app into $AppsDir ..."
if (Test-Path (Join-Path $RadiologyAppDir "main.py")) {
    Write-Host "      Already present at $RadiologyAppDir (skipping download)."
} else {
    python -m monailabel.main apps --download --name radiology --output $AppsDir
}

Write-Host "[2/3] Downloading Medical Segmentation Decathlon 'Task04_Hippocampus' (~27 MB) into $DatasetsDir ..."
if (Test-Path (Join-Path $HippoDir "imagesTr")) {
    Write-Host "      Already extracted at $HippoDir (skipping download)."
} else {
    python -m monailabel.main datasets --download --name Task04_Hippocampus --output $DatasetsDir
}

# Clean up redundant .tar archive if monailabel left it behind
if (Test-Path $HippoTar) {
    Write-Host "      Removing redundant archive $HippoTar ..."
    Remove-Item $HippoTar -Force
}

Write-Host "[3/3] Creating 10-scan unlabeled demo datastore at datasets\hippocampus_demo ..."
python "$PSScriptRoot\prepare_demo_dataset.py"

Write-Host ""
Write-Host "Setup complete!"
Write-Host "  Next: Run .\scripts\start_server.ps1 in Terminal 1"
Write-Host "        Run .\scripts\start_viewer.ps1 in Terminal 2"
