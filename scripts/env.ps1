# =============================================================================
# MONAI Label Learning Project - Environment Isolation (Windows PowerShell)
# =============================================================================
# Source this script before running any Python/MONAI Label command:
#   . .\scripts\env.ps1
#
# Purpose:
#   Redirects all pip, PyTorch, MONAI, Hugging Face, Matplotlib, and XDG caches
#   into ./.cache inside this repository folder so nothing leaks to %USERPROFILE%
#   or %LOCALAPPDATA%. Deleting the repo folder cleanly removes everything.
# =============================================================================

$script:RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

$env:MONAI_PROJECT_ROOT = $script:RepoRoot
$env:PIP_CACHE_DIR = Join-Path $script:RepoRoot ".cache\pip"
$env:TORCH_HOME = Join-Path $script:RepoRoot ".cache\torch"
$env:MONAI_DATA_DIRECTORY = Join-Path $script:RepoRoot ".cache\monai"
$env:XDG_CACHE_HOME = Join-Path $script:RepoRoot ".cache\xdg"
$env:MPLCONFIGDIR = Join-Path $script:RepoRoot ".cache\matplotlib"
$env:HF_HOME = Join-Path $script:RepoRoot ".cache\huggingface"
$env:MONAI_LABEL_SESSION_PATH = Join-Path $script:RepoRoot ".cache\monailabel\sessions"
$env:MONAI_LABEL_DATASTORE_CACHE_PATH = Join-Path $script:RepoRoot ".cache\monailabel\datastore"
$env:PYTHONUTF8 = "1"

# Ensure cache directories exist
foreach ($dir in @(
    $env:PIP_CACHE_DIR,
    $env:TORCH_HOME,
    $env:MONAI_DATA_DIRECTORY,
    $env:XDG_CACHE_HOME,
    $env:MPLCONFIGDIR,
    $env:HF_HOME,
    $env:MONAI_LABEL_SESSION_PATH,
    $env:MONAI_LABEL_DATASTORE_CACHE_PATH
)) {
    if (-not (Test-Path $dir)) {
        New-Item -ItemType Directory -Path $dir -Force | Out-Null
    }
}

# Prepend local venv Scripts to PATH if not already active
$venvScripts = Join-Path $script:RepoRoot "venv\Scripts"
if ((Test-Path $venvScripts) -and ($env:PATH -notlike "$venvScripts*")) {
    $env:VIRTUAL_ENV = Join-Path $script:RepoRoot "venv"
    $env:PATH = "$venvScripts;$env:PATH"
}
