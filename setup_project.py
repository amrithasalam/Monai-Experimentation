#!/usr/bin/env python3
"""One-command self-contained setup for the MONAI Label Hippocampus project.

Run from the repository root with Python 3.10+ (cross-platform: Windows, macOS, Linux):
    python setup_project.py
    python setup_project.py --no-sam2        # Skip ~898 MB SAM2 weights download
    python setup_project.py --demo-count 10  # Choose number of scans in hippocampus_demo
    python setup_project.py --force          # Re-download app/dataset and overwrite demo files

What this script sets up strictly inside this repository folder:
    1. ./.cache/                 Isolated pip, PyTorch, MONAI, HuggingFace, Matplotlib, and session caches
    2. ./venv/                   Virtual environment with pinned packages from requirements.txt
    3. ./apps/radiology/         Official MONAI Label `radiology` sample application
    4. ./datasets/Task04_Hippocampus/   MSD Hippocampus 3D MRI dataset (~27 MB)
    5. ./datasets/hippocampus_demo/     10-scan unlabeled datastore + separate reference_labels/
    6. ./apps/radiology/model/   Pre-initialized model configuration & weights (SAM2 if enabled)
"""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
import venv
from pathlib import Path
from typing import Dict, List


REPO_ROOT = Path(__file__).resolve().parent


def build_isolated_env() -> Dict[str, str]:
    """Create local ./.cache folders and return an isolated environment dictionary."""
    cache_root = REPO_ROOT / ".cache"
    cache_dirs = {
        "PIP_CACHE_DIR": cache_root / "pip",
        "TORCH_HOME": cache_root / "torch",
        "MONAI_DATA_DIRECTORY": cache_root / "monai",
        "XDG_CACHE_HOME": cache_root / "xdg",
        "MPLCONFIGDIR": cache_root / "matplotlib",
        "HF_HOME": cache_root / "huggingface",
        "MONAI_LABEL_SESSION_PATH": cache_root / "monailabel" / "sessions",
        "MONAI_LABEL_DATASTORE_CACHE_PATH": cache_root / "monailabel" / "datastore",
    }

    env = os.environ.copy()
    env["MONAI_PROJECT_ROOT"] = str(REPO_ROOT)
    env["PYTHONUTF8"] = "1"
    for key, path in cache_dirs.items():
        path.mkdir(parents=True, exist_ok=True)
        env[key] = str(path)

    return env


def venv_python_path(venv_dir: Path) -> Path:
    """Return the Python executable path inside `./venv` across Windows and POSIX."""
    if platform.system() == "Windows":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def run_step(cmd: List[str], env: Dict[str, str], cwd: Path = REPO_ROOT) -> None:
    """Run a subprocess command streaming output directly to the console."""
    subprocess.run(cmd, cwd=str(cwd), env=env, check=True)


def ensure_venv_and_packages(env: Dict[str, str], skip_install: bool, force: bool) -> Path:
    """Create `./venv` if needed and install dependencies from requirements.txt."""
    venv_dir = REPO_ROOT / "venv"
    py_exe = venv_python_path(venv_dir)

    if not py_exe.is_file():
        print(f"      Creating virtual environment at {venv_dir} ...")
        venv.create(str(venv_dir), with_pip=True)
        if not py_exe.is_file():
            raise RuntimeError(f"Expected Python binary not found after venv creation: {py_exe}")

    # Prepend venv Scripts/bin to PATH for child processes
    env["VIRTUAL_ENV"] = str(venv_dir)
    env["PATH"] = f"{py_exe.parent}{os.pathsep}{env.get('PATH', '')}"

    if skip_install:
        print("      --skip-install specified; skipping pip install.")
        return py_exe

    # Check if core packages are already installed unless --force is requested
    if not force:
        check = subprocess.run(
            [
                str(py_exe),
                "-c",
                "import monailabel, monai, torch, nibabel, fastapi, uvicorn, matplotlib, requests",
            ],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if check.returncode == 0:
            print("      Core packages already installed in ./venv (use --force to reinstall).")
            return py_exe

    req_file = REPO_ROOT / "requirements.txt"
    if not req_file.is_file():
        raise FileNotFoundError(f"Missing {req_file}")

    print("      Upgrading pip and installing requirements.txt into ./venv ...")
    run_step([str(py_exe), "-m", "pip", "install", "--upgrade", "pip"], env=env)
    run_step([str(py_exe), "-m", "pip", "install", "-r", str(req_file)], env=env)
    return py_exe


def download_radiology_app(py_exe: Path, env: Dict[str, str], force: bool) -> Path:
    """Download the official MONAI Label `radiology` sample app into ./apps/radiology."""
    apps_dir = REPO_ROOT / "apps"
    radiology_dir = apps_dir / "radiology"
    apps_dir.mkdir(parents=True, exist_ok=True)

    if (radiology_dir / "main.py").is_file():
        if not force:
            print(f"      Already present at {radiology_dir} (skipping).")
            return radiology_dir
        shutil.rmtree(radiology_dir)

    run_step(
        [
            str(py_exe),
            "-m",
            "monailabel.main",
            "apps",
            "--download",
            "--name",
            "radiology",
            "--output",
            str(apps_dir),
        ],
        env=env,
    )
    return radiology_dir


def download_hippocampus_dataset(py_exe: Path, env: Dict[str, str], force: bool) -> Path:
    """Download and extract Task04_Hippocampus (~27 MB) into ./datasets/Task04_Hippocampus."""
    datasets_dir = REPO_ROOT / "datasets"
    hippo_dir = datasets_dir / "Task04_Hippocampus"
    hippo_tar = datasets_dir / "Task04_Hippocampus.tar"
    datasets_dir.mkdir(parents=True, exist_ok=True)

    if (hippo_dir / "imagesTr").is_dir():
        if not force:
            print(f"      Already extracted at {hippo_dir} (skipping).")
        else:
            shutil.rmtree(hippo_dir)

    if not (hippo_dir / "imagesTr").is_dir():
        run_step(
            [
                str(py_exe),
                "-m",
                "monailabel.main",
                "datasets",
                "--download",
                "--name",
                "Task04_Hippocampus",
                "--output",
                str(datasets_dir),
            ],
            env=env,
        )

    if hippo_tar.is_file():
        hippo_tar.unlink()

    return hippo_dir


def prepare_demo_datastore(
    py_exe: Path,
    env: Dict[str, str],
    count: int,
    force: bool,
) -> Path:
    """Create the compact unlabeled demo datastore at ./datasets/hippocampus_demo."""
    script_path = REPO_ROOT / "scripts" / "prepare_demo_dataset.py"
    cmd = [str(py_exe), str(script_path), "--count", str(count)]
    if force:
        cmd.append("--overwrite")
    run_step(cmd, env=env)
    return REPO_ROOT / "datasets" / "hippocampus_demo"


def initialize_models(
    py_exe: Path,
    env: Dict[str, str],
    app_dir: Path,
    studies_dir: Path,
    models: str,
    labels: str,
    enable_sam2: bool,
) -> None:
    """Initialize the MONAI Label app once so configured models/weights are downloaded locally."""
    model_dir = app_dir / "model"
    model_dir.mkdir(parents=True, exist_ok=True)

    # Clear sam2 image cache folder before startup to avoid OneDrive rmdir locks on Windows
    sam2_cache = REPO_ROOT / ".cache" / "monailabel" / "datastore" / "sam2"
    if sam2_cache.exists():
        if platform.system() == "Windows":
            subprocess.run(["cmd", "/c", "rmdir", "/s", "/q", str(sam2_cache)], check=False)
        else:
            shutil.rmtree(sam2_cache, ignore_errors=True)

    init_code = """
import json, os, sys
from monailabel.config import settings
from monailabel.interfaces.utils.app import app_instance

app_dir = sys.argv[1]
studies_dir = sys.argv[2]
conf = json.loads(sys.argv[3])

settings.MONAI_LABEL_APP_DIR = app_dir
settings.MONAI_LABEL_STUDIES = studies_dir
settings.MONAI_LABEL_APP_CONF = conf
if app_dir not in sys.path:
    sys.path.insert(0, app_dir)

app = app_instance()
info = app.info()
print("Initialized app:", info.get("name"), flush=True)
print("Models ready:", list(info.get("models", {}).keys()), flush=True)
print("Labels configured:", info.get("labels"), flush=True)
sys.stdout.flush()
sys.stderr.flush()
# Timeloop inside monailabel.sam2.infer spawns a non-daemon thread on import.
os._exit(0)
"""
    import json

    conf = {
        "models": models,
        "labels": labels,
        "sam2": "true" if enable_sam2 else "false",
    }
    run_step(
        [
            str(py_exe),
            "-c",
            init_code,
            str(app_dir),
            str(studies_dir),
            json.dumps(conf),
        ],
        env=env,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download dataset, official radiology app, and models for MONAI Label."
    )
    parser.add_argument(
        "--demo-count",
        type=int,
        default=10,
        help="Number of MRI scans to place in datasets/hippocampus_demo (default: 10).",
    )
    parser.add_argument(
        "--models",
        default="segmentation",
        help="Comma-separated radiology app models to configure (default: segmentation).",
    )
    parser.add_argument(
        "--labels",
        default="Anterior,Posterior",
        help="Comma-separated label names for segmentation (default: Anterior,Posterior).",
    )
    parser.add_argument(
        "--no-sam2",
        action="store_true",
        help="Skip downloading ~898 MB SAM2 weights (sam2_hiera_large.pt) into apps/radiology/model.",
    )
    parser.add_argument(
        "--skip-install",
        action="store_true",
        help="Skip creating ./venv or running pip install -r requirements.txt.",
    )
    parser.add_argument(
        "--skip-models",
        action="store_true",
        help="Skip model initialization / weight download.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Reinstall packages and re-download app/dataset even if already present.",
    )
    args = parser.parse_args()

    print("[1/6] Configuring self-contained caches in ./.cache ...")
    env = build_isolated_env()

    print("[2/6] Checking ./venv and Python dependencies ...")
    py_exe = ensure_venv_and_packages(env, skip_install=args.skip_install, force=args.force)

    print("[3/6] Setting up official MONAI Label 'radiology' app ...")
    app_dir = download_radiology_app(py_exe, env, force=args.force)

    print("[4/6] Downloading Medical Segmentation Decathlon 'Task04_Hippocampus' (~27 MB) ...")
    download_hippocampus_dataset(py_exe, env, force=args.force)

    print(f"[5/6] Creating {args.demo_count}-scan unlabeled demo datastore ...")
    demo_dir = prepare_demo_datastore(py_exe, env, count=args.demo_count, force=args.force)
    studies_dir = demo_dir / "imagesTr"

    if args.skip_models:
        print("[6/6] --skip-models specified; skipping model weight initialization.")
    else:
        sam_note = "without SAM2" if args.no_sam2 else "including SAM2 weights (~898 MB on first run)"
        print(f"[6/6] Initializing app & models ({sam_note}) ...")
        initialize_models(
            py_exe=py_exe,
            env=env,
            app_dir=app_dir,
            studies_dir=studies_dir,
            models=args.models,
            labels=args.labels,
            enable_sam2=not args.no_sam2,
        )

    (REPO_ROOT / "outputs").mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 70)
    print("MONAI Label Hippocampus project setup complete!")
    print("=" * 70)
    if platform.system() == "Windows":
        print("Next steps (Windows PowerShell):")
        print("  Terminal 1: .\\scripts\\start_server.ps1")
        print("  Terminal 2: .\\scripts\\start_viewer.ps1")
        print("  Walkthrough: . .\\scripts\\env.ps1; python client\\walkthrough_client.py --train --epochs 1")
    else:
        print("Next steps (macOS / Linux / Git Bash):")
        print("  Terminal 1: ./scripts/start_server.sh")
        print("  Terminal 2: ./scripts/start_viewer.sh")
        print("  Walkthrough: source ./scripts/env.sh && python client/walkthrough_client.py --train --epochs 1")


if __name__ == "__main__":
    main()
