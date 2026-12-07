# MONAI Label Learning Project — Implementation Plan

## Goal Description

Create a completely self-contained, beginner-friendly **MONAI Label** learning project inside `/Users/osl/Documents/Personal/Monai` centered on a real-life clinical use case: **3D Abdominal CT Spleen Segmentation** using the official `radiology` sample app from [Project-MONAI/MONAILabel](https://github.com/Project-MONAI/MONAILabel) and the Medical Segmentation Decathlon `Task09_Spleen` dataset.

Everything—Python virtual environment (`./venv`), model/dataset caches (`./.cache`), the downloaded `radiology` app (`./apps/radiology`), CT scans (`./datasets`), a heavily-commented interactive Web Viewer + Python API client (`./client`), launcher scripts (`./scripts`), and learning documentation (`README.md`)—will reside strictly inside this repository folder so that deleting the folder cleanly removes everything.

```mermaid
flowchart LR
    subgraph Repo["/Users/osl/Documents/Personal/Monai (Self-Contained)"]
        direction LR
        DS[("Datastore\n./datasets/spleen_demo")]
        APP["Official App\n./apps/radiology\n(segmentation_spleen, deepedit)"]
        SRV["MONAI Label Server\nhttp://127.0.0.1:8000"]
        WEB["Interactive Web Viewer\n./client/web_viewer.py\nhttp://127.0.0.1:8080"]
        CLI["Python Walkthrough Client\n./client/walkthrough_client.py"]
        CACHE["Local Caches\n./.cache & ./venv"]
    end
    SLICER["Optional: 3D Slicer Desktop\n(External if installed later)"]

    APP --> SRV
    DS <--> SRV
    CACHE -.-> SRV
    WEB <-->|"REST API (/info, /datastore,\n/infer, /activelearning, /train)"| SRV
    CLI <-->|"REST API"| SRV
    SLICER -.->|"Same REST API"| SRV
```

---

## User Review Required

> [!IMPORTANT]
> **Dataset Download Size (~1.6 GB) & Isolation Strategy**
> - `Task09_Spleen` from the Medical Segmentation Decathlon is ~1.6 GB compressed (`Task09_Spleen.tar`).
> - During setup, we will download and extract it into `./datasets/Task09_Spleen`, remove the redundant `.tar` archive to save disk space, and build a compact 5-scan learning datastore at `./datasets/spleen_demo` (with matching ground-truth masks stored separately in `./datasets/spleen_demo/reference_labels` so the scans start *unlabeled* for authentic Active Learning experiments).
> - If you'd prefer keeping only the 5-scan demo (~150 MB) and deleting the remaining 36 scans from `Task09_Spleen` after creating the demo, let me know when approving!

> [!NOTE]
> **macOS Apple Silicon (`arm64`) & Python 3.12.15**
> - The existing `./venv` uses Python 3.12.15 on macOS `arm64`. Some older `monailabel` releases have strict dependency pins or compile issues on Python 3.12; during installation we will verify `monailabel` installs cleanly into `./venv` (and document the exact pinned versions in `requirements.txt`).
> - Training on macOS CPU/MPS is slower than NVIDIA CUDA GPUs, so our scripts and defaults will configure lightweight training runs (e.g., `max_epochs=1`, small patch/subset) for fast hands-on experimentation.

---

## Proposed Changes

### 1. Environment & Self-Contained Isolation

Set up all dependencies and caches strictly within the repository directory so nothing leaks into `~/.cache` or global Python environments.

#### [NEW] requirements.txt
Pin `monailabel` along with client visualization/NIfTI utilities (`nibabel`, `numpy`, `matplotlib`, `requests`, `fastapi`, `uvicorn`) after verifying clean installation inside `./venv`.

#### [NEW] scripts/env.sh
Shell helper sourced by all scripts to isolate caches and environment variables inside the repo:
```bash
# All downloads, PyTorch weights, MONAI datasets, and pip caches stay inside this folder
export MONAI_PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PIP_CACHE_DIR="$MONAI_PROJECT_ROOT/.cache/pip"
export TORCH_HOME="$MONAI_PROJECT_ROOT/.cache/torch"
export MONAI_DATA_DIRECTORY="$MONAI_PROJECT_ROOT/.cache/monai"
export XDG_CACHE_HOME="$MONAI_PROJECT_ROOT/.cache/xdg"
export MPLCONFIGDIR="$MONAI_PROJECT_ROOT/.cache/matplotlib"
export HF_HOME="$MONAI_PROJECT_ROOT/.cache/huggingface"
```

---

### 2. Official `radiology` App & `Task09_Spleen` Dataset Setup

Use the official `monailabel` CLI to download the `Project-MONAI/MONAILabel` `radiology` sample app and the real-world Spleen CT dataset.

#### [NEW] scripts/setup_data.sh
Automates downloading the official app and preparing the datasets inside the repo:
1. Sources `scripts/env.sh` and activates `./venv`.
2. Runs `monailabel apps --download --name radiology --output ./apps`.
3. Runs `monailabel datasets --download --name Task09_Spleen --output ./datasets`.
4. Runs a small helper `scripts/prepare_demo_dataset.py` to copy 5 real 3D CT volumes from `./datasets/Task09_Spleen/imagesTr` into `./datasets/spleen_demo/imagesTr` and their ground-truth segmentations into `./datasets/spleen_demo/reference_labels` (outside MONAI Label's `labels/final` directory so they begin as unlabeled studies ready for AI inference + active learning).

#### [NEW] scripts/prepare_demo_dataset.py
Well-commented Python script explaining the MONAI Label datastore directory layout (`imagesTr/`, `labels/final/`, `labels/original/`) while creating the 5-volume `./datasets/spleen_demo` subset.

#### [NEW] scripts/start_server.sh
One-command launcher to start the official MONAI Label server inside `./venv` with isolated cache paths:
```bash
monailabel start_server \
  --app "$MONAI_PROJECT_ROOT/apps/radiology" \
  --studies "$MONAI_PROJECT_ROOT/datasets/spleen_demo/imagesTr" \
  --conf models segmentation_spleen,deepedit
```
*(Supports optional CLI args like `--studies` to switch to the full `Task09_Spleen/imagesTr` or `--conf models deepedit`.)*

---

### 3. Self-Contained Interactive Web Viewer & Python Walkthrough Client

Provide two complementary ways to learn and experiment with MONAI Label's REST API—both heavily commented and 100% compatible with connecting 3D Slicer to `http://127.0.0.1:8000`.

#### [NEW] client/monai_api.py
Clean, thoroughly commented wrapper around the MONAI Label REST API (`requests`-based) explaining every endpoint and payload:
- `get_info()` → `GET /info/` (models, active learning strategies, labels, datastore stats)
- `get_datastore()` → `GET /datastore/` (lists labeled vs. unlabeled CT volumes)
- `next_sample(strategy)` → `POST /activelearning/{strategy}` (selects next scan to annotate)
- `run_infer(model, image_id, params)` → `POST /infer/{model}` (runs `segmentation_spleen` or `deepedit` and saves the returned NIfTI mask locally)
- `save_label(image_id, label_path)` → `PUT /datastore/label` (submits the corrected segmentation mask back to the datastore)
- `start_train(model, params)` / `get_train_status()` → `POST /train/{model}` & `GET /train/` (triggers and monitors fine-tuning)

#### [NEW] client/web_viewer.py
A self-contained **FastAPI + HTML5 Canvas** interactive medical viewer served at `http://127.0.0.1:8080` (using packages already installed by `monailabel` + `nibabel`/`numpy`):
- **Server & Datastore Panel:** Displays loaded models, label colors, and labeled/unlabeled scan counts.
- **Active Learning Button:** Calls `POST /activelearning/{strategy}` (`random`, `first`, etc.) to select the next priority CT scan.
- **2D Axial CT Slice Viewer:** Renders NIfTI CT slices with radiological soft-tissue windowing (e.g., WW=400, WL=40) and a slice slider.
- **AI Inference & Interactive Mask Editing:**
  - Click **Run AI Inference (`segmentation_spleen`)** to fetch the 3D predicted spleen mask and overlay it in semi-transparent color on the CT slice.
  - Optional **DeepEdit Click Prompts** toggle: click foreground/background seed points on the slice and send `foreground`/`background` coordinates to `POST /infer/deepedit`.
  - **Paint / Erase Brush** on the canvas to manually refine the segmentation mask on any slice, or click **"Simulate Radiologist (Load Reference Mask)"** to load the real ground-truth spleen mask from `./datasets/spleen_demo/reference_labels` for quick experimentation.
- **Submit & Train Controls:**
  - Click **Submit Label to Datastore** (`PUT /datastore/label`) to persist the edited 3D `.nii.gz` mask into MONAI Label's `labels/final/` folder.
  - Click **Start Fine-Tuning (`POST /train/segmentation_spleen`)** and view live training progress (`GET /train/`).

#### [NEW] scripts/start_viewer.sh
One-command launcher for `client/web_viewer.py` on `http://127.0.0.1:8080`.

#### [NEW] client/walkthrough_client.py
A step-by-step, heavily-commented Python CLI script that walks through the entire MONAI Label Active Learning loop programmatically:
1. Checks server health & prints available models/strategies (`GET /info/`).
2. Inspects the datastore (`GET /datastore/`).
3. Queries Active Learning for the next unlabeled scan (`POST /activelearning/random`).
4. Runs `segmentation_spleen` AI inference (`POST /infer/segmentation_spleen`) and computes a Dice score against the reference mask.
5. Saves a multi-slice PNG visualization (`./outputs/step4_ai_prediction.png`).
6. Submits a corrected label (`PUT /datastore/label`) and optionally triggers a 1-epoch fine-tuning test (`POST /train/segmentation_spleen` with `--train` flag).

---

### 4. Learning Documentation (`README.md`)

#### [NEW] README.md
A comprehensive, beginner-friendly guide covering:
1. **What is MONAI Label?** (Active Learning loop: Infer → Correct → Submit → Retrain).
2. **Project Architecture & Self-Containment Guarantee** (how `./venv`, `./.cache`, `./apps`, `./datasets`, and `./client` stay 100% inside this folder).
3. **Quickstart Guide** (launching the MONAI Label server, opening Swagger `/docs`, launching the Web Viewer, and running the Python walkthrough script).
4. **Guided Tour of the Official `radiology` App (`apps/radiology`)** explaining:
   - `main.py` (`MONAILabelApp` entry point & dynamic config discovery)
   - `lib/configs/segmentation_spleen.py` (`TaskConfig` linking network, transforms, inferer, trainer)
   - `lib/configs/deepedit.py` (interactive click-based segmentation)
   - `lib/infers/`, `lib/trainers/`, `lib/activelearning/`
5. **Hands-On Experiments to Try** (testing `deepedit` click prompts, running 1-epoch fine-tuning, comparing Dice scores before/after training, switching to full `Task09_Spleen`, and optionally connecting 3D Slicer).

---

## Verification Plan

### Automated Verification
After implementation, we will verify the entire stack inside `/Users/osl/Documents/Personal/Monai`:
1. **Dependency & Isolation Check:** Verify `monailabel` and client packages import cleanly from `./venv/bin/python` with all cache env vars pointing inside `./.cache`.
2. **App & Dataset Check:** Verify `./apps/radiology/main.py` exists and `./datasets/spleen_demo/imagesTr` contains 5 valid `.nii.gz` 3D CT volumes with matching `./datasets/spleen_demo/reference_labels`.
3. **End-to-End Server + Walkthrough Test:**
   - Start `monailabel start_server` in the background pointing at `./apps/radiology` and `./datasets/spleen_demo/imagesTr`.
   - Run `./venv/bin/python client/walkthrough_client.py` to verify `GET /info/`, `GET /datastore/`, `POST /activelearning/random`, `POST /infer/segmentation_spleen`, and `PUT /datastore/label` all succeed with HTTP 200 and produce `./outputs/step4_ai_prediction.png` + a saved label in `labels/final/`.
   - Start `client/web_viewer.py` and verify its HTTP endpoints (`/`, `/api/info`, `/api/datastore`, `/api/slice`) respond cleanly with HTTP 200.
   - Optionally trigger a short training check (`POST /train/segmentation_spleen` with `max_epochs=1`) to confirm the training pipeline executes without errors, then clean up test artifacts from `spleen_demo/labels` so the user starts with a fresh unlabeled demo datastore.

### Manual Verification (for the User)
1. Run `./scripts/start_server.sh` in Terminal 1 and open `http://127.0.0.1:8000/docs` to explore the official MONAI Label Swagger API.
2. Run `./scripts/start_viewer.sh` in Terminal 2 and open `http://127.0.0.1:8080` in your browser to scroll CT slices, run AI inference, paint/submit corrections, and trigger training.
3. Read `client/walkthrough_client.py` and `README.md` to experiment with the code directly.
