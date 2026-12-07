# MONAI Label Learning Project: 3D Brain MRI Hippocampus Segmentation

A **completely self-contained**, beginner-friendly **MONAI Label** learning project for **3D Brain MRI Hippocampus Segmentation**, built with the official `radiology` app from `Project-MONAI/MONAILabel` and the Medical Segmentation Decathlon `Task04_Hippocampus` dataset (~27 MB).

Everything—Python virtual environment (`./venv`), model & dataset caches (`./.cache`), the official `radiology` app (`./apps/radiology`), MRI datasets (`./datasets`), interactive Web Viewer + Python REST client (`./client`), launcher scripts (`./scripts`), and outputs (`./outputs`)—lives strictly inside this folder. Deleting this folder removes everything cleanly.

---

## 1. Quick Setup (For Anyone Cloning This Repo)

### Prerequisites
- **Python 3.10 – 3.12** (tested on Python 3.11.9)
- Internet access for downloading Python packages, `Task04_Hippocampus` (~27 MB), and model weights (~898 MB for SAM2, or skip with `--no-sam2`)
- ~3.5 GB free disk space (or ~2.6 GB with `--no-sam2`)

### One-Command Python Setup

From the repository root, run:

```bash
python setup_project.py
```

What [`setup_project.py`](setup_project.py) automatically does:
1. Creates isolated cache directories in `./.cache/` (`pip`, `torch`, `monai`, `huggingface`, `matplotlib`, `xdg`, `monailabel`) so nothing leaks into your home directory.
2. Creates `./venv/` and installs pinned dependencies from [`requirements.txt`](requirements.txt).
3. Downloads the official MONAI Label `radiology` sample app into `./apps/radiology/`.
4. Downloads and extracts `Task04_Hippocampus` (~27 MB, 260 training + 130 test 3D MRI volumes) into `./datasets/Task04_Hippocampus/`.
5. Creates a compact 10-scan **unlabeled** learning datastore at `./datasets/hippocampus_demo/imagesTr/` with matching ground-truth masks stored separately in `./datasets/hippocampus_demo/reference_labels/`.
6. Initializes the `radiology` app (`models=segmentation`, `labels=Anterior,Posterior`) and pre-downloads model weights into `./apps/radiology/model/`.

#### Optional Setup Flags

```bash
python setup_project.py --no-sam2        # Skip downloading ~898 MB SAM2 weights
python setup_project.py --demo-count 15  # Put 15 scans instead of 10 in hippocampus_demo
python setup_project.py --skip-models    # Skip model pre-initialization step
python setup_project.py --force          # Reinstall packages and re-download app/dataset
```

---

## 2. Run, Test & Experiment

You only need two terminals: one for the **MONAI Label Server** and one for either the **Interactive Web Viewer** or the **Python Walkthrough CLI**.

### Step 1: Start the MONAI Label Server (Terminal 1)

**Windows (PowerShell):**
```powershell
.\scripts\start_server.ps1
```

**macOS / Linux / Git Bash:**
```bash
./scripts/start_server.sh
```

Wait until you see `Uvicorn running on http://127.0.0.1:8000`.
- Open **`http://127.0.0.1:8000/docs`** in your browser to explore the live MONAI Label Swagger / OpenAPI endpoints.

---

### Step 2: Launch the Interactive Web Viewer (Terminal 2)

**Windows (PowerShell):**
```powershell
.\scripts\start_viewer.ps1
```

**macOS / Linux / Git Bash:**
```bash
./scripts/start_viewer.sh
```

Open **`http://127.0.0.1:8080`** in your browser and try the Active Learning loop:
1. Click **Pick Next Sample (Active Learning)** to select an unlabeled MRI volume via `POST /activelearning/random`.
2. Browse axial MRI slices with the **slice slider** or **mouse wheel** (auto-windowed for MRI intensities).
3. Click **Run AI Inference** (`POST /infer/segmentation`) to overlay predicted `Anterior` (orange, label `1`) and `Posterior` (blue, label `2`) masks.
4. Paint or erase slices directly with the **Anterior (1) / Posterior (2) / Erase** brush—or click **Simulate Clinician (Load Reference Mask)** to load the ground-truth mask from `reference_labels/` and see the Dice score against the previous mask.
5. Click **Submit Label to Datastore (PUT)** (`PUT /datastore/label`) to save the 3D `.nii.gz` mask into `datasets/hippocampus_demo/imagesTr/labels/final/`.
6. Set **Max Epochs** (e.g., `1` or `5`) and click **Start Fine-Tuning** (`POST /train/segmentation`) to train the 3D `SegResNet` on your submitted labels.

---

### Step 3: Run the Automated Python Walkthrough (Optional, Terminal 2 or 3)

With the MONAI Label server running in Terminal 1:

**Windows (PowerShell):**
```powershell
. .\scripts\env.ps1
python client\walkthrough_client.py --train --epochs 1
```

**macOS / Linux / Git Bash:**
```bash
source ./scripts/env.sh
python client/walkthrough_client.py --train --epochs 1
```

This script programmatically executes:
1. `GET /info/` — prints server models, trainers, strategies, and labels
2. `GET /datastore/?output=all` — lists labeled vs. unlabeled MRI scans
3. `POST /activelearning/random` — picks the next unlabeled scan
4. `POST /infer/segmentation` — runs 3D inference and computes 3D Dice (`Overall`, `Anterior`, `Posterior`) against `reference_labels/`
5. Saves a 3-slice visualization to `./outputs/step4_ai_prediction.png`
6. `PUT /datastore/label` — submits a simulated clinician-corrected label
7. `POST /train/segmentation` (when `--train` is passed) — runs lightweight fine-tuning and polls `GET /train/` until `DONE`

---

## 3. What Is MONAI Label? (Active Learning Loop)

**MONAI Label** is an open-source, server-client AI medical image annotation framework built on **MONAI** and **FastAPI**.

```text
  +--------------------+      1. Pick priority unlabeled scan (POST /activelearning/{strategy})
  |                    | -------------------------------------------------------------------> +-----------------+
  |   Viewer / Client  |                                                                      |   MONAI Label   |
  | (Web UI / Python / | <------------------------------------------------------------------- |     Server      |
  |     3D Slicer)     |      2. Return 3D AI mask prediction (POST /infer/{model})           |  (apps/radiology|
  |                    |                                                                      |  + Datastore)   |
  |  Clinician refines |      3. Save final corrected mask (PUT /datastore/label)             |                 |
  |  Anterior (1) /    | -------------------------------------------------------------------> |                 |
  |  Posterior (2)     |      4. Fine-tune model on newly labeled scans (POST /train/{model}) |                 |
  +--------------------+ -------------------------------------------------------------------> +-----------------+
```

> **Why `hippocampus_demo/reference_labels/` is kept outside `imagesTr/labels/`:**  
> MONAI Label treats any mask inside `imagesTr/labels/final/` as already annotated. Keeping ground-truth masks in `reference_labels/` ensures all 10 demo scans start *unlabeled* so you can practice Active Learning authentically while still measuring Dice accuracy.

---

## 4. Repository Layout

Tracked source files vs. folders generated by `python setup_project.py`:

| Path | Tracked in Git? | Purpose |
| --- | --- | --- |
| [`setup_project.py`](setup_project.py) | Yes | Cross-platform one-command setup script (venv, packages, app, dataset, models) |
| [`requirements.txt`](requirements.txt) | Yes | Pinned Python dependencies |
| [`client/monai_api.py`](client/monai_api.py) | Yes | Heavily-commented Python REST API client (`MonaiLabelClient`) |
| [`client/web_viewer.py`](client/web_viewer.py) | Yes | FastAPI + HTML5 Canvas interactive 2D/3D axial viewer (`:8080`) |
| [`client/walkthrough_client.py`](client/walkthrough_client.py) | Yes | CLI Active Learning walkthrough + Dice evaluation + PNG export |
| [`scripts/`](scripts/) | Yes | `env`, `setup_data`, `start_server`, `start_viewer` (`.ps1` & `.sh`), and `prepare_demo_dataset.py` |
| `./venv/` | Ignored | Isolated Python virtual environment |
| `./.cache/` | Ignored | Isolated caches (`pip`, `torch`, `monai`, `matplotlib`, `huggingface`, `monailabel`) |
| `./apps/radiology/` | Ignored | Official MONAI Label `radiology` app + downloaded model weights in `model/` |
| `./datasets/` | Ignored | `Task04_Hippocampus` (~27 MB) and 10-scan `hippocampus_demo` (~0.74 MB) |
| `./outputs/` | Ignored | Saved predictions (`.nii.gz`), visualizations (`step4_ai_prediction.png`), viewer cache |

---

## 5. Guided Tour of the Official `radiology` App (`apps/radiology`)

After running `python setup_project.py`, inspect `./apps/radiology/` to see how MONAI Label apps work:
- **`apps/radiology/main.py`**: Defines `MyApp(MONAILabelApp)`. Discovers `TaskConfig` subclasses in `lib/configs/`, filters by `--conf models`, and registers `init_infers()`, `init_trainers()`, `init_strategies()` (`random`, `first`, `last`), and `init_scoring_methods()`.
- **`apps/radiology/lib/configs/segmentation.py`**: Defines `Segmentation(TaskConfig)`. Passing `--conf labels Anterior,Posterior` configures a 3-class 3D `SegResNet` (`background=0`, `Anterior=1`, `Posterior=2`) without downloading CT multi-organ weights.
- **`apps/radiology/lib/infers/segmentation.py`**: Defines the inference pipeline (`LoadImaged` → `Orientationd("RAS")` → `Spacingd` → `NormalizeIntensityd(nonzero=True)` → `GaussianSmoothd` → `ScaleIntensityd` → `SlidingWindowInferer`).
- **`apps/radiology/lib/trainers/segmentation.py`**: Defines `Segmentation(BasicTrainTask)` using `AdamW`, `DiceCELoss`, `NormalizeLabelsInDatasetd`, `RandSpatialCropd`, and `SlidingWindowInferer` validation.
- **`apps/radiology/lib/activelearning/last.py`**: Example custom Active Learning strategy selecting from `datastore.get_unlabeled_images()`.

---

## 6. Experiments to Try

1. **Watch Dice Improve via Active Learning (0 → 5 → 10 Labels):**
   - Custom-label `segmentation` starts without pretrained hippocampus weights (so initial Dice is low, ~0.1).
   - In the Web Viewer, annotate or `Simulate Clinician` + `Submit Label` on 5 scans, run **Start Fine-Tuning** for 5–10 epochs (`task` takes seconds/minutes on compact `35×51×35` volumes), then run **AI Inference** on the remaining 5 unlabeled scans and compare Dice!
2. **Test Other Models (`sam_2d`, `sam_3d`, `Histogram+GraphCut`):**
   - Select `sam_2d` or `sam_3d` in the Web Viewer model dropdown or inspect their schemas at `http://127.0.0.1:8000/docs` (note: interactive models accept prompt coordinates via `params`).
3. **Train on the Full 260-Scan `Task04_Hippocampus` Dataset:**
   ```powershell
   .\scripts\start_server.ps1 -Studies ".\datasets\Task04_Hippocampus\imagesTr"
   ```
   *(Or on macOS/Linux: `STUDIES_PATH=./datasets/Task04_Hippocampus/imagesTr ./scripts/start_server.sh`)*
4. **Reset the Demo Datastore Back to All-Unlabeled:**
   Delete `datasets\hippocampus_demo\imagesTr\labels\` (and `datastore_v2.json` if present) and restart `start_server`.
5. **Connect 3D Slicer (Optional):**
   Install the **MONAI Label** extension in 3D Slicer and connect it to `http://127.0.0.1:8000`—it uses the exact same REST endpoints as [`client/monai_api.py`](client/monai_api.py).
