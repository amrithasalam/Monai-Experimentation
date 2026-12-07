# MONAI Label Learning Project: 3D Brain MRI Hippocampus Segmentation

A completely **self-contained** hands-on learning project for **MONAI Label**, centered on a lightweight, fast-to-run 3D medical imaging task: **3D Brain MRI Hippocampus Segmentation** using the official `radiology` sample app from `Project-MONAI/MONAILabel` and the Medical Segmentation Decathlon `Task04_Hippocampus` dataset (~27 MB).

Everything—virtual environment (`./venv`), model & dataset caches (`./.cache`), the official `radiology` app (`./apps/radiology`), MRI datasets (`./datasets`), interactive Web Viewer + Python API client (`./client`), launcher scripts (`./scripts`), and generated outputs (`./outputs`)—lives strictly inside this repository folder. Deleting this folder cleanly removes everything.

---

## 1. What Is MONAI Label?

**MONAI Label** is an open-source, server-client AI medical image annotation framework built on **MONAI** and **FastAPI**. Instead of manually contouring 3D MRI volumes slice by slice from scratch, clinicians and researchers use an **Active Learning** loop:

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

1. **Active Learning (`POST /activelearning/{strategy}`):** Picks the next unlabeled MRI study to annotate (`random`, `first`, `last`).
2. **AI Inference (`POST /infer/{model}`):** Runs the 3D `SegResNet` segmentation model (`segmentation`) configured for `Anterior` (1) and `Posterior` (2) hippocampus labels and returns a 3D NIfTI mask (`.nii.gz`).
3. **Human-in-the-Loop Correction & Submission (`PUT /datastore/label`):** A clinician (or our Web Viewer's multi-label brush / "Simulate Clinician" control) refines the mask and saves it to `labels/final/`.
4. **Incremental Fine-Tuning (`POST /train/{model}`):** Trains/fine-tunes the 3D `SegResNet` model on the growing set of verified labels, improving future predictions. Because `Task04_Hippocampus` volumes are compact (~35×51×35 voxels), both inference and training run quickly even on CPU!

---

## 2. Project Architecture & Self-Containment Guarantee

All environment variables are configured in [`scripts/env.ps1`](scripts/env.ps1) (and [`scripts/env.sh`](scripts/env.sh) for Bash/macOS/Linux) so nothing leaks into user-wide cache folders:

| Folder / File | Purpose |
| --- | --- |
| `./venv/` | Isolated Python 3.11 virtual environment (`monailabel`, `monai`, `torch`, `fastapi`, `nibabel`, etc.) |
| `./.cache/` | Local `PIP_CACHE_DIR`, `TORCH_HOME`, `MONAI_DATA_DIRECTORY`, `XDG_CACHE_HOME`, `MPLCONFIGDIR`, `HF_HOME` |
| `./apps/radiology/` | Official MONAI Label `radiology` sample app |
| `./datasets/Task04_Hippocampus/` | Full Medical Segmentation Decathlon Hippocampus MRI dataset (~27 MB, 260 training + 130 test volumes) |
| `./datasets/hippocampus_demo/` | Compact 10-scan learning datastore (`imagesTr/` starts *unlabeled*; `reference_labels/` stores ground truth separately) |
| [`client/monai_api.py`](client/monai_api.py) | Heavily-commented Python REST API client (`MonaiLabelClient`) |
| [`client/web_viewer.py`](client/web_viewer.py) | Self-contained FastAPI + HTML5 Canvas interactive axial MRI viewer (`http://127.0.0.1:8080`) |
| [`client/walkthrough_client.py`](client/walkthrough_client.py) | Step-by-step CLI walkthrough of Active Learning, Inference, Dice evaluation, PNG export, Label upload, and Training |
| [`scripts/`](scripts/) | Setup and launcher scripts (`.ps1` for Windows PowerShell and `.sh` for Bash) |
| [`outputs/`](outputs/) | Generated predictions (`.nii.gz`), slice visualizations (`step4_ai_prediction.png`), and viewer cache |

> **Why `hippocampus_demo/reference_labels/` is kept outside `imagesTr/labels/`:**  
> MONAI Label treats any mask in `imagesTr/labels/final/` as already annotated. Keeping ground-truth masks in `reference_labels/` ensures all 10 demo scans start *unlabeled* so you can experience Active Learning authentically, while still allowing Dice score checks and the "Simulate Clinician" button.

---

## 3. Quickstart Guide (Windows PowerShell)

> *(If you are using Git Bash, macOS, or Linux, use the corresponding `.sh` scripts in `scripts/` instead of `.ps1`.)*

### Step 1: Launch the MONAI Label Server (Terminal 1)

```powershell
.\scripts\start_server.ps1
```

This starts the official MONAI Label server on `http://127.0.0.1:8000` with `--conf models segmentation --conf labels Anterior,Posterior` against `./datasets/hippocampus_demo/imagesTr`.
- Open `http://127.0.0.1:8000/docs` in your browser to inspect the live Swagger / OpenAPI documentation.

### Step 2: Launch the Interactive Web Viewer (Terminal 2)

```powershell
.\scripts\start_viewer.ps1
```

Open `http://127.0.0.1:8080` in your browser:
1. Click **Pick Next Sample (Active Learning)** to select an unlabeled MRI scan.
2. Scroll through axial MRI slices using the slider or mouse wheel (auto-windowed for MRI intensities).
3. Click **Run AI Inference** to overlay the predicted 3D mask (`Anterior` = orange, `Posterior` = blue).
4. Refine the mask with the **Anterior (1) / Posterior (2) / Erase** brush, or click **Simulate Clinician (Load Reference Mask)**.
5. Click **Submit Label to Datastore (PUT)** to save the mask into `datasets/hippocampus_demo/imagesTr/labels/final/`.
6. Set **Max Epochs** (e.g. `1` or `5`) and click **Start Fine-Tuning** to train the `segmentation` `SegResNet` model on your submitted labels.

### Step 3: Run the Python API Walkthrough Script (Terminal 2 or 3)

```powershell
. .\scripts\env.ps1
python client/walkthrough_client.py
```

Add `--train --epochs 1` to also trigger a 1-epoch training run after label submission:

```powershell
python client/walkthrough_client.py --train --epochs 1
```

---

## 4. Guided Tour of the Official `radiology` App (`apps/radiology`)

Exploring [`apps/radiology`](apps/radiology) shows how production MONAI Label apps are structured:

- **[`apps/radiology/main.py`](apps/radiology/main.py):**
  Defines `MyApp(MONAILabelApp)`. It discovers every `TaskConfig` subclass inside `lib/configs/`, filters them by `--conf models <names>`, and registers `init_infers()`, `init_trainers()`, `init_strategies()` (`random`, `first`, `last`), and `init_scoring_methods()`.

- **[`apps/radiology/lib/configs/segmentation.py`](apps/radiology/lib/configs/segmentation.py):**
  Defines `Segmentation(TaskConfig)`. When `--conf labels Anterior,Posterior` is passed, it automatically configures a 3-class 3D `SegResNet` (`background=0`, `Anterior=1`, `Posterior=2`) without downloading CT multi-organ weights.

- **[`apps/radiology/lib/infers/segmentation.py`](apps/radiology/lib/infers/segmentation.py):**
  Defines `Segmentation(BasicInferTask)` using MRI-friendly intensity transforms (`NormalizeIntensityd(nonzero=True)` → `GaussianSmoothd` → `ScaleIntensityd`) and `SlidingWindowInferer`.

- **[`apps/radiology/lib/trainers/segmentation.py`](apps/radiology/lib/trainers/segmentation.py):**
  Defines `Segmentation(BasicTrainTask)` using `AdamW`, `DiceCELoss`, `NormalizeLabelsInDatasetd`, `RandSpatialCropd`, and `SlidingWindowInferer` validation.

- **[`apps/radiology/lib/activelearning/last.py`](apps/radiology/lib/activelearning/last.py):**
  Shows how concise a custom Active Learning `Strategy` is—implement `__call__(self, request, datastore)` returning `{"id": image}` from `datastore.get_unlabeled_images()`.

---

## 5. Hands-On Experiments to Try

1. **Train from Scratch via Active Learning:**
   Because custom-label `segmentation` starts without pretrained hippocampus weights, submit 3–5 reference masks via `Simulate Clinician` + `Submit Label`, click **Start Fine-Tuning** (e.g., 5–10 epochs), and watch Dice scores jump on the remaining unlabeled scans!
2. **Switch to the Full 260-Scan `Task04_Hippocampus` Dataset:**
   ```powershell
   .\scripts\start_server.ps1 -Studies ".\datasets\Task04_Hippocampus\imagesTr"
   ```
3. **Reset the Demo Datastore Back to All-Unlabeled:**
   Delete `datasets\hippocampus_demo\imagesTr\labels\` and restart `start_server.ps1` to practice the Active Learning loop from scratch.
4. **Connect 3D Slicer (Optional):**
   Install the **MONAI Label** extension inside 3D Slicer and point it to `http://127.0.0.1:8000`—it uses the exact same REST endpoints as `client/monai_api.py`.
