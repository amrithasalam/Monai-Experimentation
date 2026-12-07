#!/usr/bin/env python3
"""Self-contained FastAPI + HTML5 Canvas interactive viewer for MONAI Label.

Serves on http://127.0.0.1:8080 and talks to the MONAI Label Server at
http://127.0.0.1:8000 (configurable via MONAI_LABEL_URL) using the same
REST API used by 3D Slicer.

Tailored for `Task04_Hippocampus` (3D Brain MRI; labels: 1=Anterior, 2=Posterior)
while also supporting CT windowing presets.

Features:
  - Server & Datastore panel (models, labels, labeled/unlabeled study counts)
  - Active Learning button (`POST /activelearning/{strategy}`)
  - Interactive 2D Axial Slice viewer with automatic MRI intensity windowing
  - AI Inference (`POST /infer/{model}`) with multi-label 3D mask overlay
  - Multi-label Paint (Anterior=1, Posterior=2) / Erase (0) brush
  - "Simulate Clinician (Load Reference Mask)" for rapid experimentation
  - Submit corrected 3D mask (`PUT /datastore/label`) & live Fine-Tuning (`POST /train/{model}`)
"""

from __future__ import annotations

import base64
import io
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import nibabel as nib
import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from PIL import Image
from pydantic import BaseModel
import uvicorn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from client.monai_api import MonaiLabelClient

MONAI_URL = os.environ.get("MONAI_LABEL_URL", "http://127.0.0.1:8000")
VIEWER_HOST = os.environ.get("VIEWER_HOST", "127.0.0.1")
VIEWER_PORT = int(os.environ.get("VIEWER_PORT", "8080"))

DEMO_IMAGES_DIR = REPO_ROOT / "datasets" / "hippocampus_demo" / "imagesTr"
REF_LABELS_DIR = REPO_ROOT / "datasets" / "hippocampus_demo" / "reference_labels"
OUTPUTS_DIR = REPO_ROOT / "outputs" / "viewer_cache"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="MONAI Label Interactive Learning Viewer")
client = MonaiLabelClient(base_url=MONAI_URL)


# ---------------------------------------------------------------------------
# In-memory session cache of loaded 3D volumes & working segmentation masks
# ---------------------------------------------------------------------------
class VolumeState:
    def __init__(self, image_id: str, nii: nib.Nifti1Image):
        self.image_id = image_id
        self.affine = nii.affine
        self.header = nii.header
        self.vol_data = nii.get_fdata().astype(np.float32)  # shape: (W, H, D)
        self.mask_data = np.zeros(self.vol_data.shape, dtype=np.uint8)
        self.auto_wl, self.auto_ww = self._compute_auto_window(self.vol_data)

    @staticmethod
    def _compute_auto_window(vol: np.ndarray) -> tuple[float, float]:
        nonzero = vol[vol > 0]
        sample = nonzero if nonzero.size > 0 else vol
        low = float(np.percentile(sample, 1))
        high = float(np.percentile(sample, 99.5))
        if high <= low:
            low, high = float(vol.min()), float(vol.max()) + 1.0
        wl = round((low + high) / 2.0, 1)
        ww = round(max(high - low, 1.0), 1)
        return wl, ww


VOLUME_CACHE: Dict[str, VolumeState] = {}


def _find_local_image(image_id: str) -> Optional[Path]:
    for candidate_dir in (
        DEMO_IMAGES_DIR,
        REPO_ROOT / "datasets" / "Task04_Hippocampus" / "imagesTr",
        OUTPUTS_DIR,
    ):
        for ext in (".nii.gz", ".nii"):
            p = candidate_dir / f"{image_id}{ext}"
            if p.is_file():
                return p
    return None


def _get_or_load_volume(image_id: str) -> VolumeState:
    if image_id in VOLUME_CACHE:
        return VOLUME_CACHE[image_id]

    img_path = _find_local_image(image_id)
    if img_path is None:
        img_path = OUTPUTS_DIR / f"{image_id}.nii.gz"
        client.download_image(image_id, img_path)

    nii = nib.load(str(img_path))
    state = VolumeState(image_id=image_id, nii=nii)

    # If the study already has a final label in the datastore, load it
    try:
        ds = client.get_datastore(output="all")
        obj = ds.get("objects", {}).get(image_id, {})
        if "final" in obj.get("labels", {}):
            lbl_path = OUTPUTS_DIR / f"{image_id}_existing_final.nii.gz"
            client.download_label(image_id, lbl_path, tag="final")
            lbl_arr = nib.load(str(lbl_path)).get_fdata()
            if lbl_arr.shape == state.vol_data.shape:
                state.mask_data = np.rint(lbl_arr).astype(np.uint8)
    except Exception:
        pass

    VOLUME_CACHE[image_id] = state
    return state


def _encode_png_base64(pil_img: Image.Image) -> str:
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _render_slice_payload(
    state: VolumeState,
    z: int,
    wl: Optional[float],
    ww: Optional[float],
) -> Dict[str, Any]:
    depth = state.vol_data.shape[2]
    z = max(0, min(z, depth - 1))

    eff_wl = state.auto_wl if wl is None else wl
    eff_ww = state.auto_ww if ww is None else ww

    # Orientation convention shared with canvas click coordinates:
    # Transpose (W, H) -> (H, W) and flip vertically so row=0 is top,
    # col=x in [0..W-1], and row = H - 1 - y for y in [0..H-1].
    slice_2d = np.flipud(state.vol_data[:, :, z].T)
    low = eff_wl - eff_ww / 2.0
    high = eff_wl + eff_ww / 2.0
    norm = np.clip((slice_2d - low) / max(high - low, 1e-5), 0.0, 1.0)
    img_u8 = (norm * 255.0).astype(np.uint8)
    img_b64 = _encode_png_base64(Image.fromarray(img_u8, mode="L"))

    mask_2d = np.flipud(state.mask_data[:, :, z].T)
    rgba = np.zeros((mask_2d.shape[0], mask_2d.shape[1], 4), dtype=np.uint8)

    # Label 1 (Anterior Hippocampus) -> Orange
    m1 = mask_2d == 1
    rgba[m1, 0], rgba[m1, 1], rgba[m1, 2], rgba[m1, 3] = 249, 115, 22, 150

    # Label 2 (Posterior Hippocampus) -> Sky Cyan
    m2 = mask_2d == 2
    rgba[m2, 0], rgba[m2, 1], rgba[m2, 2], rgba[m2, 3] = 56, 189, 248, 150

    # Any other positive labels -> Emerald
    m_other = mask_2d > 2
    rgba[m_other, 0], rgba[m_other, 1], rgba[m_other, 2], rgba[m_other, 3] = 34, 197, 94, 150

    mask_b64 = _encode_png_base64(Image.fromarray(rgba, mode="RGBA"))

    return {
        "image_id": state.image_id,
        "z": z,
        "depth": depth,
        "width": int(state.vol_data.shape[0]),
        "height": int(state.vol_data.shape[1]),
        "wl": eff_wl,
        "ww": eff_ww,
        "auto_wl": state.auto_wl,
        "auto_ww": state.auto_ww,
        "img_png_b64": img_b64,
        "mask_png_b64": mask_b64,
        "slice_fg_pixels": int((mask_2d > 0).sum()),
        "total_fg_voxels": int((state.mask_data > 0).sum()),
        "has_reference": (REF_LABELS_DIR / f"{state.image_id}.nii.gz").is_file(),
    }


def _best_z_slice(state: VolumeState, fallback_z: int) -> int:
    counts = (state.mask_data > 0).sum(axis=(0, 1))
    if counts.max() > 0:
        return int(np.argmax(counts))
    return fallback_z


# ---------------------------------------------------------------------------
# Request Models
# ---------------------------------------------------------------------------
class ActiveLearningReq(BaseModel):
    strategy: str = "random"


class InferReq(BaseModel):
    image_id: str
    model: str = "segmentation"


class PaintStrokeReq(BaseModel):
    image_id: str
    z: int
    points: List[List[int]]  # Canvas coordinates [[cx, cy], ...]
    radius: int = 2
    value: int = 1  # 1=Anterior, 2=Posterior, 0=Erase


class SubmitReq(BaseModel):
    image_id: str


class TrainReq(BaseModel):
    model: str = "segmentation"
    max_epochs: int = 1


# ---------------------------------------------------------------------------
# Backend Proxy API Endpoints (called by the HTML5 Canvas UI)
# ---------------------------------------------------------------------------
@app.get("/api/info")
def api_info() -> Dict[str, Any]:
    try:
        return client.get_info()
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"MONAI Label server unreachable at {MONAI_URL}: {exc}")


@app.get("/api/datastore")
def api_datastore() -> Dict[str, Any]:
    try:
        summary = client.get_datastore_summary()
        full = client.get_datastore(output="all")
        return {"summary": summary, "objects": full.get("objects", {})}
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Failed to query datastore: {exc}")


@app.get("/api/slice")
def api_slice(
    image_id: str = Query(...),
    z: int = Query(-1),
    wl: Optional[float] = Query(None),
    ww: Optional[float] = Query(None),
) -> Dict[str, Any]:
    try:
        state = _get_or_load_volume(image_id)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to load volume '{image_id}': {exc}")

    if z < 0:
        z = _best_z_slice(state, state.vol_data.shape[2] // 2)
    return _render_slice_payload(state, z, wl, ww)


@app.post("/api/activelearning")
def api_activelearning(req: ActiveLearningReq) -> Dict[str, Any]:
    try:
        return client.next_sample(strategy=req.strategy)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Active learning call failed: {exc}")


@app.post("/api/infer")
def api_infer(req: InferReq) -> Dict[str, Any]:
    state = _get_or_load_volume(req.image_id)
    pred_path = OUTPUTS_DIR / f"{req.image_id}_{req.model}_pred.nii.gz"
    try:
        client.run_infer(model=req.model, image_id=req.image_id, output_path=pred_path)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Inference failed: {exc}")

    pred_arr = nib.load(str(pred_path)).get_fdata()
    state.mask_data = np.rint(pred_arr).astype(np.uint8)
    suggested_z = _best_z_slice(state, state.vol_data.shape[2] // 2)
    return {
        "image_id": req.image_id,
        "model": req.model,
        "suggested_z": suggested_z,
        "total_fg_voxels": int((state.mask_data > 0).sum()),
    }


@app.post("/api/mask/paint")
def api_mask_paint(req: PaintStrokeReq) -> Dict[str, Any]:
    state = _get_or_load_volume(req.image_id)
    w, h, d = state.vol_data.shape
    if not (0 <= req.z < d):
        raise HTTPException(status_code=400, detail="Slice z out of bounds")

    r = max(0, min(req.radius, 30))
    yy, xx = np.ogrid[:w, :h]
    slice_mask = state.mask_data[:, :, req.z]

    for cx, cy in req.points:
        vx = int(round(cx))
        vy = h - 1 - int(round(cy))
        if 0 <= vx < w and 0 <= vy < h:
            if r == 0:
                slice_mask[vx, vy] = req.value
            else:
                circle = (xx - vy) ** 2 + (yy - vx) ** 2 <= r * r
                slice_mask[circle] = req.value

    return {"total_fg_voxels": int((state.mask_data > 0).sum())}


@app.post("/api/mask/clear")
def api_mask_clear(req: SubmitReq) -> Dict[str, Any]:
    state = _get_or_load_volume(req.image_id)
    state.mask_data.fill(0)
    return {"status": "cleared"}


@app.post("/api/mask/load_reference")
def api_load_reference(req: SubmitReq) -> Dict[str, Any]:
    state = _get_or_load_volume(req.image_id)
    ref_path = REF_LABELS_DIR / f"{req.image_id}.nii.gz"
    if not ref_path.is_file():
        raise HTTPException(status_code=404, detail=f"No reference label found at {ref_path}")

    ref_arr = nib.load(str(ref_path)).get_fdata()
    if ref_arr.shape != state.vol_data.shape:
        raise HTTPException(status_code=500, detail="Reference mask shape mismatch")

    dice = None
    if state.mask_data.sum() > 0:
        p = state.mask_data > 0
        g = ref_arr > 0
        dice = float((2.0 * np.logical_and(p, g).sum()) / (p.sum() + g.sum()))

    state.mask_data = np.rint(ref_arr).astype(np.uint8)
    return {
        "image_id": req.image_id,
        "suggested_z": _best_z_slice(state, state.vol_data.shape[2] // 2),
        "total_fg_voxels": int((state.mask_data > 0).sum()),
        "previous_vs_reference_dice": dice,
    }


@app.post("/api/label/submit")
def api_submit_label(req: SubmitReq) -> Dict[str, Any]:
    state = _get_or_load_volume(req.image_id)
    with tempfile.NamedTemporaryFile(suffix=".nii.gz", delete=False) as tmp:
        tmp_path = Path(tmp.name)

    try:
        out_nii = nib.Nifti1Image(state.mask_data.astype(np.uint8), state.affine)
        nib.save(out_nii, str(tmp_path))
        return client.save_label(image_id=req.image_id, label_path=tmp_path, tag="final")
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Failed to submit label: {exc}")
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


@app.post("/api/train")
def api_train(req: TrainReq) -> Dict[str, Any]:
    try:
        params = {
            "max_epochs": max(1, req.max_epochs),
            "val_split": 0.0,
            "train_batch_size": 1,
        }
        return client.start_train(model=req.model, params=params, run_sync=False)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Failed to start training: {exc}")


@app.get("/api/train/status")
def api_train_status() -> Dict[str, Any]:
    try:
        return client.get_train_status()
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Failed to fetch training status: {exc}")


# ---------------------------------------------------------------------------
# Single-Page HTML5 Canvas Medical Viewer UI
# ---------------------------------------------------------------------------
HTML_UI = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>MONAI Label Learning Viewer (Hippocampus MRI)</title>
<style>
  :root {
    --bg: #0b1120;
    --panel: #111827;
    --card: #1e293b;
    --border: #334155;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --green: #22c55e;
    --orange: #f97316;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    display: grid;
    grid-template-columns: 330px 1fr 330px;
    min-height: 100vh;
  }
  aside, main { padding: 16px; }
  aside {
    background: var(--panel);
    border-right: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    gap: 14px;
    overflow-y: auto;
    max-height: 100vh;
  }
  aside.right {
    border-right: none;
    border-left: 1px solid var(--border);
  }
  main {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: flex-start;
    gap: 12px;
  }
  h1 { font-size: 16px; margin: 0 0 4px 0; color: var(--accent); }
  h2 { font-size: 13px; margin: 0 0 8px 0; text-transform: uppercase; letter-spacing: .05em; color: var(--muted); }
  .card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px;
  }
  .btn {
    width: 100%;
    padding: 9px 12px;
    border: 1px solid var(--border);
    border-radius: 7px;
    background: #0f172a;
    color: var(--text);
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
    transition: all .15s;
    margin-bottom: 6px;
  }
  .btn:hover { border-color: var(--accent); background: #172554; }
  .btn.primary { background: #0284c7; border-color: #38bdf8; color: white; }
  .btn.primary:hover { background: #0369a1; }
  .btn.success { background: #15803d; border-color: #22c55e; color: white; }
  .btn.success:hover { background: #166534; }
  .btn.warn { background: #c2410c; border-color: #f97316; color: white; }
  .btn.active { outline: 2px solid var(--accent); background: #1e3a8a; }
  .row { display: flex; gap: 6px; align-items: center; }
  .row .btn { margin-bottom: 0; }
  label { font-size: 12px; color: var(--muted); display: block; margin-bottom: 4px; }
  select, input[type="number"], input[type="range"] {
    width: 100%;
    background: #0f172a;
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px 8px;
    margin-bottom: 8px;
  }
  .study-list { max-height: 210px; overflow-y: auto; display: flex; flex-direction: column; gap: 5px; }
  .study-item {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 7px 9px;
    border-radius: 6px;
    background: #0f172a;
    border: 1px solid transparent;
    cursor: pointer;
    font-size: 13px;
  }
  .study-item:hover { border-color: var(--border); }
  .study-item.selected { border-color: var(--accent); background: #172554; }
  .badge {
    font-size: 10px;
    padding: 2px 6px;
    border-radius: 99px;
    font-weight: 700;
  }
  .badge.done { background: rgba(34,197,94,.18); color: var(--green); }
  .badge.todo { background: rgba(249,115,22,.18); color: var(--orange); }
  .canvas-wrap {
    position: relative;
    background: #000;
    border: 2px solid var(--border);
    border-radius: 10px;
    overflow: hidden;
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 8px;
  }
  canvas {
    display: block;
    width: 380px;
    height: auto;
    image-rendering: pixelated;
    cursor: crosshair;
  }
  .toolbar { width: 520px; display: flex; flex-direction: column; gap: 6px; }
  .stat { font-size: 12px; color: var(--muted); line-height: 1.5; }
  .stat strong { color: var(--text); }
  #logBox {
    font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
    font-size: 11px;
    background: #020617;
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 8px;
    height: 155px;
    overflow-y: auto;
    white-space: pre-wrap;
    color: #cbd5e1;
  }
</style>
</head>
<body>
  <aside>
    <div>
      <h1>MONAI Label Viewer</h1>
      <div class="stat" id="serverStatus">Connecting to MONAI Label...</div>
    </div>

    <div class="card">
      <h2>1. Active Learning & Studies</h2>
      <label>Strategy</label>
      <select id="strategySelect">
        <option value="random">random</option>
        <option value="first">first</option>
      </select>
      <button class="btn primary" onclick="pickNextSample()">Pick Next Sample (Active Learning)</button>
      <div class="stat" id="dsCounts" style="margin: 6px 0;">Studies: -</div>
      <div class="study-list" id="studyList"></div>
      <button class="btn" style="margin-top:8px" onclick="refreshDatastore()">Refresh Datastore</button>
    </div>

    <div class="card">
      <h2>Intensity Windowing</h2>
      <div class="row">
        <div style="flex:1">
          <label>Level (WL)</label>
          <input type="number" id="wlInput" value="" onchange="loadSlice(currentZ)" />
        </div>
        <div style="flex:1">
          <label>Width (WW)</label>
          <input type="number" id="wwInput" value="" onchange="loadSlice(currentZ)" />
        </div>
      </div>
      <div class="row">
        <button class="btn" onclick="resetAutoWindow()">Auto MRI</button>
        <button class="btn" onclick="setWindow(40,400)">Soft Tissue CT</button>
      </div>
    </div>
  </aside>

  <main>
    <div class="toolbar card">
      <div class="row" style="justify-content:space-between;">
        <span class="stat">Study: <strong id="activeStudyLabel">None</strong></span>
        <span class="stat">Slice: <strong id="sliceLabel">0 / 0</strong></span>
        <span class="stat">Mask Voxels: <strong id="voxelLabel">0</strong></span>
      </div>
      <input type="range" id="sliceSlider" min="0" max="0" value="0" oninput="onSliderChange(this.value)" />
      <div class="stat">Orange = Anterior (1) | Blue = Posterior (2) &bull; Scroll wheel to browse axial slices.</div>
    </div>

    <div class="canvas-wrap">
      <canvas id="sliceCanvas" width="35" height="51"></canvas>
    </div>
  </main>

  <aside class="right">
    <div class="card">
      <h2>2. AI Inference</h2>
      <label>Model</label>
      <select id="modelSelect"></select>
      <button class="btn primary" onclick="runInfer()">Run AI Inference</button>
      <div style="margin-top:8px; border-top:1px solid var(--border); padding-top:8px;">
        <label>Brush Mode (Paint / Erase on Slice)</label>
        <div class="row" style="margin-bottom:6px;">
          <button class="btn active" id="modeAntBtn" onclick="setBrush(1)">Anterior (1)</button>
          <button class="btn" id="modePostBtn" onclick="setBrush(2)">Posterior (2)</button>
          <button class="btn" id="modeEraseBtn" onclick="setBrush(0)">Erase</button>
        </div>
        <label>Brush Radius (px): <span id="brushVal">2</span></label>
        <input type="range" id="brushRange" min="0" max="12" value="2" oninput="document.getElementById('brushVal').innerText=this.value" />
      </div>
    </div>

    <div class="card">
      <h2>3. Correct & Submit Label</h2>
      <button class="btn warn" onclick="simulateClinician()">Simulate Clinician (Load Reference Mask)</button>
      <button class="btn" onclick="clearMask()">Clear Working Mask</button>
      <button class="btn success" onclick="submitLabel()">Submit Label to Datastore (PUT)</button>
    </div>

    <div class="card">
      <h2>4. Fine-Tune Model</h2>
      <label>Max Epochs (fast on Task04_Hippocampus!)</label>
      <input type="number" id="epochsInput" value="1" min="1" max="50" />
      <button class="btn primary" onclick="startTrain()">Start Fine-Tuning</button>
      <div class="stat" id="trainStatus">Training status: IDLE</div>
    </div>

    <div class="card">
      <h2>Activity Log</h2>
      <div id="logBox"></div>
    </div>
  </aside>

<script>
let currentImageId = null;
let currentZ = 0;
let maxZ = 0;
let volW = 35, volH = 51;
let autoWL = null, autoWW = null;
let customWindow = false;
let brushValue = 1; // 1=Anterior, 2=Posterior, 0=Erase
let isDrawing = false;
let strokePoints = [];
let bgImg = new Image();
let maskImg = new Image();
let trainPoller = null;

const canvas = document.getElementById("sliceCanvas");
const ctx = canvas.getContext("2d");

function log(msg) {
  const box = document.getElementById("logBox");
  const ts = new Date().toLocaleTimeString();
  box.textContent = `[${ts}] ${msg}\n` + box.textContent;
}

function setBrush(val) {
  brushValue = val;
  document.getElementById("modeAntBtn").classList.toggle("active", val === 1);
  document.getElementById("modePostBtn").classList.toggle("active", val === 2);
  document.getElementById("modeEraseBtn").classList.toggle("active", val === 0);
}

function resetAutoWindow() {
  customWindow = false;
  if (autoWL !== null) {
    document.getElementById("wlInput").value = autoWL;
    document.getElementById("wwInput").value = autoWW;
  }
  if (currentImageId) loadSlice(currentZ);
}

function setWindow(wl, ww) {
  customWindow = true;
  document.getElementById("wlInput").value = wl;
  document.getElementById("wwInput").value = ww;
  if (currentImageId) loadSlice(currentZ);
}

async function init() {
  try {
    const res = await fetch("/api/info");
    const info = await res.json();
    if (!res.ok) throw new Error(info.detail || "Server error");
    const models = Object.keys(info.models || {});
    document.getElementById("serverStatus").innerHTML =
      `Connected: <strong>${info.name}</strong><br/>Models: ${models.join(", ")}`;

    const modelSel = document.getElementById("modelSelect");
    modelSel.innerHTML = "";
    models.forEach(m => {
      const opt = document.createElement("option");
      opt.value = m; opt.textContent = m;
      modelSel.appendChild(opt);
    });

    const stratSel = document.getElementById("strategySelect");
    stratSel.innerHTML = "";
    Object.keys(info.strategies || {random:1, first:1}).forEach(s => {
      const opt = document.createElement("option");
      opt.value = s; opt.textContent = s;
      stratSel.appendChild(opt);
    });
    log("Connected to MONAI Label Server.");
  } catch (e) {
    document.getElementById("serverStatus").innerText = "Error: " + e.message;
    log("ERROR: " + e.message);
  }
  await refreshDatastore();
}

async function refreshDatastore() {
  const res = await fetch("/api/datastore");
  const data = await res.json();
  if (!res.ok) { log("Datastore error: " + data.detail); return; }

  const summary = data.summary || {};
  document.getElementById("dsCounts").innerHTML =
    `Labeled: <strong>${summary.completed || 0}</strong> / Total: <strong>${summary.total || 0}</strong>`;

  const listEl = document.getElementById("studyList");
  listEl.innerHTML = "";
  const objs = data.objects || {};
  const ids = Object.keys(objs).sort();
  ids.forEach(id => {
    const labeled = objs[id].labels && objs[id].labels.final;
    const div = document.createElement("div");
    div.className = "study-item" + (id === currentImageId ? " selected" : "");
    div.onclick = () => selectStudy(id);
    div.innerHTML = `<span>${id}</span><span class="badge ${labeled ? 'done' : 'todo'}">${labeled ? 'LABELED' : 'UNLABELED'}</span>`;
    listEl.appendChild(div);
  });

  if (!currentImageId && ids.length > 0) {
    await selectStudy(ids[0]);
  }
}

async function selectStudy(imageId, z = -1) {
  currentImageId = imageId;
  customWindow = false;
  document.getElementById("activeStudyLabel").innerText = imageId;
  document.querySelectorAll(".study-item").forEach(el => {
    el.classList.toggle("selected", el.firstChild.innerText === imageId);
  });
  await loadSlice(z);
}

async function loadSlice(z) {
  if (!currentImageId) return;
  let url = `/api/slice?image_id=${encodeURIComponent(currentImageId)}&z=${z}`;
  const wlVal = document.getElementById("wlInput").value;
  const wwVal = document.getElementById("wwInput").value;
  if (customWindow && wlVal !== "" && wwVal !== "") {
    url += `&wl=${encodeURIComponent(wlVal)}&ww=${encodeURIComponent(wwVal)}`;
  }

  const res = await fetch(url);
  const data = await res.json();
  if (!res.ok) { log("Slice error: " + data.detail); return; }

  currentZ = data.z;
  maxZ = data.depth - 1;
  volW = data.width;
  volH = data.height;
  autoWL = data.auto_wl;
  autoWW = data.auto_ww;

  canvas.width = volW;
  canvas.height = volH;
  canvas.style.aspectRatio = `${volW} / ${volH}`;

  if (!customWindow) {
    document.getElementById("wlInput").value = data.wl;
    document.getElementById("wwInput").value = data.ww;
  }

  const slider = document.getElementById("sliceSlider");
  slider.max = maxZ;
  slider.value = currentZ;
  document.getElementById("sliceLabel").innerText = `${currentZ} / ${maxZ}`;
  document.getElementById("voxelLabel").innerText = data.total_fg_voxels.toLocaleString();

  await new Promise(resolve => {
    bgImg.onload = resolve;
    bgImg.src = "data:image/png;base64," + data.img_png_b64;
  });
  await new Promise(resolve => {
    maskImg.onload = resolve;
    maskImg.src = "data:image/png;base64," + data.mask_png_b64;
  });
  redrawCanvas();
}

function redrawCanvas() {
  ctx.imageSmoothingEnabled = false;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (bgImg.complete) ctx.drawImage(bgImg, 0, 0);
  if (maskImg.complete) ctx.drawImage(maskImg, 0, 0);
}

function canvasCoords(evt) {
  const rect = canvas.getBoundingClientRect();
  const cx = Math.floor((evt.clientX - rect.left) * (canvas.width / rect.width));
  const cy = Math.floor((evt.clientY - rect.top) * (canvas.height / rect.height));
  return [cx, cy];
}

canvas.addEventListener("mousedown", (evt) => {
  if (!currentImageId) return;
  isDrawing = true;
  const [cx, cy] = canvasCoords(evt);
  strokePoints = [[cx, cy]];
  previewBrush(cx, cy);
});

canvas.addEventListener("mousemove", (evt) => {
  if (!isDrawing) return;
  const [cx, cy] = canvasCoords(evt);
  strokePoints.push([cx, cy]);
  previewBrush(cx, cy);
});

window.addEventListener("mouseup", async () => {
  if (!isDrawing) return;
  isDrawing = false;
  if (strokePoints.length === 0) return;
  const radius = parseInt(document.getElementById("brushRange").value, 10);
  await fetch("/api/mask/paint", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ image_id: currentImageId, z: currentZ, points: strokePoints, radius, value: brushValue })
  });
  strokePoints = [];
  await loadSlice(currentZ);
});

function previewBrush(cx, cy) {
  const r = parseInt(document.getElementById("brushRange").value, 10);
  ctx.beginPath();
  ctx.arc(cx + 0.5, cy + 0.5, Math.max(0.5, r), 0, Math.PI * 2);
  ctx.fillStyle = brushValue === 1
    ? "rgba(249,115,22,0.55)"
    : brushValue === 2
      ? "rgba(56,189,248,0.55)"
      : "rgba(0,0,0,0.65)";
  ctx.fill();
}

canvas.addEventListener("wheel", (evt) => {
  evt.preventDefault();
  if (!currentImageId) return;
  const delta = evt.deltaY > 0 ? 1 : -1;
  const nextZ = Math.max(0, Math.min(maxZ, currentZ + delta));
  if (nextZ !== currentZ) loadSlice(nextZ);
});

let sliderTimer = null;
function onSliderChange(val) {
  clearTimeout(sliderTimer);
  sliderTimer = setTimeout(() => loadSlice(parseInt(val, 10)), 30);
}

async function pickNextSample() {
  const strategy = document.getElementById("strategySelect").value;
  log(`Querying POST /activelearning/${strategy} ...`);
  const res = await fetch("/api/activelearning", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ strategy })
  });
  const data = await res.json();
  if (!res.ok) { log("Error: " + data.detail); return; }
  if (!data.id) { log("All studies are already labeled!"); return; }
  log(`Active Learning selected: ${data.id}`);
  await selectStudy(data.id);
}

async function runInfer() {
  if (!currentImageId) return;
  const model = document.getElementById("modelSelect").value || "segmentation";
  log(`Running ${model} inference on ${currentImageId}...`);
  const res = await fetch("/api/infer", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ image_id: currentImageId, model })
  });
  const data = await res.json();
  if (!res.ok) { log("Infer error: " + data.detail); return; }
  log(`AI prediction ready (${data.total_fg_voxels.toLocaleString()} foreground voxels).`);
  await loadSlice(data.suggested_z);
}

async function simulateClinician() {
  if (!currentImageId) return;
  const res = await fetch("/api/mask/load_reference", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ image_id: currentImageId })
  });
  const data = await res.json();
  if (!res.ok) { log("Reference error: " + data.detail); return; }
  const diceMsg = data.previous_vs_reference_dice !== null
    ? ` (Previous AI vs Reference Dice: ${data.previous_vs_reference_dice.toFixed(4)})`
    : "";
  log(`Loaded ground-truth reference mask${diceMsg}.`);
  await loadSlice(data.suggested_z);
}

async function clearMask() {
  if (!currentImageId) return;
  await fetch("/api/mask/clear", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ image_id: currentImageId })
  });
  log("Cleared working mask.");
  await loadSlice(currentZ);
}

async function submitLabel() {
  if (!currentImageId) return;
  log(`Submitting label for ${currentImageId} via PUT /datastore/label ...`);
  const res = await fetch("/api/label/submit", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ image_id: currentImageId })
  });
  const data = await res.json();
  if (!res.ok) { log("Submit error: " + data.detail); return; }
  log(`Saved to datastore: ${data.label || currentImageId}`);
  await refreshDatastore();
}

async function startTrain() {
  const model = document.getElementById("modelSelect").value || "segmentation";
  const maxEpochs = parseInt(document.getElementById("epochsInput").value, 10) || 1;
  log(`Starting fine-tuning (${model}, max_epochs=${maxEpochs})...`);
  const res = await fetch("/api/train", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model, max_epochs: maxEpochs })
  });
  const data = await res.json();
  if (!res.ok) { log("Train error: " + data.detail); return; }
  log("Training triggered.");
  if (trainPoller) clearInterval(trainPoller);
  trainPoller = setInterval(pollTrainStatus, 2500);
  await pollTrainStatus();
}

async function pollTrainStatus() {
  const res = await fetch("/api/train/status");
  const data = await res.json();
  const status = data.status || "UNKNOWN";
  document.getElementById("trainStatus").innerText = `Training status: ${status}`;
  if (status !== "RUNNING" && status !== "QUEUED" && status !== "PENDING") {
    if (trainPoller) { clearInterval(trainPoller); trainPoller = null; }
  }
}

init();
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse(content=HTML_UI)


if __name__ == "__main__":
    uvicorn.run(app, host=VIEWER_HOST, port=VIEWER_PORT)
