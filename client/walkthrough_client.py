#!/usr/bin/env python3
"""Step-by-step Python walkthrough of the MONAI Label Active Learning loop.

Configured for the compact 3D Brain MRI `Task04_Hippocampus` dataset
(labels: 0=Background, 1=Anterior Hippocampus, 2=Posterior Hippocampus).

Run this script while the MONAI Label server is running (`.\scripts\start_server.ps1`):
    python client/walkthrough_client.py
    python client/walkthrough_client.py --train --epochs 1

Steps covered:
    1. GET  /info/                     -> Verify server health, models, strategies
    2. GET  /datastore/?output=all     -> List labeled vs. unlabeled MRI volumes
    3. POST /activelearning/{strategy} -> Pick the next priority scan
    4. POST /infer/{model}             -> Run 3D AI inference + compute Dice vs reference
    5. Visualize axial MRI + overlay   -> Save ./outputs/step4_ai_prediction.png
    6. PUT  /datastore/label           -> Submit corrected mask to labels/final/
    7. POST /train/{model} (optional)  -> Trigger lightweight fine-tuning (--train)
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Optional

# Ensure non-interactive matplotlib backend works cleanly in headless/CLI runs
import matplotlib

matplotlib.use("Agg")
from matplotlib.colors import ListedColormap
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

# Allow running from repo root (`python client/walkthrough_client.py`)
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from client.monai_api import MonaiLabelClient


def compute_dice(pred_mask: np.ndarray, gt_mask: np.ndarray, label_value: Optional[int] = None) -> float:
    """Compute binary 3D Dice Similarity Coefficient (for a label or all >0 foreground)."""
    if label_value is None:
        pred_bin = pred_mask > 0
        gt_bin = gt_mask > 0
    else:
        pred_bin = pred_mask == label_value
        gt_bin = gt_mask == label_value
    denom = int(pred_bin.sum() + gt_bin.sum())
    if denom == 0:
        return 1.0
    intersection = int(np.logical_and(pred_bin, gt_bin).sum())
    return (2.0 * intersection) / denom


def choose_representative_slices(
    vol: np.ndarray,
    pred_vol: np.ndarray,
    gt_vol: Optional[np.ndarray],
    num_slices: int = 3,
) -> list[int]:
    """Select axial Z-slice indices that contain foreground voxels (or evenly spaced fallback)."""
    depth = vol.shape[2]
    mask_union = (pred_vol > 0) | (gt_vol > 0 if gt_vol is not None else False)
    active_z = np.where(mask_union.sum(axis=(0, 1)) > 0)[0]

    if len(active_z) >= num_slices:
        quantiles = np.linspace(0.2, 0.8, num_slices)
        indices = [int(active_z[int(q * (len(active_z) - 1))]) for q in quantiles]
        return sorted(set(indices)) if len(set(indices)) == num_slices else list(
            np.linspace(active_z[0], active_z[-1], num_slices, dtype=int)
        )

    return [int(depth * f) for f in (0.35, 0.50, 0.65)]


def auto_mri_window(vol: np.ndarray) -> tuple[float, float]:
    """Compute clean grayscale display bounds (vmin, vmax) from MRI intensities."""
    nonzero = vol[vol > 0]
    sample = nonzero if nonzero.size > 0 else vol
    vmin = float(np.percentile(sample, 1))
    vmax = float(np.percentile(sample, 99.5))
    if vmax <= vmin:
        vmin, vmax = float(vol.min()), float(vol.max()) + 1e-5
    return vmin, vmax


def save_prediction_figure(
    img_path: Path,
    pred_path: Path,
    ref_path: Optional[Path],
    output_png: Path,
    image_id: str,
    dice_fg: Optional[float],
) -> None:
    """Render 3 axial slices with auto-windowed MRI + multi-label overlay to a PNG."""
    mri_vol = nib.load(str(img_path)).get_fdata()
    pred_vol = nib.load(str(pred_path)).get_fdata()
    gt_vol = nib.load(str(ref_path)).get_fdata() if ref_path and ref_path.is_file() else None

    slices = choose_representative_slices(mri_vol, pred_vol, gt_vol, num_slices=3)
    vmin, vmax = auto_mri_window(mri_vol)
    label_cmap = ListedColormap(["#00000000", "#f97316", "#38bdf8"])

    fig, axes = plt.subplots(1, len(slices), figsize=(4.5 * len(slices), 4.8), facecolor="#0f172a")
    if len(slices) == 1:
        axes = [axes]

    for ax, z in zip(axes, slices):
        mri_slice = np.flipud(mri_vol[:, :, z].T)
        pred_slice = np.flipud(pred_vol[:, :, z].T)

        ax.imshow(mri_slice, cmap="gray", vmin=vmin, vmax=vmax, interpolation="nearest")
        if gt_vol is not None:
            gt_slice = np.flipud((gt_vol[:, :, z] > 0).T)
            if gt_slice.any():
                ax.contour(gt_slice.astype(float), levels=[0.5], colors=["#22c55e"], linewidths=1.6)

        if (pred_slice > 0).any():
            masked = np.ma.masked_where(pred_slice == 0, np.clip(pred_slice, 0, 2))
            ax.imshow(masked, cmap=label_cmap, alpha=0.55, vmin=0, vmax=2, interpolation="nearest")

        ax.set_title(f"Axial Slice z={z}", color="white", fontsize=11)
        ax.axis("off")

    dice_text = f" | Foreground Dice: {dice_fg:.4f}" if dice_fg is not None else ""
    legend_text = (
        "Orange/Blue = AI Prediction (Anterior/Posterior) | Green contour = Reference GT"
        if gt_vol is not None
        else "Orange/Blue = AI Prediction (Anterior/Posterior)"
    )
    fig.suptitle(
        f"MONAI Label Hippocampus Segmentation: {image_id}{dice_text}\n{legend_text}",
        color="white",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(output_png), dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="MONAI Label REST API Walkthrough Client")
    parser.add_argument(
        "--url",
        default=os.environ.get("MONAI_LABEL_URL", "http://127.0.0.1:8000"),
        help="MONAI Label server base URL (default: http://127.0.0.1:8000)",
    )
    parser.add_argument(
        "--strategy",
        default="random",
        help="Active learning strategy name (default: random)",
    )
    parser.add_argument(
        "--model",
        default="segmentation",
        help="Inference/training model name (default: segmentation)",
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Trigger a lightweight fine-tuning run after submitting the label.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=1,
        help="Number of epochs when --train is specified (default: 1).",
    )
    parser.add_argument(
        "--no-submit",
        action="store_true",
        help="Skip PUT /datastore/label (useful for read-only inference checks).",
    )
    args = parser.parse_args()

    client = MonaiLabelClient(base_url=args.url)
    outputs_dir = REPO_ROOT / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    demo_dir = REPO_ROOT / "datasets" / "hippocampus_demo"
    ref_labels_dir = demo_dir / "reference_labels"

    # ------------------------------------------------------------------
    # Step 1: Server Info
    # ------------------------------------------------------------------
    print("=" * 70)
    print(f"[Step 1] GET /info/  -> Connecting to {args.url}")
    info = client.get_info()
    print(f"  App Name:   {info.get('name')}")
    print(f"  Models:     {list(info.get('models', {}).keys())}")
    print(f"  Trainers:   {list(info.get('trainers', {}).keys())}")
    print(f"  Strategies: {list(info.get('strategies', {}).keys())}")
    print(f"  Labels:     {info.get('labels')}")

    # ------------------------------------------------------------------
    # Step 2: Inspect Datastore
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("[Step 2] GET /datastore/?output=all  -> Inspecting MRI studies")
    ds_stats = client.get_datastore_summary()
    ds_all = client.get_datastore(output="all")
    objects = ds_all.get("objects", {})
    print(f"  Total scans:       {ds_stats.get('total', len(objects))}")
    print(f"  Completed/labeled: {ds_stats.get('completed', 0)}")
    for img_id, meta in sorted(objects.items()):
        labels = meta.get("labels", {})
        status = "LABELED (final)" if "final" in labels else "UNLABELED"
        print(f"    - {img_id:<22} [{status}]")

    if not objects:
        raise RuntimeError("Datastore is empty! Run scripts/setup_data.ps1 first.")

    # ------------------------------------------------------------------
    # Step 3: Active Learning Next Sample
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print(f"[Step 3] POST /activelearning/{args.strategy}  -> Selecting next scan")
    sample = client.next_sample(strategy=args.strategy)
    image_id = sample.get("id")
    if not image_id:
        print("  All scans are already labeled; falling back to first scan in datastore.")
        image_id = sorted(objects.keys())[0]
    print(f"  Selected study ID: {image_id}")

    # ------------------------------------------------------------------
    # Step 4: Run AI Inference & Evaluate Dice
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print(f"[Step 4] POST /infer/{args.model}?image={image_id}&output=image")
    t0 = time.time()
    pred_path = outputs_dir / f"{image_id}_pred.nii.gz"
    client.run_infer(model=args.model, image_id=image_id, output_path=pred_path)
    elapsed = time.time() - t0
    print(f"  Inference finished in {elapsed:.1f}s -> saved to {pred_path}")

    local_img = demo_dir / "imagesTr" / f"{image_id}.nii.gz"
    if not local_img.is_file():
        local_img = outputs_dir / f"{image_id}_mri.nii.gz"
        client.download_image(image_id, local_img)

    ref_path = ref_labels_dir / f"{image_id}.nii.gz"
    dice_fg: Optional[float] = None
    if ref_path.is_file():
        pred_vol = nib.load(str(pred_path)).get_fdata()
        gt_vol = nib.load(str(ref_path)).get_fdata()
        dice_fg = compute_dice(pred_vol, gt_vol, label_value=None)
        dice_ant = compute_dice(pred_vol, gt_vol, label_value=1)
        dice_post = compute_dice(pred_vol, gt_vol, label_value=2)
        print(
            f"  3D Dice vs. Reference GT ({ref_path.name}): "
            f"Overall={dice_fg:.4f} | Anterior(1)={dice_ant:.4f} | Posterior(2)={dice_post:.4f}"
        )
        if dice_fg < 0.15:
            print("  (Note: Custom-label SegResNet starts untrained; submit labels and run --train to improve!)")
    else:
        print("  No reference ground-truth mask found; skipping Dice calculation.")

    # ------------------------------------------------------------------
    # Step 5: Save Multi-Slice PNG Visualization
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    viz_path = outputs_dir / "step4_ai_prediction.png"
    print(f"[Step 5] Saving axial MRI + segmentation visualization -> {viz_path}")
    save_prediction_figure(
        img_path=local_img,
        pred_path=pred_path,
        ref_path=ref_path if ref_path.is_file() else None,
        output_png=viz_path,
        image_id=image_id,
        dice_fg=dice_fg,
    )
    print(f"  Saved PNG: {viz_path}")

    # ------------------------------------------------------------------
    # Step 6: Submit Corrected Label Back to Datastore
    # ------------------------------------------------------------------
    if not args.no_submit:
        print("\n" + "=" * 70)
        label_to_submit = ref_path if ref_path.is_file() else pred_path
        source_desc = "simulated clinician reference mask" if ref_path.is_file() else "AI prediction mask"
        print(f"[Step 6] PUT /datastore/label?image={image_id}&tag=final ({source_desc})")
        save_res = client.save_label(image_id=image_id, label_path=label_to_submit, tag="final")
        print(f"  Server response: {save_res}")

        updated_stats = client.get_datastore_summary()
        print(
            f"  Updated datastore: {updated_stats.get('completed')} / "
            f"{updated_stats.get('total')} scans labeled."
        )

    # ------------------------------------------------------------------
    # Step 7: Optional Lightweight Fine-Tuning
    # ------------------------------------------------------------------
    if args.train:
        print("\n" + "=" * 70)
        print(f"[Step 7] POST /train/{args.model}  -> Triggering {args.epochs}-epoch fine-tuning")
        train_params = {
            "max_epochs": args.epochs,
            "val_split": 0.0,
            "train_batch_size": 1,
        }
        train_res = client.start_train(model=args.model, params=train_params, run_sync=False)
        print(f"  Training started: {train_res}")

        while True:
            time.sleep(3)
            status = client.get_train_status()
            state = status.get("status", "UNKNOWN")
            print(f"  Training status: {state}")
            if state not in ("RUNNING", "QUEUED", "PENDING"):
                break

    print("\nWalkthrough complete!")


if __name__ == "__main__":
    main()
