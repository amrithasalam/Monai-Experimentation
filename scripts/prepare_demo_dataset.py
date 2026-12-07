#!/usr/bin/env python3
"""Prepare a compact 10-scan MONAI Label learning datastore from Task04_Hippocampus.

How a MONAI Label Datastore Works
---------------------------------
When you point `monailabel start_server --studies <STUDIES_DIR>` at a folder
(for example `./datasets/hippocampus_demo/imagesTr`), MONAI Label treats that
folder as the root of its LocalDatastore:

    datasets/hippocampus_demo/
    ├── imagesTr/                 <-- Pass THIS folder to `--studies`
    │   ├── hippocampus_001.nii.gz <-- Unlabeled 3D MRI volume (.nii.gz)
    │   ├── ...
    │   └── labels/               <-- Created/managed automatically by MONAI Label
    │       ├── final/            <-- Approved human/corrected masks (PUT /datastore/label)
    │       └── original/         <-- Raw intermediate/AI masks saved during annotation
    └── reference_labels/         <-- OUTSIDE `imagesTr/labels/`!
        └── hippocampus_001.nii.gz    Holds real ground-truth masks (1=Anterior,
                                      2=Posterior) for Dice evaluation and
                                      "Simulate Radiologist" experiments without
                                      marking the scans as already labeled.

Because `reference_labels/` lives outside `imagesTr/labels/`, all 10 MRI scans
start *unlabeled* in MONAI Label's datastore—ideal for practicing the full
Active Learning loop:
  Active Learning -> AI Inference -> Manual/Simulated Correction -> Submit -> Retrain
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def is_valid_nifti_file(path: Path) -> bool:
    """Return True for real .nii.gz files while skipping macOS '._*' AppleDouble files."""
    return (
        path.is_file()
        and path.name.endswith(".nii.gz")
        and not path.name.startswith("._")
        and not path.name.startswith(".")
    )


def prepare_demo_dataset(
    source_root: Path,
    demo_root: Path,
    count: int = 10,
    overwrite: bool = False,
) -> list[str]:
    """Copy `count` paired MRI scans and reference masks into `demo_root`."""
    src_images = source_root / "imagesTr"
    src_labels = source_root / "labelsTr"

    if not src_images.is_dir() or not src_labels.is_dir():
        raise FileNotFoundError(
            f"Expected Task04_Hippocampus folders at '{src_images}' and '{src_labels}'. "
            "Run scripts/setup_data.ps1 (or setup_data.sh) first."
        )

    dst_images = demo_root / "imagesTr"
    dst_ref_labels = demo_root / "reference_labels"
    dst_images.mkdir(parents=True, exist_ok=True)
    dst_ref_labels.mkdir(parents=True, exist_ok=True)

    # Collect MRI volumes that also have a matching ground-truth mask in labelsTr
    candidates = sorted(
        (p for p in src_images.iterdir() if is_valid_nifti_file(p)),
        key=lambda p: p.name,
    )
    paired = [p for p in candidates if (src_labels / p.name).is_file()]

    if len(paired) < count:
        raise RuntimeError(
            f"Found only {len(paired)} paired MRI/label scans in '{source_root}', "
            f"needed {count}."
        )

    selected = paired[:count]
    copied_names: list[str] = []

    for img_path in selected:
        lbl_path = src_labels / img_path.name
        target_img = dst_images / img_path.name
        target_lbl = dst_ref_labels / lbl_path.name

        if overwrite or not target_img.exists():
            shutil.copy2(img_path, target_img)
        if overwrite or not target_lbl.exists():
            shutil.copy2(lbl_path, target_lbl)

        copied_names.append(img_path.name)

    return copied_names


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Create a 10-scan unlabeled hippocampus_demo datastore from Task04_Hippocampus."
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=repo_root / "datasets" / "Task04_Hippocampus",
        help="Path to extracted Task04_Hippocampus directory.",
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=repo_root / "datasets" / "hippocampus_demo",
        help="Destination demo datastore directory.",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=10,
        help="Number of MRI scans to copy into hippocampus_demo (default: 10).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing files in hippocampus_demo.",
    )
    args = parser.parse_args()

    copied = prepare_demo_dataset(
        source_root=args.source,
        demo_root=args.dest,
        count=args.count,
        overwrite=args.overwrite,
    )

    print(f"Prepared {len(copied)} unlabeled MRI scans in: {args.dest / 'imagesTr'}")
    print(f"Reference ground-truth masks stored in:    {args.dest / 'reference_labels'}")
    for name in copied:
        print(f"  - {name}")


if __name__ == "__main__":
    main()
