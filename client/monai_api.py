"""Heavily-commented Python wrapper around the MONAI Label REST API.

Every interactive MONAI Label client (including 3D Slicer, OHIF, our local
FastAPI Web Viewer, and automated CLI pipelines) talks to the MONAI Label
server over the same HTTP/REST endpoints documented at `http://127.0.0.1:8000/docs`.

Core Active Learning Workflow via REST:
    1. GET  /info/                      -> Discover loaded models, labels, strategies
    2. GET  /datastore/?output=all      -> Inspect labeled vs. unlabeled CT studies
    3. POST /activelearning/{strategy}  -> Pick the next priority scan to annotate
    4. POST /infer/{model}?image=...    -> Run AI inference (e.g. segmentation_spleen)
    5. PUT  /datastore/label?image=...  -> Submit human/corrected 3D mask (.nii.gz)
    6. POST /train/{model}              -> Fine-tune model on newly labeled scans
    7. GET  /train/                     -> Poll training progress / status
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import requests


class MonaiLabelClient:
    """Thin, educational REST client for a running MONAI Label server."""

    def __init__(self, base_url: str = "http://127.0.0.1:8000", timeout: int = 120):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()

    def _url(self, path: str) -> str:
        return f"{self.base_url}/{path.lstrip('/')}"

    # ------------------------------------------------------------------
    # 1. Server Discovery & Datastore Inspection
    # ------------------------------------------------------------------
    def get_info(self) -> Dict[str, Any]:
        """GET /info/ - Fetch app metadata, models, trainers, strategies, and labels."""
        resp = self.session.get(self._url("/info/"), timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def get_datastore(self, output: str = "all") -> Dict[str, Any]:
        """GET /datastore/?output={output} - Inspect datastore studies and labels.

        Parameters:
            output:
              - "stats": compact summary counts (total, completed, label_tags)
              - "all":   full JSON map of every study in `objects`
              - "train": training datalist formatted for MONAI
        """
        resp = self.session.get(
            self._url("/datastore/"),
            params={"output": output},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()

    def get_datastore_summary(self) -> Dict[str, Any]:
        """GET /datastore/ - Return high-level labeled vs. unlabeled study counts."""
        return self.get_datastore(output="stats")

    def download_image(self, image_id: str, output_path: Path) -> Path:
        """GET /datastore/image?image={image_id} - Download a CT volume (.nii.gz)."""
        resp = self.session.get(
            self._url("/datastore/image"),
            params={"image": image_id},
            timeout=self.timeout,
            stream=True,
        )
        resp.raise_for_status()
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
        return output_path

    def download_label(self, image_id: str, output_path: Path, tag: str = "final") -> Path:
        """GET /datastore/label?label={image_id}&tag={tag} - Download a saved mask."""
        resp = self.session.get(
            self._url("/datastore/label"),
            params={"label": image_id, "tag": tag},
            timeout=self.timeout,
            stream=True,
        )
        resp.raise_for_status()
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
        return output_path

    # ------------------------------------------------------------------
    # 2. Active Learning Sample Selection
    # ------------------------------------------------------------------
    def next_sample(
        self,
        strategy: str = "random",
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """POST /activelearning/{strategy} - Select the next unlabeled scan.

        Built-in strategies in `radiology`:
          - "random": random unlabeled study
          - "first":  first unlabeled study in sorted order
          - "epistemic" / "tta" (when configured): uncertainty-based selection
        """
        resp = self.session.post(
            self._url(f"/activelearning/{strategy}"),
            json=params or {},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()

    # ------------------------------------------------------------------
    # 3. AI Inference (Segmentation & Interactive DeepEdit)
    # ------------------------------------------------------------------
    def run_infer(
        self,
        model: str,
        image_id: str,
        output_path: Path,
        params: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """POST /infer/{model}?image={image_id}&output=image - Run 3D AI inference.

        Notes on MONAI Label's /infer endpoint:
          - `image` and `output` are query parameters.
          - `params` is sent as a JSON string inside multipart/form-data (`Form("{}")`),
            NOT as a raw application/json request body.
          - For `deepedit`, pass click prompts in `params`, e.g.:
              {"spleen": [[z, y, x], ...], "background": [[z, y, x], ...]}
            (exact coordinate convention depends on the app's DeepEdit transform).
        """
        resp = self.session.post(
            self._url(f"/infer/{model}"),
            params={"image": image_id, "output": "image"},
            data={"params": json.dumps(params or {})},
            timeout=max(self.timeout, 300),
            stream=True,
        )
        resp.raise_for_status()

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
        return output_path

    # ------------------------------------------------------------------
    # 4. Submitting Corrected Segmentations to the Datastore
    # ------------------------------------------------------------------
    def save_label(
        self,
        image_id: str,
        label_path: Path,
        tag: str = "final",
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """PUT /datastore/label?image={image_id}&tag={tag} - Upload a mask (.nii.gz).

        Saving a label with `tag="final"` moves the study from unlabeled to
        labeled in MONAI Label's datastore (`imagesTr/labels/final/`), making it
        eligible for the next training run.
        """
        label_path = Path(label_path)
        with open(label_path, "rb") as f:
            files = {"label": (label_path.name, f, "application/octet-stream")}
            data = {"params": json.dumps(params or {})}
            resp = self.session.put(
                self._url("/datastore/label"),
                params={"image": image_id, "tag": tag},
                data=data,
                files=files,
                timeout=self.timeout,
            )
        resp.raise_for_status()
        return resp.json()

    # ------------------------------------------------------------------
    # 5. Model Fine-Tuning & Status Polling
    # ------------------------------------------------------------------
    def start_train(
        self,
        model: str = "segmentation_spleen",
        params: Optional[Dict[str, Any]] = None,
        run_sync: bool = False,
        enqueue: bool = False,
    ) -> Dict[str, Any]:
        """POST /train/{model} - Launch fine-tuning on labeled studies.

        Example lightweight `params` for CPU/laptop experimentation:
            {"max_epochs": 1, "val_split": 0.2, "train_batch_size": 1}
        """
        resp = self.session.post(
            self._url(f"/train/{model}"),
            params={"run_sync": str(run_sync).lower(), "enqueue": str(enqueue).lower()},
            json=params or {},
            timeout=max(self.timeout, 600) if run_sync else self.timeout,
        )
        resp.raise_for_status()
        return resp.json()

    def get_train_status(self, all_tasks: bool = False) -> Dict[str, Any]:
        """GET /train/ - Check status of the current or recent training task."""
        resp = self.session.get(
            self._url("/train/"),
            params={"all": str(all_tasks).lower()},
            timeout=self.timeout,
        )
        if resp.status_code == 404:
            return {"status": "IDLE", "detail": "No training task has been started yet."}
        resp.raise_for_status()
        return resp.json()

    def stop_train(self) -> Dict[str, Any]:
        """DELETE /train/ - Request cancellation of a running training task."""
        resp = self.session.delete(self._url("/train/"), timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()
