# MONAI Learning Roadmap & Project Plan

MONAI (Medical Open Network for AI) is an open-source, PyTorch-based ecosystem built specifically for healthcare imaging. Rather than a single monolithic library, it consists of **three main pillars** that share a unified data convention:

1. **MONAI Core:** The primary training, preprocessing, and research library.
2. **MONAI Label:** An active-learning, server-side annotation tool that connects to medical viewers (3D Slicer, OHIF).
3. **MONAI Deploy:** The clinical production framework for packaging models into MONAI Application Packages (MAPs) and integrating with hospital DICOM and FHIR systems.

Most engineering teams spend 80% of their time in **MONAI Core** before touching Label or Deploy. Below is a 6-phase roadmap covering every core framework module alongside progressive, portfolio-ready projects.

---

## Phase 1: Medical I/O, Transforms, and Caching (`monai.transforms` & `monai.data`)
Standard computer vision libraries (like `torchvision`) fail on medical data because scans are 3D/4D, anisotropic (different voxel spacing along X, Y, and Z axes), and carry spatial affine matrices.

### Core Concepts to Master
* **Array vs. Dictionary Transforms:** MONAI uses a `d` suffix (e.g., `LoadImaged`, `Spacingd`) to apply identical spatial augmentations simultaneously to both `"image"` and `"label"` keys in a Python dictionary.
* **Spatial & Intensity Normalization:** `Orientationd` (aligning scans to RAS/LPS coordinates), `Spacingd` (resampling voxel dimensions), `ScaleIntensityRanged` (CT Hounsfield Unit windowing), and `RandCropByPosNegLabeld` (sampling foreground patches from large 3D volumes).
* **Smart Caching:** `CacheDataset` and `PersistentDataset` pre-compute deterministic transforms in RAM or on disk, speeding up 3D training by up to 10x.

### Small Project: 3D CT Preprocessing & Patch-Sampling Pipeline
* **Dataset:** Medical Segmentation Decathlon (MSD) — Task09 Spleen (downloaded automatically via `monai.apps.DecathlonDataset`).
* **Deliverable:** Build a deterministic preprocessing script that loads 3D NIfTI scans, reorients them to RAS, resamples voxel spacing to `(1.5, 1.5, 2.0) mm`, clips soft-tissue Hounsfield Units (`-57` to `164`), extracts balanced foreground/background 3D patches, and benchmarks data-loading throughput between standard `Dataset` and `CacheDataset`.

---

## Phase 2: Networks, Losses, and Metrics (`monai.networks`, `monai.losses`, `monai.metrics`)
Medical segmentation suffers from severe class imbalance (a tumor may occupy less than 1% of a 3D scan) and requires boundary-sensitive evaluation.

### Core Concepts to Master
* **Architectures:** 2D/3D `DenseNet121` for classification; `UNet`, `DynUNet` (nnU-Net style), `UNETR`, and `SwinUNETR` (Vision Transformer backbones) for 3D segmentation.
* **Domain Losses:** `DiceLoss`, `DiceCELoss`, `DiceFocalLoss`, and `TverskyLoss`.
* **Clinical Metrics:** `DiceMetric`, `SurfaceDistanceMetric`, and `HausdorffDistanceMetric` (crucial for surgical planning where boundary error matters more than volume overlap).
* **Inference:** `SlidingWindowInferer` to run inference across full high-resolution 3D volumes without running out of GPU VRAM.

### Small Project: 2D Multi-Class Classification with MedNIST
* **Dataset:** `MedNISTDataset` (built into `monai.apps` — 60,000 2D images across 6 classes: Hand, AbdomenCT, CXR, ChestCT, BreastMRI, HeadCT).
* **Deliverable:** Train a `DenseNet121` classifier using `CacheDataset` and `ROCAUCMetric`. Visualize class activation maps (`GradCAM` from `monai.visualize`) to verify the model focuses on anatomical structures rather than image artifacts.

---

## Phase 3: Workflows, Engines, and Reproducible Bundles (`monai.engines` & `monai.bundle`)
Writing raw PyTorch training loops for 3D volumes gets repetitive when adding mixed precision, multi-GPU training, sliding-window validation, and post-processing.

### Core Concepts to Master
* **MONAI Engines:** Event-driven `SupervisedTrainer` and `SupervisedEvaluator` (built on PyTorch Ignite) paired with `Handlers` (checkpointing, TensorBoard logging, early stopping, and validation scheduling).
* **Post-Processing Transforms:** `Activationsd`, `AsDiscreted`, `KeepLargestConnectedComponentd`, and `Invertd` (mapping predictions back to the original raw scan's resolution and coordinate space).
* **MONAI Bundles & Model Zoo:** Standardized JSON/YAML configuration packages that bundle network definitions, weights, preprocessing, and metadata for reproducible execution and sharing.

### Medium Project: End-to-End 3D Spleen Segmentation Pipeline
* **Dataset:** MSD Task09 Spleen (41 3D CT volumes).
* **Deliverable:** Train a 3D `UNet` or `SwinUNETR` using `SupervisedTrainer`, `DiceCELoss`, and `SlidingWindowInferer`. Apply `Invertd` to save predicted segmentation masks aligned with the original NIfTI headers, then package the trained model as a self-contained **MONAI Bundle**.

---

## Phase 4: Automated 3D Pipelines & Foundation Models (`Auto3DSeg`, `VISTA-3D`, `MAISI`)
Modern MONAI workflows avoid training 3D models from scratch when automated pipelines or medical foundation models can establish strong baselines immediately.

### Core Concepts to Master
* **Auto3DSeg:** Automated end-to-end 3D segmentation framework that analyzes dataset statistics (voxel spacing, intensity distribution, class ratios), generates network configs (`SegResNet`, `DynUNet`, `SwinUNETR`), trains models, and ensembles predictions.
* **Foundation Models (Model Zoo):** Fine-tuning pre-trained weights such as **VISTA-3D** (interactive/automatic segmentation across 100+ anatomical classes) or **MAISI** (latent diffusion model for generating synthetic 3D CT scans with controllable anatomical masks).

### Medium Project: Multi-Organ Segmentation Benchmark
* **Dataset:** MSD Task03 Liver (or BTCV Multi-Organ Abdomen dataset).
* **Deliverable:** Run `Auto3DSeg` on a subset of the data to generate a baseline model, then download a pre-trained bundle from the **MONAI Model Zoo** and compare zero-shot/fine-tuned Dice and Hausdorff scores against your custom model.

---

## Phase 5: Interactive Annotation (`MONAI Label`)
Data labeling is the biggest bottleneck in medical AI because radiologists must annotate hundreds of 2D slices per 3D volume.

### Core Concepts to Master
* **Client-Server Architecture:** Running a MONAI Label server backed by PyTorch models while connecting a clinical viewer client (3D Slicer or OHIF Web Viewer).
* **Active Learning & Interactive Models:** Using DeepEdit or VISTA-3D apps where a user places foreground/background clicks on a scan, the model updates the 3D mask in real time, and corrected labels continuously fine-tune the server model.

### Medium Project: Human-in-the-Loop Annotation Loop
* **Setup:** Install `monailabel` and 3D Slicer locally.
* **Deliverable:** Spin up a MONAI Label server with the `radiology` app on 10 unlabeled CT scans. Annotate 3 scans interactively in 3D Slicer using AI-assisted segmentation, trigger background training, and verify that auto-segmentation accuracy improves on the remaining 7 scans.

---

## Phase 6: Clinical Production (`MONAI Deploy`)
A model in a Jupyter notebook cannot run inside a hospital PACS network.

### Core Concepts to Master
* **App SDK:** Defining modular `Operator` classes (`DICOMDataLoaderOperator`, `SegmentationOperator`, `DICOMSegWriterOperator`) connected in a directed acyclic graph.
* **MONAI Application Packages (MAPs):** Packaging your inference pipeline and MONAI Bundle into a standardized Docker container with GPU runtime support.

### Capstone Project: Clinical DICOM-to-DICOM Inference Service
* **Deliverable:** Wrap your Phase 3 Spleen Segmentation Bundle into a `monai-deploy-app-sdk` application. Feed a raw folder of 2D DICOM slices into the packaged Docker container and output a standard **DICOM Segmentation Object (DICOM-SEG)** that can be overlaid directly in a radiology viewer.

---

## Summary Reference Matrix

| Ecosystem Pillar | Primary Python Modules | Key Problem Solved | Recommended Starter Dataset |
| :--- | :--- | :--- | :--- |
| **MONAI Core (Data)** | `monai.transforms`, `monai.data` | 3D voxel spacing, orientation, intensity windowing, fast RAM/disk caching | MedNIST / MSD Spleen |
| **MONAI Core (Models)** | `monai.networks`, `monai.losses`, `monai.metrics` | 3D architectures (`UNETR`, `SwinUNETR`), class imbalance losses, boundary metrics | MSD Spleen / Brain Tumor |
| **MONAI Core (Scale)** | `monai.engines`, `monai.bundle`, `Auto3DSeg` | Reproducible configs, sliding-window 3D inference, automated model ensembling | BTCV Multi-Organ CT |
| **MONAI Label** | `monailabel` | Active learning and click-based 3D annotation inside 3D Slicer / OHIF | Any 10–20 unlabeled NIfTI scans |
| **MONAI Deploy** | `monai.deploy` | Converting PyTorch models into DICOM-compatible clinical Docker containers | Public TCIA DICOM series |

---

## Progress Checklist

- [ ] **Phase 1:** Build 3D CT preprocessing pipeline with `CacheDataset`
- [ ] **Phase 2:** Train 2D MedNIST classifier and visualize `GradCAM`
- [ ] **Phase 3:** Train 3D Spleen segmentation model and export as a MONAI Bundle
- [ ] **Phase 4:** Run `Auto3DSeg` and benchmark against a MONAI Model Zoo foundation model
- [ ] **Phase 5:** Deploy a local `MONAI Label` server connected to 3D Slicer
- [ ] **Phase 6:** Package a DICOM-to-DICOM inference pipeline using `MONAI Deploy`