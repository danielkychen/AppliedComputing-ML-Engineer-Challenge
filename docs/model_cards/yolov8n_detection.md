# Model Card: yolov8n_detection

_Starter card from `configs/train/yolov8n_coco_sample.yml`. Re-run `python -m models.model_cli card --id <uuid>` after train/validate to refresh from catalog lineage._

## Overview

- **architecture / variant:** `yolo` / `yolov8n`
- **train config:** `configs/train/yolov8n_coco_sample.yml`

## Intended use

Object detection on the COCO sample catalog dataset (`make dataset-seed` → `coco_sample@2`).

## Training data

- **dataset_id pin:** `a5f0f3fc-d5ff-5764-8262-36070ca63326` (resolve slug/version via `make dataset-list`).

## Transforms

- Detection jobs use the YOLO `data.yaml` pipeline (no Albumentations recipe pin).

## Training

- Detection AMP is forwarded to Ultralytics (`amp=True`).

## Metrics

### Train

- Not recorded in this starter card (run `make train`).

### Evaluation

- **No evaluation recorded.** Do not treat this checkpoint as `production_ready` until `make validate` writes a passing evaluation.

## Limitations

- CPU INT8 quantization is typically slower than fp32/GPU inference paths.
- TensorRT engine export is skipped when CUDA or TensorRT/`trtexec` is unavailable.
- Starter card only: catalog `model_id`, `training_run`, and evaluation rows are absent until you follow the documented train/validate path.

## Lineage

- **source config:** `configs/train/yolov8n_coco_sample.yml`
