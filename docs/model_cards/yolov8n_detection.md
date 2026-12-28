# Model Card: yolov8n_detection

_Generated 2026-12-28 13:12 UTC from the operational catalog._

## Overview

- **model_id:** `4aa5b795-250b-428b-a3fa-791025f882be`
- **architecture / variant:** `yolo` / `yolov8n`
- **model_type:** `object_detection`
- **status / alias:** `active` / `production_ready`
- **artifact_uri:** `models/artifacts/yolov8n_detection/yolo/weights/best.pt`
- **artifact_file_id:** `018b6f6e-6b67-4d28-8fef-f315057c10bd`
- **mlflow_model_uri:** `models:/yolov8n_detection/2`

## Intended use

Object detection for the registered YOLO dataset version. Use `load_model` / the detect API with a promoted alias only after a passing evaluation.

## Out-of-scope use

- Decisions about people, safety or access. No fairness, robustness or adversarial testing was done.
- Classes outside the training label set. The model can only answer with the labels it knows.
- Images unlike the training data, unless you evaluate on them first.

## Training data

- **coco_sample@2** (`yolo`): `dataset_id=a5f0f3fc-d5ff-5764-8262-36070ca63326`, content_hash=`0a6f981536c3b3a2571ebdb0c35a9ac4f559126281906056857c4e56311f0510`
- **fitted on:** `train` images of the dataset's `data.yaml`
- **checkpoint selected on:** its `val` images
- **evaluated on:** `coco_sample@2`, split `val`

## Transforms

- Detection jobs use the YOLO `data.yaml` pipeline (no Albumentations recipe pin).

## Training

- **epochs / batch size:** 10 / 8
- **starting point:** pretrained weights
- **optimizer, schedule and augmentation:** Ultralytics defaults
- **mixed precision requested:** True (Ultralytics turns it off on CPU)

## Metrics

### Train

- **fitness:** 0.4072
- **metrics/mAP50(B):** 0.5708
- **metrics/mAP50-95(B):** 0.4072
- **metrics/precision(B):** 0.6878
- **metrics/recall(B):** 0.4998

### Evaluation

- **evaluation_id:** `b19f7d79-84e1-4e96-b6fe-31bc4fd027d4` (stage=`validate`, passed=`True`)
- **eval dataset_id:** `a5f0f3fc-d5ff-5764-8262-36070ca63326`

| artifact | mAP50-95 | mAP50 | precision | recall |
|---|---:|---:|---:|---:|
| PyTorch | 0.4109 | 0.5722 | 0.6938 | 0.5022 |
| ONNX FP32 | 0.4109 | 0.5722 | 0.6938 | 0.5022 |
| ONNX INT8 | 0.4127 | 0.5734 | 0.6951 | 0.4900 |

### FP32 versus INT8

| export | mAP50-95 | change | size (MB) | CPU latency (ms) |
|---|---:|---:|---:|---:|
| ONNX FP32 | 0.4109 | +0.0000 | 12.1 | 77.8 |
| ONNX INT8 | 0.4127 | +0.0018 | 3.4 | 74.3 |

Change is against PyTorch. Latency is the median for one image; [`benchmarks/comparison.md`](../../benchmarks/comparison.md) has the CPU, the other batch sizes and the tail latencies.

### Release gates

- **limits:** `min_map50_95` 0.391, `max_map50_95_drop` 0.01
- **failed:** none

## Drift sensitivity

- `configs/drift/yolov8n.yml` monitors this model's input images, but its false-alarm and detection rates have not been measured.

## Limitations

- The COCO sample has 1,000 images: 800 to train on and 200 to evaluate. Scores for rare classes are unreliable.
- The best epoch was picked on the same `val` images that the evaluation uses, so the scores are slightly optimistic.
- CPU INT8 results depend on the CPU: without VNNI, static INT8 can lose accuracy and may run no faster than FP32.
- TensorRT engine export is skipped when CUDA or TensorRT/`trtexec` is unavailable.

## Lineage

- **training_run_id:** `166bc928-d173-49c3-af40-4a8a832f300e`
- **git_sha:** `2c9e6082577f7301a9be3fffdfe74d43c2cf992e`
- **git_dirty:** `False`
- **reproducible:** `True`
- **training MLflow run:** `d8f1238316a34d35a93d3985fa056f45`
- **evaluation MLflow run:** `49f85d1b62744c749f378227204d6e0b`
- **evaluation git_sha:** `df0665a0f82def1c045b8b3e370c77c563729796`
