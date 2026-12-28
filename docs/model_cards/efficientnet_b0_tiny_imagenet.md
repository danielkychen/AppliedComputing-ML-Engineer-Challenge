# Model Card: efficientnet_b0_tiny_imagenet

_Generated 2026-12-28 13:12 UTC from the operational catalog._

## Overview

- **model_id:** `5c76b185-7f8e-485d-8bf0-f59ef89b4df7`
- **architecture / variant:** `efficientnet` / `efficientnet_b0`
- **model_type:** `classification`
- **status / alias:** `active` / `production_ready`
- **artifact_uri:** `models/artifacts/efficientnet_b0_tiny_imagenet/best.pt`
- **artifact_file_id:** `10fd6a73-1105-49f7-a5a0-e5cdc2928c28`
- **mlflow_model_uri:** `models:/efficientnet_b0_tiny_imagenet/2`

## Intended use

Image classification for the registered dataset version scored at validate time. Use `load_model` with `production_ready` only when a passing evaluation exists.

## Out-of-scope use

- Decisions about people, safety or access. No fairness, robustness or adversarial testing was done.
- Classes outside the training label set. The model can only answer with the labels it knows.
- Images unlike the training data, unless you evaluate on them first.

## Training data

- **tiny_imagenet@1** (`tiny_imagenet`): `dataset_id=47f264f7-d233-5300-8efc-0dce8835673b`, content_hash=`51d7ac6e887f0ca90edede0401836fdb4a350b9b8ff3eb58be8da13863abe5c1`
- **fitted on:** `train_fit` (90,000 images)
- **checkpoint selected on:** `holdout` (10,000 images)
- The holdout is a class-stratified 10% of the official training set (seed 42).
- **evaluated on:** `tiny_imagenet@1`, split `val`

## Transforms

- **recipe:** `imagenet_classify@2`
- **evaluation recipe:** `imagenet_classify@1` at 224 px

## Training

- **epochs / batch size:** 2 / 64
- **starting point:** pretrained weights
- **trained layers:** last 2 feature blocks and the classifier head
- **optimizer:** adamw, learning rate 0.0003, weight decay 0.01
- **schedule:** cosine, updated every step, 0.5 warm-up epochs
- **gradient clipping:** max norm 1.0
- **label smoothing:** 0.1
- **MixUp / CutMix:** alpha 0.8 / 1.0, applied to 100% of batches
- **amp_effective:** False
- **amp_dtype_effective:** none

## Metrics

### Train

- **accuracy:** 0.5161
- **best_metric:** 0.5161
- **epoch:** 2
- **lr:** 1e-06
- **top1:** 0.5161
- **train_accuracy:** 0.2429
- **train_loss:** 4.189
- **val_accuracy:** 0.5161
- **val_loss:** 2.675

### Evaluation

- **evaluation_id:** `c1cf9d7e-44a3-403b-9bd9-d66405318e65` (stage=`validate`, passed=`True`)
- **eval dataset_id:** `47f264f7-d233-5300-8efc-0dce8835673b`

| artifact | top-1 | top-5 | macro-F1 | ECE | log loss | worst-class recall |
|---|---:|---:|---:|---:|---:|---:|
| PyTorch | 0.5262 | 0.7787 | 0.5095 | 0.2048 | 2.1964 | 0.0200 |
| ONNX FP32 | 0.5262 | 0.7787 | 0.5095 | 0.2048 | 2.1964 | 0.0200 |
| ONNX INT8 | 0.3051 | 0.5632 | 0.2849 | 0.1220 | 3.2474 | 0.0000 |

### FP32 versus INT8

| export | top-1 | change | size (MB) | CPU latency (ms) |
|---|---:|---:|---:|---:|
| ONNX FP32 | 0.5262 | +0.0000 | 16.9 | 11.3 |
| ONNX INT8 | 0.3051 | -0.2211 | 5.3 | 12.3 |

Change is against PyTorch. Latency is the median for one image; [`benchmarks/comparison.md`](../../benchmarks/comparison.md) has the CPU, the other batch sizes and the tail latencies.

### Release gates

- **limits:** `min_top1` 0.506, `min_top5` 0.758, `min_macro_f1` 0.489, `max_log_loss` 2.3, `max_ece` 0.235, `max_top1_drop` 0.25
- **failed:** none

## Drift sensitivity

- `configs/drift/efficientnet_b0_tiny_imagenet.yml` monitors the input images with a separate pretrained encoder, so this measures the monitor and not the model's accuracy under drift.
- **false alarms:** 0 of 20 resampled windows of 10,000 clean images
- **brightness:** detected in at least half the windows from severity 1 of 5
- **gaussian blur:** detected in at least half the windows from severity 1 of 5
- **gaussian noise:** detected in at least half the windows from severity 1 of 5
- **jpeg:** detected in at least half the windows from severity 1 of 5
- Full rates: [`benchmarks/drift_calibration_efficientnet_b0_tiny_imagenet.md`](../../benchmarks/drift_calibration_efficientnet_b0_tiny_imagenet.md)

## Limitations

- Tiny ImageNet images are 64×64 pixels, upsampled to the model's input size. They come from ImageNet, which the pretrained weights were trained on, so the scores may be optimistic.
- CPU INT8 results depend on the CPU: without VNNI, static INT8 can lose accuracy and may run no faster than FP32.
- TensorRT engine export is skipped when CUDA or TensorRT/`trtexec` is unavailable.

## Lineage

- **training_run_id:** `32907d90-6313-4520-bcc0-c6f25b430653`
- **git_sha:** `2c9e6082577f7301a9be3fffdfe74d43c2cf992e`
- **git_dirty:** `False`
- **reproducible:** `True`
- **training MLflow run:** `ae254feb810f405da7332be94bd15800`
- **evaluation MLflow run:** `acbe6ab30603493691ea59277ed9e08b`
- **evaluation git_sha:** `df0665a0f82def1c045b8b3e370c77c563729796`
