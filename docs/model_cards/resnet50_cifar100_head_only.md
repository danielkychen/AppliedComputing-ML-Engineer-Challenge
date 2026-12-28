# Model Card: resnet50_cifar100_head_only

_Generated 2026-12-28 13:12 UTC from the operational catalog._

## Overview

- **model_id:** `96e6aa0e-dc20-4c5e-9d11-e0771b5a65a0`
- **architecture / variant:** `resnet` / `resnet50`
- **model_type:** `classification`
- **status / alias:** `active` / `production_ready`
- **artifact_uri:** `models/artifacts/part1/resnet50_cifar100/challenger/best.pt`
- **artifact_file_id:** `898c4c07-fa0b-46f7-9c48-659fef931cf7`
- **mlflow_model_uri:** `models:/resnet50_cifar100_head_only/3`

## Intended use

Image classification for the registered dataset version scored at validate time. Use `load_model` with `production_ready` only when a passing evaluation exists.

## Out-of-scope use

- Decisions about people, safety or access. No fairness, robustness or adversarial testing was done.
- Classes outside the training label set. The model can only answer with the labels it knows.
- Images unlike the training data, unless you evaluate on them first.

## Training data

- **cifar100@1** (`cifar100`): `dataset_id=c726012c-7a30-5b42-9f9b-8b08e9779b7b`, content_hash=`54c2dc9681ca698f8c5deba2b618e3729c23a165d87b1890cf9d7d5ae2a90c72`
- **fitted on:** `train_fit` (45,000 images)
- **checkpoint selected on:** `holdout` (5,000 images)
- The holdout is a class-stratified 10% of the official training set (seed 42).
- **evaluated on:** `cifar100_test@1`, split `test`

## Transforms

- **recipe:** `cifar100_classify@1`
- **evaluation recipe:** `cifar100_classify@1` at 224 px

## Training

- **epochs / batch size:** 2 / 64
- **starting point:** pretrained weights
- **trained layers:** last 2 feature blocks and the classifier head
- **optimizer:** adamw, learning rate 0.001, weight decay 0.01
- **schedule:** cosine, updated every step, 0.2 warm-up epochs
- **gradient clipping:** max norm 1.0
- **label smoothing:** off
- **MixUp / CutMix:** off
- **amp_effective:** False
- **amp_dtype_effective:** none

## Metrics

### Train

- **accuracy:** 0.7886
- **best_metric:** 0.7886
- **epoch:** 2
- **lr:** 1e-05
- **top1:** 0.7886
- **train_accuracy:** 0.7766
- **train_loss:** 0.7421
- **val_accuracy:** 0.7886
- **val_loss:** 0.7066

### Evaluation

- **evaluation_id:** `8f2e4d3a-54fd-401b-b462-c9e0fe36f7b5` (stage=`validate`, passed=`True`)
- **eval dataset_id:** `c61c706e-162f-5ef9-a8f1-62150d458ed9`

| artifact | top-1 | top-5 | macro-F1 | ECE | log loss | worst-class recall |
|---|---:|---:|---:|---:|---:|---:|
| PyTorch | 0.7840 | 0.9614 | 0.7844 | 0.0136 | 0.7037 | 0.4800 |
| ONNX FP32 | 0.7840 | 0.9614 | 0.7844 | 0.0136 | 0.7037 | 0.4800 |
| ONNX INT8 | 0.7409 | 0.9429 | 0.7404 | 0.0144 | 0.8749 | 0.3100 |

### FP32 versus INT8

| export | top-1 | change | size (MB) | CPU latency (ms) |
|---|---:|---:|---:|---:|
| ONNX FP32 | 0.7840 | +0.0000 | 90.6 | 52.8 |
| ONNX INT8 | 0.7409 | -0.0431 | 23.2 | 31.1 |

Change is against PyTorch. Latency is the median for one image; [`benchmarks/comparison.md`](../../benchmarks/comparison.md) has the CPU, the other batch sizes and the tail latencies.

### Release gates

- **limits:** `min_top1` 0.764, `min_top5` 0.941, `min_macro_f1` 0.764, `max_log_loss` 0.8, `max_ece` 0.044, `min_min_per_class_recall` 0.38, `max_top1_drop` 0.073
- **failed:** none

## Drift sensitivity

- `configs/drift/resnet50_cifar100.yml` monitors the input images with a separate pretrained encoder, so this measures the monitor and not the model's accuracy under drift.
- **false alarms:** 0 of 20 resampled windows of 10,000 clean images
- **brightness:** detected in at least half the windows from severity 1 of 5
- **gaussian blur:** detected in at least half the windows from severity 1 of 5
- **gaussian noise:** detected in at least half the windows from severity 1 of 5
- **jpeg:** detected in at least half the windows from severity 1 of 5
- Full rates: [`benchmarks/drift_calibration_resnet50_cifar100.md`](../../benchmarks/drift_calibration_resnet50_cifar100.md)

## Limitations

- CIFAR-100 images are 32×32 pixels, upsampled to the model's input size. Accuracy on real photos is untested.
- CPU INT8 results depend on the CPU: without VNNI, static INT8 can lose accuracy and may run no faster than FP32.
- TensorRT engine export is skipped when CUDA or TensorRT/`trtexec` is unavailable.
- The name says `head_only`, but this version also trained part of the backbone. The name predates the recipe change.

## Lineage

- **training_run_id:** `2a6b4e3d-ac7d-44c3-bff2-8a1b0b5c3e69`
- **git_sha:** `2c9e6082577f7301a9be3fffdfe74d43c2cf992e`
- **git_dirty:** `False`
- **reproducible:** `True`
- **training MLflow run:** `ae847f5c73e543f18cafb6d98f749587`
- **evaluation MLflow run:** `d0ebc64a7c0b4f01a4b71137e1f7a871`
- **evaluation git_sha:** `df0665a0f82def1c045b8b3e370c77c563729796`
