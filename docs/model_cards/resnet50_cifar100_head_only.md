# Model Card: resnet50_cifar100_head_only

_Starter card from `configs/train/resnet50_cifar100.yml`. Re-run `python -m models.model_cli card --id <uuid>` after train/validate to refresh from catalog lineage._

## Overview

- **architecture / variant:** `resnet` / `resnet50`
- **train config:** `configs/train/resnet50_cifar100.yml`

## Intended use

Image classification for the challenge dataset pinned in the shipped train YAML. Promote only after a passing validate evaluation.

## Training data

- **train dataset_id:** `c726012c-7a30-5b42-9f9b-8b08e9779b7b`
- **val dataset_id:** `c726012c-7a30-5b42-9f9b-8b08e9779b7b`

## Transforms

- **recipe:** `cifar100_classify@1`

## Training

- **mixed_precision.enabled:** False
- **mixed_precision.dtype:** `bfloat16`
- Effective AMP dtype is recorded after `make train` (`amp_effective`, `amp_dtype_effective`).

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

- **source config:** `configs/train/resnet50_cifar100.yml`
