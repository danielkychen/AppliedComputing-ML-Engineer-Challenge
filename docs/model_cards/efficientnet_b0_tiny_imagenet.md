# Model Card: efficientnet_b0_tiny_imagenet

_Starter card from `configs/train/efficientnet_b0_tiny_imagenet.yml`. Re-run `python -m models.model_cli card --id <uuid>` after train/validate to refresh from catalog lineage._

## Overview

- **architecture / variant:** `efficientnet` / `efficientnet_b0`
- **train config:** `configs/train/efficientnet_b0_tiny_imagenet.yml`

## Intended use

Image classification for the challenge dataset pinned in the shipped train YAML. Promote only after a passing validate evaluation.

## Training data

- **train dataset_id:** `47f264f7-d233-5300-8efc-0dce8835673b`
- **val dataset_id:** `47f264f7-d233-5300-8efc-0dce8835673b`

## Transforms

- **recipe:** `imagenet_classify@2`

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

- **source config:** `configs/train/efficientnet_b0_tiny_imagenet.yml`
