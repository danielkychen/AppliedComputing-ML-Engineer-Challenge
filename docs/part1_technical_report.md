# Part 1 technical report

Part 1 trains, optimises and validates three vision models on one laptop CPU: an Intel i7-7500U with two physical cores, AVX2, and neither AVX-512 nor VNNI. This report explains the choices and what the measurements showed.

- **Serve the classifiers as FP32 ONNX.** INT8 costs ResNet-50 4.3 points of top-1 and EfficientNet-B0 22.1 points on this CPU.
- **Serve YOLOv8n as INT8 ONNX.** It is 72% smaller than FP32, about as fast, and no less accurate.
- **Unfreezing the last two backbone blocks beat training only the head** on both classifiers.

| Model | Data | Score | Format to serve | p50 latency, batch 1 |
| --- | --- | ---: | --- | ---: |
| ResNet-50 | CIFAR-100 | 0.784 top-1 | FP32 ONNX | 52.8 ms |
| EfficientNet-B0 | Tiny ImageNet | 0.526 top-1 | FP32 ONNX | 11.3 ms |
| YOLOv8n | COCO sample | 0.413 mAP50-95 | INT8 ONNX | 74.3 ms |

Source: [benchmark comparison](../benchmarks/comparison.md). It lists the MLflow run, catalog `model_id` and commit behind each figure.

## Why these three models

The challenge asks for three models that cover classification and detection, and this project had to run without a GPU.

- **ResNet-50 on CIFAR-100** is a well-understood baseline. It is built mostly from standard convolutions, which suit INT8 kernels, so it shows what quantization can gain.
- **EfficientNet-B0 on Tiny ImageNet** is the small, fast classifier: its FP32 file is 16.9 MB against 90.6 MB for ResNet-50. Its depthwise convolutions are harder to quantize, which makes it a useful contrast.
- **YOLOv8n on a COCO sample** is the smallest YOLOv8 detector. Larger variants would be slow to train and serve on two cores.

Image similarity search reuses the EfficientNet-B0 features instead of adding a fourth network. Searching 90,000 training images, the nearest one has the query's class 49.5% of the time, and at least one of the nearest five does 70.7% of the time ([similarity card](model_cards/efficientnet_b0_tiny_imagenet_similarity.md)).

## Training

All three start from pretrained weights. The classifiers hold out 10% of the training images for model selection, so the official test or validation split is used only for the scores and comparisons in this report.

| | ResNet-50 | EfficientNet-B0 | YOLOv8n |
| --- | --- | --- | --- |
| Images: train / selection / scoring | 45,000 / 5,000 / 10,000 | 90,000 / 10,000 / 10,000 | 800 / 200 / the same 200 |
| Trained layers | last 2 blocks and head | last 2 blocks and head | all |
| Epochs, batch size | 2, 64 | 2, 64 | 10, 8 |
| Optimiser | AdamW, 0.001 | AdamW, 0.0003 | Ultralytics default |
| Regularisation | light augmentation | AugMix, MixUp, CutMix, label smoothing 0.1 | Ultralytics default |
| Training time | 4 h 56 min | 3 h 19 min | 1 h 3 min |

Both classifiers use a cosine schedule with warm-up, updated every step, and clip gradients at norm 1.0. Augmentation is a custom pipeline defined in [`configs/transforms/`](../configs/transforms/). The settings are in the [ResNet-50](model_cards/resnet50_cifar100_head_only.md), [EfficientNet-B0](model_cards/efficientnet_b0_tiny_imagenet.md) and [YOLOv8n](model_cards/yolov8n_detection.md) cards, and the times are in [`reports/part1/`](../reports/part1/).

**Mixed precision is implemented but switched off for the classifiers.** This CPU has no bfloat16 instructions and emulates them, which made training about six times slower ([training config](../configs/train/efficientnet_b0_tiny_imagenet.yml)).

### A/B result: train the head only, or part of the backbone?

Each model was trained twice. For the classifiers, the only difference was which layers were frozen. YOLOv8n was repeated with another random seed, to show how much the score moves by chance.

| Model | Version in production | Challenger | p-value | Decision |
| --- | --- | --- | ---: | --- |
| [ResNet-50](../reports/part1/resnet50_cifar100/ab_test.md) | head only: 0.609 | last 2 blocks: 0.784 | < 0.001 | challenger promoted |
| [EfficientNet-B0](../reports/part1/efficientnet_b0_tiny_imagenet/ab_test.md) | last 2 blocks: 0.526 | head only: 0.401 | 1.0 | production kept |
| [YOLOv8n](../reports/part1/yolov8n/ab_test.md) | seed 42: 0.411 | seed 43: 0.417 | 0.106 | production kept |

Partial unfreezing gained 17.5 points on ResNet-50 and 12.6 on EfficientNet-B0. It took 4 h 56 min against 3 h 44 min for ResNet-50, and nine minutes longer for EfficientNet-B0. ResNet-50's registered name still ends in `head_only`, because the catalog and other configs refer to it.

## Optimisation

Each model is exported to ONNX as FP32 and as static INT8, calibrated on 512 training images. The classifiers also have a dynamic INT8 export for comparison. Accuracy is top-1 for the classifiers and mAP50-95 for YOLOv8n.

| Model | Format | Size (MB) | p50, batch 1 (ms) | p50, batch 8 (ms) | Accuracy |
| --- | --- | ---: | ---: | ---: | ---: |
| ResNet-50 | PyTorch | 90.7 | 91.6 | 703.9 | 0.784 |
| | FP32 ONNX | 90.6 | 52.8 | 434.5 | 0.784 |
| | INT8 ONNX | 23.2 | 31.1 | 244.6 | 0.741 |
| EfficientNet-B0 | PyTorch | 16.5 | 29.2 | 267.7 | 0.526 |
| | FP32 ONNX | 16.9 | 11.3 | 111.2 | 0.526 |
| | INT8 ONNX | 5.3 | 12.3 | 81.4 | 0.305 |
| YOLOv8n | PyTorch | 6.2 | 117.5 | 992.3 | 0.411 |
| | FP32 ONNX | 12.1 | 77.8 | 679.1 | 0.411 |
| | INT8 ONNX | 3.4 | 74.3 | 682.9 | 0.413 |

Source: [benchmark comparison](../benchmarks/comparison.md).

- **ONNX Runtime alone is worth having.** At batch 1, FP32 ONNX is 1.5 to 2.6 times faster than PyTorch, with the same accuracy.
- **INT8 always saves space, but not always time.** Files shrink by 68% to 74%. At batch 1, ResNet-50 runs 1.7 times faster than FP32, YOLOv8n is about level, and EfficientNet-B0 is slightly slower.
- **Dynamic INT8 is not useful here.** It takes 254.8 ms for ResNet-50 and 114.6 ms for EfficientNet-B0 at batch 1, slower than PyTorch.

### Why INT8 hurts the classifiers

A sweep tried 30 INT8 settings on each classifier, scoring 1,000 images. It used earlier checkpoints, so compare its rows with each other and not with the table above.

| Setting changed, others as shipped | ResNet-50 top-1 | EfficientNet-B0 top-1 |
| --- | ---: | ---: |
| FP32 | 0.616 | 0.494 |
| **Shipped:** 7-bit weights, per-channel, percentile calibration | **0.525** | **0.281** |
| 8-bit weights instead of 7-bit | 0.349 | 0.201 |
| Min-max calibration instead of percentile | 0.339 | 0.067 |
| One scale per layer instead of per channel | 0.058 | 0.009 |

Sources: sweeps for [ResNet-50](../benchmarks/quant_sweep_resnet50_cifar100.md) and [EfficientNet-B0](../benchmarks/quant_sweep_efficientnet_b0_tiny_imagenet.md).

- **Integer overflow.** Without VNNI, the fast AVX2 kernel adds pairs of 8-bit products in a 16-bit register, which can saturate. Seven-bit weights leave enough headroom, and recover 17.6 points on ResNet-50.
- **Outliers.** Min-max calibration stretches the scale to cover rare large activations and leaves few levels for the rest. Percentile calibration ignores the extremes.
- **Uneven channels.** One scale per layer fails when channel ranges differ widely, as is common with depthwise convolutions.

These fixes don't close the gap. The most accurate ResNet-50 setting in the sweep still loses 5.5 points, and takes 302 ms per image against 51 ms for FP32. On EfficientNet-B0 no setting beats 0.281, including those that avoid the overflow, so something else causes most of its loss. The sweep doesn't isolate what.

**The gap was accepted, not hidden.** Keeping the most sensitive layers in floating point might recover accuracy, but it was not tried, to keep the time for the full training runs. FP32 already gives EfficientNet-B0 its lowest batch-1 latency. INT8 is faster at batch 8, but not by enough to justify losing 22 points. A CPU with VNNI doesn't have this overflow, so both classifiers should be measured again there.

## Validation, drift and regression

**Validation** scores the PyTorch, FP32 and INT8 versions on the evaluation split and compares them with minimum scores and a maximum INT8 loss. All three production models pass. The limits were set from these same models' results, with a margin such as two points of top-1, so they protect against future regressions and are not independent proof of quality.

**A/B tests** score both versions on the same images. Classifiers use an exact one-sided McNemar test on the images where the two disagree: for ResNet-50, 2,237 went to the challenger and 486 to production. YOLOv8n uses a paired bootstrap of per-image AP50. A challenger wins only if it scores higher, passes minimum scores and has p < 0.05.

**Regression checks** compare a candidate with production on accuracy, calibration, size and latency. ResNet-50's and YOLOv8n's challengers passed. EfficientNet-B0's was blocked: it lost 12.6 points of top-1 against a limit of 2 ([report](../reports/part1/efficientnet_b0_tiny_imagenet/regression.md)). The latency check is the weakest one, because it compares timings from different runs. The two ResNet-50 versions share one architecture, yet measured 93.0 and 52.5 ms ([report](../reports/part1/resnet50_cifar100/regression.md)).

**Drift detection** compares image features from a separate pretrained network, using the population stability index, Kolmogorov–Smirnov tests and a chi-square test on feature clusters. It needs no labels.

| Calibration, 20 windows of 10,000 images | False alarms | Lowest detection rate at mildest severity |
| --- | ---: | ---: |
| [ResNet-50 / CIFAR-100](../benchmarks/drift_calibration_resnet50_cifar100.md) | 0 of 20 | 20 of 20 |
| [EfficientNet-B0 / Tiny ImageNet](../benchmarks/drift_calibration_efficientnet_b0_tiny_imagenet.md) | 0 of 20 | 19 of 20 (brightness) |

The corruptions tested were brightness, blur, noise and JPEG compression. The published drift runs report no drift, as they should: they compare images from the same evaluation split. They check the pipeline and say nothing about live traffic.

## Limitations

- **TensorRT was not built or measured.** The export code is there, but it needs an NVIDIA GPU and is skipped without one.
- **The source images are small.** CIFAR-100 images are 32 pixels wide and Tiny ImageNet images are 64, both enlarged to 224. Accuracy on full-size photos is unknown.
- **EfficientNet-B0's score may be optimistic.** Tiny ImageNet is drawn from ImageNet, which the pretrained weights have already seen.
- **EfficientNet-B0 is uneven and poorly calibrated.** Its worst class has 2% recall, and its calibration error is 0.205 against 0.014 for ResNet-50.
- **YOLOv8n's score rests on 200 images.** The whole sample is 1,000 images, and the best epoch was chosen on the same 200 that give the score. There is no score for the original pretrained weights, so the gain from fine-tuning is unknown.
- **Training was short.** Two epochs fit the time available, and each recipe was run once, so the classifier results don't show variation between seeds. The winning recipe was picked on the split that gives the score, but the gaps are too large for that to change the outcome.
- **Latency comes from one laptop.** Expect different numbers, and possibly a different best format, on other CPUs.

## Next steps

1. Repeat the INT8 benchmark on a CPU with VNNI, then try keeping sensitive layers in floating point or quantization-aware training.
2. Build and time the TensorRT engines on a GPU.
3. Train both classifiers for longer with several seeds, and calibrate EfficientNet-B0's confidence.
4. Train YOLOv8n on more of COCO, with separate images for choosing the epoch and for scoring.
5. Calibrate YOLOv8n's drift monitor, and test drift detection on smaller windows closer to real traffic.
6. Time both models in the same regression run, so that the latency check is a fair comparison.
