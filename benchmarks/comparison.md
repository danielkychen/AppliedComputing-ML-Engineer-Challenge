# Optimization benchmark comparison

Generated: 2026-12-27 14:56:27 UTC

- CPU: Intel(R) Core(TM) i7-7500U CPU @ 2.70GHz (2 physical cores)
- AVX2: yes; AVX-512: no; VNNI: no
- ONNX Runtime: 1.32.0 (AzureExecutionProvider, CPUExecutionProvider)

| experiment | model | variant | artifact | image_size | batch | size_mb | p50 | p90 | p99 | mean | std | throughput_ips | latency_ms_cpu | latency_ms_gpu | top1 | map50_95 | delta_vs_pytorch | run_id | model_uri |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| efficientnet_b0_tiny_imagenet_embedder | efficientnet | efficientnet_b0 | model.onnx | 224 | 1 | 15.724 | 11.135 | 12.230 | 14.307 | 11.417 | 0.764 | 89.81 | 11.135 | n/a |  |  |  | 3c023700f99e4354920b939a7e0b5f93 | models:/efficientnet_b0_tiny_imagenet/2 |
| efficientnet_b0_tiny_imagenet_embedder | efficientnet | efficientnet_b0 | model.onnx | 224 | 8 | 15.724 | 111.455 | 115.313 | 142.998 | 112.646 | 4.904 | 71.78 | 111.455 | n/a |  |  |  | 3c023700f99e4354920b939a7e0b5f93 | models:/efficientnet_b0_tiny_imagenet/2 |
| efficientnet_b0_tiny_imagenet_embedder | efficientnet | efficientnet_b0 | model_int8.onnx | 224 | 1 | 4.904 | 12.273 | 12.884 | 14.188 | 12.390 | 0.379 | 81.48 | 12.273 | n/a |  |  |  | 3c023700f99e4354920b939a7e0b5f93 | models:/efficientnet_b0_tiny_imagenet/2 |
| efficientnet_b0_tiny_imagenet_embedder | efficientnet | efficientnet_b0 | model_int8.onnx | 224 | 8 | 4.904 | 81.918 | 84.073 | 100.942 | 82.762 | 3.244 | 97.66 | 81.918 | n/a |  |  |  | 3c023700f99e4354920b939a7e0b5f93 | models:/efficientnet_b0_tiny_imagenet/2 |
| efficientnet_b0_tiny_imagenet_embedder | efficientnet | efficientnet_b0 | pytorch | 224 | 1 | 16.533 | 29.488 | 32.586 | 43.722 | 30.402 | 2.732 | 33.91 | 29.488 | n/a |  |  |  | 3c023700f99e4354920b939a7e0b5f93 | models:/efficientnet_b0_tiny_imagenet/2 |
| efficientnet_b0_tiny_imagenet_embedder | efficientnet | efficientnet_b0 | pytorch | 224 | 8 | 16.533 | 256.493 | 266.010 | 287.258 | 258.567 | 8.198 | 31.19 | 256.493 | n/a |  |  |  | 3c023700f99e4354920b939a7e0b5f93 | models:/efficientnet_b0_tiny_imagenet/2 |
| efficientnet_b0_tiny_imagenet_optimize | efficientnet | efficientnet_b0 | model.onnx | 224 | 1 | 16.879 | 11.273 | 12.425 | 16.974 | 11.738 | 1.392 | 88.71 | 11.273 | n/a | 0.5262 |  | 0.0000 | 5ff275573e244481b80708f7afeec848 | models:/efficientnet_b0_tiny_imagenet/2 |
| efficientnet_b0_tiny_imagenet_optimize | efficientnet | efficientnet_b0 | model.onnx | 224 | 8 | 16.879 | 111.181 | 113.422 | 127.641 | 111.921 | 4.022 | 71.95 | 111.181 | n/a | 0.5262 |  | 0.0000 | 5ff275573e244481b80708f7afeec848 | models:/efficientnet_b0_tiny_imagenet/2 |
| efficientnet_b0_tiny_imagenet_optimize | efficientnet | efficientnet_b0 | model_int8.onnx | 224 | 1 | 5.321 | 12.253 | 12.874 | 15.233 | 12.428 | 0.660 | 81.61 | 12.253 | n/a | 0.3051 |  | -0.2211 | 5ff275573e244481b80708f7afeec848 | models:/efficientnet_b0_tiny_imagenet/2 |
| efficientnet_b0_tiny_imagenet_optimize | efficientnet | efficientnet_b0 | model_int8.onnx | 224 | 8 | 5.321 | 81.399 | 84.279 | 95.273 | 82.166 | 3.126 | 98.28 | 81.399 | n/a | 0.3051 |  | -0.2211 | 5ff275573e244481b80708f7afeec848 | models:/efficientnet_b0_tiny_imagenet/2 |
| efficientnet_b0_tiny_imagenet_optimize | efficientnet | efficientnet_b0 | model_int8_dynamic.onnx | 224 | 1 | 4.673 | 114.576 | 117.850 | 136.154 | 115.573 | 4.856 | 8.73 | 114.576 | n/a |  |  |  | 5ff275573e244481b80708f7afeec848 | models:/efficientnet_b0_tiny_imagenet/2 |
| efficientnet_b0_tiny_imagenet_optimize | efficientnet | efficientnet_b0 | model_int8_dynamic.onnx | 224 | 8 | 4.673 | 957.874 | 992.049 | 1003.069 | 963.903 | 14.899 | 8.35 | 957.874 | n/a |  |  |  | 5ff275573e244481b80708f7afeec848 | models:/efficientnet_b0_tiny_imagenet/2 |
| efficientnet_b0_tiny_imagenet_optimize | efficientnet | efficientnet_b0 | pytorch | 224 | 1 | 16.533 | 29.163 | 30.669 | 31.094 | 29.469 | 0.837 | 34.29 | 29.163 | n/a | 0.5262 |  | 0.0000 | 5ff275573e244481b80708f7afeec848 | models:/efficientnet_b0_tiny_imagenet/2 |
| efficientnet_b0_tiny_imagenet_optimize | efficientnet | efficientnet_b0 | pytorch | 224 | 8 | 16.533 | 267.727 | 277.660 | 300.937 | 268.608 | 9.229 | 29.88 | 267.727 | n/a | 0.5262 |  | 0.0000 | 5ff275573e244481b80708f7afeec848 | models:/efficientnet_b0_tiny_imagenet/2 |
| resnet50_cifar100_optimize | resnet | resnet50 | model.onnx | 224 | 1 | 90.606 | 52.798 | 53.815 | 71.293 | 53.240 | 2.800 | 18.94 | 52.798 | n/a | 0.7840 |  | 0.0000 | 2d45fcd0b0404881a705977cf804fe80 | models:/resnet50_cifar100_head_only/3 |
| resnet50_cifar100_optimize | resnet | resnet50 | model.onnx | 224 | 8 | 90.606 | 434.466 | 440.142 | 474.873 | 437.786 | 11.315 | 18.41 | 434.466 | n/a | 0.7840 |  | 0.0000 | 2d45fcd0b0404881a705977cf804fe80 | models:/resnet50_cifar100_head_only/3 |
| resnet50_cifar100_optimize | resnet | resnet50 | model_int8.onnx | 224 | 1 | 23.221 | 31.092 | 32.106 | 38.564 | 31.503 | 1.579 | 32.16 | 31.092 | n/a | 0.7409 |  | -0.0431 | 2d45fcd0b0404881a705977cf804fe80 | models:/resnet50_cifar100_head_only/3 |
| resnet50_cifar100_optimize | resnet | resnet50 | model_int8.onnx | 224 | 8 | 23.221 | 244.588 | 249.580 | 272.906 | 246.725 | 9.788 | 32.71 | 244.588 | n/a | 0.7409 |  | -0.0431 | 2d45fcd0b0404881a705977cf804fe80 | models:/resnet50_cifar100_head_only/3 |
| resnet50_cifar100_optimize | resnet | resnet50 | model_int8_dynamic.onnx | 224 | 1 | 22.857 | 254.842 | 267.500 | 358.485 | 260.477 | 19.044 | 3.92 | 254.842 | n/a |  |  |  | 2d45fcd0b0404881a705977cf804fe80 | models:/resnet50_cifar100_head_only/3 |
| resnet50_cifar100_optimize | resnet | resnet50 | model_int8_dynamic.onnx | 224 | 8 | 22.857 | 2114.551 | 2155.402 | 2185.616 | 2127.521 | 24.033 | 3.78 | 2114.551 | n/a |  |  |  | 2d45fcd0b0404881a705977cf804fe80 | models:/resnet50_cifar100_head_only/3 |
| resnet50_cifar100_optimize | resnet | resnet50 | pytorch | 224 | 1 | 90.744 | 91.634 | 94.005 | 117.848 | 92.458 | 4.413 | 10.91 | 91.634 | n/a | 0.7840 |  | 0.0000 | 2d45fcd0b0404881a705977cf804fe80 | models:/resnet50_cifar100_head_only/3 |
| resnet50_cifar100_optimize | resnet | resnet50 | pytorch | 224 | 8 | 90.744 | 703.913 | 731.328 | 742.961 | 708.173 | 12.021 | 11.37 | 703.913 | n/a | 0.7840 |  | 0.0000 | 2d45fcd0b0404881a705977cf804fe80 | models:/resnet50_cifar100_head_only/3 |
| yolov8n_optimize | yolo | yolov8n | model.onnx | 640 | 1 | 12.090 | 77.829 | 80.579 | 98.975 | 78.791 | 4.057 | 12.85 | 77.829 | n/a |  | 0.4109 | 0.0000 | f74404ba1e2a491297f240df1f61d05c | models:/yolov8n_detection/2 |
| yolov8n_optimize | yolo | yolov8n | model.onnx | 640 | 8 | 12.090 | 679.108 | 707.014 | 715.993 | 683.578 | 11.582 | 11.78 | 679.108 | n/a |  | 0.4109 | 0.0000 | f74404ba1e2a491297f240df1f61d05c | models:/yolov8n_detection/2 |
| yolov8n_optimize | yolo | yolov8n | model_int8.onnx | 640 | 1 | 3.366 | 74.339 | 76.074 | 94.390 | 74.916 | 3.127 | 13.45 | 74.339 | n/a |  | 0.4127 | 0.0018 | f74404ba1e2a491297f240df1f61d05c | models:/yolov8n_detection/2 |
| yolov8n_optimize | yolo | yolov8n | model_int8.onnx | 640 | 8 | 3.366 | 682.906 | 703.989 | 731.138 | 686.302 | 10.792 | 11.71 | 682.906 | n/a |  | 0.4127 | 0.0018 | f74404ba1e2a491297f240df1f61d05c | models:/yolov8n_detection/2 |
| yolov8n_optimize | yolo | yolov8n | pytorch | 640 | 1 | 6.219 | 117.462 | 124.496 | 149.223 | 119.044 | 6.380 | 8.51 | 117.462 | n/a |  | 0.4109 | 0.0000 | f74404ba1e2a491297f240df1f61d05c | models:/yolov8n_detection/2 |
| yolov8n_optimize | yolo | yolov8n | pytorch | 640 | 8 | 6.219 | 992.272 | 1030.958 | 1096.847 | 1002.667 | 44.991 | 8.06 | 992.272 | n/a |  | 0.4109 | 0.0000 | f74404ba1e2a491297f240df1f61d05c | models:/yolov8n_detection/2 |

## Highlights

### efficientnet_b0_tiny_imagenet_embedder / efficientnet efficientnet_b0 (models:/efficientnet_b0_tiny_imagenet/2)

- INT8 size vs FP32: `model_int8.onnx` 4.904 MB vs `model.onnx` 15.724 MB (68.8% smaller)
- Speed-up vs PyTorch: 2.40× (`model_int8.onnx` vs `pytorch` at batch 1)

### efficientnet_b0_tiny_imagenet_optimize / efficientnet efficientnet_b0 (models:/efficientnet_b0_tiny_imagenet/2)

- Fastest within accuracy budget: `model.onnx` (11.273 ms p50, top1 0.5262)
- INT8 size vs FP32: `model_int8.onnx` 5.321 MB vs `model.onnx` 16.879 MB (68.5% smaller)
- Speed-up vs PyTorch: 2.38× (`model_int8.onnx` vs `pytorch` at batch 1)

### resnet50_cifar100_optimize / resnet resnet50 (models:/resnet50_cifar100_head_only/3)

- Fastest within accuracy budget: `model.onnx` (52.798 ms p50, top1 0.7840)
- INT8 size vs FP32: `model_int8.onnx` 23.221 MB vs `model.onnx` 90.606 MB (74.4% smaller)
- Speed-up vs PyTorch: 2.95× (`model_int8.onnx` vs `pytorch` at batch 1)

### yolov8n_optimize / yolo yolov8n (models:/yolov8n_detection/2)

- Fastest within accuracy budget: `model_int8.onnx` (74.339 ms p50, map50_95 0.4127)
- INT8 size vs FP32: `model_int8.onnx` 3.366 MB vs `model.onnx` 12.090 MB (72.2% smaller)
- Speed-up vs PyTorch: 1.58× (`model_int8.onnx` vs `pytorch` at batch 1)

## Similarity search

Class labels as relevance. The embedder's size and latency are its optimize rows above (`export_output=embeddings`).

### efficientnet_b0_tiny_imagenet_similarity

- embedder: `models:/efficientnet_b0_tiny_imagenet/2` (`efficientnet_b0`, 1280-d)
- index: `train_fit` (90000 images); queries: `val` (10000)
- run_id: `be032b7de51843b9a48f2805fab5c736`

| embeddings | recall@1 | recall@5 | mAP@10 |
|---|---:|---:|---:|
| FP32 | 0.4953 | 0.7072 | 0.3762 |
| INT8 | 0.2892 | 0.5136 | 0.1807 |
| INT8 query, FP32 index | 0.2647 | 0.4582 | 0.1888 |

## Sources

The jobs behind the numbers above. `optimize` measures size and latency, `validate` accuracy, and `similarity` retrieval.

| stage | run_id | model_uri | model_id | git commit | wall time |
|---|---|---|---|---|---:|
| optimize | 3c023700f99e4354920b939a7e0b5f93 | models:/efficientnet_b0_tiny_imagenet/2 | 5c76b185-7f8e-485d-8bf0-f59ef89b4df7 | 1153704 | 3 min 9 s |
| optimize | 5ff275573e244481b80708f7afeec848 | models:/efficientnet_b0_tiny_imagenet/2 | 5c76b185-7f8e-485d-8bf0-f59ef89b4df7 | d4f5138 | 5 min 10 s |
| validate | 07da4087139c4108ad058ef2d362532d | models:/efficientnet_b0_tiny_imagenet/2 | 5c76b185-7f8e-485d-8bf0-f59ef89b4df7 | 2c9e608 | 12 min 18 s |
| optimize | 2d45fcd0b0404881a705977cf804fe80 | models:/resnet50_cifar100_head_only/3 | 96e6aa0e-dc20-4c5e-9d11-e0771b5a65a0 | d4f5138 | 10 min 32 s |
| validate | 57465d80d66d4313afe22ab2bb3fa936 | models:/resnet50_cifar100_head_only/3 | 96e6aa0e-dc20-4c5e-9d11-e0771b5a65a0 | 2c9e608 | 34 min 47 s |
| optimize | f74404ba1e2a491297f240df1f61d05c | models:/yolov8n_detection/2 | 4aa5b795-250b-428b-a3fa-791025f882be | d4f5138 | 10 min 43 s |
| validate | 3827c74e3b944707872cd00f5f0903b9 | models:/yolov8n_detection/2 | 4aa5b795-250b-428b-a3fa-791025f882be | 2c9e608 | 1 min 3 s |
| similarity | be032b7de51843b9a48f2805fab5c736 | models:/efficientnet_b0_tiny_imagenet/2 | 5c76b185-7f8e-485d-8bf0-f59ef89b4df7 | 1153704 | 53 min 14 s |
