# Model Card: efficientnet_b0_tiny_imagenet_similarity

_Starter card from `configs/similarity/efficientnet_b0_tiny_imagenet.yml`. Build the index with `make similarity` (Part 1 checklist step 7b) to fill in the metrics._

## Overview

- **task:** image similarity search (k nearest gallery images)
- **embedder:** `efficientnet` / `efficientnet_b0` penultimate layer (`backbone.avgpool`, pooled features before the classifier)
- **embedder checkpoint:** `models:/efficientnet_b0_tiny_imagenet (latest, or --model-uri)`
- **index:** scikit-learn `NearestNeighbors` (brute force, cosine) over L2-normalised `float32` embeddings
- **embedder export:** `configs/optimize/efficientnet_b0_tiny_imagenet_embedder.yml` (ONNX FP32 and static INT8 graphs that output embeddings)

## Intended use

Return the Tiny ImageNet training images most similar to a query image. The API serves the index at `POST /api/v1/similar` (Parts 2-4 plan, G14). Similarity is learnt from class labels, so neighbours share semantics (the same class), not exact near-duplicate structure.

## Data

- **index (gallery):** dataset_id `47f264f7-d233-5300-8efc-0dce8835673b`, split `train_fit`
- **queries:** dataset_id `47f264f7-d233-5300-8efc-0dce8835673b`, split `val`

## Preprocessing

- **recipe:** `imagenet_classify@1` at 224 px (the eval transform; queries must use the same one)

## Metrics

Relevance is the class label: a gallery image is relevant when it has the query's class. recall@k is the fraction of queries with a relevant image in the top k; mAP@10 averages AP@10 = sum(P@i * rel_i) / min(10, relevant images).

- **Not built yet.** No retrieval metrics are recorded for this starter card.

## Limitations

- INT8 embeddings lose accuracy on x86 CPUs without VNNI (AVX2 only), where ONNX Runtime's u8s8 kernels can saturate. With the same INT8 settings the EfficientNet-B0 classifier fell from 0.494 to 0.281 top-1 in the B4 sweep (`benchmarks/quant_sweep_efficientnet_b0_tiny_imagenet.md`). The gap was accepted; the metrics table reports it for embeddings.
- Class labels as relevance undercount visually similar images from other classes and overcount dissimilar images of the same class.
- Brute-force search is linear in the gallery size; fine for the ~90k-image `train_fit` split, not for millions of images.
- Rebuild the index whenever the embedder checkpoint changes: embeddings from different checkpoints are not comparable.

## Lineage

- **similarity config:** `configs/similarity/efficientnet_b0_tiny_imagenet.yml`
- **optimize config:** `configs/optimize/efficientnet_b0_tiny_imagenet_embedder.yml`
