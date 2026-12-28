# Applied Computing — ML Engineer Challenge

This project trains three computer vision models and serves them behind a production-style API. It covers image classification, object detection and image similarity search. The models were trained and benchmarked on a two-core laptop CPU, with no GPU.

Part 1 is complete: the models are trained, exported to ONNX and INT8, and checked for accuracy, drift and regressions. The [technical report](docs/part1_technical_report.md) explains the choices and findings. The API runs as a Docker Compose stack with a gateway, rate limits, a cache, batch jobs and monitoring; see the [API guide](docs/api/README.md).

## Part 1 results

| Model | Data | Score | Recommended format | p50 latency | Speed-up over PyTorch |
| --- | --- | ---: | --- | ---: | ---: |
| [ResNet-50](docs/model_cards/resnet50_cifar100_head_only.md) | CIFAR-100 | 0.784 top-1 | FP32 ONNX | 52.8 ms | 1.7× |
| [EfficientNet-B0](docs/model_cards/efficientnet_b0_tiny_imagenet.md) | Tiny ImageNet | 0.526 top-1 | FP32 ONNX | 11.3 ms | 2.6× |
| [YOLOv8n](docs/model_cards/yolov8n_detection.md) | COCO sample | 0.413 mAP50-95 | INT8 ONNX | 74.3 ms | 1.6× |
| [Similarity search](docs/model_cards/efficientnet_b0_tiny_imagenet_similarity.md) | Tiny ImageNet | 0.707 recall@5 | FP32 ONNX | 11.1 ms | 2.6× |

Latency is for one image on an Intel i7-7500U. For similarity search it covers the embedding only, not the index lookup.

- **INT8 suits only YOLOv8n here.** On this CPU it costs ResNet-50 4.3 points of top-1 and EfficientNet-B0 22.1. The [report](docs/part1_technical_report.md#why-int8-hurts-the-classifiers) shows what was tried and what is known about the cause.
- **All results are committed:** [benchmarks](benchmarks/comparison.md), and the validation, A/B, drift and regression reports for [ResNet-50](reports/part1/resnet50_cifar100/index.md), [EfficientNet-B0](reports/part1/efficientnet_b0_tiny_imagenet/index.md) and [YOLOv8n](reports/part1/yolov8n/index.md). Each names the MLflow run, model and commit behind it.

## Quickstart

You need [uv](https://docs.astral.sh/uv/) and Docker with Compose. From the repository root:

```bash
make demo
```

This installs the dependencies, downloads the three training datasets, starts Postgres, and runs the whole Part 1 pipeline for all three models with small smoke configs. Summaries land in `reports/part1/smoke/<model>/`, which is gitignored. The smoke models are barely trained, so expect low scores.

> **If you already have fully trained models in the catalog,** `make demo` gives its smoke models the `production_ready` alias instead. `make benchmarks` then stops and says how to restore the full versions.

For a full run, use `make part1` with one model at a time. On the i7-7500U it took 2.5 hours for YOLOv8n, 7.6 for EfficientNet-B0 and 11 for ResNet-50:

```bash
make download_all_datasets
make part1 MODEL=yolov8n        # or efficientnet_b0_tiny_imagenet, resnet50_cifar100
make part1-report MODEL=yolov8n # copy the summaries into reports/part1/
```

## Repository map

```text
.
├── api/                # FastAPI service: routers, services, middleware, Celery worker
├── models/             # Training, optimisation, validation, similarity, catalog; one CLI module per job
│   ├── architectures/  # ResNet, EfficientNet and YOLO wrappers
│   ├── data/           # Datasets, transforms, MixUp / CutMix
│   ├── training/       # Trainers and train configs
│   ├── optimization/   # ONNX / TensorRT export, INT8 quantization, benchmarks
│   ├── validation/     # Release gates, A/B, drift, regression
│   ├── similarity/     # Embedder, cosine index, retrieval metrics
│   ├── db/             # Postgres catalog: tables, repositories, seeding
│   └── mlflow_tracking/ # MLflow settings, runs and registry helpers
├── configs/            # One folder of YAML files per job, plus transform recipes
├── scripts/            # Dataset download, sweeps, calibration, load test, API docs export
├── tests/              # Unit, integration, end-to-end and performance tests
├── docs/               # Technical report, model cards, API guide, lineage, plans
├── benchmarks/         # Committed benchmark, sweep and drift calibration results
├── reports/part1/      # Committed validation, A/B, drift and regression results
├── docker/             # Images for the gateway, API and worker
├── monitoring/         # Prometheus and Grafana configuration
├── serving/            # ONNX serving bundles (gitignored) and their format
├── alembic/            # Catalog schema migrations
└── docker-compose.yml  # Local stack; docker-compose.prod.yml runs replicas
```

`datasets/`, `outputs/`, `models/artifacts/` and `models/mlflow/` are created locally and gitignored.

| Read more | |
| --- | --- |
| [Technical report](docs/part1_technical_report.md) | Model choice, training, INT8 findings, validation, limitations |
| [Model cards](docs/model_cards/) | Data, metrics, intended use and limits of each model |
| [Lineage and catalog](docs/lineage.md) | Rules every job follows, the Postgres catalog, reproducing a run, MLflow |
| [API guide](docs/api/README.md) | Endpoints, keys, rate limits, errors, batch jobs, versions, Postman |
| [Serving bundles](serving/README.md) | Files the API loads |
| [Deployment and scaling](docs/deployment.md) | Production stack, secrets, replicas, backups, Kubernetes mapping |
| [API load test](benchmarks/api_load_test.md) | Throughput, latency and memory of the API under load, and how to reproduce them |

## Setup

- [uv](https://docs.astral.sh/uv/) manages Python and the dependencies. `uv sync` installs them; Python is pinned in `.python-version`.
- Docker and Docker Compose run Postgres and the API stack. Building the API image needs BuildKit (the `docker buildx` plugin).

If `docker` fails with permission denied on `/var/run/docker.sock`, add your user to the `docker` group and open a new login shell.

### CPU-only PyTorch (and the GPU override)

On Linux, `uv sync` installs CPU-only `torch` / `torchvision` wheels from the PyTorch CPU index (`[tool.uv.sources]` in `pyproject.toml`). This skips about 3 GB of CUDA libraries that Part 1 never uses. macOS and Windows get CPU wheels from PyPI as before.

To use a CUDA GPU on Linux (TensorRT export, CUDA training or latency):

1. Change the `pytorch-cpu` index `url` in `pyproject.toml` to the CUDA index for your driver. Pick it with the selector on pytorch.org; for example `https://download.pytorch.org/whl/cu<version>`.
2. Run `uv lock && uv sync`.
3. Don't commit those two changes. CI and the shared lock stay CPU-only.

### Datasets

```bash
make download_all_datasets
# Or one at a time:
uv run python scripts/download_datasets.py --dataset cifar100 --data-dir datasets
```

Available `--dataset` values: `cifar100`, `tiny_imagenet`, `coco_sample`, `test_images`, `all`. Datasets already under `datasets/<name>/` are skipped.

`coco_sample` downloads COCO val2017 + annotations, keeps a 1000-image subset with YOLO labels, and writes `datasets/coco-sample/data.yaml`. A fixed seed divides the subset into `train.txt` (800 images, used for training and INT8 calibration) and `val.txt` (200 held-out images, used for validate, A/B, drift and regression).

If your `datasets/coco-sample` predates this split, its `data.yaml` uses the same images for train and val. Split it in place (nothing is downloaded), then register it as `coco_sample@2`, which the shipped YOLO configs pin:

```bash
uv run python scripts/download_datasets.py --dataset coco_sample --data-dir datasets
make dataset-seed
```

## Training

Training is config-driven: each experiment is a YAML file under `configs/train/`. Jobs need Postgres and registered datasets (`make db-up && make db-init && make dataset-seed`), and refuse to run on a dirty git tree. [Lineage and catalog](docs/lineage.md#rules-every-job-follows) lists the rules that apply to every job.

```bash
# Classification (ResNet / EfficientNet)
make train CONFIG=configs/train/resnet50_cifar100.yml
make train CONFIG=configs/train/efficientnet_b0_tiny_imagenet.yml

# Detection (YOLOv8n on the COCO sample catalog row)
make train CONFIG=configs/train/yolov8n_coco_sample.yml

# Or equivalently:
uv run python -m models.train --config configs/train/resnet50_cifar100.yml
```

```yaml
data:
  train_dataset:
    dataset_id: c726012c-7a30-5b42-9f9b-8b08e9779b7b  # cifar100@1 from dataset-seed
    split: train_fit
  val_dataset:
    dataset_id: c726012c-7a30-5b42-9f9b-8b08e9779b7b  # same train row; holdout is carved from train
    split: holdout
  selection:
    fraction: 0.1
    seed: 42
```

Dataset ids come from `make dataset-list`. Configs load as `ClassifyTrainConfig` (`resnet` / `efficientnet`) with freeze policy, datasets, Albumentations recipes, and optimizer/scheduler/AMP/grad-clip knobs. Each run copies the train config (and transform recipe) into `output_dir` and writes checkpoints plus `metrics.json`. The run is recorded in the catalog and registered in MLflow as `models:/<name>/<version>`, but training never makes a model `production_ready`.

Supported classification formats: `cifar100`, `tiny_imagenet`, `image_folder`. Official eval splits remain `test` for CIFAR-100 (no official val split) and `val` for Tiny ImageNet (`val_annotations.txt`). Shipped classifier train configs set `data.selection: {fraction: 0.1, seed: 42}` and train on `split: train_fit` while early stopping and `best.pt` use `split: holdout`. Those two splits are a class-stratified partition of the official train set (10%: 5,000 CIFAR-100 / 10,000 Tiny-ImageNet images). Combining `data.selection` with `val_dataset.split: val` or `test` is rejected. Validate, A/B, drift, and regression keep the official eval split.

Optional `data.max_samples` caps each of the train and val loaders after that split (seeded). The `*_smoke.yml` train configs set this so `make demo` stays cheap on CPU. YOLO smoke configs use `train.yolo_kwargs.fraction` instead.

### Transform recipes

Classification transforms are Albumentations pipelines defined under `configs/transforms/` and referenced from the train YAML:

```yaml
data:
  image_size: 224
  transforms:
    name: imagenet_classify   # or cifar100_classify
    version: "1"              # eval jobs still pin @1; EfficientNet train uses @2
```

`$IMAGE_SIZE` in a recipe is replaced by `data.image_size`. Each recipe YAML declares `name` and `version`. Train, validate, A/B, drift, regression, and classifier INT8 calibration configs must pin that pair; unknown pairs fail with the valid list. Changing train or val steps requires a version bump. Add a new recipe by creating another YAML in `configs/transforms/` with `name`, `version`, and `train:` / `val:` step lists. Extra recipe directories can be appended with `TRANSFORMS_DIRS` (colon-separated, same as `PATH`). Duplicate `name@version` files are rejected. Short names resolve only when a single version exists; otherwise pass `name@version` or the YAML path.

Recipe v2 (`imagenet_classify@2`, `cifar100_classify@2`) keeps the v1 val pipeline and changes train augmentation. ImageNet-style v2 uses `RandomResizedCrop` scale `0.35–1.0` instead of `0.08–1.0`, light `ColorJitter`, and `AugMix`. CIFAR-100 v2 keeps the v1 upsample / affine geometry and adds the same light jitter plus `AugMix`. `AugMix` is a project transform in `models/data/custom_transforms.py`; the recipe builder checks that registry before Albumentations. EfficientNet production and timing train configs pin `imagenet_classify@2`. ResNet train configs and the eval / optimize jobs still pin `@1`; the v2 val pipeline matches v1.

Preview a train recipe without downloading datasets:

```bash
uv run python scripts/preview_augmentations.py --recipe imagenet_classify@2
```

That writes a 4×4 grid to [`docs/images/imagenet_classify_v2_preview.png`](docs/images/imagenet_classify_v2_preview.png):

![imagenet_classify@2 train augmentation preview](docs/images/imagenet_classify_v2_preview.png)

### Training hyperparameters

Classification configs support mixed precision, gradient clipping, and LR scheduling under `train:`:

```yaml
train:
  mixed_precision:
    enabled: true
    dtype: bfloat16         # CPU: bfloat16. CUDA: float16 (GradScaler) | bfloat16
  grad_clip:
    enabled: true
    max_norm: 1.0
  scheduler:
    name: cosine            # cosine | step | plateau | none
    interval: step          # step | epoch; cosine defaults to step
    warmup_epochs: 2        # linear warmup; may be fractional when interval is step
    # warmup_steps: 100     # optional; sets warmup length in optimizer steps
    eta_min: 0.00001
    # step: step_size, gamma
    # plateau: monitor, patience, factor, mode (always stepped per epoch)
```

The per-step curve is logged to MLflow as `learning_rate`. The summary metric `lr` stays the best-epoch learning rate.

On CPU, mixed precision uses `torch.autocast` with `bfloat16`. Requesting `float16` on CPU fails at config load. `GradScaler` runs only for CUDA `float16`. Training writes `amp_effective` and `amp_dtype_effective` to `metrics.json`, MLflow params, and the model card.

Legacy scalars still work: `amp: true` and `grad_clip: 1.0`. On CPU, `amp: true` defaults to `bfloat16`.

The production and timing classifier configs set `mixed_precision.enabled: false`. CPUs without AVX512-BF16 or AMX have to emulate `bfloat16`. On the i7-7500U used here, EfficientNet-B0 training ran at 4.0 images per second with it and 22.9 without it (synthetic images, batch 16). Turn it on for a GPU or a CPU with native support. The smoke configs keep it on, so CI still exercises mixed precision.

EfficientNet production trains with `freeze.except_last_n: 2` (last two feature blocks plus the head), MixUp / CutMix, and `label_smoothing: 0.1`. `except_last_n` counts feature blocks (`features.7` / `features.8` on EfficientNet-B0, `layer3` / `layer4` on ResNet), not raw backbone children. Production runs 2 epochs, sized for about 2.5 hours on that CPU. To size a run for another machine, measure train images per second with `configs/train/efficientnet_b0_tiny_imagenet_timing.yml` (`max_samples: 2000`, one epoch). ResNet-50 production also trains with `freeze.except_last_n: 2` (`layer3`, `layer4` and the head), for 2 epochs, about 5 hours. It replaced head-only training after winning the A/B test, 0.784 to 0.609 test top-1; the registered name `resnet50_cifar100_head_only` stays the same. YOLOv8n production trains for 10 epochs. Smoke configs stay at one epoch.

Each classifier epoch prints wall time and train images per second. The run writes `wall_time_s` and `train_images_per_sec` to `metrics.json` and MLflow. YOLO records Ultralytics total wall time in the same places.

## Optimization (export / quantization)

Typical flow (train registers to MLflow; optimize loads that registered model):

```bash
make train CONFIG=configs/train/efficientnet_b0_tiny_imagenet.yml

make optimize CONFIG=configs/optimize/efficientnet_b0_tiny_imagenet.yml
make optimize CONFIG=configs/optimize/resnet50_cifar100.yml
make optimize CONFIG=configs/optimize/yolov8n.yml
make benchmarks
```

Export ONNX (and optional INT8 / TensorRT) from a YAML under `configs/optimize/`:

```bash
make optimize CONFIG=configs/optimize/efficientnet_b0_tiny_imagenet.yml
# Or:
uv run python -m models.optimize --config configs/optimize/efficientnet_b0_tiny_imagenet.yml
# Override registry identity:
uv run python -m models.optimize \
  --config configs/optimize/efficientnet_b0_tiny_imagenet.yml \
  --model-uri models:/efficientnet_b0_tiny_imagenet/1
```

Optimize **requires** an MLflow model reference: `model.mlflow_model_uri` or `model.mlflow_model_name` (+ optional version/alias), or CLI `--model-uri`. Optional `model.weights_path` overrides the downloaded checkpoint with a local file. There is no pretrained / `<output_dir>/best.pt` fallthrough. INT8 calibration pins a catalog `dataset_id` (classifiers draw a class-stratified sample from the **train** split, or from `holdout` when configured; YOLO jobs resolve `data.yaml` from a `format=yolo` row). Artifacts are written under `<output_dir>/export/`:

- `model.onnx` — fp32 ONNX
- `model_int8.onnx` — ORT static INT8 (classifiers and YOLO)
- `model_fp16.engine` / `model_int8.engine` — TensorRT engines when CUDA + TensorRT/`trtexec` are available
- `manifest.json` — produced/skipped formats, the resolved `quantization:` and `benchmark:` knobs, and an `environment` block (CPU model, physical cores, AVX2 / AVX-512 / VNNI, ORT version and execution providers)
- `export_metrics.json` — per-artifact size and inference latency for every produced format, plus a `pytorch` eager baseline:
  - PyTorch: the loaded checkpoint under `torch.inference_mode()` with the same dummy input, warmup, runs and thread count as the ONNX CPU timing
  - ONNX / ONNX INT8: ORT latency stats (`latency_cpu` with `p50`, `p90`, `p99`, `mean`, `std`, `throughput_ips`; `latency_ms_cpu` remains the p50 for release gates). GPU stats are recorded the same way when CUDA EP is available
  - TensorRT engines: GPU latency via `trtexec --loadEngine` (`latency_ms_gpu`) when TensorRT tooling is present
  - When `benchmark.batch_sizes` lists more than one size, each PyTorch / ONNX entry keeps the first size at the top level and stores the rest under `batches`

Optional `export.output` (default `logits`) picks what a classifier graph outputs. `embeddings` stops it at the penultimate layer (`backbone.avgpool`, 1280-d for EfficientNet-B0) through `torchvision`'s feature extractor, so every format, the PyTorch baseline and the INT8 calibration use the embedder; the ONNX output is named `embeddings`. YOLO configs reject it. `configs/optimize/efficientnet_b0_tiny_imagenet_embedder.yml` is the F5 similarity embedder.

Optional `benchmark:` YAML keys (defaults shown): `warmup: 10`, `runs: 100`, `intra_op_threads: 0` (`0` uses one thread per physical core, set explicitly: ONNX Runtime's own default pins its workers to cores, and the calling thread can end up sharing one), `batch_sizes: [1]`. Production optimize configs set `batch_sizes: [1, 8]`. Sessions always set `graph_optimization_level` to `ORT_ENABLE_ALL`. YOLO ONNX export uses a dynamic batch axis when more than one batch size is requested.

Optional `calibration:` keys `num_samples` (default `512`) and `seed` (default `42`) control the stratified INT8 calibration subset. Classifier calibration loads one image at a time for a static batch-1 graph, or up to 32 images at a time when the ONNX batch axis is dynamic, independently of `export.batch_size`. `manifest.json` records the calibration split, sample count and seed. ONNX Runtime collects calibration activations in chunks sized from the graph's activation shapes so each chunk stays under about 1 GiB; holding all 512 samples at once would need tens of GB. MinMax ranges merge exactly across chunks, while entropy and percentile histograms merge by widening bins, so their scales can differ slightly from a single pass. `scripts/quant_sweep.py --calib-memory-mb` changes the per-chunk budget. YOLO calibrates on the same keys: a seeded random sample of the calibration split, letterboxed like serving.

Optional `quantization:` YAML keys control ORT static INT8 (defaults match the previously hard-coded settings): `format: qdq` (`qdq` or `qoperator`), `activation_type: qint8` (`quint8` or `qint8`), `weight_type: qint8`, `per_channel: false`, `reduce_range: false`, `calibrate_method: minmax` (`minmax`, `entropy` or `percentile`), `nodes_to_exclude: null` and `op_types_to_quantize: null`. The shipped EfficientNet-B0, ResNet-50 and YOLOv8n configs override these with `activation_type: quint8`, `weight_type: qint8`, `per_channel: true`, `reduce_range: true` and `calibrate_method: percentile`. On x86 CPUs without VNNI (AVX2 only), ONNX Runtime multiplies unsigned activations by signed weights with an instruction whose 16-bit sums can saturate, which cost both classifiers most of their top-1; 7-bit weights (`reduce_range`) or unsigned weights avoid it. Percentile calibration clips the activation outliers that MinMax keeps. `make quant-sweep CONFIG=…` measures 30 variants: format (`qdq`, `qoperator`) × integer scheme (`u8s8`, `u8s8rr` with 7-bit weights, `u8u8`, `s8s8`) × per-channel × calibration (`minmax`, `percentile`), less QOperator u8u8 per-channel, whose convolution weights ONNX Runtime stores as int8. It writes `benchmarks/quant_sweep_<config>.md`. The resolved block is written to `manifest.json` and logged as MLflow `quant_*` params. YOLO's FP32 ONNX goes through the same quantizer. When `nodes_to_exclude` is unset, YOLO's decode and detect-head output nodes stay in float, as in Ultralytics' own INT8 export. That export isn't used, because its fixed settings (signed activations, MinMax) ran slower than FP32 on the AVX2 laptop.

After export finishes, the CLI also prints a benchmark summary to the terminal. Latency collection is best-effort: if a runtime is unavailable for a given artifact, size is still recorded without failing the optimize run. Missing CUDA is recorded under `skipped` (`CUDA not available`); `latency_error` is reserved for real timing failures.

TensorRT **system** libraries and `trtexec` are outside uv package management (NVIDIA driver/CUDA/TensorRT install). If engines are requested but TensorRT/CUDA is missing, those formats are **skipped** (ONNX outputs still succeed) and reasons are recorded in `manifest.json`.

### Benchmarks report

After one or more optimize runs, aggregate metrics from MLflow into a comparison report:

```bash
make benchmarks
# Or:
uv run python -m models.benchmarks_report
```

The report reads only MLflow runs tagged `stage=optimize` (via `search_runs_by_stage`), reconstructing size/latency from logged `<stem>__size_mb` / `<stem>__latency_ms_*` / `<stem>__cpu_*` metrics. When multiple optimize runs share the same `export_dir` or model version, the newest run wins. For a model with a `production_ready` version in the catalog, only that version is listed, so rejected challengers don't appear. Optimize still writes `export_metrics.json` next to the engines (and logs it as an MLflow artifact) for local inspection; that file is not used as a report input. Outputs include `run_id` and `model_uri` when available:

- `benchmarks/summary.json` — machine-readable rows plus the environment header
- `benchmarks/comparison.md` — environment header (CPU, VNNI) + Markdown table with pytorch / ONNX rows, a `batch` column, p50/p90/p99/throughput + fastest/smallest highlights, and a **Sources** table with the MLflow run, catalog `model_id`, git commit and wall time behind the numbers
- `benchmarks/comparison.csv` — spreadsheet-friendly export

`make demo` gives its smoke models the `production_ready` alias. If fully trained versions of the same models exist, `make benchmarks` then stops without writing anything and says how to restore the full version.

Embedder exports (`export.output: embeddings`, logged as the `export_output` param) appear as ordinary rows with an `output` column and never receive the classifier's validate top-1. The newest `stage=similarity` run per experiment adds a **Similarity search** section (recall@k and mAP@k for FP32, INT8, and INT8 queries against the FP32 index) to `comparison.md` and a `similarity` list to `summary.json`.

### Similarity search

This job builds an image similarity index from EfficientNet-B0's penultimate layer:

```bash
make similarity CONFIG=configs/similarity/efficientnet_b0_tiny_imagenet.yml \
  MODEL_URI=models:/efficientnet_b0_tiny_imagenet/<version> CARD_DIR=docs/model_cards
# Or:
uv run python -m models.similarity \
  --config configs/similarity/efficientnet_b0_tiny_imagenet.yml \
  --model-uri models:/efficientnet_b0_tiny_imagenet/<version>
```

One run:

1. runs the embedder optimize config named by `optimize_config` (ONNX FP32 + static INT8 graphs that output embeddings; a normal `stage=optimize` run and job row);
2. embeds the `index` split (`train_fit`) and the `query` split (official `val`) with both graphs;
3. builds an exact cosine index (NumPy dot product, brute force) over L2-normalised `float32` embeddings for each precision and scores the queries with class labels as relevance: recall@k (a relevant image in the top k) and mAP@k (AP@k = sum of P@i at relevant ranks / min(k, relevant images));
4. writes `<output_dir>/index/` (the serving artifact: `index.json`, `embeddings.npy`, `labels.npy`, `image_ids.json`, `model_fp32.onnx`, `model_int8.onnx`), `similarity_metrics.json` and `model_card.md` (also to `--card-dir`);
5. logs a `stage=similarity` MLflow run (flat `fp32_*`, `int8_*`, `int8_query_fp32_index_*` metrics and `int8_*_drop`) and a `similarity` `job_runs` row.

Config keys: `experiment` (`name`, `output_dir`), `optimize_config` (must set `export.output: embeddings` and include `onnx` and `onnx_int8`), `index` and `query` (catalog `dataset`, `transforms`, `image_size`, `batch_size`, `num_workers`, optional `max_batches`; both blocks need the same transforms and image size, matching the embedder export, and must be different splits) and `metrics` (`recall_at`, default `[1, 5]`; `map_at`, default `10`). `models.similarity.index.load_similarity_index` loads the index with NumPy and scikit-learn only; the [API guide](docs/api/README.md#similarity-indexes) shows how to serve it. INT8 embeddings lose accuracy on AVX2-only CPUs, like the INT8 classifier, and the metrics report that gap.

### Validate (release gate)

Re-score a registered checkpoint on a locked eval split and apply config gates:

```bash
make validate CONFIG=configs/validate/efficientnet_b0_tiny_imagenet.yml
# Or:
uv run python -m models.validate --config configs/validate/efficientnet_b0_tiny_imagenet.yml \
  --model-uri models:/efficientnet_b0_tiny_imagenet/1
```

Validate always re-infers (never copies train metrics). Optional `artifacts: [pytorch, onnx, …]` also scores exports from the linked optimize run and checks `top1_drop`. On pass it logs `validation_passed=1` and sets the Postgres `production_ready` alias only when that model has a passing evaluation; on failure the CLI exits non-zero and leaves the alias alone. The full configs set each gate from the production model's measured result minus a small margin, with the source run in a comment; `tests/models/test_release_gates.py` checks them against `reports/part1/`.

### A/B test

Compare two registry checkpoints on the same locked eval set:

```bash
make ab_test CONFIG=configs/ab_test/efficientnet_b0_tiny_imagenet.yml
make ab_test CONFIG=configs/ab_test/yolov8n.yml
```

Baseline defaults to catalog `production_ready`, candidate to `challenger` (set the challenger pin first via `model_cli promote --alias challenger` or the API). Classification uses McNemar on per-example top-1 correctness plus a bootstrap CI for macro-F1. Detection uses Ultralytics global `map50_95` for gates/improvement and a **paired bootstrap** of per-image AP@0.5 on the fixed YOLO val split for significance (Ultralytics `val` only exposes unpaired dataset-level mAP). The challenger wins only if quality gates pass, the primary metric improves, and `pvalue < alpha`. Set `promote: true` to move Postgres `production_ready` to the challenger (and clear `challenger`) when that rule passes. A/B promote uses the same passing-evaluation check as validate, so the challenger must already have a passing evaluation row.

### Drift detection

Compare the **current image window** to a locked **embedding reference**. The embedder is configured separately via `embedding_model` (pretrained encoder, `weights_path`, or registry URI) and is **not** tied to classifier `production_ready`. PCA is fit once per embedder (validate tagged with `embedding_model_uri`, or `reference.eval` bootstrap) and only transformed on the current window.

```bash
make drift CONFIG=configs/drift/efficientnet_b0_tiny_imagenet.yml
make drift CONFIG=configs/drift/efficientnet_b0_tiny_imagenet_shifted.yml
make drift CONFIG=configs/drift/efficientnet_b0_tiny_imagenet_semantic.yml
```

Primary checks (PCA space): PSI (`psi_max`), KS (`ks_frac_failed`), and chi-square on soft-cluster assignments. Optional `prediction_model` enables secondary score drift. Any gated trip sets `drift_detected=1` and exits non-zero. Drift never moves registry aliases.

The chi-square check is a two-sample test, because the reference is a finite sample too. The classifier configs fit the reference on about 5,000 images and use `alpha: 0.01`. PCA overfits a small reference (1,280 rows for 1,280 features), so the reference's own projections spread wider than those of new images and KS reports drift that isn't there. On EfficientNet-B0 embeddings of Tiny ImageNet `val`, 1,280 images with `alpha: 0.05` raised an alarm on 54 of 60 resampled windows without drift, even with the two-sample test; the shipped settings raised none. The YOLOv8n config has only 200 images and compares them with themselves, so it shows that the check runs, not that it can detect drift.

Optional `current.shift` corrupts every image in the current window before the val recipe. Keys: `corruption` (`gaussian_blur`, `brightness`, `jpeg`, or `gaussian_noise`), `severity` (1–5), and optional `seed` (default 0). The shifted EfficientNet config applies covariate shift; the semantic config scores CIFAR-100 test images against the Tiny-ImageNet reference. Calibrate the configured thresholds with:

```bash
uv run python scripts/drift_calibration.py \
  --config configs/drift/efficientnet_b0_tiny_imagenet.yml
```

The script resamples K=20 windows from the eval split, reports the false-alarm rate, and records the detection rate for each corruption and severity in `benchmarks/drift_calibration_<model>.md`. With the shipped settings, neither classifier config raised a false alarm in 20 windows, and both detected every corruption from severity 1 ([EfficientNet-B0](benchmarks/drift_calibration_efficientnet_b0_tiny_imagenet.md), [ResNet-50](benchmarks/drift_calibration_resnet50_cifar100.md)). The windows are resampled from the same 10,000 images that supply the reference, so new data may raise alarms slightly more often.

### Performance regression

Compare a **candidate** to **`production_ready`** on quality deltas and optimize latency/size budgets:

```bash
make regression CONFIG=configs/regression/efficientnet_b0_tiny_imagenet.yml
```

Baseline quality comes from the latest passing validate; the candidate is re-scored on the locked eval split. Latency/size come from each side’s optimize run. Any exceeded budget sets `regression_passed=0` and exits non-zero. Regression never moves registry aliases.

## API and Compose stack

Export serving bundles from trained models, then start the stack:

```bash
cp -n .env.example .env         # then set API_KEY in .env
make serving-bundle MODEL=yolov8n_detection   # a name from `make model-list`
make api-up                     # gateway on http://127.0.0.1:8000
curl -s http://127.0.0.1:8000/health
```

The [API guide](docs/api/README.md) has a `curl` example for every endpoint, plus keys, rate limits, errors, batch jobs and model versions.

`docker-compose.yml` runs the whole serving stack. All public traffic goes through the Nginx `gateway`, published on `GATEWAY_PORT` (default 8000); `ml-api`, `worker` and `redis` are reachable only on the internal `backend` network. Postgres keeps its published port (`POSTGRES_PORT`, default 5432) for Part 1 training and host tools.

| Service | Image | Health check | Default limits |
| --- | --- | --- | --- |
| `gateway` | `docker/gateway` | `/nginx-health` (Dockerfile) | 0.25 CPU, 64 MB |
| `ml-api` | `docker/ml-api` | `/health` (Dockerfile) | 1 CPU, 1.5 GB |
| `worker` | `docker/worker`, built on `ml-api` | `celery inspect ping` (Dockerfile) | 1 CPU, 1 GB |
| `redis` | `redis:7.4.10-alpine`, AOF on | `redis-cli ping` | 0.25 CPU, 256 MB |
| `postgres` | `postgres:16` | `pg_isready` | 1 CPU, 512 MB |
| `prometheus` (profile `monitoring`) | `prom/prometheus:v3.5.0` | `/-/ready` | 0.5 CPU, 512 MB |
| `grafana` (profile `monitoring`) | `grafana/grafana:12.4.2`, on `127.0.0.1:3000` | `/api/health` | 0.5 CPU, 384 MB |

Every setting comes from `.env`; `.env.example` lists each one with its default, including the limits. Prometheus and Grafana sit behind the `monitoring` profile so the default stack stays small next to a training run on the 2-core, 7.5 GB laptop. Start them with `COMPOSE_PROFILES=monitoring make api-up` or `docker compose --profile monitoring up -d --wait`.

To try the stack while training uses the Compose Postgres, run it as another project with other host ports, so the training database is not touched: `GATEWAY_PORT=8001 POSTGRES_PORT=5433 docker compose -p ml-dev up -d --build --wait`.

`make api-up` builds the `ml-api` image from `docker/ml-api/Dockerfile` (the root `Dockerfile` links to it). The build uses a BuildKit cache mount for uv, so it needs BuildKit: install the Docker buildx plugin (`docker buildx version` should print a version). Without it the build fails with "the --mount option requires BuildKit". Serving bundles are mounted read-only from `./serving/models` (override with `SERVING_MODELS_HOST_DIR`), and `UVICORN_WORKERS` sets the worker count.

The Celery batch worker has its own image, `docker/worker/Dockerfile`, built on top of the `ml-api` image so both share one dependency install and the same code. `make worker-image` builds `ml-api` and then `worker`; rebuild both after code changes. The worker runs `celery -A api.worker worker` as a non-root user with a `celery inspect ping` health check, reads `REDIS_URL` (or `CELERY_BROKER_URL` / `CELERY_RESULT_BACKEND`), `DATABASE_URL` and the bundles at `SERVING_MODELS_DIR`, and takes extra worker options as arguments (`docker run worker --concurrency=2`). In the Compose stack, the `worker` service builds from the `ml-api` service's image (`additional_contexts`), so `make api-up` rebuilds both together.

`make prod-up` runs `docker-compose.prod.yml` with two API and two worker replicas. The [deployment guide](docs/deployment.md) covers secrets, scaling and backups.

## Make targets

| Command | Description |
|---------|-------------|
| `make download_all_datasets` | Create `datasets/` if needed and download all datasets |
| `make db-up` | Start local Postgres via Docker Compose |
| `make db-down` | Stop local Postgres |
| `make db-init` | Apply Alembic migrations to head (`python -m models.db` / `alembic upgrade head`) |
| `make dataset-seed` | Register CIFAR-100, Tiny-ImageNet, and COCO sample catalog defaults |
| `make dataset-list` | List registered datasets |
| `make model-list` | List registered model records |
| `make model-card ID=...` | Write `outputs/model_cards/<name>.md` (`OUT=docs/model_cards` publishes it; `SHIPPED=1` writes starters without metrics) |
| `make run-list` | List catalog training runs |
| `make job-list` | List catalog optimize/validate/A-B/drift/regression/similarity runs |
| `make api-up` | Build/start the Compose stack: `gateway` on port 8000, `ml-api`, `worker`, `redis`, `postgres` (waits until healthy; `COMPOSE_PROFILES=monitoring` adds Prometheus + Grafana) |
| `make api-down` | Stop the Compose stack except Postgres |
| `make openapi` | Write `docs/api/openapi.json` from the FastAPI app |
| `make postman` | Refresh `openapi.json`, then write `docs/api/postman_collection.json` from it |
| `make prod-up` / `make prod-down` | Start or stop the production stack with replicas |
| `make api-dev` | Run catalog API on the host (`uvicorn` on port 8000) |
| `make tests` | Run the unit pytest suite with coverage for `models` and `api` |
| `make test-unit` | Same unit suite as `make tests` |
| `make test-integration` | Run `pytest -m integration` against real Postgres and Redis, with the env from `.env` |
| `make test-e2e` | Run `tests/e2e` (`-m e2e`) |
| `make test-performance` | Run `tests/performance` (`-m performance`) |
| `make load-test` | Locust load test, headless, per cache phase (`LOAD_USERS`, `LOAD_DURATION`, `LOAD_CONTAINER`); results in `benchmarks/load/` |
| `make profile-memory` | Memory per serving model while bundles load (RSS and `tracemalloc`) |
| `make profile-memory-serve` | API memory under load with `tracemalloc` (`make profile-memory-native` runs it under memray) |
| `make ci` | Targeted CI suite (strict YAML contracts, shipped configs, transform golden, train smoke) |
| `make train CONFIG=...` | Train from a YAML config (see Training) |
| `make reproduce RUN_ID=...` | Retrain from a catalog `training_run`; compare metrics (CPU atol/rtol) |
| `make optimize CONFIG=...` | Export/quantize + per-artifact latency metrics |
| `make benchmarks` | Aggregate MLflow optimize metrics (and similarity retrieval metrics) into `benchmarks/` |
| `make validate CONFIG=...` | Release-gate validate; set `production_ready` on pass |
| `make ab_test CONFIG=...` | Offline A/B (`production_ready` vs `challenger`); optional promote |
| `make drift CONFIG=...` | Drift vs passing validate reference (PSI / KS / chi-square) |
| `make regression CONFIG=...` | Quality + latency/size budgets vs `production_ready` |
| `make quant-sweep CONFIG=...` | Measure 30 INT8 variants of one model and write `benchmarks/quant_sweep_<config>.md` |
| `make serving-bundle MODEL=...` | Export the ONNX files and metadata that the API loads (`VERSION=` optional) |
| `make similarity CONFIG=...` | Build the image similarity index and report recall@k / mAP@10 for FP32 and INT8 embeddings (`MODEL_URI=`, `CARD_DIR=` optional; see Similarity search) |
| `make part1 MODEL=...` | End-to-end Part 1: db-up → seed → train → optimize → validate → drift → challenger A/B + regression. Summaries stay under `models/artifacts/`. `DRY_RUN=1` prints the command chain. `SMOKE=1` uses `*_smoke.yml`. |
| `make part1-report MODEL=...` | Copy validate / A/B / drift / regression summaries into `reports/part1/<model>/`, each with its machine, MLflow run, git commit, wall time and model ids (`SMOKE=1` copies the smoke run's into `reports/part1/smoke/<model>/`) |
| `make demo` | Download smoke datasets, start the catalog, run Part 1 smoke configs for all three models, and write `reports/part1/smoke/`. `DRY_RUN=1` prints the chain. |
| `make requirements` | Write `requirements.txt` from `uv.lock` (`make check-requirements` fails if it is stale) |
| `make format` | Format code with ruff |
| `make lint` | Run ruff + docstring coverage checks |
| `make docstrings` | Check docstring coverage (interrogate) |
| `make check-all` | Run format, lint, docstrings, and tests |

## Running tests

After `uv sync`, from the repository root:

```bash
make tests
```

This runs `coverage run -m pytest` under `tests/`, then prints a terminal coverage report for `models` and `api`. Prefer this over `pytest --cov` with the current Torch stack (pytest-cov can abort during tracer startup). `make test-unit` is the same suite.

The default pytest run (and `make tests`) skips the `integration`, `e2e`, and `performance` markers. Existing tests stay in `tests/models`, `tests/api`, and `tests/scripts`. Later layers live in their own folders and run with:

```bash
make test-integration
make test-e2e
make test-performance
```

| Layer | Folder | Marker | Command |
|-------|--------|--------|---------|
| Unit | `tests/models`, `tests/api`, `tests/scripts`, and other tests outside the folders below | *(none)* | `make test-unit` / `make tests` / default `pytest` |
| Integration | `tests/integration` | `integration` | `make test-integration` |
| End-to-end | `tests/e2e` | `e2e` | `make test-e2e` |
| Performance | `tests/performance` | `performance` | `make test-performance` |

The performance layer holds the load-test tooling: `tests/performance/locustfile.py` (run by `make load-test`) and a smoke run of it against tiny ONNX bundles: one user sends a fixed classify, detect and batch sequence over every model twice (`LOAD_SEQUENTIAL=1`), so its coverage and cache-hit checks are exact. The report, with the exact commands for a full run, is [`benchmarks/api_load_test.md`](benchmarks/api_load_test.md).

Shared fixtures in `tests/conftest.py` provide a SQLite catalog (`catalog_db`), a fakeredis client (`fake_redis`), and a Postgres fixture (`postgres_db`) that creates a throwaway database, runs Alembic migrations, and drops it afterwards. `postgres_db` skips when no Postgres server is configured (`DATABASE_ENABLED=false`, a non-Postgres URL, or an unreachable server), so the default CI job stays green without Postgres. If a server is reachable but rejects the session (bad credentials or a missing catalog database), the fixture fails instead of skipping. The `redis_url` fixture does the same for Redis: it reads `REDIS_URL` (default `redis://localhost:6379/0`, as in the API), skips when the server is unreachable, and fails on bad credentials. Redis is not throwaway, so integration tests never flush it; they use their own API key, images and Celery queue, and delete the keys they create.

The integration tests in `tests/integration` start the app against a migrated throwaway Postgres database, a real Redis and the tiny ONNX bundles from `tests/api/bundle_fixtures.py`. They check that each request writes a prediction row, that Alembic migrations run down to base and back up, that rate-limit windows and cache entries land in Redis, that bundles load from disk, and that a queued batch job runs in a real `celery -A api.worker worker` process. `make test-integration` loads `.env` (variables already set in the shell win), so with the Compose Postgres and a local Redis running:

```bash
make db-up
redis-server --daemonize yes   # or any Redis at REDIS_URL
make test-integration
```

The end-to-end tests in `tests/e2e` build and start the whole Compose stack (`docker-compose.yml` with the `monitoring` profile) with the tiny bundles, then call it through the gateway as a client would: classify, detect, a queued batch job finished by the worker container, 401 without a key, 429 once the `free` tier's limit (set low for the run) is passed, `/api/v1/metrics` blocked with 403, and Prometheus showing the `ml-api` target as up (read through Grafana's datasource proxy). The run is isolated from a stack you already have, such as the Postgres that Part 1 training uses: it has its own Compose project name (`ml-e2e`, or `E2E_COMPOSE_PROJECT`), free host ports, and its own env file instead of `.env`, and it removes its containers and volumes (`down --volumes`) at the end, even when a test fails. It needs Docker with the Compose plugin and skips when Docker is not available:

```bash
make test-e2e
```

GitHub Actions runs `make tests` as its own job ("Full test suite + coverage") on every PR, with the 90% gate enforced, and uploads `coverage.xml` and `htmlcov/` as the `coverage-report` artifact. To write those files locally after `make tests`, run `make coverage-files`. CI has no `datasets/`, so tests that need downloaded data are skipped there.

For a faster check of the [job rules](docs/lineage.md#rules-every-job-follows) (what GitHub Actions runs after `make lint`):

```bash
make ci
```

That suite loads every shipped job YAML under `configs/`, asserts unknown keys fail, checks transform golden hashes, and runs the CPU train smoke. A deliberately unknown YAML key or a silent transform-recipe edit fails CI.

## Development notes

- Prefer `uv run <command>` (or activate `.venv`) so the project environment is used.
- Commit `uv.lock`; do not commit `datasets/`, `.venv/`, or model weight files (see `.gitignore`).
- `models/artifacts/` is gitignored (checkpoints, ONNX, TensorRT engines). Re-run `make optimize` locally to regenerate export metrics, then `make benchmarks`.
- `benchmarks/summary.json`, `comparison.md`, and `comparison.csv` are small text reports and are fine to commit if you want the comparison checked in.
