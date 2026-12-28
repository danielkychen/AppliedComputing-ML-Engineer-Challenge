# Part 1 remediation plan — ML Engineer Challenge

Written 2026-12-18. This file is the brief that Cursor agents read; PR status is tracked outside the repo, so agents never edit this file unless a PR says to.

## Context and scope

Part 1 has every feature in place, but its evidence is weak:

- The benchmark report is wrong and out of date.
- INT8 is slower than FP32 on every model.
- No trained-model metrics reach the model cards.

This plan fixes that in small, independent PRs, with the cheapest correctness fixes first.

- **Repo:** `AppliedComputing-ML-Engineer-Challenge`, planned against `main` at `965b7dc`. The lint fix and coverage tests (#38, `7ad3f19`) have since landed.
- **Scope:** Part 1 of the challenge: model development, optimisation and validation. Parts 2–4 (API, testing pyramid, containers) are out of scope except where a Part 1 fix touches them.
- **Constraint:** CPU only. TensorRT engines and GPU training recipes stay out of scope. The existing path that skips TensorRT with a reason is kept.
- **Goal:** a reviewer can read real, reproducible numbers for all three models: accuracy, latency, size and the INT8 delta. They can also see the validation, A/B, drift and regression tools produce a result.

Each finding this plan addresses, with its evidence and the PR that fixes it:

| Finding | Evidence | Fixed by |
| --- | --- | --- |
| FP32 ONNX external weights (`model.onnx.data`) are left out of size, file hashing and MLflow upload | `models/optimization/formats.py` `file_size_mb`; ResNet-50 reported as 0.25 MB, real size ~90.6 MB | A1 |
| Benchmarks come from ImageNet-pretrained weights, dated Dec 7 | `export/manifest.json` `source_checkpoint: pretrained:<variant>` | E1, E3 |
| INT8 is slower than FP32 (EfficientNet-B0 42 vs 13 ms, ResNet-50 63 vs 54 ms, YOLOv8n 144 vs 85 ms) | `models/optimization/ort_quantize.py`: QDQ, QInt8 activations, MinMax, per-tensor, 50 images | B1–B4 |
| LR schedule does nothing in the shipped EfficientNet run | 1 epoch, `warmup_epochs: 0`, scheduler steps once per epoch | C2 |
| Mixed precision is silently off on CPU | `classifier_trainer.py`: `use_amp` requires CUDA | C3 |
| One split does model selection, release gate, A/B and calibration | Tiny-ImageNet `val`, CIFAR-100 `test` | C1 |
| Augmentation uses stock transforms only | `configs/transforms/*.yml` | C4, C5 |
| ResNet-50 has no validate / A/B / drift / regression configs | `configs/` | D1 |
| Drift demo can never fire | reference and current windows are the same split | D2 |
| Model cards have no metrics | `docs/model_cards/*.md` | E4 |

## PR sequence

The plan has 28 PRs in six phases. 14 of them have no dependencies and can start in any order. The critical path is A1 → B4 → E3 → E4: the committed results need correct sizes, tuned INT8 and trained models.

Sizes:

- **S:** fewer than ~150 changed lines in one area.
- **M:** touches two or three modules, or needs a long CPU run.

Phases A–D and PRs E1–E2 can run in parallel. Nothing is published until E3 has run all three models with the fixes in place.

| PR | Title | Size | Depends on |
| --- | --- | --- | --- |
| A1 | Include ONNX external data in size, hashing and MLflow upload | S | — |
| A2 | Latency percentiles, throughput and environment metadata | S | — |
| A3 | PyTorch eager baseline and batch-size sweep | M | A2 |
| B1 | Configurable ORT quantization settings | S | — |
| B2 | Larger calibration sample drawn from train | S | B1 |
| B3 | Dynamic INT8 as a comparison format | S | B1 |
| B4 | Quantization sweep and tuned defaults | M | A1, A2, B1–B3 |
| B5 | Score YOLO ONNX and INT8 exports in validate | S | — |
| C1 | Held-out selection split carved from train | M | — |
| C2 | Per-step LR schedule with step-based warmup | S | — |
| C3 | Mixed precision on CPU (bfloat16 autocast) | S | — |
| C4 | MixUp / CutMix and label smoothing | M | — |
| C5 | Recipe v2, custom transforms and augmentation preview | M | — |
| C6 | CPU-feasible fine-tune configs | S | C1–C5 |
| C7 | Training configs sized from the timing run | S | C6 |
| D1 | ResNet-50 and YOLO job configs | S | — |
| D2 | Drift scenarios that fire, with a false-alarm rate | M | — |
| D3 | Release gates set from measured baselines | S | E3 |
| E1 | `make part1` end-to-end target per model | M | — |
| E2 | Accuracy and INT8 delta in the benchmark report | S | A1, A2 |
| E3 | Run the CPU pipeline and commit results | M | B4, C7, D1, D2, E1, E2 |
| E4 | Model cards with real metrics | S | E3 |
| E5 | Part 1 technical write-up | S | E3 |
| E6 | README restructured around Part 1 | S | E5 |
| F1 | Remove template leftovers and placeholders | S | — |
| F2 | CPU-only PyTorch wheels | S | — |
| F3 | Full test suite with coverage in CI | S | F2 |
| F4 | `make demo` quick path | M | E1 |
| F5 | Image similarity search model | M | C1 |

### Lanes for parallel agents

Run at most one agent per lane at a time. Within a lane, start the next PR only after the previous one has merged.

| Lane | PRs, in order |
| --- | --- |
| Optimize | A1 → A2 → B1 → B2 → B3 → A3 → E2 |
| Training | C1 → C2 → C3 → C4 (C5 can run beside them) |
| Validation | B5 → D1 → D2 |
| Infrastructure | F1 → E1 → F4 |

Do F2 and F3 first, before any lanes start.

Some PRs need a person to run them:

- **B4:** an agent writes the sweep script; the human runs it and picks the defaults.
- **C6:** an agent adds timing and the configs; the human runs the timing config and sets the EfficientNet epochs.
- **E3:** the human runs the pipeline with no agents running.

The [human checklist](#human-checklist) at the end lists every manual step in order.

After E3, run D3, E4, E5 and E6.

## Phase A — Benchmark correctness

Phase A makes the numbers trustworthy before anything is re-run. All three PRs change code only and can be tested without datasets.

### A1 · Include ONNX external data in size, hashing and MLflow upload

**Why:** The FP32 exporter writes the weights to `model.onnx.data`, but today three things skip that file:

- the `size_mb` figure;
- the `files` catalog, because `.data` is not in `_EXPORT_SUFFIXES`;
- the MLflow upload, because `pipeline.py` keeps only `.onnx` and `.engine` files.

So the FP32 lineage points at a graph whose weights were never checked.

**Change:**

- `models/optimization/formats.py`: add `onnx_artifact_files(path) -> list[Path]`. It returns the `.onnx` file plus every external-data location the model names; read these with `onnx.load(path, load_external_data=False)`. Add `artifact_size_mb(path)`, which sums those files. Keep `file_size_mb` for non-ONNX files.
- `models/optimization/benchmark.py` (lines ~263, ~305): use `artifact_size_mb`.
- `models/job_lineage.py`: classify the external-data files that belong to an `.onnx` as `export`.
- `models/optimization/pipeline.py` (~171): upload those files together with their `.onnx`.

**Tests:** export a tiny model with `save_as_external_data=True` into `tmp_path`. Assert that the size counts both files, both are catalogued and both are logged. Extend `tests/models/test_optimize_benchmark.py` and the job-lineage tests.

**Done when:** a fresh optimize run of ResNet-50 reports ~90.6 MB for FP32 and ~22.9 MB for INT8, and `make job-list` shows the `.data` file hashed.

### A2 · Latency percentiles, throughput and environment metadata

**Why:** the report gives only the median of 20 runs on random input and doesn't record the machine. INT8 results depend heavily on the CPU's instruction set.

**Change:**

- `benchmark.py`: return a stats dict (`p50`, `p90`, `p99`, `mean`, `std`, `throughput_ips`) instead of one float. Default to 10 warmup and 100 timed runs. Make these configurable in a new `benchmark:` block in the optimize YAML (`warmup`, `runs`, `intra_op_threads`).
- Set `SessionOptions.intra_op_num_threads` and `graph_optimization_level = ORT_ENABLE_ALL` explicitly.
- Write an `environment` block to `manifest.json` and to the MLflow params, containing:
  - CPU model and physical core count;
  - AVX2, AVX-512 and VNNI flags, from `/proc/cpuinfo` or `py-cpuinfo`;
  - ORT version and execution providers.
- Record "CUDA not available" under `skipped` instead of `latency_error`, so `latency_error` always means a real failure.
- `models/optimization/report.py`: add the new columns and an environment header to `comparison.md`.

**Tests:**

- Stats on a fake session with fixed timings.
- The config rejects unknown `benchmark:` keys.
- The report renders the new columns.

**Done when:** `export_metrics.json` carries p50, p90, p99 and throughput for each artifact, and the report header names the CPU and whether it supports VNNI.

### A3 · PyTorch eager baseline and batch-size sweep

**Why:** without the source model's latency, the gain from ONNX can't be stated, and measuring only batch 1 hides how throughput changes with batch size.

**Change:**

- Add a `pytorch` row: time the loaded checkpoint under `torch.inference_mode()` with the same input, threads and stats as A2.
- Add `benchmark.batch_sizes: [1, 8]` (default `[1]`). When more than one size is requested, export with a dynamic batch axis or loop over static exports.
- Give each report row a `batch` column.

**Tests:** baseline timing works on a tiny module, and the sweep produces one row per batch size.

**Done when:** `comparison.md` shows PyTorch, ONNX FP32 and ONNX INT8 side by side at batch 1 and 8 for each model.

## Phase B — INT8 quantization

Phase B turns INT8 from an artifact that is slower into a measured trade-off.

The current classifier setting is:

- QDQ format;
- signed INT8 activations;
- MinMax calibration;
- per-tensor weights;
- 50 calibration images.

On x86 CPUs, ONNX Runtime's fast path is usually unsigned activations with signed per-channel weights, and that path needs VNNI to beat FP32.

### B1 · Configurable ORT quantization settings

**Why:** every setting is hard-coded in `models/optimization/ort_quantize.py`, so no alternative can be tried without editing code.

**Change:**

- Add a new strict `quantization:` block to the optimize YAML, parsed in `models/optimization/config.py`, with these keys:
  - `format`: `qdq` or `qoperator`;
  - `activation_type`: `quint8` or `qint8`;
  - `weight_type`, `per_channel` and `reduce_range`;
  - `calibrate_method`: `minmax`, `entropy` or `percentile`;
  - `nodes_to_exclude` and `op_types_to_quantize`.
- Make the defaults equal today's values, so this PR changes no output.
- Log the resolved block as MLflow params and in `manifest.json`.

**Tests:** unknown keys fail. With the defaults, `quantize_static` gets today's arguments: mock it and assert on the call.

**Done when:** the three shipped optimize configs load unchanged and `make ci` passes.

### B2 · Larger calibration sample drawn from train

**Why:** 50 single images from the eval split is a small calibration set, and it leaks the eval data into calibration.

**Change:**

- Add `calibration.num_samples` (default 512) and `calibration.seed`. Sample a class-stratified subset of the **train** split, or of the C1 holdout once it exists.
- Batch the reader independently of the static export batch: feed one image at a time to a batch-1 graph, or N at a time to a graph with a dynamic batch axis.
- Update the three shipped optimize configs to `split: train`.

**Tests:** for a given seed the sampler is deterministic and stratified, and it never touches the eval split.

**Done when:** `manifest.json` records the calibration split, sample count and seed.

### B3 · Dynamic INT8 as a comparison format

**Why:** dynamic quantization needs no calibration and is a common CPU baseline. It shows whether static INT8 is worth its setup.

**Change:** add the format `onnx_int8_dynamic` (`quantize_dynamic`, weights only) to `formats.py` and the classifier exporter. Benchmark and catalog it like the other formats.

**Tests:** the config accepts the format, and a tiny model quantizes and runs.

**Done when:** the report has an `onnx_int8_dynamic` row for each classifier.

### B4 · Quantization sweep and tuned defaults

**Why:** the right setting depends on this CPU, so pick it from measurements rather than guesses.

**Change:**

- Add `scripts/quant_sweep.py`, run as `make quant-sweep CONFIG=…`. For one optimize config it runs a small grid of format × integer scheme (activation type, weight type and `reduce_range`) × per-channel × calibration method. For each variant it records p50 latency (from A2) and top-1 on 1,000 eval images.
- Write `benchmarks/quant_sweep_<model>.md`.
- Make the winning settings the defaults in the shipped classifier configs.
- Set the classifier `max_top1_drop` gates in `configs/validate/efficientnet_b0_tiny_imagenet.yml` and `configs/validate/resnet50_cifar100.yml` from the sweep's best fast setting plus a margin, with a comment citing the sweep table. At 0.05, validate fails on INT8 and `make part1` (E3) stops at that step. D3 replaces these interim values with ones measured in E3.
- YOLO: check what Ultralytics' `int8=True` ONNX export actually does. If it is not static INT8:
  - quantize the FP32 YOLO ONNX through the same ORT path;
  - exclude the detect head's final Concat and Sigmoid nodes via `nodes_to_exclude`.

**Tests:** the sweep runs end to end on a tiny model and fake loader in under 30 s.

**Done when:** each model's INT8 is faster than FP32 within a small accuracy loss:

- classifiers: under 1 point of top-1;
- YOLO: under 0.02 mAP50-95.

**Or**, if that isn't possible on this machine, the sweep table plus the CPU flags from A2 explain why.

**Decision (Dec 21):** accept the classifier INT8 gap rather than keep layers in float. On the i7-7500U (AVX2, no VNNI) the best fast settings lose about 9 points of top-1 on ResNet-50 (0.525 vs 0.616) and about 21 on EfficientNet-B0 (0.281 vs 0.494). D3, E4 and E5 report and explain this instead of hiding it.

**Results (Dec 21 sweeps, `benchmarks/quant_sweep_*.md`):** all three models ship the same settings, `qdq_u8s8rr_pc1_percentile`. The sweep's single p50 readings are noisy on this laptop, so the leading variants were timed again on Dec 23, idle, in four interleaved rounds. The table gives the median round.

| Model | FP32 p50 | INT8 p50 | INT8 loss | Meets the B4 limit? |
| --- | --- | --- | --- | --- |
| EfficientNet-B0 | 15.1 ms (best 12.0) | 14.4 ms (best 13.3) | 0.213 top-1 | No: no clear speed-up, and the gap was accepted |
| ResNet-50 | 75.1 ms (best 54.8) | 33.4 ms (best 33.3) | 0.091 top-1 | Faster; the gap was accepted |
| YOLOv8n | 108.1 ms (best 84.5) | 87.7 ms (best 85.4) | 0.009 mAP50-95 | Yes; checked again through the pipeline below |

The wide gaps between median and best came from thread placement, not only noise (found Dec 25). With `intra_op_threads: 0`, ONNX Runtime pinned its worker to one core, and runs where the calling thread shared that core were up to 1.8x slower. The benchmark now sets the thread count explicitly. The best rounds above are the fair comparison. At batch 1 on this CPU, INT8 is about 1.5x faster than FP32 for ResNet-50, no faster for YOLOv8n and about 10% slower for EfficientNet-B0. E3 re-times all three models before publishing.

QOperator with the same settings timed the same as QDQ. Ultralytics' `int8=True` is static INT8, but with signed activations and MinMax: 139.2 ms and a loss of 0.025 mAP50-95 for YOLOv8n. The YOLO export therefore quantizes its FP32 ONNX through `quantize_onnx_static` instead. Run end to end on the Dec 20 checkpoint with 512 calibration images (Dec 23), that export gives:

| YOLOv8n export | p50, batch 1 | p50, batch 8 | mAP50-95 (200 `val` images) |
| --- | --- | --- | --- |
| FP32 | 90.5 ms | 1,055 ms | 0.412 |
| INT8 | 76.0 ms | 700 ms | 0.410 |

### B5 · Score YOLO ONNX and INT8 exports in validate

**Why:** `configs/validate/yolov8n.yml` scores only `pytorch`, so the accuracy that detection INT8 loses is never measured. Its `output_dir` also says `yolov8n/` where every other YOLO job says `yolov8n_detection/`.

**Change:** set `artifacts: [pytorch, onnx, onnx_int8]`, enable `max_map50_95_drop` and fix `output_dir`. If `evaluate_onnx_detector` cannot read the exports from the linked optimize run, connect it the same way classifiers do.

**Tests:** extend `tests/models/test_validate_detect_exports.py` to cover the INT8 artifact and the drop gate.

**Done when:** a YOLO validate run logs mAP50-95 for all three artifacts and fails when the INT8 drop exceeds the gate.

## Phase C — Training recipe

Phase C makes the required training techniques take effect in a CPU run:

- mixed precision;
- gradient clipping;
- LR scheduling;
- custom augmentation.

It also stops model selection from reusing the evaluation split. C1–C5 are independent; C6 switches the shipped configs over once they land.

### C1 · Held-out selection split carved from train

**Why:** Tiny-ImageNet `val` (and CIFAR-100 `test`) currently does four jobs:

- picks the best checkpoint;
- gates the release;
- decides the A/B test;
- calibrates INT8.

So the reported accuracy is optimistic.

**Change:**

- `models/data/datasets.py`: support the splits `train_fit` and `holdout`. They come from `train` through a class-stratified split with a fixed seed. The default is 10%: 10,000 Tiny-ImageNet and 5,000 CIFAR-100 images.
- Train config: add `data.selection: {fraction: 0.1, seed: 42}`. Train on `train_fit`; do early stopping and keep `best.pt` on `holdout`.
- Hash the holdout index list into `resolved_config` and the `training_runs` row, so reproduce gets the same split.
- Validate, A/B, drift and regression keep the official `val` / `test` split, which no training step now sees.

**Tests:**

- The split is disjoint, stratified and stable for a given seed.
- The train config rejects `val_dataset.split: val` together with `selection`.
- Reproduce restores the same indices.

**Done when:** no shipped config uses the official eval split for selecting a model during training.

### C2 · Per-step LR schedule with step-based warmup

**Why:** `step_scheduler` runs once per epoch. So a one-epoch cosine run trains at a constant LR, and `warmup_epochs` cannot express less than one epoch.

**Change:**

- Add `scheduler.interval: step | epoch`, defaulting to `step` for `cosine`. Add `warmup_steps`, or allow a fractional `warmup_epochs`, converted to steps from `len(train_loader)`.
- In `models/training/classifier_trainer.py`, step per-step schedulers after `optimizer.step()`. `plateau` stays per epoch.
- Log the LR to MLflow every `log_every_n_steps`.

**Tests:** in `tests/models/test_train_hparams.py`, assert that over a fake one-epoch run the LR rises during warmup and then decays to `eta_min`.

**Done when:** the logged LR curve of a one-epoch run clearly shows warmup followed by cosine decay.

### C3 · Mixed precision on CPU (bfloat16 autocast)

**Why:** `use_amp` requires CUDA, so on this machine mixed precision is silently off and the requirement is never exercised.

**Change:**

- Use `torch.autocast(device.type, dtype=…)` on CPU as well as CUDA.
- On CPU, `float16` becomes a config error that names `bfloat16` as the alternative. `GradScaler` stays limited to CUDA with float16.
- Record `amp_effective` and `amp_dtype_effective` in `metrics.json`, the MLflow params and the model card.

**Tests:**

- A tiny CPU run under bf16 autocast produces bf16 activations inside the forward pass and a finite loss.
- Requesting float16 on CPU fails at config load.

**Done when:** the training log line reads `amp=True dtype=bfloat16` on CPU.

**Later finding:** this CPU has no native bf16 support, so C7 turns mixed precision off in the production configs. The smoke configs keep it on.

### C4 · MixUp / CutMix and label smoothing

**Why:** all augmentation is stock per-image transforms. Mixing images within a batch is the usual custom pipeline step for fine-tuning, and it pairs with label smoothing.

**Change:**

- `models/data/mixing.py`: batch MixUp and CutMix, or `torchvision.transforms.v2.MixUp` / `CutMix`. Configure with `train.mixing: {mixup_alpha, cutmix_alpha, prob, switch_prob}`.
- Pass `train.label_smoothing` to `CrossEntropyLoss`, and use a soft-target loss when mixing is on.
- When mixing is on, compute train accuracy against the dominant label and mark it as approximate.

**Tests:** targets sum to 1, mixing is seeded, and `prob: 0` leaves batches byte-identical.

**Done when:** a smoke run with mixing on trains, and the config and MLflow params show the settings.

### C5 · Recipe v2, custom transforms and augmentation preview

**Why:** `RandomResizedCrop(scale=0.08–1.0)` on 64-pixel images upscaled to 224 often keeps only a few source pixels. Also, the recipe system cannot use transforms the project defines itself.

**Change:**

- Add `models/data/custom_transforms.py` and a registry that `build_compose_from_steps` checks before Albumentations. Include one real custom transform: AugMix, which Albumentations lacks.
- Add `configs/transforms/imagenet_classify_v2.yml` (`imagenet_classify@2`): crop scale 0.35–1.0, AugMix and light ColorJitter. Add `cifar100_classify@2` the same way.
- `scripts/preview_augmentations.py --recipe imagenet_classify@2` writes a 4×4 grid to `docs/images/`.
- Add golden tensor hashes for both v2 recipes in `tests/models/test_transform_golden.py`.

**Tests:**

- The registry resolves custom names and rejects unknown ones.
- AugMix output has the right shape and value range.
- The golden hashes match.

**Done when:** the v2 recipes load by pin, and the preview grid is committed and linked from the README.

### C6 · CPU-feasible fine-tune configs

**Why:** the shipped EfficientNet run is 1 epoch with the backbone frozen, so it says little about fine-tuning. YOLO is also 1 epoch.

**Change:**

- Record training speed and time. The classifier trainer prints the wall time and train images per second for each epoch, plus the run's total wall time, and writes them to `metrics.json` and MLflow. YOLO reports the total wall time Ultralytics records, in the same places.
- EfficientNet:
  - unfreeze the last 2 feature blocks (`freeze.except_last_n: 2`);
  - use recipe `@2`, with mixing and label smoothing 0.1;
  - bf16, gradient clipping at 1.0;
  - per-step cosine with about 0.5 epoch of warmup;
  - select on `holdout`;
  - set the number of epochs from the timing run (below).
- ResNet-50: keep head-only (the card already says so), and switch to the holdout split and per-step schedule. Changed Dec 25: E3's A/B test showed that unfreezing the last 2 blocks is much better, so that is now the production recipe (see E3).
- YOLOv8n: 10–20 epochs on the COCO sample.
- Keep a `*_smoke.yml` per model for CI and `make demo`.
- Add `configs/train/efficientnet_b0_tiny_imagenet_timing.yml`: the production config with `max_samples: 2000`, `epochs: 1` and its own `output_dir`.
- Keep the A/B test meaningful. `write_challenger_train_config` in `models/part1.py` builds the classifier challenger by unfreezing the last 2 blocks, which the new EfficientNet production config already does. Make the challenger flip the freeze instead:
  - head-only production gets a challenger with the last 2 blocks unfrozen (ResNet-50);
  - partly unfrozen production gets a head-only challenger (EfficientNet).

  E3's A/B test then still compares head-only training with partial unfreezing, as E1 intends. Since Dec 25 both production configs are partly unfrozen, so both get a head-only challenger; the smoke configs stay head-only.

**Sizing the run (human):**

1. With no agents running, run `make train CONFIG=configs/train/efficientnet_b0_tiny_imagenet_timing.yml ALLOW_DIRTY=1` and note the train images per second.
2. Epochs = target hours × 3,600 × images per second ÷ 90,000 (the Tiny ImageNet `train_fit` images).
3. Aim for 2.5 to 3 hours per training run, so that each model's three runs (one for the B4 sweep, then production and challenger in E3) fit in about one night.

**Tests:** `tests/models/test_shipped_configs.py` covers the new files automatically. Add tests for the timing fields in `metrics.json` and for the challenger's freeze flip.

**Done when:** the timing run reports images per second, the EfficientNet epochs come from it, and the smoke configs train in CI. The full-length runs behind the published results happen in E3, which records their wall time.

### C7 · Training configs sized from the timing run

**Why:** the C6 timing run measured 3.97 train images per second, or about 6.3 hours per EfficientNet epoch. The i7-7500U has AVX2 but no AVX512-BF16 or AMX, so it emulates bf16.

Short tests on synthetic images (224 px, batch 16, 2 threads):

| Model | bf16 | FP32 |
| --- | --- | --- |
| EfficientNet-B0, last 2 blocks and head | 4.0 images/s | 22.9 images/s |
| ResNet-50, head only | did not finish in 50 s | 8.4 images/s |

**Change:**

- Set `mixed_precision.enabled: false` in both production classifier configs and the timing config. The smoke configs keep bf16 on, so CI still covers it. YOLO is unaffected, because Ultralytics turns AMP off on CPU.
- EfficientNet: 2 epochs, about 2.5 hours per run.
- ResNet-50: 2 epochs instead of 20, with `warmup_epochs: 0.2`, about 3 hours per run. 20 epochs would take about 30 hours.

**Tests:** the shipped-config tests check the new values, and that the timing config uses the same precision as production.

**Done when:** a second timing run confirms the speed-up.

## Phase D — Validation coverage and evidence

Phase D gives every model the same validation, A/B, drift and regression coverage, and shows that the drift detector can fire. The statistics code already exists, so these PRs are mostly configs and scenarios.

### D1 · ResNet-50 and YOLO job configs

**Why:** EfficientNet has all four job configs. ResNet-50 has none, and YOLO has no drift or regression config.

**Change:**

- Add four ResNet-50 configs that mirror the EfficientNet files:
  - `configs/validate/resnet50_cifar100.yml`
  - `configs/ab_test/resnet50_cifar100.yml`
  - `configs/drift/resnet50_cifar100.yml`
  - `configs/regression/resnet50_cifar100.yml`

  Use the CIFAR-100 dataset id, the `cifar100_classify` recipe and `artifacts: [pytorch, onnx, onnx_int8]`.
- Add `configs/regression/yolov8n.yml`; the regression config already has a detection path.
- Add `configs/drift/yolov8n.yml`, using the pretrained image embedder on COCO sample images. If drift cannot read a `format=yolo` dataset, add an images-only loader for it in the same PR.

**Tests:** `tests/models/test_shipped_configs.py` loads every new file under the strict parsers.

**Done when:** each of the three models has validate, A/B, drift and regression configs.

### D2 · Drift scenarios that fire, with a false-alarm rate

**Why:** the shipped drift config compares Tiny-ImageNet `val` with itself, so it can only ever pass. A detector that is never shown to trip hasn't been tested.

**Change:**

- Add a `current.shift:` block, or a corruption transform recipe. It applies Gaussian blur, brightness changes, JPEG artifacts or noise, at severities 1–5, to the current window.
- Add `configs/drift/efficientnet_b0_tiny_imagenet_shifted.yml` for covariate shift. Add one semantic-shift config: CIFAR-100 images against the Tiny-ImageNet reference.
- Add `scripts/drift_calibration.py`. It runs K = 20 windows from the same distribution, resampled from the eval split, and reports:
  - the false-alarm rate at the configured thresholds;
  - the detection rate for each corruption and severity.
- Write `benchmarks/drift_calibration_<model>.md`.

**Tests:** on synthetic embeddings, a mean shift trips PSI and KS while a resample does not. The shift block is parsed strictly.

**Done when:** the report shows a false-alarm rate of at most 5% on windows from the same distribution, and the severity at which each corruption is detected.

**Correction (Dec 25):** E3's drift step raised alarms on ordinary `val` images. Three changes fix it before step 7 publishes the false-alarm rate: the cluster chi-square is a two-sample test instead of goodness of fit, the classifier configs fit the reference on 5,000 images instead of 1,280, and `alpha` drops from 0.05 to 0.01.

### D3 · Release gates set from measured baselines

**Why:** gates such as `min_top1: 0.20` and `min_map50_95: 0.05` are placeholders that almost any checkpoint passes.

**Change:** after E3, set each validate config's gates from the measured result minus a stated margin: for example, top-1 − 2 points, ECE + 0.03, and an INT8 drop of at most 1 point. Add a YAML comment citing the run id each number came from.

For the classifiers, the INT8 drop gate follows the B4 decision: B4 sets interim values from the sweep so E3 can run, and D3 replaces them with E3's measured INT8 drop plus a margin, citing the run. A 1-point limit would fail every classifier on this CPU.

**Margins used (Dec 28):** 2 points on top-1, top-5, macro-F1 and mAP50-95; 0.03 on ECE; 0.1 on log loss; 3 points on the classifiers' INT8 drop and 1 point on YOLOv8n's. ResNet-50 also gets a worst-class recall gate, 10 points below the measured value. EfficientNet doesn't, because its worst class got 1 of 50 images right.

**Tests:** `test_shipped_configs` still loads. A validate rerun on the E3 checkpoints passes, and a deliberately degraded checkpoint fails.

**Done when:** every gate value has a comment naming its source run.

## Phase E — Results, model cards and write-up

Phase E produces what a reviewer actually reads: one reproducible CPU run per model, its numbers committed, and the cards and write-up built from them. E3 is the only long-running PR; the rest are small.

### E1 · `make part1` end-to-end target per model

**Why:** the full flow is eight commands typed by hand, with registry versions pinned in YAML (`mlflow_model_version: "1"`). A re-run on a fresh catalog therefore silently points at the wrong version.

**Change:**

- `make part1 MODEL=efficientnet_b0_tiny_imagenet` (and `resnet50_cifar100`, `yolov8n`) runs db-up → db-init → dataset-seed (idempotent) → train → optimize → validate → drift. Each step passes the model URI to the next with `--model-uri` instead of relying on YAML pins.
- Train the alternative recipe a second time as `challenger`, then run A/B and regression against `production_ready`. For EfficientNet, comparing head-only training (today's recipe) with partial unfreezing (C6) makes the A/B test a real question.
- `make part1-report MODEL=…` copies the small summaries (validate, A/B, drift and regression JSON and Markdown) from `models/artifacts/` and MLflow into a committed `reports/part1/<model>/`.

**Tests:** a dry-run mode prints the command chain. Running the smoke configs in CI is optional (F3).

**Done when:** one command takes a clean catalog to a populated `reports/part1/<model>/`.

### E2 · Accuracy and INT8 delta in the benchmark report

**Why:** latency alone cannot justify INT8. Also, the current highlights compare sizes across different models, which tells the reader nothing.

**Change:**

- `models/benchmarks_report.py` / `models/optimization/report.py`: join each optimize row to the validate run for the same model version and artifact. Add `top1` (or `map50_95`) and `delta_vs_pytorch`.
- Highlights per model: the fastest artifact within the accuracy budget, the size reduction of INT8 against FP32, and the speed-up against PyTorch.

**Tests:** report rows join on fake MLflow runs. A missing validate run leaves the accuracy cell empty rather than failing.

**Done when:** `comparison.md` shows in one table, for each model, what INT8 costs in accuracy and what it gains in speed and size.

### E3 · Run the CPU pipeline and commit results

**Why:** every number committed today comes from ImageNet-pretrained weights exported on Dec 7.

**Change:**

- On a clean tree, run `make part1` for all three models, then `make benchmarks` and `make part1-report`.
- Commit `benchmarks/*`, `reports/part1/*`, the B4 sweep tables and the D2 drift calibration tables. Delete the stale Dec 7 files.
- Record the machine, the wall time per step and the git SHA at the top of each report.
- Budget for two trainings per model: `make part1` trains production and challenger. With C7's configs that is about 5 hours for EfficientNet and 7 to 8 hours for ResNet-50. Measured Dec 24–25 for the whole pipeline: 2.5 hours for YOLOv8n, 7.6 for EfficientNet-B0 and 11 for ResNet-50.

**A/B results (Dec 24–25)**, scored on the official eval splits:

| Model | Production at the start | Challenger | Outcome |
| --- | --- | --- | --- |
| EfficientNet-B0, top-1 | last 2 blocks unfrozen: 0.526 | head only: 0.401 | production kept |
| ResNet-50, top-1 | head only: 0.609 | last 2 blocks unfrozen: 0.784 | challenger promoted |
| YOLOv8n, mAP50-95 | seed 42: 0.411 | seed 43: 0.417 | no significant difference (p = 0.106), production kept |

**ResNet-50 decision (Dec 25):** promote the challenger, `models:/resnet50_cifar100_head_only/3`. It passed validate with an INT8 top-1 of 0.741, a loss of 0.043 against 0.071 for the head-only model. `configs/train/resnet50_cifar100.yml` now holds the winning recipe, so no retraining is needed. The registered name stays, because the registry, the catalog and the other job configs use it.

**Tests:** none beyond CI; this PR is data.

**Done when:** every number in `benchmarks/` and `reports/` traces to an MLflow run id and catalog `model_id` listed beside it.

### E4 · Model cards with real metrics

**Why:** the three cards in `docs/model_cards/` say "Not recorded" and "No evaluation recorded".

**Change:**

- Add `model_cli card --id <uuid> --out docs/model_cards/`, so cards from the catalog can be written to the committed folder.
- Each card covers:
  - data and splits, including the holdout;
  - the transform recipe;
  - the training settings that took effect: AMP dtype, schedule, clipping and mixing;
  - metrics on the official split: top-1, top-5, macro-F1 and ECE, or mAP50 and mAP50-95 for YOLO;
  - FP32 versus INT8 accuracy, latency and size;
  - drift sensitivity from D2;
  - intended and out-of-scope use;
  - limitations;
  - lineage ids.

**Tests:** extend `tests/models/test_model_cards.py` for every new section and for the `--out` path.

**Done when:** all three cards are regenerated from E3's catalog rows with no placeholder text.

### E5 · Part 1 technical write-up

**Why:** the challenge asks for the reasoning behind model selection and optimisation, but the README is operations detail.

**Change:** add `docs/part1_technical_report.md`, about 2–3 pages, covering:

- why these three models;
- the training recipe and the result of the head-only versus partial-unfreeze A/B test;
- the optimisation results, with the INT8 explanation and CPU flags: why the classifiers lose 9–21 points of top-1 under post-training INT8 on an AVX2-only CPU (16-bit saturation in u8s8 kernels, ReLU outliers), what was tried, and why the gap was accepted;
- how validation, A/B, drift and regression work, and what they found;
- limitations: TensorRT is not built without a GPU, the source images are 64 pixels, and the COCO sample is only 1,000 images;
- next steps.

**Done when:** every number in it links to a committed report from E3.

### E6 · README restructured around Part 1

**Why:** the README has 500 lines of lineage contracts, including an internal "wave 1 / PR 1–14" table, before any result.

**Change:** open with:

- a two-paragraph summary;
- a quickstart: `make demo` from F4, else `make part1`;
- a Part 1 results table linking E3–E5;
- the repo map.

Move the contract and catalog detail to `docs/lineage.md`, and delete the wave table.

**Done when:** a reviewer reaches the results within the first screen.

## Phase F — Cleanup, developer experience and CI

Phase F removes noise and makes the repo cheap to run and check. F2 and F3 land first, before any lanes start, so CI checks every agent PR.

### F1 · Remove template leftovers and placeholders

**Change:**

- Delete the unchanged challenge-template scripts that nothing imports:
  - `scripts/basic_cnn.py`
  - `scripts/sample_serving_script.py`
  - `scripts/tiny_imagenet_dataloader.py`
  - `scripts/models/*`
  - `scripts/testing/*`
  - `scripts/utils/logging_config.py`
  - `scripts/docker/*`
  - `scripts/setup/setup_project.py`

  Keep `scripts/download_datasets.py`, which the challenge names. Grep for imports before deleting each file.
- Remove the empty `monitoring/` package, and drop it from `[tool.coverage.run] source` and the `make tests` include list; it comes back in Part 2.
- Remove the empty `data/` folder, and set a real `description` in `pyproject.toml`.
- Fold `test_review_fixes_coverage.py`, `test_optimize_coverage.py` and `test_validation_coverage.py` into modules named after the behaviour they test. Move `test_inference_api.py` to `tests/api/`.

**Done when:** `make lint` and `make tests` pass with the same coverage, and no test file is named after coverage.

### F2 · CPU-only PyTorch wheels

**Why:** `uv sync` on Linux pulls about 3 GB of CUDA wheels, and CI frees runner disk space just to install them. (The Docker image builds only the catalog API and already leaves PyTorch out.)

**Change:**

- Add a `pytorch-cpu` index in `pyproject.toml`: `[[tool.uv.index]]` with `explicit = true`, plus `[tool.uv.sources]` for `torch` and `torchvision` on Linux.
- Relock, and remove the "Free disk space" CI step.
- Document a GPU override in the README.

**Done when:** `uv.lock` has no `nvidia-*` CUDA wheels (only the pure-Python `nvidia-ml-py` that Ultralytics needs), `torch.version.cuda` is `None` on Linux, and the CI sync time drops, recorded in the PR description.

### F3 · Full test suite with coverage in CI

**Why:** CI runs only the `make ci` subset, so the 90% coverage gate in `pyproject.toml` is enforced only locally.

**Change:** add a second CI job that runs `make tests` with `DATABASE_ENABLED=false` and uploads the coverage report as an artifact. Add `pytest-xdist` (`-n auto`) if the job runs over 20 minutes.

**Done when:** a PR that lowers coverage below 90% fails CI.

### F4 · `make demo` quick path

**Why:** running anything needs Docker, Postgres, migrations, seeding, MLflow and full dataset downloads.

**Change:** `make demo` does the following, in about 15 minutes on a laptop CPU:

- downloads only what the smoke configs need;
- starts Postgres, runs the migrations and seeds the catalog;
- runs `make part1` with the `*_smoke.yml` configs.

**Done when:** a fresh clone with Docker and uv reaches a populated `reports/part1/` with one command.

### F5 · Image similarity search model

**Why:** the challenge overview names image similarity search as the third task, but the repo's three models are two classifiers and a detector. Embedding extraction already exists in `models/validation/embeddings.py`.

**Change:**

- An embedder: the EfficientNet-B0 penultimate layer.
- An index over `train_fit`: scikit-learn `NearestNeighbors`, or FAISS. Query it with the official `val` split. (Dec 26: replaced `NearestNeighbors` with an exact NumPy dot product, which finds the same neighbours faster.)
- Metrics: recall@1, recall@5 and mAP@10, with class labels as relevance.
- ONNX and INT8 export through the existing optimize path.
- A model card.

The drift config can then use this registered embedder, as its comments already anticipate.

**Done when:** the similarity model appears in the benchmark report and has its own card.

**Required (Dec 21):** the challenge overview lists similarity search as one of the API's services, so F5 is no longer optional. Build and test it now on the current EfficientNet-B0 checkpoint. After step 6 has trained EfficientNet, rebuild the index and metrics from the E3 production checkpoint. Report recall for both FP32 and INT8 embeddings, because EfficientNet-B0 loses most of its accuracy under INT8 on this CPU. The API endpoint is G14 in `docs/plans/parts2_4_plan.md`.

**Serving contract for G14:** `make similarity` writes one directory, `<experiment.output_dir>/index/` (`models/artifacts/efficientnet_b0_tiny_imagenet/similarity/index/` for the shipped config), that loads without the training code. `models.similarity.index.load_similarity_index` reads it with NumPy and scikit-learn only. The files:

- `index.json`: `format_version` (1), `metric: cosine`, `normalized: true`, `count`, `embedding_dim` (1280), `dtype: float32`, `class_names` (label id → Tiny ImageNet wnid), `embedder` and `preprocessing`. `embedder` holds the source checkpoint (`model_uri`, catalog `model_id`), the embedder `optimize_run_id`, the layer (`backbone.avgpool`), the ONNX input and output names (`input`, `embeddings`) and the graph files. `preprocessing` uses the serving-bundle `metadata.json` terms: `recipe` (`imagenet_classify@1`), `input_size`, `resize`, `normalize`, RGB, NCHW, `float32`.
- `embeddings.npy`: `float32` `(count, 1280)`, rows L2-normalised (FP32 embeddings of `train_fit`).
- `labels.npy`: `int64` `(count,)` class ids.
- `image_ids.json`: image paths relative to the dataset root, in row order.
- `model_fp32.onnx` and `model_int8.onnx`: the embedder graphs (input `input` `(N, 3, 224, 224)`, output `embeddings` `(N, 1280)`), with any external-data files.

To answer a query, the API resizes and normalises the image as `preprocessing` says, runs `model_fp32.onnx` (or `model_int8.onnx`, whose recall against the FP32 index is reported as `int8_query_fp32_index`), and calls `SimilarityIndex.search(embedding, k)`. That L2-normalises the query and returns cosine similarities and row indices; `image_ids`, `labels` and `class_names` turn rows into results. The same directory is logged as the `index` artifact of the `stage=similarity` MLflow run.

## Running each PR in Cursor

Use one PR per branch, one git worktree per PR, and one new agent chat per PR. Keeping each session small is the point: the agent reads less and guesses less, and the diff stays reviewable.

The repo is set up so each agent picks up the context it needs:

- `.cursor/rules/project.mdc` is read by every agent. It holds the repo rules and the checks to run.
- `.cursor/worktrees.json` runs `uv sync --frozen` in each new worktree.
- `.cursor/BUGBOT.md` tells Bugbot to review each PR against its section of this file.

For each PR:

1. Start a new agent in a worktree that branches from an up-to-date `main`. Name the branch `part1/<id>-<slug>`, for example `part1/a1-onnx-external-data`.
2. In Plan mode, send: `Implement PR <id> from @docs/plans/part1_remediation.md. Read the files it names, then propose a plan. Don't edit yet.` Check that the plan stays in scope, then let it build.
3. Review the diff yourself. Reject changes outside the files the PR lists, unless the agent explains why.
4. Run the checks in the definition of done, then open the PR. Use the section's "Done when" as its test plan.
5. Feed CI and Bugbot findings back to the same chat, for at most 2 rounds, then squash-merge.

Definition of done for every PR:

- [ ] `make lint` passes: ruff check, ruff format and interrogate.
- [ ] `make ci` passes, plus the test files you touched.
- [ ] Coverage of `models` and `api` stays at or above 90% (`make tests`, or the F3 CI job).
- [ ] New config keys appear in the shipped configs or have documented defaults, and the README section that describes them is updated.
- [ ] No artifacts, datasets, `.env` or MLflow files are committed, and `git status` is clean after the run.
- [ ] The PR description states the "Done when" result with evidence: command output, numbers or a screenshot.

Training, optimize and validate refuse to run on a dirty git tree. Commit before any real run, or pass `ALLOW_DIRTY=1` only for throwaway local checks.

## Open questions

- [x] **Third model:** decided Dec 21: similarity search (F5) is required, alongside the two classifiers and the detector.
- [ ] **CPU time budget for C6 / E3:** how many hours can the full CPU run take? C7 assumes 2.5 to 3 hours per training run, or about one night per model including the B4 checkpoint. A different budget changes the epochs.
- [ ] **GPU users after F2:** is a CPU-only default lock acceptable, with GPU documented as an override?
- [ ] **What to commit from E3:** only the summaries, as proposed? Or also the small ONNX INT8 files, through Git LFS or a release asset, so reviewers can run inference without retraining?
- [ ] **Dataset pins:** keep raw catalog UUIDs in configs, or also accept `slug@version` pins that resolve to the same deterministic `uuid5`? This isn't planned as a PR yet.

## Human checklist

These steps need a person, this machine and no agents running. Do them in order, after the code-only PRs have merged: B3, A3, E2, B4 (sweep script, current defaults kept) and C6 (timing and configs).

D3, E4, E5 and E6 come after step 8, because they use E3's results.

- [x] **1. Set up the catalog:** run `make db-up`, `make db-init` and `make dataset-seed`. Training needs Postgres.
- [x] **2. C6, measure speed:** run `make train CONFIG=configs/train/efficientnet_b0_tiny_imagenet_timing.yml` and note the train images per second and the `model_uri=` line. Result: 3.97 images per second with bf16, `models:/efficientnet_b0_tiny_imagenet_timing/1`.
- [x] **3. C7, confirm the speed:** after C7 merges, repeat step 2. Expect about 20 images per second. If it is much lower, recalculate the epochs (hours × 3,600 × images per second ÷ 90,000) before step 4. Result (Dec 23, quiet laptop): 16.55 images per second, which still gives 2 epochs for a 3-hour run.
- [x] **4. B4, train checkpoints for the sweep:** run `make train CONFIG=…` with each model's production config. The sweep measures accuracy, so it needs trained weights. Result (Dec 20): EfficientNet-B0 0.515 top-1 in 3.3 h, ResNet-50 0.606 top-1 in 3.7 h (both on `holdout`), YOLOv8n 0.392 mAP50-95 in 1.0 h.
- [x] **5. B4, run the sweep:** run `make quant-sweep CONFIG=…` for each model. Pick the fastest INT8 settings within the accuracy limit, then merge the new defaults, the interim classifier `max_top1_drop` gates and the sweep tables in one B4 results PR. The first EfficientNet-B0 and ResNet-50 sweeps (Dec 20) lost most of their top-1 to integer overflow on this AVX2-only CPU, so the grid now includes 7-bit and unsigned weights and the classifier configs default to `u8s8` with `reduce_range` and percentile calibration. Rerun both classifier sweeps with the new grid before YOLOv8n. Result (Dec 21): all three models use `qdq` `u8s8` with `reduce_range`, per-channel weights and percentile calibration; see the B4 results.
- [x] **6. E3, run the pipeline:** first make sure the B4 results PR from step 5 has merged, because it raises the classifier `max_top1_drop` gates; at 0.05, validate fails on INT8 for both classifiers and `make part1` stops at that step. Then, on a clean `main`, run `make part1 MODEL=…` and then `make part1-report MODEL=…` for `efficientnet_b0_tiny_imagenet`, `resnet50_cifar100` and `yolov8n`. Note each model's first `model_uri=models:/…` line: that is the E3 production checkpoint, and step 9 needs it. Result (Dec 25): production is `models:/efficientnet_b0_tiny_imagenet/2`, `models:/yolov8n_detection/2` and, after its challenger won, `models:/resnet50_cifar100_head_only/3`. All three passed the interim gates.
- [x] **7. E3, calibrate drift:** run `uv run python scripts/drift_calibration.py --config configs/drift/<model>.yml` for the two classifiers. Commit after each run, because the script refuses a dirty tree. Result (Dec 26): both classifiers raised no false alarms in 20 windows and first detected every corruption at severity 1. The lowest detection rate was 19 of 20, for EfficientNet-B0 on severity 1 brightness. The runs took 3.6 hours for EfficientNet-B0 and 8 hours for ResNet-50.
- [x] **7b. F5, build the similarity model:** once F5 has merged and step 6 has trained EfficientNet-B0, build the index from the E3 EfficientNet checkpoint (the `model_uri=` from step 6), on a clean `main`: `make similarity CONFIG=configs/similarity/efficientnet_b0_tiny_imagenet.yml MODEL_URI=models:/efficientnet_b0_tiny_imagenet/<E3 version> CARD_DIR=docs/model_cards`. It exports the embedder (ONNX FP32 and INT8), embeds `train_fit` and `val` with both graphs, and writes the index, `similarity_metrics.json` and the card. Commit `docs/model_cards/efficientnet_b0_tiny_imagenet_similarity.md`; step 8's `make benchmarks` then lists the similarity metrics and the embedder's latency. Result (Dec 26, 55 minutes): built from `models:/efficientnet_b0_tiny_imagenet/2`. FP32 scores 0.495 recall@1, 0.707 recall@5 and 0.376 mAP@10; INT8 scores 0.289, 0.514 and 0.181. The API keeps its FP32 default, because INT8 is less accurate and no faster for single images on this CPU (12.3 ms against 11.1 ms).
- [x] **8. E3, publish the results:** run `make benchmarks`, then commit `benchmarks/` and the reports in `reports/part1/`. Result (Dec 27): published for the three production models and the similarity index, with each number's MLflow run, catalog `model_id`, commit and wall time. The step 6 drift reports still had the false alarms that #113 fixed, so all three drift checks were rerun; none detects drift. `make demo` now writes to the ignored `reports/part1/smoke/`, so it can't replace these results.
- [x] **9. D3, check the gates:** once an agent has set the gates, run `uv run python -m models.validate --config configs/validate/<model>.yml --model-uri <uri>`. Don't use `make validate`, because the configs pin version 1. First use the step 2 timing checkpoint for EfficientNet (version 1), which should fail. It was never exported, so score it with a temporary copy of the config that sets `artifacts: [pytorch]` and drops `max_top1_drop`. Then use the three `production_ready` versions, which should pass. The models that lost the A/B tests, such as ResNet-50 version 2, now fail by design. Keep this order, because a passing model becomes `production_ready`. Result (Dec 28): the timing checkpoint failed on top-1, top-5, macro-F1 and log loss, and all three production versions passed.
- [x] **10. E4, regenerate the cards:** once the `--out` option has merged, run `uv run python -m models.model_cli card --id <uuid> --out docs/model_cards/` for each E3 model, then commit the cards.

Before step 6, settle the open questions above about the CPU time budget and what to commit from E3.
