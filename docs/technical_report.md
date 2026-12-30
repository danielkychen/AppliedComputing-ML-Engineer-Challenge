# Technical report

This project trains three vision models and serves them behind an API. Everything was built and measured on one laptop CPU: an Intel i7-7500U with two physical cores, AVX2, and neither AVX-512 nor VNNI. This report explains the choices and what the measurements showed.

The first half covers the models: [the pipeline](#part-1-pipeline), [why these three](#why-these-three-models), [training](#training), [optimisation](#optimisation) and [validation](#validation-drift-and-regression). The second half covers the service: [architecture](#serving-architecture), [failure handling](#handling-failures), [monitoring](#monitoring-and-logging), [testing](#testing-strategy) and [scalability](#scalability).

- **Serve the classifiers as FP32 ONNX.** INT8 costs ResNet-50 4.3 points of top-1 and EfficientNet-B0 22.1 points on this CPU.
- **Serve YOLOv8n as INT8 ONNX.** It is 72% smaller than FP32, about as fast, and no less accurate.
- **Unfreezing the last two backbone blocks beat training only the head** on both classifiers.
- **One API container on one CPU core handles about 10 new images per second**, and every model answers in under one second at p95 with four users.
- **The API keeps answering without Redis or Postgres.** Throughput with several replicas has not been measured.

| Model | Data | Score | Format to serve | p50 latency, batch 1 |
| --- | --- | ---: | --- | ---: |
| ResNet-50 | CIFAR-100, 100 classes | 0.784 top-1 | FP32 ONNX | 52.8 ms |
| EfficientNet-B0 | Tiny ImageNet, 200 classes | 0.526 top-1 | FP32 ONNX | 11.3 ms |
| YOLOv8n | COCO sample | 0.413 mAP50-95 | INT8 ONNX | 74.3 ms |

Source: [benchmark comparison](../benchmarks/comparison.md). It lists the MLflow run, catalog `model_id` and commit behind each figure.

## Part 1 pipeline

Every model goes through the same jobs. `make part1` runs them in order, up to the comparison with a challenger, which is a second version trained with one setting changed. The similarity index and the serving bundles are separate commands.

```mermaid
flowchart TB
    subgraph jobs ["Training pipeline, run for each model"]
        data[("Datasets<br/>CIFAR-100, Tiny ImageNet, COCO sample")]
        train["Train<br/>PyTorch, settings from YAML"]
        optimise["Optimise<br/>export ONNX as FP32 and INT8"]
        validate["Validate<br/>must meet the minimum scores"]
        production(["Production version"])
        compare["A/B test and regression check<br/>a winner is promoted by hand"]
        drift["Drift check<br/>compares new images with the validated ones"]
        bundle["Export serving bundle"]
        index["Build similarity index<br/>EfficientNet-B0 only"]
    end

    records[("Records of every job<br/>Postgres catalog and MLflow")]
    deployed[["Deployed system"]]

    data --> train
    train --> optimise
    optimise -->|first version| validate
    optimise -->|challenger| compare
    validate -->|passes| production
    production --> compare
    production --> drift
    production --> bundle
    production --> index
    bundle --> deployed
    index --> deployed
    jobs -.-> records
```

Dotted lines show records being written. Each job stores its settings, dataset version, Git commit and results, so a production model can be traced back to the run that made it ([lineage](lineage.md)).

**Only validation promotes a model automatically.** Winning an A/B test doesn't: a person promotes the challenger, and the catalog accepts it only if that version has also passed validation.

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

**The gap was accepted, not hidden.** Keeping the most sensitive layers in floating point might recover accuracy, but it was not tried, to keep the time for the full training runs. FP32 already gives EfficientNet-B0 its lowest batch-1 latency. INT8 is faster at batch 8, but not by enough to justify losing 22 points. Every serving bundle therefore starts as FP32, and a setting (`SERVING_FORMAT_OVERRIDES`) switches YOLOv8n to INT8. A CPU with VNNI doesn't have this overflow, so both classifiers should be measured again there.

## Validation, drift and regression

**Validation** scores the PyTorch, FP32 and INT8 versions on the evaluation split and compares them with minimum scores and a maximum INT8 loss. All three production models pass. The limits were set from these same models' results, with a margin such as two points of top-1, so they protect against future regressions and are not independent proof of quality.

**Passing doesn't mean INT8 is good enough to serve.** EfficientNet-B0 loses 22.1 points as INT8 and still passes, because its limit was set at 25 points once that loss had been accepted. ResNet-50 loses 4.3 against a limit of 7.3. These limits only catch INT8 getting worse. The classifiers are served as FP32, so the loss doesn't reach users.

**A/B tests** score both versions on the same images. Classifiers use an exact one-sided McNemar test on the images where the two disagree: for ResNet-50, 2,237 went to the challenger and 486 to production. YOLOv8n uses a paired bootstrap of per-image AP50. A challenger wins only if it scores higher, passes minimum scores and has p < 0.05.

**Regression checks** compare a candidate with production on accuracy, calibration, size and latency. ResNet-50's and YOLOv8n's challengers passed. EfficientNet-B0's was blocked: it lost 12.6 points of top-1 against a limit of 2 ([report](../reports/part1/efficientnet_b0_tiny_imagenet/regression.md)). The latency check is the weakest one, because it compares timings from different runs. The two ResNet-50 versions share one architecture, yet measured 93.0 and 52.5 ms ([report](../reports/part1/resnet50_cifar100/regression.md)).

**Drift detection** compares image features from a separate pretrained network, using the population stability index, Kolmogorov–Smirnov tests and a chi-square test on feature clusters. It needs no labels.

| Calibration, 20 windows of 10,000 images | False alarms | Lowest detection rate at mildest severity |
| --- | ---: | ---: |
| [ResNet-50 / CIFAR-100](../benchmarks/drift_calibration_resnet50_cifar100.md) | 0 of 20 | 20 of 20 |
| [EfficientNet-B0 / Tiny ImageNet](../benchmarks/drift_calibration_efficientnet_b0_tiny_imagenet.md) | 0 of 20 | 19 of 20 (brightness) |

The corruptions tested were brightness, blur, noise and JPEG compression. The published drift runs report no drift, as they should: they compare images from the same evaluation split. They check the pipeline and say nothing about live traffic.

## Serving architecture

This is the production stack. The local stack has the same services, but with one API container and one worker, no Redis password, and Postgres and Grafana reachable from the laptop.

```mermaid
flowchart TB
    client["Client"] -->|HTTPS| tls["Caddy (optional)<br/>or your own<br/>TLS proxy"]

    subgraph host ["One Docker host"]
        gateway["gateway<br/>Nginx"]
        bundles[("Serving bundles<br/>read-only")]

        subgraph backend ["Internal network"]
            api["ml-api, 2 replicas<br/>FastAPI,<br/>ONNX Runtime"]
            worker["worker, 2 replicas<br/>Celery,<br/>ONNX Runtime"]
            prometheus["prometheus<br/>metrics, alert rules<br/>(optional)"]
            redis[("redis<br/>cache, rate limits,<br/>batch queue")]
            postgres[("postgres<br/>model catalog,<br/>predictions")]
            grafana["grafana<br/>dashboards<br/>(optional)"]
            alertmanager["alertmanager<br/>sends alerts<br/>(optional)"]
        end
    end

    tls -->|HTTP| gateway
    gateway --> api
    bundles -.-> api
    bundles -.-> worker
    api --> redis
    api --> postgres
    worker --> redis
    worker --> postgres
    api -.->|metrics| prometheus
    prometheus -.-> grafana
    prometheus -.->|alerts| alertmanager
```

Solid arrows point from a caller to the service it uses. Dotted arrows show models loaded at startup, and where metrics and alerts go. Only the gateway publishes a port, or Caddy in its place when HTTPS is on.

Nginx receives all traffic and passes it to FastAPI, which runs the models in its own process. A Celery worker handles large batches, Redis holds shared short-lived state, and Postgres holds the model catalog and the prediction history.

| Decision | Main reason | Cost |
| --- | --- | --- |
| Run ONNX Runtime inside the API process | No network hop, and no second service to run | Each API process keeps its own copy of every model |
| Deliver models as [bundles](../serving/README.md), separate from the image | A new model needs no image build | Bundles load at startup, so a new one needs a restart |
| Queue large batches with Celery on Redis | Long jobs don't hold a request open, and Redis is needed anyway | A dead worker's job waits for a timeout before it continues |
| Put Nginx in front | One published port, limits per client address, and load balancing between replicas | One more container, and a single copy of it |
| Keep the catalog in Postgres | Every prediction traces back to a model version, training run and dataset | A new model needs a catalog row as well as its bundle |

**ONNX Runtime instead of PyTorch.** It is 1.5 to 2.6 times faster at batch 1 (see [Optimisation](#optimisation)). It also keeps PyTorch, MLflow and the training code out of the API image. A dedicated model server would add features such as request batching on a GPU, but this project has three models and no GPU.

**Bundles.** A bundle holds the FP32 and INT8 graphs and a `metadata.json` with the input size, normalisation, class labels and default format. The API takes its preprocessing from that file, so serving can't drift from the settings the model was evaluated with. As a check on the whole path, 400 CIFAR-100 test images gave the same labels through the API as through the evaluation code ([load test](../benchmarks/api_load_test.md#setup)).

**Batches.** Up to 8 images run inside the request. Larger batches, up to 100 images, are queued, and the client polls for results ([API guide](api/README.md#batch-jobs)). Small batches therefore need no polling and still work without Redis.

**Redis for three jobs.** It holds the result cache, the rate-limit counters and the batch queue. One small service covers all three, and none of its data has to survive for good. The cost is that losing Redis affects all three at once, which the next section covers.

**Security.** These measures protect the production stack ([deployment guide](deployment.md#configuration-and-secrets)):

- **API keys:** only their SHA-256 hashes are stored. Each key has a tier, which sets its rate limit, and a role: only admin keys can use the catalog. Uploads are refused before they are read if the key isn't valid.
- **Least privilege:** the API and the workers run as a non-root user, and their database role can't change tables or delete rows.
- **Secrets:** passwords and key hashes are read from files, never from environment variables. An optional [OpenBao vault](ops/vault.md) can store them.
- **HTTPS:** the API has no TLS of its own. Turn on the included [Caddy proxy](ops/tls.md), or put your own in front.

**Operations.** One command copies a new model version into production, [its bundle and its catalog rows together](deployment.md#update-a-model-or-the-code), and leaves stored predictions alone. Two optional services run on a schedule: one [backs up the database](ops/backup.md), and the other [deletes old predictions](ops/retention.md).

## Handling failures

The rule is to give a correct answer in a reduced way when possible, and otherwise to fail fast with a clear error.

| Failure | What happens |
| --- | --- |
| An INT8 graph fails | The request runs again on FP32 and is marked `degraded` |
| A format fails 5 times in 60 seconds | A circuit breaker skips that format for 30 seconds, then tries one request |
| No format of a model works | 503 with `Retry-After`, without waiting on the model |
| Redis is down | Single images and small batches still work, without the cache. Each process counts rate limits on its own. Large batches get 503 |
| Postgres is down | Models already looked up keep serving. Predictions are not recorded, and a metric counts the gaps |
| A worker dies during a job | Another worker continues it 10 to 12 minutes later, and skips images that already have results |

Sources: [API guide](api/README.md#fallbacks-and-degraded-health) and [deployment guide](deployment.md#scaling-the-batch-workers).

- **FP32 is the safe format, so it never falls back to INT8.** That would swap a visible failure for a less accurate answer.
- **The breaker counts failures in a time window.** A format that fails most of the time still trips it, even if some requests succeed. The `pybreaker` library counts consecutive failures, which would miss that case, so this one is hand-written ([code](../api/services/circuit_breaker.py)).
- **Health checks stay green while the API can still answer.** `/health` returns 503 only when no model can serve. Otherwise, losing Redis would take every replica out of rotation at once.
- **Rate limits have two layers.** Nginx limits each address to 20 requests per second before a request reaches Python. The API then applies the key's tier: 60, 600 or 6,000 requests a minute.
- **The weak point is recovery time for batch jobs.** Redis can't tell a dead worker from a slow one, so the job waits for a 10-minute timeout. A shorter timeout would risk running a long job twice.

## Monitoring and logging

**One id follows a request everywhere.** The API takes the client's `X-Request-ID` or creates one, and returns it in the response. The same id is in the gateway log, the API log, the API's error messages and the stored prediction. A queued batch carries it to the worker. From one failed response, you can find every record of that request.

**The gateway and the API log JSON, one object per line.** The API logs each request's status and latency. For model requests it adds the model, version, format and key tier, and whether the answer came from the cache or a fallback. It never logs images, headers or API keys.

**Prometheus collects metrics from every API replica**, and Grafana shows them on one dashboard ([screenshot](#what-one-container-can-do)). Twelve alert rules cover these problems:

| Problem | Alert when |
| --- | --- |
| API down | An instance or every instance is unreachable for 1 minute, or one has disappeared for 5 |
| Errors | More than 5% of requests return a 5xx status for 5 minutes |
| Slow requests | p95 for single images is above 1 second for 10 minutes |
| Slow models | p95 model time is above 500 ms for 10 minutes |
| Fallbacks | A model has switched from INT8 to FP32 in the last 10 minutes |
| Model unavailable | No format of a model can serve for 1 minute |
| Batch backlog | More than 50 jobs wait for 10 minutes |
| Redis or Postgres down | An API instance can't reach it for 1 minute |
| Predictions lost | A prediction couldn't be saved in the last 5 minutes |

Sources: [alert rules](../monitoring/prometheus/alerts.yml), [metrics](api/README.md#metrics) and [log format](../api/utils/logging.py).

- **Alertmanager sends the alerts** to a log by default, or to Slack or a webhook in production. [How to set it up](deployment.md#alerts).
- **Drift isn't monitored live.** The drift check is a job run by hand, not a metric.

## Testing strategy

Each layer tests what the one below it can't. The [testing guide](testing.md) has the details.

| Layer | Runs against | What it catches |
| --- | --- | --- |
| Unit | SQLite, a fake Redis and tiny ONNX models | Logic, input validation, fallbacks and the breaker |
| Integration | Real Postgres, Redis and Celery | Migrations, stored predictions, shared limits, and a worker killed during a job |
| End-to-end | The whole Compose stack, through Nginx | Images, networking, authentication and monitoring |
| Performance | The API with tiny models | A broken load-test script, not slow code |

GitHub Actions runs the first three on every pull request and requires 90% line coverage of `models` and `api`. It also checks style and type hints, and [scans the images](testing.md#image-scan) for secrets and for serious vulnerabilities that already have a fix. The tests use tiny generated models, because the trained ones are not in the repository. That keeps them fast, but **CI can't see a drop in accuracy or speed**. Validation and regression checks cover accuracy when a model is trained, and the load test covers speed. Both are run by hand.

## Scalability

### What one container can do

Four users sent requests without pausing to one API container pinned to one CPU core. The mix was classify, detect, similarity and small batches.

| Traffic | Requests per second | p50 | p95 | Errors |
| --- | ---: | ---: | ---: | ---: |
| Every image new | 9.65 | 410 ms | 850 ms | 0 |
| Same images repeated | 34.45 | 35 ms | 450 ms | 0 |

| Single new image | p50 | p95 | p99 |
| --- | ---: | ---: | ---: |
| EfficientNet-B0 | 120 ms | 220 ms | 360 ms |
| Similarity search | 200 ms | 280 ms | 320 ms |
| ResNet-50 | 420 ms | 640 ms | 850 ms |
| YOLOv8n | 570 ms | 840 ms | 1,000 ms |

Source: [API load test](../benchmarks/api_load_test.md).

- **Model time is the limit.** A cached answer skips the model and takes 19 to 36 ms, whichever model is asked.
- **These times include waiting.** Four users share one core, so their requests compete for it. ResNet-50 takes 420 ms here, about 100 ms when requests come one at a time, and 52.8 ms in the earlier benchmark, which used both cores.
- **The cache helps only when the same image comes back.** The repeated test is its best case, not a forecast.
- **How the CPU is limited matters.** Docker's CPU limit alone gave 1.56 requests per second on this laptop, because the clock dropped from 3.5 to about 0.9 GHz. Pinning the container to one core fixed it. Other machines may not behave this way ([details](../benchmarks/api_load_test.md#cpu-limit-and-clock-speed)).

The same effect shows on the monitoring dashboard. In this separate five-minute run, with a short pause between requests, four users sent new images until about 17:44 and then repeated ones. The cache hit rate went to 100% and latency fell, while the request rate rose.

![Grafana dashboard with request rate, latency and cache hit rate during five minutes of traffic](images/grafana_dashboard.png)

### Growing beyond it

**API replicas** hold no user data, so any of them can answer any request, and Nginx picks up new ones within 10 seconds. Restarting two replicas one at a time under steady traffic lost none of 760 requests ([deployment guide](deployment.md#update-a-model-or-the-code)).

As a planning estimate, 50 new images per second would need 8 replicas with one core each. That uses 70% of the measured rate and assumes that throughput grows in step with cores, **which has not been tested**. These limits come next:

| Limit | Why | What to do |
| --- | --- | --- |
| Memory | Each replica loads every model, and one container peaked at 1,200 MiB. The similarity index is the largest part | Raise the limit, or leave the index out where it isn't needed |
| Postgres connections | Each process can open 15, and Postgres accepts 100 by default, so 6 processes are safe | Use smaller pools, or add PgBouncer |
| Similarity search | It compares the query with all 90,000 stored images, so its cost grows with the index | Use an approximate index for much larger collections |
| Single copies | Nginx, Redis and Postgres each run once, on one host | Use managed services and more than one host |

**Batch workers** scale separately. Each takes one job at a time, and the API reports the number of waiting jobs, which is the signal for adding workers. Their throughput has not been measured.

**Beyond one host**, a Helm chart runs the API as a Deployment that scales on CPU and the workers as a Deployment of their own. CI lints and renders the chart, but it has never run on a real cluster. The [deployment guide](deployment.md#kubernetes) shows how to use it.

## Limitations

- **TensorRT was not built or measured.** The export code is there, but it needs an NVIDIA GPU and is skipped without one.
- **The source images are small.** CIFAR-100 images are 32 pixels wide and Tiny ImageNet images are 64, both enlarged to 224. Accuracy on full-size photos is unknown.
- **EfficientNet-B0's score may be optimistic.** Tiny ImageNet is drawn from ImageNet, which the pretrained weights have already seen.
- **EfficientNet-B0 is uneven and poorly calibrated.** Its worst class has 2% recall, and its calibration error is 0.205 against 0.014 for ResNet-50.
- **YOLOv8n's score rests on 200 images.** The whole sample is 1,000 images, and the best epoch was chosen on the same 200 that give the score. There is no score for the original pretrained weights, so the gain from fine-tuning is unknown.
- **Training was short.** Two epochs fit the time available, and each recipe was run once, so the classifier results don't show variation between seeds. The winning recipe was picked on the split that gives the score, but the gaps are too large for that to change the outcome.
- **Latency comes from one laptop.** Expect different numbers, and possibly a different best format, on other CPUs.
- **Only one API container was load-tested.** Several replicas, the production stack and the batch workers were not.
- **The Helm chart has not run on a real cluster.** It also has no monitoring, backups or prediction retention yet.
- **Nobody is notified of problems by default.** Alerts go to a container log until you give Alertmanager a Slack or webhook URL.

## Next steps

1. Repeat the INT8 benchmark on a CPU with VNNI, then try keeping sensitive layers in floating point or quantization-aware training.
2. Build and time the TensorRT engines on a GPU.
3. Train both classifiers for longer with several seeds, and calibrate EfficientNet-B0's confidence.
4. Train YOLOv8n on more of COCO, with separate images for choosing the epoch and for scoring.
5. Calibrate YOLOv8n's drift monitor, and test drift detection on smaller windows closer to real traffic.
6. Time both models in the same regression run, so that the latency check is a fair comparison.
7. Load-test several replicas and the batch workers on a machine with more cores.
8. Run the Helm chart on a real cluster, then add monitoring and backups to it.
