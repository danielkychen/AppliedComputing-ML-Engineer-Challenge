# Part 1 report: resnet50_cifar100

- CPU: Intel(R) Core(TM) i7-7500U CPU @ 2.70GHz (2 physical cores)
- AVX2: yes; AVX-512: no; VNNI: no
- ONNX Runtime: 1.32.0 (AzureExecutionProvider, CPUExecutionProvider)

| report | outcome | MLflow run | git commit | wall time |
|---|---|---|---|---:|
| [validate](validate.md) | `validation_passed`: yes | `57465d80d66d4313afe22ab2bb3fa936` | 2c9e608 | 34 min 47 s |
| [ab_test](ab_test.md) | `challenger_wins`: yes | `64c0849ca00341d0884d8c07e17f4c40` | 2c9e608 | 39 min 35 s |
| [drift](drift.md) | `drift_detected`: no | `bdfea2825c31415a81bde1116ea0f645` | c667a77 | 29 min 47 s |
| [regression](regression.md) | `regression_passed`: yes | `b5fcc571c01140ae8fd219690dc7e012` | 2c9e608 | 19 min 19 s |

| model | A/B role | catalog alias now | model_id | training run | git commit | training time |
|---|---|---|---|---|---|---:|
| `models:/resnet50_cifar100_head_only/2` | baseline | none | 9ad47268-c778-4813-8d72-f484659eaa28 | `b89d985e88de4e1a979082971046ce70` | 2c9e608 | 3 h 44 min |
| `models:/resnet50_cifar100_head_only/3` | challenger | production_ready | 96e6aa0e-dc20-4c5e-9d11-e0771b5a65a0 | `ae847f5c73e543f18cafb6d98f749587` | 2c9e608 | 4 h 56 min |
