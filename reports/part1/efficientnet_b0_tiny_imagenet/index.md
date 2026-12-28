# Part 1 report: efficientnet_b0_tiny_imagenet

- CPU: Intel(R) Core(TM) i7-7500U CPU @ 2.70GHz (2 physical cores)
- AVX2: yes; AVX-512: no; VNNI: no
- ONNX Runtime: 1.32.0 (AzureExecutionProvider, CPUExecutionProvider)

| report | outcome | MLflow run | git commit | wall time |
|---|---|---|---|---:|
| [validate](validate.md) | `validation_passed`: yes | `07da4087139c4108ad058ef2d362532d` | 2c9e608 | 12 min 18 s |
| [ab_test](ab_test.md) | `challenger_wins`: no | `cfa439ed8c1a40ddb4c9ea904f2155cd` | 2c9e608 | 14 min 10 s |
| [drift](drift.md) | `drift_detected`: no | `2efec712e6c948dd8d444d4d3621542e` | c667a77 | 13 min 36 s |
| [regression](regression.md) | `regression_passed`: no | `cd13bf84070f443583ad02922873c0b0` | 2c9e608 | 7 min 34 s |

| model | A/B role | catalog alias now | model_id | training run | git commit | training time |
|---|---|---|---|---|---|---:|
| `models:/efficientnet_b0_tiny_imagenet/2` | baseline | production_ready | 5c76b185-7f8e-485d-8bf0-f59ef89b4df7 | `ae254feb810f405da7332be94bd15800` | 2c9e608 | 3 h 19 min |
| `models:/efficientnet_b0_tiny_imagenet/3` | challenger | challenger | b4423950-f9c1-4bbd-8dd2-5cd45825bcd5 | `e92d8b2c7229448a913613a4dfbde8ee` | 2c9e608 | 3 h 10 min |
