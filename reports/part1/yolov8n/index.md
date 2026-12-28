# Part 1 report: yolov8n

- CPU: Intel(R) Core(TM) i7-7500U CPU @ 2.70GHz (2 physical cores)
- AVX2: yes; AVX-512: no; VNNI: no
- ONNX Runtime: 1.32.0 (AzureExecutionProvider, CPUExecutionProvider)

| report | outcome | MLflow run | git commit | wall time |
|---|---|---|---|---:|
| [validate](validate.md) | `validation_passed`: yes | `3827c74e3b944707872cd00f5f0903b9` | 2c9e608 | 1 min 3 s |
| [ab_test](ab_test.md) | `challenger_wins`: no | `0aaab4b536f047bda36dcc6475bdb6a3` | 2c9e608 | 1 min 17 s |
| [drift](drift.md) | `drift_detected`: no | `7a8607d0273048bdbf32f73e2a0130e0` | c667a77 | 21 s |
| [regression](regression.md) | `regression_passed`: yes | `a2af04e9cb3f4cdbb98fbbccea66f659` | 2c9e608 | 22 s |

| model | A/B role | catalog alias now | model_id | training run | git commit | training time |
|---|---|---|---|---|---|---:|
| `models:/yolov8n_detection/2` | baseline | production_ready | 4aa5b795-250b-428b-a3fa-791025f882be | `d8f1238316a34d35a93d3985fa056f45` | 2c9e608 | 1 h 3 min |
| `models:/yolov8n_detection/3` | challenger | challenger | e1208336-5414-4229-bd29-f5cc6d4818ca | `8baa37a2e3fa4451b8e226bdd2a1e1b5` | 2c9e608 | 58 min 47 s |
