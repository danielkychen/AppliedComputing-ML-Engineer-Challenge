# Serving bundles

Each model version is exported with `make serving-bundle MODEL=<name>` (optional
`VERSION=<n>`). The command writes:

```
serving/models/<name>/<version>/
  model_fp32.onnx
  model_int8.onnx
  metadata.json
  <optional ONNX external-data files>
```

`metadata.json` holds everything the API needs at request time: task, class
labels, input size, resize and normalisation values from the eval transform
recipe, default format, source `model_id`, training and optimize run ids, and
validate metrics.

Classifier eval recipes resize then apply Albumentations `Normalize` (divide by
`max_pixel_value`, then mean/std). YOLO eval uses letterbox resize to a square
canvas filled with 114, then divides pixels by 255.

Generated bundles are gitignored. Rebuild them from the catalog after Part 1
optimize and validate have produced the three models.

The API loads bundles from `SERVING_MODELS_DIR` (default `serving/models`) at
startup. Every bundle is written with `default_format: fp32`. Override per model with
`SERVING_FORMAT_OVERRIDES` (for example `yolov8n_detection=int8`) so YOLO can serve INT8
without rebuilding the bundle. `SERVING_INTRA_OP_NUM_THREADS` sets ONNX Runtime
`intra_op_num_threads` (`0` means one per physical core).

Several versions of one model can sit side by side under
`serving/models/<name>/`. `GET /api/v1/models` lists each loaded model with its
versions, formats, input size, load state and validate metrics. `/classify` and
`/detect` take optional `model` and `version` form fields; without a version
they use the one pinned in `SERVING_VERSION_PINS` (for example `resnet50=2`),
else the newest. The response's `version` field says which version answered.
An unknown model or version returns 404 listing the loaded choices.
