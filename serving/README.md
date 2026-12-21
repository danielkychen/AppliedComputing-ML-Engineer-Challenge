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
