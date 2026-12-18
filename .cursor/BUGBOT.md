# Review guide

This repo is an ML engineering challenge: Python 3.12, uv, PyTorch, ONNX Runtime, MLflow, SQLModel with Alembic, and FastAPI. Most PRs implement one item of the plan in [docs/plans/part1_remediation.md](../docs/plans/part1_remediation.md). Agents working on the repo follow the rules in [rules/project.mdc](rules/project.mdc).

## Find the PR's spec

Branches are named `part1/<id>-<slug>`, and PR titles start with the id, for example `A1`. Review the change against that id's section of the plan:

- **Why:** does the change fix the stated problem?
- **Change:** is every listed item done, and is nothing unlisted added?
- **Tests:** do the listed tests exist and check real behaviour?
- **Done when:** can the result be shown from this diff and the PR description?

## Flag

- Files changed that the PR's section doesn't name, without a stated reason.
- Behaviour changes with no new or updated test, or tests that only assert a mock was called when real behaviour could be checked.
- New YAML config keys that aren't parsed strictly, or a strict parser that now accepts unknown keys.
- Edits to a shipped transform recipe in place, or a new recipe version with no golden hash.
- Changes to catalog models with no Alembic revision under `alembic/versions/`.
- Changed `dataset_id` UUID pins in `configs/`.
- Regenerated `benchmarks/`, `reports/` or `docs/model_cards/` outside PRs E3 and E4.
- Committed artifacts: `*.onnx`, `*.onnx.data`, `*.pt`, `mlruns/`, `models/artifacts/`, datasets or `.env`.
- Benchmark or metric code that mixes up models, artifacts or splits. For example: timing different inputs for different formats; reading accuracy from the wrong split; leaving ONNX external data (`*.onnx.data`) out of sizes or hashes.
- Training code where the official eval split (`val` for Tiny-ImageNet, `test` for CIFAR-100) is used to select checkpoints.
- Weakened lint, coverage or CI settings: changes to `fail_under`, ruff config, interrogate thresholds or `.github/workflows/`.

## Don't flag

- Style that `ruff format` already enforces.
- Missing GPU or TensorRT coverage. This plan is CPU only, and TensorRT is skipped with a reason.
