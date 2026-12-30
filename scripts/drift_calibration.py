"""Calibrate drift false-alarm and corruption detection rates.

Runs K resampled windows from the eval split (same distribution) and then
each ``current.shift`` corruption at severities 1–5. Writes
``benchmarks/drift_calibration_<model>.md``.

Example::

    uv run python scripts/drift_calibration.py \\
        --config configs/drift/efficientnet_b0_tiny_imagenet.yml
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from models.job_lineage import inspect_job_git  # noqa: E402
from models.validation.classify_eval import resolve_device  # noqa: E402
from models.validation.config import ValidateEvalConfig  # noqa: E402
from models.validation.drift_calibration import (  # noqa: E402
    DEFAULT_CALIBRATION_WINDOWS,
    calibrate_from_embedding_pools,
    write_calibration_markdown,
)
from models.validation.drift_config import load_drift_config  # noqa: E402
from models.validation.drift_pipeline import (  # noqa: E402
    _embed_eval,
    _load_torch_classifier,
)
from models.validation.drift_shift import (  # noqa: E402
    SHIFT_CORRUPTIONS,
    DriftShiftConfig,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Estimate the drift false-alarm rate on resampled eval windows "
            "and the detection rate of each corruption / severity."
        )
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to a drift config YAML under configs/drift/.",
    )
    parser.add_argument(
        "--windows",
        type=int,
        default=DEFAULT_CALIBRATION_WINDOWS,
        help="Number of resampled windows (K). Default: 20.",
    )
    parser.add_argument(
        "--window-size",
        type=int,
        default=None,
        help="Embeddings per window. Defaults to the current eval pool size.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="RNG seed for window resampling and noise corruptions.",
    )
    parser.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help="Optional cap on eval batches when embedding images.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help=(
            "Markdown report path. Default: "
            "benchmarks/drift_calibration_<config-stem>.md"
        ),
    )
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Allow a dirty git tree.",
    )
    return parser.parse_args(argv)


def _default_output(config_path: Path) -> Path:
    return _REPO_ROOT / "benchmarks" / f"drift_calibration_{config_path.stem}.md"


def _cap_batches(
    eval_cfg: ValidateEvalConfig, max_batches: int | None
) -> ValidateEvalConfig:
    if max_batches is None:
        return eval_cfg
    return replace(eval_cfg, max_batches=int(max_batches))


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    inspected = inspect_job_git(allow_dirty=args.allow_dirty)
    if inspected is None:
        print(
            "Refusing to run on a dirty git tree. Commit changes or pass --allow-dirty."
        )
        return 1

    config_path = Path(args.config)
    config = load_drift_config(config_path)
    if config.reference.eval is None:
        raise ValueError("drift calibration requires reference.eval")
    if config.current.eval is None:
        raise ValueError("drift calibration requires current.eval")
    if config.embedding_model is None:
        raise ValueError("drift calibration requires embedding_model")

    device = resolve_device(config.experiment.device)
    work_dir = Path(config.experiment.output_dir) / "drift_calibration"
    work_dir.mkdir(parents=True, exist_ok=True)
    model, _identity = _load_torch_classifier(
        config.embedding_model,
        device=device,
        settings=None,
        work_dir=work_dir / "embedding_model",
    )

    ref_eval = _cap_batches(config.reference.eval, args.max_batches)
    cur_eval = _cap_batches(config.current.eval, args.max_batches)
    ref_emb, _s, _p = _embed_eval(model, ref_eval, device, collect_logits=False)
    clean_emb, _s, _p = _embed_eval(model, cur_eval, device, collect_logits=False)
    if ref_emb is None or clean_emb is None:
        raise RuntimeError("Embedding the reference or current window failed")

    shifted_pools = {}
    for corruption in sorted(SHIFT_CORRUPTIONS):
        for severity in range(1, 6):
            shift = DriftShiftConfig(
                corruption=corruption,
                severity=severity,
                seed=int(args.seed),
            )
            emb, _s, _p = _embed_eval(
                model,
                cur_eval,
                device,
                collect_logits=False,
                shift=shift,
            )
            if emb is None:
                raise RuntimeError(
                    f"Embedding failed for {corruption} severity {severity}"
                )
            shifted_pools[(corruption, severity)] = emb

    report = calibrate_from_embedding_pools(
        reference_embeddings=ref_emb,
        clean_pool=clean_emb,
        shifted_pools=shifted_pools,
        thresholds=config.thresholds,
        n_windows=int(args.windows),
        window_size=args.window_size,
        seed=int(args.seed),
        model_name=config_path.stem,
        config_path=str(config_path),
    )
    output = Path(args.output) if args.output else _default_output(config_path)
    write_calibration_markdown(report, output)
    json_path = output.with_suffix(".json")
    json_path.write_text(json.dumps(report.as_dict(), indent=2) + "\n")
    print(f"Wrote {output}")
    print(
        f"False-alarm rate: {report.false_alarm_rate:.2%} "
        f"({report.n_false_alarms}/{report.n_windows})"
    )
    for name, severity in sorted(report.first_detected_severity.items()):
        label = "not detected" if severity is None else str(severity)
        print(f"  {name}: first detected at severity {label}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
