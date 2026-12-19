"""Drift false-alarm and corruption-detection calibration helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from models.validation.drift import DriftThresholds, evaluate_embedding_drift
from models.validation.drift_shift import SHIFT_CORRUPTIONS
from models.validation.embeddings import (
    EmbeddingReferenceArtifacts,
    assign_clusters,
    fit_embedding_reference,
    transform_embeddings,
)

DEFAULT_CALIBRATION_WINDOWS = 20
DEFAULT_DETECTION_RATE = 0.5


@dataclass(frozen=True)
class WindowScore:
    """Outcome of scoring one embedding window against a frozen reference."""

    drift_detected: bool
    psi_failed: bool
    ks_failed: bool


@dataclass(frozen=True)
class CorruptionResult:
    """Detection rate for one corruption at one severity."""

    corruption: str
    severity: int
    detection_rate: float
    n_detected: int
    n_windows: int


@dataclass(frozen=True)
class CalibrationReport:
    """False-alarm and corruption-detection summary."""

    n_windows: int
    window_size: int
    false_alarm_rate: float
    n_false_alarms: int
    thresholds: DriftThresholds
    corruptions: tuple[CorruptionResult, ...]
    first_detected_severity: dict[str, int | None]
    model_name: str
    config_path: str | None = None

    def as_dict(self) -> dict[str, Any]:
        """JSON-serializable summary."""
        return {
            "model_name": self.model_name,
            "config_path": self.config_path,
            "n_windows": self.n_windows,
            "window_size": self.window_size,
            "false_alarm_rate": self.false_alarm_rate,
            "n_false_alarms": self.n_false_alarms,
            "thresholds": {
                "max_psi": self.thresholds.max_psi,
                "alpha": self.thresholds.alpha,
                "max_ks_frac_failed": self.thresholds.max_ks_frac_failed,
            },
            "first_detected_severity": dict(self.first_detected_severity),
            "corruptions": [
                {
                    "corruption": row.corruption,
                    "severity": row.severity,
                    "detection_rate": row.detection_rate,
                    "n_detected": row.n_detected,
                    "n_windows": row.n_windows,
                }
                for row in self.corruptions
            ],
        }


def sample_window_indices(
    n_pool: int,
    window_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw a bootstrap window of ``window_size`` rows from ``n_pool``.

    Samples with replacement so successive windows of the same pool are
    distinct multisets. Drawing without replacement when ``window_size``
    equals the pool size would only permute the same rows, and the drift
    tests ignore row order.
    """
    if n_pool < 1:
        raise ValueError("Cannot sample a window from an empty pool")
    if window_size < 1:
        raise ValueError("window_size must be >= 1")
    return rng.choice(n_pool, size=window_size, replace=True)


def score_embedding_window(
    *,
    artifacts: EmbeddingReferenceArtifacts,
    current_raw: np.ndarray,
    thresholds: DriftThresholds,
) -> WindowScore:
    """Project ``current_raw`` and run the embedding drift gate."""
    projected = transform_embeddings(
        current_raw,
        pca_mean=artifacts.pca_mean,
        pca_components=artifacts.pca_components,
    )
    cluster_ids = assign_clusters(projected, artifacts.cluster_centers)
    cluster_counts = np.bincount(
        cluster_ids, minlength=int(artifacts.cluster_counts.size)
    ).astype(np.float64)
    evaluation = evaluate_embedding_drift(
        reference_projected=artifacts.projected,
        current_projected=projected,
        bin_edges=artifacts.bin_edges,
        reference_cluster_counts=artifacts.cluster_counts,
        current_cluster_counts=cluster_counts,
        thresholds=thresholds,
    )
    by_name = {test.name: test for test in evaluation.tests}
    return WindowScore(
        drift_detected=evaluation.drift_detected,
        psi_failed=bool(by_name["psi_embedding"].failed),
        ks_failed=bool(by_name["ks_embedding"].failed),
    )


def false_alarm_rate_from_embeddings(
    *,
    reference_embeddings: np.ndarray,
    pool_embeddings: np.ndarray,
    thresholds: DriftThresholds,
    n_windows: int = DEFAULT_CALIBRATION_WINDOWS,
    window_size: int | None = None,
    seed: int = 0,
    embedding_kwargs: dict[str, Any] | None = None,
) -> tuple[float, int, EmbeddingReferenceArtifacts, int]:
    """Estimate the same-distribution false-alarm rate on resampled windows.

    Returns:
        ``(rate, n_false_alarms, artifacts, window_size)``.
    """
    if n_windows < 1:
        raise ValueError("n_windows must be >= 1")
    artifacts = fit_embedding_reference(
        reference_embeddings, **(embedding_kwargs or {})
    )
    pool = np.asarray(pool_embeddings, dtype=np.float64)
    size = int(window_size) if window_size is not None else int(pool.shape[0])
    rng = np.random.default_rng(seed)
    alarms = 0
    for _ in range(n_windows):
        idx = sample_window_indices(pool.shape[0], size, rng)
        score = score_embedding_window(
            artifacts=artifacts,
            current_raw=pool[idx],
            thresholds=thresholds,
        )
        if score.drift_detected:
            alarms += 1
    return alarms / n_windows, alarms, artifacts, size


def detection_rate_from_embeddings(
    *,
    artifacts: EmbeddingReferenceArtifacts,
    pool_embeddings: np.ndarray,
    thresholds: DriftThresholds,
    n_windows: int = DEFAULT_CALIBRATION_WINDOWS,
    window_size: int | None = None,
    seed: int = 0,
) -> tuple[float, int, int]:
    """Detection rate of resampled windows drawn from a (shifted) pool."""
    pool = np.asarray(pool_embeddings, dtype=np.float64)
    size = int(window_size) if window_size is not None else int(pool.shape[0])
    rng = np.random.default_rng(seed)
    detected = 0
    for _ in range(n_windows):
        idx = sample_window_indices(pool.shape[0], size, rng)
        score = score_embedding_window(
            artifacts=artifacts,
            current_raw=pool[idx],
            thresholds=thresholds,
        )
        if score.drift_detected:
            detected += 1
    return detected / n_windows, detected, size


def first_detected_severity(
    rows: list[CorruptionResult] | tuple[CorruptionResult, ...],
    *,
    min_rate: float = DEFAULT_DETECTION_RATE,
) -> dict[str, int | None]:
    """Lowest severity whose detection rate is at least ``min_rate``."""
    found: dict[str, int | None] = {name: None for name in sorted(SHIFT_CORRUPTIONS)}
    for row in sorted(rows, key=lambda item: (item.corruption, item.severity)):
        if found.get(row.corruption) is not None:
            continue
        if row.detection_rate >= min_rate:
            found[row.corruption] = row.severity
    return found


def render_calibration_markdown(report: CalibrationReport) -> str:
    """Render ``benchmarks/drift_calibration_<model>.md``."""
    lines = [
        f"# Drift calibration: {report.model_name}",
        "",
        f"- Config: `{report.config_path or 'n/a'}`",
        f"- Windows: {report.n_windows}",
        f"- Window size: {report.window_size}",
        (
            "- Thresholds: "
            f"max_psi={report.thresholds.max_psi}, "
            f"alpha={report.thresholds.alpha}, "
            f"max_ks_frac_failed={report.thresholds.max_ks_frac_failed}"
        ),
        (
            f"- False-alarm rate: {report.false_alarm_rate:.2%} "
            f"({report.n_false_alarms}/{report.n_windows})"
        ),
        "",
        "## Detection rate by corruption",
        "",
        "| corruption | severity | detection rate | detected / windows |",
        "| --- | --- | --- | --- |",
    ]
    for row in report.corruptions:
        lines.append(
            f"| {row.corruption} | {row.severity} | {row.detection_rate:.2%} | "
            f"{row.n_detected}/{row.n_windows} |"
        )
    lines.extend(
        [
            "",
            "## First detected severity",
            "",
            "A corruption is detected at the lowest severity whose detection "
            f"rate is at least {DEFAULT_DETECTION_RATE:.0%}.",
            "",
            "| corruption | severity |",
            "| --- | --- |",
        ]
    )
    for name in sorted(SHIFT_CORRUPTIONS):
        severity = report.first_detected_severity.get(name)
        label = "not detected" if severity is None else str(severity)
        lines.append(f"| {name} | {label} |")
    lines.append("")
    return "\n".join(lines)


def write_calibration_markdown(report: CalibrationReport, path: str | Path) -> Path:
    """Write the calibration Markdown report."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(render_calibration_markdown(report))
    return dest


def calibrate_from_embedding_pools(
    *,
    reference_embeddings: np.ndarray,
    clean_pool: np.ndarray,
    shifted_pools: dict[tuple[str, int], np.ndarray],
    thresholds: DriftThresholds,
    n_windows: int = DEFAULT_CALIBRATION_WINDOWS,
    window_size: int | None = None,
    seed: int = 0,
    model_name: str,
    config_path: str | None = None,
    embedding_kwargs: dict[str, Any] | None = None,
) -> CalibrationReport:
    """Compute FAR and per-corruption detection rates from embedding pools.

    Args:
        reference_embeddings: Reference window used to fit PCA / clusters.
        clean_pool: Same-distribution embeddings resampled for the FAR.
        shifted_pools: Map ``(corruption, severity)`` to corrupted embeddings.
        thresholds: Drift gate under test.
        n_windows: Number of resampled windows (``K``).
        window_size: Rows per window. Defaults to the clean pool size.
        seed: RNG seed for window resampling.
        model_name: Label written into the report.
        config_path: Optional source YAML path.
        embedding_kwargs: Optional ``fit_embedding_reference`` overrides.

    Returns:
        A ``CalibrationReport``.
    """
    far, n_alarms, artifacts, size = false_alarm_rate_from_embeddings(
        reference_embeddings=reference_embeddings,
        pool_embeddings=clean_pool,
        thresholds=thresholds,
        n_windows=n_windows,
        window_size=window_size,
        seed=seed,
        embedding_kwargs=embedding_kwargs,
    )
    rows: list[CorruptionResult] = []
    for corruption in sorted(SHIFT_CORRUPTIONS):
        for severity in range(1, 6):
            pool = shifted_pools.get((corruption, severity))
            if pool is None:
                continue
            rate, n_detected, _size = detection_rate_from_embeddings(
                artifacts=artifacts,
                pool_embeddings=pool,
                thresholds=thresholds,
                n_windows=n_windows,
                window_size=size,
                seed=seed + 1000 * severity + len(corruption),
            )
            rows.append(
                CorruptionResult(
                    corruption=corruption,
                    severity=severity,
                    detection_rate=rate,
                    n_detected=n_detected,
                    n_windows=n_windows,
                )
            )
    return CalibrationReport(
        n_windows=n_windows,
        window_size=size,
        false_alarm_rate=far,
        n_false_alarms=n_alarms,
        thresholds=thresholds,
        corruptions=tuple(rows),
        first_detected_severity=first_detected_severity(rows),
        model_name=model_name,
        config_path=config_path,
    )
