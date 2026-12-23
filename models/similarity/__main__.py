r"""Build the image similarity index from a YAML config.

Example::

    uv run python -m models.similarity \
        --config configs/similarity/efficientnet_b0_tiny_imagenet.yml \
        --model-uri models:/efficientnet_b0_tiny_imagenet/3
    make similarity CONFIG=configs/similarity/efficientnet_b0_tiny_imagenet.yml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from models.job_lineage import inspect_job_git
from models.similarity.config import load_similarity_config
from models.similarity.pipeline import run_similarity


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        prog="python -m models.similarity",
        description=(
            "Export the penultimate-layer embedder (ONNX FP32 + INT8), index "
            "the gallery split and report recall@k / mAP@k on the query split."
        ),
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to a similarity config YAML under configs/similarity/.",
    )
    parser.add_argument(
        "--model-uri",
        default=None,
        help=(
            "MLflow model URI (models:/<name>/<version|alias>) of the classifier "
            "whose penultimate layer is the embedder. Overrides the optimize "
            "config's model identity."
        ),
    )
    parser.add_argument(
        "--card-dir",
        default=None,
        help="Also write the model card here (for example docs/model_cards).",
    )
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Allow a dirty git tree. Dirty trees store reproducible=false.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Load the config, build the index and print the retrieval metrics."""
    args = parse_args(argv)
    inspected = inspect_job_git(allow_dirty=args.allow_dirty)
    if inspected is None:
        print(
            "Refusing to run on a dirty git tree. Commit changes or pass --allow-dirty."
        )
        return 1
    git, reproducible = inspected
    config = load_similarity_config(args.config, model_uri=args.model_uri)
    print(f"Loaded config: {config.source_path}")
    print(f"Embedder optimize config: {config.optimize_config}")

    summary = run_similarity(
        config,
        git=git,
        reproducible=reproducible,
        card_dir=Path(args.card_dir) if args.card_dir else None,
    )
    print("Similarity index built.")
    print(json.dumps(summary["metrics"], indent=2))
    print(f"Index: {summary['index_dir']}")
    print(f"Model card: {summary['model_card']}")
    print(f"MLflow run_id={summary['mlflow_run_id']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
