"""Write a 4x4 train-augmentation preview grid for a transform recipe."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import yaml
from PIL import Image

if TYPE_CHECKING:
    import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from models.data.transforms import load_transform_recipe, resolve_recipe_path  # noqa: E402

DEFAULT_RECIPE = "imagenet_classify@2"
DEFAULT_OUTPUT = Path("docs/images/imagenet_classify_v2_preview.png")
GRID_ROWS = 4
GRID_COLS = 4
TILE_GAP = 4
SOURCE_SIZE = 64


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the preview renderer."""
    parser = argparse.ArgumentParser(
        description="Render a 4x4 preview of a recipe's train augmentations."
    )
    parser.add_argument(
        "--recipe",
        default=DEFAULT_RECIPE,
        help="Recipe pin (name@version) or YAML path.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="PNG path. Defaults to docs/images/<name>_v<version>_preview.png.",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=None,
        help="Optional $IMAGE_SIZE override.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Base seed; tile i uses seed + i.",
    )
    return parser.parse_args(argv)


def default_output_path(recipe: str) -> Path:
    """Return the committed preview path for a recipe pin."""
    if recipe == DEFAULT_RECIPE:
        return DEFAULT_OUTPUT
    stem = Path(recipe).stem if Path(recipe).suffix else recipe.replace("@", "_v")
    return Path("docs/images") / f"{stem}_preview.png"


def make_source_image(size: int = SOURCE_SIZE) -> Image.Image:
    """Build a deterministic RGB source image with visible structure."""
    pixels = np.zeros((size, size, 3), dtype=np.uint8)
    half = size // 2
    pixels[:half, :half] = (220, 40, 40)
    pixels[:half, half:] = (40, 180, 70)
    pixels[half:, :half] = (40, 80, 210)
    pixels[half:, half:] = (230, 200, 40)
    yy, xx = np.ogrid[:size, :size]
    circle = (yy - size // 2) ** 2 + (xx - size // 2) ** 2 <= (size // 5) ** 2
    pixels[circle] = (250, 250, 250)
    return Image.fromarray(pixels, mode="RGB")


def denormalize_chw(
    tensor: torch.Tensor,
    mean: list[float] | tuple[float, ...],
    std: list[float] | tuple[float, ...],
) -> np.ndarray:
    """Invert Normalize and return an HWC uint8 image."""
    array = tensor.detach().cpu().contiguous().numpy().astype(np.float32, copy=False)
    mean_arr = np.asarray(mean, dtype=np.float32)[:, None, None]
    std_arr = np.asarray(std, dtype=np.float32)[:, None, None]
    image = np.clip(array * std_arr + mean_arr, 0.0, 1.0)
    return (image.transpose(1, 2, 0) * 255.0).round().astype(np.uint8)


def recipe_normalize(recipe_path: Path) -> tuple[list[float], list[float]]:
    """Read mean/std from a recipe YAML ``normalize`` block."""
    raw = yaml.safe_load(recipe_path.read_text()) or {}
    block = raw.get("normalize") if isinstance(raw, dict) else None
    if not isinstance(block, dict):
        raise ValueError(f"Recipe {recipe_path} is missing a normalize mapping")
    mean = [float(v) for v in block["mean"]]
    std = [float(v) for v in block["std"]]
    return mean, std


def assemble_grid(
    tiles: list[np.ndarray], *, rows: int, cols: int, gap: int
) -> Image.Image:
    """Paste HWC uint8 tiles into a rows x cols grid."""
    if len(tiles) != rows * cols:
        raise ValueError(f"Expected {rows * cols} tiles, got {len(tiles)}")
    tile_h, tile_w = tiles[0].shape[:2]
    canvas_h = rows * tile_h + (rows + 1) * gap
    canvas_w = cols * tile_w + (cols + 1) * gap
    canvas = np.full((canvas_h, canvas_w, 3), 24, dtype=np.uint8)
    for index, tile in enumerate(tiles):
        row, col = divmod(index, cols)
        top = gap + row * (tile_h + gap)
        left = gap + col * (tile_w + gap)
        canvas[top : top + tile_h, left : left + tile_w] = tile
    return Image.fromarray(canvas, mode="RGB")


def render_preview(
    recipe: str,
    output: Path,
    *,
    image_size: int | None = None,
    seed: int = 0,
) -> Path:
    """Apply the train pipeline 16 times and write a 4x4 PNG grid.

    Args:
        recipe: Recipe pin or path.
        output: Destination PNG path.
        image_size: Optional ``$IMAGE_SIZE`` override.
        seed: Base RNG seed for the 16 tiles.

    Returns:
        The written output path.
    """
    recipe_path = resolve_recipe_path(recipe)
    pair = load_transform_recipe(recipe_path, image_size=image_size)
    mean, std = recipe_normalize(recipe_path)
    source = make_source_image()
    tiles: list[np.ndarray] = []
    for index in range(GRID_ROWS * GRID_COLS):
        pair.train.pipeline.set_random_seed(seed + index)
        tensor = pair.train(source)
        tiles.append(denormalize_chw(tensor, mean, std))
    grid = assemble_grid(tiles, rows=GRID_ROWS, cols=GRID_COLS, gap=TILE_GAP)
    output.parent.mkdir(parents=True, exist_ok=True)
    grid.save(output)
    return output


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    args = parse_args(argv)
    output = args.output or default_output_path(args.recipe)
    written = render_preview(
        args.recipe,
        output,
        image_size=args.image_size,
        seed=args.seed,
    )
    print(written)


if __name__ == "__main__":
    main()
