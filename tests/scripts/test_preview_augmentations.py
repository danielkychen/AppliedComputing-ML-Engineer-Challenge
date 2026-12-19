"""Tests for the augmentation preview script."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from scripts.preview_augmentations import GRID_COLS, GRID_ROWS, TILE_GAP, render_preview


def test_preview_writes_four_by_four_grid(tmp_path: Path):
    output = tmp_path / "preview.png"
    written = render_preview(
        "imagenet_classify@2",
        output,
        image_size=32,
        seed=0,
    )
    assert written == output
    assert output.is_file()
    image = Image.open(output)
    tile = 32
    expected = GRID_ROWS * tile + (GRID_ROWS + 1) * TILE_GAP
    assert image.size == (expected, expected)
    assert GRID_COLS == 4
    assert image.mode == "RGB"
