"""Tests du cadrage de la cellule (interface). Lancement : python -m pytest tests"""
import io
import sys
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "interface"))
import framing  # noqa: E402


def cell(size=(600, 400), centre=(420, 150), radius=40):
    image = Image.new("RGB", size, (240, 215, 205))
    x, y = centre
    ImageDraw.Draw(image).ellipse([x - radius, y - radius, x + radius, y + radius], fill=(95, 45, 130))
    return image


def test_small_cell_is_centred_and_enlarged():
    left, top, side = framing.automatic(cell())
    assert abs(left + side / 2 - 420) < 10 and abs(top + side / 2 - 150) < 10
    assert 0.55 < 80 / side < 0.75


def test_dataset_format_is_never_changed():
    assert framing.automatic(cell((64, 64), (15, 15), 6)) == (0, 0, 64)


def test_uniform_image_keeps_full_frame():
    assert framing.automatic(Image.new("RGB", (300, 200), "gray")) == (50, 0, 200)


def test_full_frame_matches_backend_centering_with_odd_offset():
    assert framing.full(Image.new("RGB", (203, 200))) == (1, 0, 200)


@pytest.mark.parametrize("cx, cy, side", [(0, 0, 100), (600, 400, 300), (300, 200, 5000), (300, 200, 1)])
def test_frame_stays_inside_image(cx, cy, side):
    left, top, side = framing.clamp(cell(), cx, cy, side)
    assert left >= 0 and top >= 0 and left + side <= 600 and top + side <= 400


def test_crop_is_a_readable_square():
    image = Image.open(io.BytesIO(framing.crop(cell(), (10, 20, 100))))
    assert image.size == (100, 100)
