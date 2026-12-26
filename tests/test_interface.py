"""Vérifie le cadrage des imports et l'affichage des scores."""
import io
import sys
from pathlib import Path

import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest
from streamlit.util import calc_hash

INTERFACE = Path(__file__).resolve().parents[1] / "interface"
sys.path.insert(0, str(INTERFACE))
import api_client  # noqa: E402
from formatting import probability_pct  # noqa: E402


@pytest.mark.parametrize("score, expected", [
    (1.0, "> 99,9 %"),
    (0.999997735, "> 99,9 %"),
    (0.999, "99,9 %"),
    (0.718, "71,8 %"),
    (0.000002265, "< 0,1 %"),
    (0.0, "0,0 %"),
])
def test_probability_display(score, expected):
    assert probability_pct(score) == expected


@pytest.mark.parametrize("size", [(256, 256), (256, 260), (256, 192)])
def test_default_upload_frame(monkeypatch, size):
    monkeypatch.setattr(api_client, "health", lambda: {"model_loaded": True})
    ui = AppTest.from_file(str(INTERFACE / "main.py"), default_timeout=60)
    # AppTest.switch_page accepte les pages définies par un fichier, pas les fonctions.
    ui._page_hash = calc_hash("prediction")
    ui.run()

    data = io.BytesIO()
    Image.new("RGB", size, "gray").save(data, "PNG")
    ui.file_uploader[0].set_value(("cellule.png", data.getvalue(), "image/png")).run()

    assert not ui.exception
    assert ui.selectbox[0].value == "Automatique"
    assert set(ui.selectbox[0].options) == {"Image entière", "Automatique", "Manuel"}
