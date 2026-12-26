"""Tests de l'API. Lancement depuis la racine du projet :  python -m pytest tests -v"""
import base64
import io
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
# Base temporaire : les tests ne modifient pas l'historique réel.
os.environ["DB_PATH"] = str(Path(tempfile.mkdtemp()) / "test.db")

from fastapi.testclient import TestClient  # noqa: E402

import app as api  # noqa: E402
from preprocessing import load_image, preprocess  # noqa: E402

SAMPLES = sorted((ROOT / "samples").glob("*.jpg"))


@pytest.fixture(scope="module")
def client():
    with TestClient(api.app) as c:
        yield c


def png(size=(80, 60), mode="RGB"):
    buffer = io.BytesIO()
    Image.new(mode, size, 128).save(buffer, "PNG")
    return buffer.getvalue()


def send(client, data, name="image.png", **params):
    return client.post("/predict", files={"file": (name, data)}, params=params)


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True}


def test_model_info(client):
    info = client.get("/model-info").json()
    assert len(info["classes"]) == 8
    assert 0 < info["metrics"]["test_accuracy"] <= 1
    assert info["limitations"] and "diagnostic" in info["disclaimer"]


@pytest.mark.parametrize("path", SAMPLES, ids=lambda p: p.stem)
def test_predict_samples(client, path):
    r = send(client, path.read_bytes(), path.name)
    body = r.json()
    assert r.status_code == 200
    expected = client.get("/model-info").json()["classes"][int(path.stem.split("_")[1]) - 1]
    assert body["predicted_class"] == expected
    assert body["predicted_class"] == body["top3"][0]["class"]
    assert len(body["top3"]) == 3 and len(body["probabilities"]) == 8
    assert sum(body["probabilities"].values()) == pytest.approx(1, abs=1e-4)
    assert body["confidence"] == pytest.approx(max(body["probabilities"].values()))
    assert body["processing_time_ms"] > 0


def test_unstable_prediction_is_flagged(client, monkeypatch):
    import tensorflow as tf

    class UnstableModel:
        def __call__(self, views, training):
            assert views.shape == (2, 96, 96, 3)
            np.testing.assert_array_equal(views[1], views[0, :, ::-1])
            return tf.constant([
                [0.0, 0.0, 0.28, 0.0, 0.0, 0.0, 0.0, 0.72],
                [0.0, 0.0, 0.63, 0.0, 0.0, 0.0, 0.0, 0.37],
            ])

    monkeypatch.setattr(api.state["service"], "model", UnstableModel())
    body = send(client, png()).json()
    assert body["predicted_class"] == "Plaquette"
    assert body["low_confidence"] is True
    assert "Prédiction instable" in body["message"]


def test_crop_sensitive_prediction_is_flagged(client, monkeypatch):
    import tensorflow as tf

    class CropSensitiveModel:
        def __call__(self, views, training):
            assert views.shape == (3, 96, 96, 3)
            return tf.constant([
                [0.10, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.90],
                [0.10, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.90],
                [0.65, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.35],
            ])

    monkeypatch.setattr(api.state["service"], "model", CropSensitiveModel())
    body = send(client, png((200, 200))).json()
    assert body["predicted_class"] == "Plaquette"
    assert body["low_confidence"] is True
    assert "sensible au cadrage" in body["message"]


@pytest.mark.parametrize("mode", ["RGB", "L", "RGBA", "P"])
def test_image_modes(client, mode):
    assert send(client, png(mode=mode)).status_code == 200


def test_gradcam(client):
    body = send(client, png(), gradcam=True).json()
    assert Image.open(io.BytesIO(base64.b64decode(body["gradcam_png_base64"]))).size == (288, 288)


@pytest.mark.parametrize("data", [b"ceci n'est pas une image", b"", png()[:60]], ids=["texte", "vide", "tronquee"])
def test_invalid_image(client, data):
    r = send(client, data)
    assert r.status_code == 400 and r.json()["detail"]


def test_missing_file(client):
    assert client.post("/predict").status_code == 422


def test_file_too_large(client):
    assert send(client, b"0" * (api.MAX_FILE_SIZE + 1)).status_code == 413


def test_model_unavailable(client, monkeypatch):
    monkeypatch.setitem(api.state, "service", None)
    assert client.get("/health").json()["status"] == "degraded"
    assert send(client, png()).status_code == 503


def test_history_feedback_stats(client):
    pid = send(client, png(), "suivi.png").json()["id"]
    assert client.post(f"/feedback/{pid}", json={"is_correct": True}).status_code == 200
    latest = client.get("/history", params={"limit": 1}).json()[0]
    assert (latest["id"], latest["filename"], latest["is_correct"]) == (pid, "suivi.png", True)
    stats = client.get("/stats").json()
    assert stats["total"] >= 1 and stats["correct_count"] >= 1
    assert client.post("/feedback/999999", json={"is_correct": True}).status_code == 404


def test_preprocessing():
    x = preprocess(load_image(png((300, 120))))
    assert x.shape == (96, 96, 3) and x.dtype == np.float32
    assert x.min() >= -1 and x.max() <= 1


def test_crop_sensitivity_is_json_serialisable(client, monkeypatch):
    """Classe identique mais score du recadrage sous le seuil : la réponse doit rester un JSON valide."""
    class FakeOutput:
        def numpy(self):
            row = lambda p: [p] + [(1 - p) / 7] * 7
            return np.array([row(0.9), row(0.9), row(0.5)], dtype=np.float32)
    service = api.state["service"]
    monkeypatch.setattr(service, "model", lambda *_, **__: FakeOutput())
    r = send(client, png((200, 200)))
    assert r.status_code == 200 and r.json()["low_confidence"] is True
