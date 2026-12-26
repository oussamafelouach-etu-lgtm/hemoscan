"""Échanges HTTP avec l'API. Toute erreur devient une ApiError au message lisible."""
import os

import requests

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000").rstrip("/")


class ApiError(Exception):
    pass


def _call(method: str, path: str, timeout: float = 30, **kwargs):
    try:
        response = requests.request(method, API_URL + path, timeout=timeout, **kwargs)
    except requests.ConnectionError as exc:
        raise ApiError(f"L'API est injoignable ({API_URL}). Vérifiez que le serveur est démarré.") from exc
    except requests.Timeout as exc:
        raise ApiError("L'API met trop de temps à répondre. Réessayez.") from exc
    except requests.RequestException as exc:
        raise ApiError("La communication avec l'API a échoué.") from exc
    try:
        body = response.json()
    except ValueError as exc:
        raise ApiError(f"Réponse illisible de l'API (code {response.status_code}).") from exc
    if not response.ok:
        raise ApiError(body.get("detail", f"Erreur {response.status_code}"))
    return body


def health():
    return _call("GET", "/health", timeout=3)


def model_info():
    return _call("GET", "/model-info", timeout=10)


def predict(name: str, data: bytes):
    return _call("POST", "/predict", timeout=60, files={"file": (name, data)}, params={"gradcam": "true"})


def history(limit: int = 1000):
    return _call("GET", "/history", params={"limit": limit})


def stats():
    return _call("GET", "/stats")


def feedback(prediction_id: int, is_correct: bool):
    return _call("POST", f"/feedback/{prediction_id}", json={"is_correct": is_correct})
