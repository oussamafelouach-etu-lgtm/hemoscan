"""API FastAPI de classification de cellules sanguines.

Lancement depuis le dossier backend :  uvicorn app:app --port 8000
Documentation interactive :            http://127.0.0.1:8000/docs
"""
import logging
from contextlib import asynccontextmanager
from pathlib import PurePath

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

import database
from model_service import ModelService
from preprocessing import InvalidImageError, load_image

logger = logging.getLogger("uvicorn.error")
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 Mo
state: dict = {"service": None}


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Charge le modèle une seule fois, au démarrage du serveur."""
    database.init()
    try:
        state["service"] = ModelService()
        logger.info("Modèle chargé.")
    except Exception:  # l'API démarre quand même : /health signale le problème
        logger.exception("Le modèle n'a pas pu être chargé.")
    yield
    state["service"] = None


app = FastAPI(title="HémoScan API", version="1.0", lifespan=lifespan,
              description="Classification de cellules sanguines. Prototype pédagogique, "
                          "pas un outil de diagnostic médical.")


@app.exception_handler(RequestValidationError)
async def validation_error(_: Request, exc: RequestValidationError):
    fields = ", ".join(str(e["loc"][-1]) for e in exc.errors())
    return JSONResponse(status_code=422, content={"detail": f"Requête invalide, champ(s) à vérifier : {fields}."})


@app.exception_handler(Exception)
async def unexpected_error(_: Request, exc: Exception):
    logger.error("Erreur inattendue", exc_info=exc)
    return JSONResponse(status_code=500, content={"detail": "Erreur interne du serveur."})


def get_service() -> ModelService:
    if state["service"] is None:
        raise HTTPException(503, "Le modèle n'est pas disponible.")
    return state["service"]


class Feedback(BaseModel):
    is_correct: bool


@app.get("/health", tags=["Serveur"])
def health():
    """Indique si le serveur fonctionne et si le modèle est chargé."""
    ready = state["service"] is not None
    return {"status": "ok" if ready else "degraded", "model_loaded": ready}


@app.get("/model-info", tags=["Modèle"])
def model_info():
    """Architecture, classes, métriques et limites du modèle."""
    return get_service().info


@app.post("/predict", tags=["Modèle"])
def predict(file: UploadFile = File(description="Image JPEG, PNG, BMP ou WEBP, 10 Mo maximum"),
            gradcam: bool = Query(False, description="Ajouter la carte Grad-CAM (PNG en base64)")):
    """Classe une image et enregistre le résultat dans l'historique."""
    service = get_service()
    data = file.file.read(MAX_FILE_SIZE + 1)
    if len(data) > MAX_FILE_SIZE:
        raise HTTPException(413, "Le fichier dépasse 10 Mo.")
    try:
        image = load_image(data)
    except InvalidImageError as exc:
        raise HTTPException(400, str(exc)) from exc
    filename = PurePath(file.filename or "image").name[:200]
    result = service.predict(image, gradcam)
    prediction_id, created_at = database.add(filename, result)
    return {"id": prediction_id, "created_at": created_at, "filename": filename, **result}


@app.get("/history", tags=["Historique"])
def history(limit: int = Query(100, ge=1, le=1000)):
    """Dernières prédictions, de la plus récente à la plus ancienne."""
    return database.history(limit)


@app.post("/feedback/{prediction_id}", tags=["Historique"])
def feedback(prediction_id: int, body: Feedback):
    """Enregistre l'avis de l'utilisateur : prédiction correcte ou incorrecte."""
    if not database.set_feedback(prediction_id, body.is_correct):
        raise HTTPException(404, "Prédiction introuvable.")
    return {"id": prediction_id, "is_correct": body.is_correct}


@app.get("/stats", tags=["Historique"])
def stats():
    """Statistiques d'utilisation pour le tableau de bord."""
    return database.stats()
