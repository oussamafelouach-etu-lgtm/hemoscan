"""Chargement du modèle, prédiction et carte Grad-CAM."""
import base64
import io
import json
import os
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

from preprocessing import INPUT_SIZE, preprocess, resize_image

MODEL_DIR = Path(os.environ.get("MODEL_DIR", Path(__file__).resolve().parent.parent / "models"))
# Dernière étape du réseau dont les cartes font encore 6x6 (la sortie finale est en 3x3).
GRADCAM_LAYER = "block_13_expand_relu"


class ModelService:
    """Garde le modèle en mémoire : une seule instance est créée au démarrage."""

    def __init__(self, model_dir: Path = MODEL_DIR):
        self.info = json.loads((model_dir / "model_info.json").read_text(encoding="utf-8"))
        self.classes = self.info["classes"]
        self.model = tf.keras.models.load_model(model_dir / "best_model.keras")
        if self.model.output_shape[-1] != len(self.classes):
            raise RuntimeError("Le modèle et model_info.json n'ont pas le même nombre de classes.")
        self.cam_model = tf.keras.Model(
            self.model.input,
            [self.model.get_layer(GRADCAM_LAYER).output, self.model.get_layer("logits").output],
        )
        # Premier appel à vide : la première prédiction de l'utilisateur n'est pas ralentie.
        self.model(tf.zeros((1, INPUT_SIZE, INPUT_SIZE, 3)), training=False)

    def predict(self, image: Image.Image, gradcam: bool = False) -> dict:
        start = time.perf_counter()
        batch = preprocess(image)[None]
        # Un reflet horizontal conserve la classe biologique de la cellule.
        views = [batch, batch[:, :, ::-1, :]]
        short_side = min(image.size)
        if short_side >= 128:
            side = round(short_side * 0.7)
            left, top = (image.width - side) // 2, (image.height - side) // 2
            centre = image.crop((left, top, left + side, top + side))
            views.append(preprocess(centre)[None])
        predictions = self.model(np.concatenate(views, axis=0), training=False).numpy()
        proba, mirrored_proba = predictions[:2]
        order = np.argsort(proba)[::-1]
        elapsed = (time.perf_counter() - start) * 1000
        confidence = float(proba[order[0]])
        unstable = int(mirrored_proba.argmax()) != int(order[0])
        threshold = self.info["low_confidence_threshold"]
        crop_sensitive = len(predictions) == 3 and (
            int(predictions[2].argmax()) != int(order[0])
            or confidence >= threshold > predictions[2, order[0]]
        )
        # bool() : NumPy renvoie son propre type, que JSON ne sait pas écrire.
        low = bool(unstable or crop_sensitive or confidence < threshold)
        result = {
            "predicted_class": self.classes[order[0]],
            "confidence": confidence,
            "low_confidence": low,
            "top3": [{"class": self.classes[i], "probability": float(proba[i])} for i in order[:3]],
            "probabilities": {c: float(v) for c, v in zip(self.classes, proba)},
            "processing_time_ms": round(elapsed, 1),
            "message": self._message(self.classes[order[0]], confidence, low, unstable, crop_sensitive),
        }
        if gradcam:
            result["gradcam_png_base64"] = self._gradcam(image, batch, int(order[0]))
        return result

    @staticmethod
    def _message(name: str, confidence: float, low: bool, unstable: bool, crop_sensitive: bool) -> str:
        # Jamais « 100 % » : le modèle n'est pas infaillible.
        level = "plus de 99 %" if confidence >= 0.99 else f"{confidence * 100:.0f} %"
        text = f"Le modèle classe cette image comme « {name} » avec une confiance de {level}. "
        if unstable:
            text += "Prédiction instable : la classe change quand l’image est retournée horizontalement. "
        elif crop_sensitive:
            text += "Prédiction sensible au cadrage : vérifiez que la cellule est bien centrée. "
        elif low:
            text += "Cette confiance est faible : le résultat est incertain, essayez une image plus nette. "
        return text + "Ce résultat doit être interprété en tenant compte des limites du modèle."

    def _gradcam(self, image: Image.Image, batch: np.ndarray, index: int) -> str:
        """Superpose à l'image les zones qui ont le plus soutenu la classe prédite."""
        with tf.GradientTape() as tape:
            features, logits = self.cam_model(batch, training=False)
            score = logits[:, index]
        weights = tf.reduce_mean(tape.gradient(score, features), axis=(1, 2), keepdims=True)
        cam = tf.nn.relu(tf.reduce_sum(weights * features, axis=-1))[0].numpy()
        cam = cam / cam.max() if cam.max() > 0 else cam
        size = (288, 288)
        heat = np.asarray(Image.fromarray(np.uint8(cam * 255)).resize(size, Image.Resampling.BICUBIC)) / 255.0
        picture = np.asarray(resize_image(image).resize(size, Image.Resampling.BICUBIC), dtype=np.float32)
        color = np.array([255, 90, 0], dtype=np.float32)
        alpha = (0.65 * heat)[..., None]
        blended = Image.fromarray(np.uint8(picture * (1 - alpha) + color * alpha))
        buffer = io.BytesIO()
        blended.save(buffer, format="PNG")
        return base64.b64encode(buffer.getvalue()).decode()
