"""Prétraitement unique, partagé par l'entraînement (notebook) et par l'API.

Toute image, quelle que soit sa taille, suit exactement les étapes suivies par
les données d'entraînement :
  1. correction de l'orientation EXIF et conversion en RVB ;
  2. découpe du plus grand carré central (pas de déformation) ;
  3. réduction à 64x64, la résolution de BloodMNIST ;
  4. agrandissement à 96x96, l'entrée du réseau ;
  5. normalisation des pixels de [0, 255] vers [-1, 1].
"""
import io

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

DATASET_SIZE = 64   # résolution des images de la base
INPUT_SIZE = 96     # taille attendue par le modèle
MAX_PIXELS = 40_000_000  # protection contre les images gigantesques
ALLOWED_FORMATS = {"JPEG", "PNG", "BMP", "WEBP"}


class InvalidImageError(ValueError):
    """Le fichier reçu n'est pas une image exploitable."""


def load_image(data: bytes) -> Image.Image:
    """Décode des octets en image RVB, ou lève InvalidImageError."""
    if not data:
        raise InvalidImageError("Le fichier est vide.")
    try:
        image = Image.open(io.BytesIO(data))
        if image.format not in ALLOWED_FORMATS:
            raise InvalidImageError(
                f"Format {image.format} non pris en charge (JPEG, PNG, BMP ou WEBP attendu)."
            )
        if image.width * image.height > MAX_PIXELS:
            raise InvalidImageError("L'image contient trop de pixels.")
        return ImageOps.exif_transpose(image).convert("RGB")
    except InvalidImageError:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError,
            ValueError, SyntaxError) as exc:
        raise InvalidImageError("Le fichier n'est pas une image lisible.") from exc


def resize_image(image: Image.Image) -> Image.Image:
    """Carré central, puis 64x64, puis 96x96 (étapes 2 à 4)."""
    side = min(image.size)
    left, top = (image.width - side) // 2, (image.height - side) // 2
    image = image.crop((left, top, left + side, top + side))
    if side != DATASET_SIZE:
        image = image.resize((DATASET_SIZE, DATASET_SIZE), Image.Resampling.BICUBIC)
    return image.resize((INPUT_SIZE, INPUT_SIZE), Image.Resampling.BILINEAR)


def normalize(pixels):
    """[0, 255] -> [-1, 1]. Fonctionne sur un tableau NumPy ou un tenseur."""
    return pixels / 127.5 - 1.0


def preprocess(image: Image.Image) -> np.ndarray:
    """Image RVB -> tableau float32 de forme (96, 96, 3)."""
    return normalize(np.asarray(resize_image(image), dtype=np.float32))
