"""Cadrage de la cellule avant l'envoi à l'API.

Le modèle a appris sur des images où une seule cellule est centrée et occupe
environ deux tiers du cadre. Une photo cadrée autrement est donc recadrée ici.
Les images de 64x64 pixels, au format de la base, ne sont jamais modifiées.
"""
import io

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

DATASET_SIZE = 64
TARGET = 0.65        # part du cadre occupée par le noyau dans la base (médiane)
THRESHOLD = 0.4      # entre le noyau (0) et le fond (1), réglé sur le jeu d'entraînement
WORK_SIZE = 160      # la détection se fait sur une copie réduite
MIN_BLOB = 0.04      # en dessous, la tache est trop petite pour être une cellule


def open_image(data: bytes) -> Image.Image:
    return ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")


def _largest_blob(mask: np.ndarray):
    """Boîte (x0, y0, x1, y1) de la plus grande tache du masque, ou None."""
    # Masque élargi d'un pixel : les lobes d'un même noyau restent ensemble.
    wide = np.asarray(Image.fromarray(np.uint8(mask) * 255).filter(ImageFilter.MaxFilter(3))) > 0
    height, width = mask.shape
    todo = set(np.flatnonzero(wide).tolist())
    solid, best, best_count = mask.ravel(), None, 0
    while todo:
        stack = [todo.pop()]
        blob = []
        while stack:
            p = stack.pop()
            blob.append(p)
            x = p % width
            for q, valid in ((p - width, True), (p + width, True), (p - 1, x > 0), (p + 1, x < width - 1)):
                if valid and q in todo:
                    todo.remove(q)
                    stack.append(q)
        blob = np.array(blob)
        blob = blob[solid[blob]]
        if len(blob) > best_count:
            best, best_count = blob, len(blob)
    if best is None:
        return None
    ys, xs = np.divmod(best, width)
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


def detect(image: Image.Image):
    """Cadre carré (centre x, centre y, côté) en pixels autour de la cellule, ou None.

    Le noyau est violet : peu de rouge, et plus de bleu que de vert. Les globules
    rouges et le fond gardent une valeur élevée.
    """
    scale = min(1.0, WORK_SIZE / max(image.size))
    small = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))),
                         Image.Resampling.BICUBIC).filter(ImageFilter.GaussianBlur(1))
    pixels = np.asarray(small, dtype=np.float32)
    value = pixels[..., 0] + 0.5 * (pixels[..., 1] - pixels[..., 2])
    background = np.percentile(value, 90)
    dark = np.percentile(value, 1)
    if background - dark < 40:      # image presque uniforme : rien à cadrer
        return None
    box = _largest_blob(value < dark + THRESHOLD * (background - dark))
    if box is None:
        return None
    x0, y0, x1, y1 = (v / scale for v in box)
    size = max(x1 - x0, y1 - y0)
    if size < MIN_BLOB * min(image.size):
        return None
    return (x0 + x1) / 2, (y0 + y1) / 2, size / TARGET


def clamp(image: Image.Image, cx: float, cy: float, side: float):
    """Garde le cadre carré à l'intérieur de l'image. Renvoie (gauche, haut, côté)."""
    side = int(round(min(max(side, 16), *image.size)))
    left = int(round(min(max(cx - side / 2, 0), image.width - side)))
    top = int(round(min(max(cy - side / 2, 0), image.height - side)))
    return left, top, side


def full(image: Image.Image):
    """Cadre par défaut de l'API : le plus grand carré central."""
    side = min(image.size)
    return (image.width - side) // 2, (image.height - side) // 2, side


def automatic(image: Image.Image):
    """Cadre proposé : autour de la cellule, ou l'image entière si rien n'est trouvé."""
    if image.size == (DATASET_SIZE, DATASET_SIZE):
        return full(image)
    found = detect(image)
    return clamp(image, *found) if found else full(image)


def crop(image: Image.Image, frame) -> bytes:
    left, top, side = frame
    buffer = io.BytesIO()
    image.crop((left, top, left + side, top + side)).save(buffer, format="PNG")
    return buffer.getvalue()


def preview(image: Image.Image, frame) -> Image.Image:
    """Image réduite sur laquelle le cadre est dessiné."""
    left, top, side = frame
    scale = 480 / max(image.size)
    shown = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))))
    box = [round(left * scale), round(top * scale), round((left + side) * scale) - 1, round((top + side) * scale) - 1]
    ImageDraw.Draw(shown).rectangle(box, outline="#1f66ba", width=5)
    return shown
