"""Export des résultats en CSV et en PDF."""
import base64
import io
from xml.sax.saxutils import escape

import pandas as pd
from PIL import Image as PILImage, ImageOps
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from formatting import probability_pct

DISCLAIMER = ("Prédiction produite par une intelligence artificielle. Prototype pédagogique : "
              "ce document ne constitue pas un diagnostic médical.")


def to_csv(results: list[dict]) -> bytes:
    rows = [{"id": r["id"], "date": r["created_at"], "fichier": r["filename"], "classe": r["predicted_class"],
             "confiance": round(r["confidence"], 4), "temps_ms": r["processing_time_ms"],
             **{f"p_{c}": round(p, 4) for c, p in r["probabilities"].items()}} for r in results]
    # Point-virgule et BOM : le fichier s'ouvre directement dans Excel en français.
    return pd.DataFrame(rows).to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig")


def to_pdf(result: dict, image: bytes) -> bytes:
    styles, buffer = getSampleStyleSheet(), io.BytesIO()
    picture = ImageOps.exif_transpose(PILImage.open(io.BytesIO(image))).convert("RGB")
    picture.thumbnail((600, 600))
    source = io.BytesIO()
    picture.save(source, "PNG")
    source.seek(0)
    ratio = 6 * cm / max(picture.size)
    cam = io.BytesIO(base64.b64decode(result["gradcam_png_base64"]))
    pictures = Table([[Image(source, picture.width * ratio, picture.height * ratio), Image(cam, 6 * cm, 6 * cm)],
                      ["Image analysée", "Zones influentes (Grad-CAM)"]], colWidths=8 * cm)
    pictures.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, 0), "MIDDLE")]))
    rows = [["Classe", "Probabilité"]] + [
        [c, probability_pct(p)]
        for c, p in sorted(result["probabilities"].items(), key=lambda x: -x[1])]
    table = Table(rows, colWidths=[8 * cm, 4 * cm])
    table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f66ba")),
                               ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("ALIGN", (1, 0), (1, -1), "RIGHT"),
                               ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor("#d5d9df"))]))
    details = (f"Fichier : {escape(result['filename'])}<br/>Date : {result['created_at'].replace('T', ' à ')}"
               f"<br/>Prédiction n° {result['id']}, calculée en {result['processing_time_ms']:.0f} ms")
    SimpleDocTemplate(buffer, pagesize=A4, title="Résultat HémoScan", topMargin=1.8 * cm).build([
        Paragraph("HémoScan : résultat d'analyse", styles["Title"]), Paragraph(details, styles["Normal"]),
        Spacer(1, 12), Paragraph(escape(result["message"]), styles["Heading3"]), Spacer(1, 6), pictures,
        Spacer(1, 14), table, Spacer(1, 16), Paragraph(DISCLAIMER, styles["Italic"])])
    return buffer.getvalue()
