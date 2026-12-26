"""Formatage des mesures et des scores du modèle pour l'affichage."""


def pct(value: float) -> str:
    return f"{value * 100:.1f} %".replace(".", ",")


def probability_pct(value: float) -> str:
    label = pct(value)
    if label == "100,0 %":
        return "> 99,9 %"
    if value > 0 and label == "0,0 %":
        return "< 0,1 %"
    return label
