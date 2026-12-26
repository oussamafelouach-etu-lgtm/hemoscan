"""Interface Streamlit d'HémoScan.

Lancement depuis le dossier interface :  streamlit run main.py
L'interface ne charge pas le modèle : elle interroge l'API par HTTP.
"""
import base64
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

import api_client as api
import exports
import framing
from formatting import pct, probability_pct

ASSETS = Path(__file__).parent / "assets"
SAMPLES = Path(__file__).parent.parent / "samples"
BLUE, LIGHT = "#1f66ba", "#a9c4e6"
MAX_FILES = 20

st.set_page_config(page_title="HémoScan", page_icon=":material/biotech:", layout="wide")
st.session_state.setdefault("results", [])   # [(résultat de l'API, octets de l'image)]
st.session_state.setdefault("errors", [])


def bars(data: pd.DataFrame, category: str, value: str, label: str, highlight: str | None = None):
    """Barres horizontales triées, valeur écrite au bout de chaque barre."""
    base = alt.Chart(data).encode(
        y=alt.Y(f"{category}:N", sort="-x", title=None, axis=alt.Axis(labelLimit=200, ticks=False, domain=False)),
        x=alt.X(f"{value}:Q", axis=None, scale=alt.Scale(domain=[0, data[value].max() * 1.15 or 1])),
        tooltip=[alt.Tooltip(f"{category}:N", title="Classe"), alt.Tooltip(f"{label}:N", title="Valeur")])
    color = alt.value(BLUE) if highlight is None else alt.condition(
        alt.datum[category] == highlight, alt.value(BLUE), alt.value(LIGHT))
    st.altair_chart(base.mark_bar(size=18, cornerRadiusEnd=4).encode(color=color)
                    + base.mark_text(align="left", dx=6, color="#1d2530").encode(text=f"{label}:N"),
                    width="stretch", height=34 * len(data) + 20)


def clear_results():
    st.session_state.results, st.session_state.errors = [], []


def analyse(files: list[tuple[str, bytes]]):
    clear_results()
    progress = st.progress(0.0, "Analyse en cours")
    for i, (name, data) in enumerate(files, 1):
        try:
            st.session_state.results.append((api.predict(name, data), data))
        except api.ApiError as exc:
            st.session_state.errors.append(f"{name} : {exc}")
        progress.progress(i / len(files), f"Analyse en cours : {i} sur {len(files)}")
    progress.empty()


def send_feedback(prediction_id: int):
    choice = st.session_state[f"feedback_{prediction_id}"]
    if choice is not None:
        try:
            api.feedback(prediction_id, choice == 1)
            st.toast("Merci, votre avis est enregistré.")
        except api.ApiError as exc:
            st.toast(str(exc), icon=":material/error:")


# --- Écran 1 : accueil -------------------------------------------------------
def home():
    left, right = st.columns([5, 6], gap="large", vertical_alignment="center")
    with left:
        st.title("HémoScan")
        st.markdown("#### Reconnaître une cellule sanguine à partir d'une photo de microscope")
        st.write("Compter et identifier les cellules d'un frottis sanguin demande du temps et un œil exercé. "
                 "HémoScan montre comment un réseau de neurones peut proposer un type de cellule, "
                 "avec son niveau de confiance et les zones de l'image qui ont compté.")
        if st.button("Analyser une image", type="primary", icon=":material/biotech:"):
            st.switch_page(PREDICTION)
    with right:
        st.image(str(ASSETS / "cellules.png"), caption="Les huit types de cellules reconnus (images BloodMNIST)")
    st.warning("Prototype pédagogique : cette application n'est pas un outil de diagnostic médical.",
               icon=":material/info:")
    st.caption("Projet 4 : classification d'images médicales. Réalisé par Oussama FELOUACH, Ayoub EL HOUANI, M'barek ETTALEBY.")


@st.cache_data(max_entries=60, show_spinner=False)
def proposed_frame(data: bytes):
    return framing.automatic(framing.open_image(data))


def choose_frame(name: str, data: bytes, key: str) -> bytes:
    """Affiche l'image et son cadre, et renvoie les octets à envoyer à l'API."""
    with st.container(border=True, width=230):
        try:
            image = framing.open_image(data)
        except Exception:
            st.caption(f":material/broken_image: {name} : aperçu impossible")
            return data   # l'API refusera le fichier avec un message clair
        if image.size == (framing.DATASET_SIZE, framing.DATASET_SIZE):
            st.image(image, caption=name, width=130)
            return data   # format de la base : aucun recadrage nécessaire
        slot = st.empty()
        mode = st.selectbox("Cadrage", ["Automatique", "Manuel", "Image entière"],
                            key=f"mode_{key}", on_change=clear_results)
        if mode == "Image entière":
            frame = framing.full(image)
            if image.width == image.height:
                slot.image(image, caption=name)
                return data
            slot.image(framing.preview(image, frame), caption=name)
            return data
        left, top, side = proposed_frame(data)
        if mode == "Manuel":
            smallest = min(image.size)
            percent = st.slider("Taille du cadre (%)", 5, 100, min(100, max(5, round(100 * side / smallest))),
                                key=f"size_{key}", on_change=clear_results)
            x = st.slider("Position horizontale (%)", 0, 100, round(100 * (left + side / 2) / image.width),
                          key=f"x_{key}", on_change=clear_results)
            y = st.slider("Position verticale (%)", 0, 100, round(100 * (top + side / 2) / image.height),
                          key=f"y_{key}", on_change=clear_results)
            left, top, side = framing.clamp(image, x * image.width / 100, y * image.height / 100,
                                            percent * smallest / 100)
        slot.image(framing.preview(image, (left, top, side)), caption=name)
        if side < framing.DATASET_SIZE:
            st.caption(":material/warning: Cellule trop petite dans l'image : résultat peu fiable.")
        return framing.crop(image, (left, top, side))


# --- Écrans 2 et 3 : prédiction et résultats ---------------------------------
def prediction():
    st.title("Prédiction")
    source = st.segmented_control("Source de l'image", ["Mes images", "Exemples"], default="Mes images",
                                  required=True, on_change=clear_results)
    files = []
    if source == "Mes images":
        # Pas de filtre strict sur le contenu : c'est l'API qui valide réellement le fichier.
        uploads = st.file_uploader("Déposez une ou plusieurs images (JPEG, PNG, BMP ou WEBP, 10 Mo maximum)",
                                   type=["jpg", "jpeg", "png", "bmp", "webp"], accept_multiple_files=True,
                                   on_change=clear_results)
        files = [(f.name, f.getvalue()) for f in uploads]
    else:
        samples = sorted(SAMPLES.glob("*.jpg"))
        picked = st.pills("Images du jeu de test", samples, selection_mode="multi", on_change=clear_results,
                          format_func=lambda p: p.stem.split("_", 2)[-1].replace("_", " ").capitalize())
        files = [(p.name, p.read_bytes()) for p in picked]
    if len(files) > MAX_FILES:
        st.warning(f"Seules les {MAX_FILES} premières images seront analysées.")
        files = files[:MAX_FILES]
    if files:
        with st.container(horizontal=True):
            files = [(name, choose_frame(name, data, f"{i}_{name}")) for i, (name, data) in enumerate(files)]
        if source == "Mes images":
            st.caption("Le modèle attend une seule cellule centrée. Si elle est décentrée ou trop petite, "
                       "essayez le cadrage « Automatique » ou « Manuel ».")
    label = "Lancer la prédiction" if len(files) < 2 else f"Lancer la prédiction ({len(files)} images)"
    if st.button(label, type="primary", disabled=not files, icon=":material/play_arrow:"):
        analyse(files)
    for error in st.session_state.errors:
        st.error(error, icon=":material/error:")
    if st.session_state.results:
        results()


def results():
    items = st.session_state.results
    st.header("Résultats")
    index = 0
    if len(items) > 1:
        st.dataframe(pd.DataFrame([{"Fichier": r["filename"], "Classe prédite": r["predicted_class"],
                                    "Confiance": probability_pct(r["confidence"]),
                                    "À vérifier": "Oui" if r["low_confidence"] else ""} for r, _ in items]),
                     hide_index=True)
        index = st.selectbox("Image à détailler", range(len(items)), format_func=lambda i: items[i][0]["filename"])
    result, image = items[index]
    (st.warning if result["low_confidence"] else st.success)(
        result["message"], icon=":material/help:" if result["low_confidence"] else ":material/check_circle:")
    with st.container(horizontal=True):
        st.metric("Classe prédite", result["predicted_class"], border=True)
        st.metric("Niveau de confiance", probability_pct(result["confidence"]), border=True)
        st.metric("Temps de traitement", f"{result['processing_time_ms']:.0f} ms", border=True)
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Trois classes les plus probables")
        for rank, item in enumerate(result["top3"], 1):
            st.markdown(f"{rank}. **{item['class']}** : {probability_pct(item['probability'])}")
        st.subheader("Probabilité de chaque classe")
        table = pd.DataFrame(result["probabilities"].items(), columns=["classe", "p"])
        table["texte"] = table["p"].map(probability_pct)
        bars(table, "classe", "p", "texte", highlight=result["predicted_class"])
    with right:
        st.subheader("Ce que le modèle a regardé")
        a, b = st.columns(2)
        a.image(image, caption="Image analysée", width="stretch")
        b.image(base64.b64decode(result["gradcam_png_base64"]), caption="Grad-CAM", width="stretch")
        st.caption("En orange : les zones qui ont le plus soutenu la classe prédite. "
                   "La carte est peu précise (6 × 6 cases agrandies).")
        st.markdown("**Cette prédiction est-elle correcte ?**")
        st.feedback("thumbs", key=f"feedback_{result['id']}", on_change=send_feedback, args=(result["id"],))
        with st.container(horizontal=True):
            st.download_button("Télécharger le PDF", exports.to_pdf(result, image),
                               f"hemoscan_{result['id']}.pdf", "application/pdf", icon=":material/picture_as_pdf:")
            st.download_button("Télécharger le CSV", exports.to_csv([r for r, _ in items]),
                               "hemoscan_resultats.csv", "text/csv", icon=":material/table_view:")
    st.caption("Prédiction produite par une intelligence artificielle. Ne pas utiliser pour un diagnostic.")


# --- Historique et statistiques ----------------------------------------------
def dashboard():
    st.title("Historique et statistiques")
    stats, rows = api.stats(), api.history()
    if not rows:
        st.info("Aucune prédiction pour le moment. Analysez une première image pour remplir cette page.")
        return
    n = stats["feedback_count"]
    with st.container(horizontal=True):
        st.metric("Prédictions", stats["total"], border=True)
        st.metric("Confiance moyenne", probability_pct(stats["average_confidence"]), border=True)
        st.metric("Temps moyen", f"{stats['average_time_ms']:.0f} ms", border=True)
        st.metric("Jugées correctes", f"{stats['correct_count']} sur {n}" if n else "Aucun avis", border=True)
    st.subheader("Prédictions par classe")
    table = pd.DataFrame(stats["by_class"].items(), columns=["classe", "nombre"])
    table["texte"] = table["nombre"].astype(str)
    bars(table, "classe", "nombre", "texte")
    st.subheader("Historique")
    verdict = {True: "Correcte", False: "Incorrecte", None: ""}
    log = pd.DataFrame([{"N°": r["id"], "Date": r["created_at"].replace("T", " "), "Fichier": r["filename"],
                         "Classe prédite": r["predicted_class"], "Confiance": probability_pct(r["confidence"]),
                         "Avis": verdict[r["is_correct"]]} for r in rows])
    st.dataframe(log, hide_index=True)
    st.download_button("Exporter l'historique (CSV)", log.to_csv(index=False, sep=";").encode("utf-8-sig"),
                       "hemoscan_historique.csv", "text/csv", icon=":material/download:")


# --- Écran 4 : informations sur le modèle ------------------------------------
def about():
    st.title("Informations sur le modèle")
    info = api.model_info()
    st.info(info["disclaimer"], icon=":material/smart_toy:")
    m, b = info["metrics"], info["baseline_metrics"]
    with st.container(horizontal=True):
        gain = (m["test_accuracy"] - b["test_accuracy"]) * 100
        st.metric("Exactitude (test)", pct(m["test_accuracy"]), border=True,
                  delta=f"{gain:+.1f} points par rapport au CNN de référence".replace(".", ","))
        st.metric("F1 macro (test)", pct(m["test_macro_f1"]), border=True)
        st.metric("AUC macro (test)", f"{m['test_macro_auc']:.4f}".replace(".", ","), border=True)
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Fiche technique")
        parameters = f"{info['parameters']:,}".replace(",", " ")
        st.markdown(f"- **Framework** : {info['framework']}\n- **Architecture** : {info['architecture']}\n"
                    f"- **Paramètres** : {parameters}\n- **Entrée** : {' × '.join(map(str, info['input_size']))}\n"
                    f"- **Prétraitement** : {info['preprocessing']}\n- **Données** : {info['dataset']}")
        st.subheader("Classes reconnues")
        st.markdown("\n".join(f"- {c}" for c in info["classes"]))
    with right:
        st.subheader("Limites")
        st.markdown("\n".join(f"- {x}" for x in info["limitations"]))
        matrix = Path(__file__).parent.parent / "results" / "confusion_matrix.png"
        if matrix.exists():
            st.subheader("Matrice de confusion")
            st.image(str(matrix), width="stretch")


PREDICTION = st.Page(prediction, title="Prédiction", icon=":material/biotech:", url_path="prediction")
HOME = st.Page(home, title="Accueil", icon=":material/home:", default=True)
page = st.navigation([
    HOME, PREDICTION,
    st.Page(dashboard, title="Historique", icon=":material/bar_chart:", url_path="historique"),
    st.Page(about, title="Modèle", icon=":material/info:", url_path="modele")], position="top")
if page == HOME:
    page.run()  # l'accueil n'a pas besoin de l'API
else:
    try:
        if not api.health()["model_loaded"]:
            st.error("Le serveur fonctionne, mais le modèle n'est pas chargé. Consultez les messages de l'API.")
            st.stop()
        page.run()
    except api.ApiError as exc:
        st.error(str(exc), icon=":material/cloud_off:")
        st.caption("Au démarrage, le chargement du modèle peut prendre une minute.")
        st.button("Réessayer", icon=":material/refresh:")
