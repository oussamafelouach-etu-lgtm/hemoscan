# HémoScan : classification d'images médicales (cellules sanguines)

Application qui reconnaît le type d'une cellule sanguine à partir d'une photo de microscope. Elle affiche la classe prédite, le niveau de confiance et les zones de l'image qui ont compté (Grad-CAM).

> Prototype pédagogique. Cette application n'est pas un outil de diagnostic médical.

**Sujet :** Projet 4, classification d'images médicales

**Réalisé par :** Oussama FELOUACH, Ayoub EL HOUANI, M'barek ETTALEBY

## Version en ligne

L'application est prévue pour Streamlit Community Cloud. `streamlit_app.py` démarre l'API sur la même machine, puis affiche l'interface. En ligne, l'API et sa documentation `/docs` ne sont pas accessibles depuis l'extérieur, et l'historique est partagé entre les visiteurs puis effacé à chaque redémarrage. N'envoyez aucune donnée personnelle ou médicale.

## Installation (Windows, Python 3.11)

`lancer.bat` installe tout au premier lancement. Pour installer à la main, depuis le dossier du projet :

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Si l'installation échoue à cause d'un chemin trop long, placez le projet dans un dossier court, par exemple `C:\ProjetDL`.

## Lancement

Double-cliquez sur `lancer.bat`. Deux fenêtres s'ouvrent, l'API et l'interface, puis le navigateur affiche http://localhost:8501. Le chargement du modèle peut prendre une minute.

Pour lancer les deux programmes à la main, utilisez deux terminaux ouverts dans le dossier du projet :

```powershell
cd backend; ..\.venv\Scripts\python.exe -m uvicorn app:app --port 8000
```

```powershell
cd interface; ..\.venv\Scripts\python.exe -m streamlit run main.py
```

Documentation interactive de l'API : http://127.0.0.1:8000/docs

Si les ports 8000 ou 8501 sont déjà occupés, choisissez-en d'autres :

```powershell
$env:HEMOSCAN_API_PORT = "8001"
$env:HEMOSCAN_UI_PORT = "8502"
.\lancer.bat
```

## Utilisation

1. Ouvrez la page **Prédiction**.
2. Déposez une ou plusieurs images, ou choisissez un exemple.
3. Cliquez sur **Lancer la prédiction**.
4. Lisez le résultat, donnez votre avis, puis exportez en PDF ou en CSV si besoin.

Pour montrer une erreur, renommez un fichier texte en `.jpg` et envoyez-le.

## Routes de l'API

| Route | Rôle |
|---|---|
| `GET /health` | État du serveur et du modèle |
| `GET /model-info` | Architecture, classes, métriques, limites |
| `POST /predict` | Champ `file` (image, 10 Mo max), option `?gradcam=true` |
| `GET /history` | Dernières prédictions |
| `POST /feedback/{id}` | Avis : `{"is_correct": true}` |
| `GET /stats` | Statistiques d'utilisation |

```powershell
curl.exe -F "file=@samples/exemple_1_basophile.jpg" http://127.0.0.1:8000/predict
```

## Modèle

MobileNetV2 pré-entraîné sur ImageNet puis ajusté (TensorFlow/Keras), comparé à un CNN simple. Résultats sur les 3 421 images du jeu de test :

| Modèle | Exactitude | F1 macro |
|---|---|---|
| CNN de référence | 96,11 % | 95,87 % |
| MobileNetV2 amélioré | **98,71 %** | **98,82 %** |

![Matrice de confusion](results/confusion_matrix.png)

- **Classes :** basophile, éosinophile, érythroblaste, granulocyte immature, lymphocyte, monocyte, neutrophile, plaquette.
- **Entrée :** image RVB ; carré central, 64×64, puis 96×96 pixels.
- **Normalisation :** pixels ramenés entre -1 et 1. Le code est dans `backend/preprocessing.py`, commun à l'entraînement et à l'API.
- **Limites :** le modèle attribue toujours l'une des huit classes, même à une image hors sujet. Les données viennent d'un seul hôpital et de donneurs sains. Une image doit contenir une seule cellule. Sur quatre photos externes, aux classes estimées à l'œil, une seule a été bien reconnue.

Robustesse, sur 800 images de test modifiées (`results/robustness.csv`) :

| Image envoyée | Sans cadrage | Avec cadrage automatique |
|---|---|---|
| Image d'origine | 98,6 % | 98,1 % |
| Cellule 2 fois plus petite | 92,1 % | 98,0 % |
| Bord blanc | 65,5 % | 98,0 % |
| Image floue | 83,6 % | 67,2 % |

Le notebook entraîne le CNN de référence et ajuste MobileNetV2 à partir des poids ImageNet. Les augmentations d'entraînement incluent la taille de la cellule, le cadrage, le flou, les couleurs, les symétries et les rotations. Les ensembles officiels de validation et de test conservent le prétraitement de l'API.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest tests -v
```

## Refaire l'entraînement

1. Téléchargez [bloodmnist_64.npz](https://zenodo.org/records/10519652) (149 Mo) dans un dossier `data/`.
2. Exécutez `notebooks/entrainement_evaluation.ipynb`. Comptez environ 30 minutes sur un processeur sans carte graphique.

L'application n'a pas besoin du dossier `data/` : ne le joignez pas à la remise. Le dossier `.venv/` ne doit pas être joint non plus.

## Contenu

```
backend/      API, prétraitement, modèle, base SQLite
interface/    application Streamlit
models/       best_model.keras, baseline_model.keras, model_info.json
notebooks/    entraînement et évaluation
tests/        tests de l'API, du cadrage et de l'interface
samples/      images d'exemple (jeu de test)
results/      métriques et figures
```

## Sources

Données : BloodMNIST, [MedMNIST v2](https://medmnist.com), licence CC BY 4.0. Images d'origine : Acevedo et al., *Data in Brief*, 2020.

## Importer ses propres images

Le modèle attend **une seule cellule, centrée, qui remplit environ les deux tiers de l'image**.

- **Automatique** (par défaut) : un cadre bleu est placé autour de la cellule.
- **Manuel** : la taille et la position du cadre se règlent avec trois curseurs.
- **Image entière** : utilise le plus grand carré central. À choisir si la photo est déjà bien cadrée, ou si l'image est floue.

Les images de 64×64 pixels, au format de la base, ne sont pas recadrées. Évitez les images floues,
les dessins et les cellules qui ne font pas partie des huit classes. Une photo prise avec un autre
microscope ou une autre coloration peut rester mal classée, même bien cadrée.

L'API compare la prédiction à celle d'un reflet horizontal et, pour les images d'au moins 128 pixels de côté, à celle d'un carré central plus serré. Elle indique quand la classe change ou quand le recadrage fait passer le score sous le seuil de confiance.
