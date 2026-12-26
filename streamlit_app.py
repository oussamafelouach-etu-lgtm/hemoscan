"""Point d'entrée pour Streamlit Community Cloud.

L'hébergeur ne lance qu'un seul programme : ce fichier démarre donc l'API FastAPI en
arrière-plan, sur la même machine, puis affiche l'interface. Elles communiquent toujours par HTTP.
"""
import os
import runpy
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
PORT = os.environ.get("HEMOSCAN_API_PORT", "8000")
URL = f"http://127.0.0.1:{PORT}"
os.environ["API_URL"] = URL


class LocalApi:
    """Un seul processus d'API pour tous les visiteurs ; il est relancé s'il s'arrête."""

    def __init__(self):
        self.lock, self.process = threading.Lock(), None

    def ensure(self, wait: float = 120) -> bool:
        with self.lock:
            if self.process is None or self.process.poll() is not None:
                env = {**os.environ, "TF_CPP_MIN_LOG_LEVEL": "2",
                       "DB_PATH": str(Path(tempfile.gettempdir()) / "hemoscan.db")}
                self.process = subprocess.Popen(
                    [sys.executable, "-m", "uvicorn", "app:app", "--host", "127.0.0.1", "--port", PORT],
                    cwd=ROOT / "backend", env=env)
            end = time.monotonic() + wait
            while time.monotonic() < end and self.process.poll() is None:
                try:
                    with urllib.request.urlopen(URL + "/health", timeout=2):
                        return True
                except OSError:
                    time.sleep(0.5)
        return False


@st.cache_resource(show_spinner=False)
def local_api() -> LocalApi:
    return LocalApi()


with st.spinner("Démarrage de l'application et chargement du modèle..."):
    local_api().ensure()

sys.path.insert(0, str(ROOT / "interface")) if str(ROOT / "interface") not in sys.path else None
runpy.run_path(str(ROOT / "interface" / "main.py"), run_name="__main__")
