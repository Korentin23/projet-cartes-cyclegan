"""Téléchargement et extraction du dataset "maps" de pix2pix.

Utilisation en ligne de commande, depuis la racine du projet :
    python -m src.data.download

Ou depuis un notebook :
    from src.data.download import download_maps
    download_maps()
"""

import tarfile
import urllib.request
from pathlib import Path

from src.config import MAPS_ARCHIVE, MAPS_DIR, MAPS_URL, RAW_DIR


def _progress(block_num: int, block_size: int, total_size: int) -> None:
    """Affiche l'avancement du téléchargement."""
    if total_size <= 0:
        return
    done = min(block_num * block_size, total_size)
    pct = 100 * done / total_size
    print(f"\r  {done / 1e6:6.1f} / {total_size / 1e6:.1f} Mo ({pct:5.1f} %)", end="")


def download_maps(force: bool = False) -> Path:
    """Télécharge et extrait le dataset maps dans data/raw/maps.

    Ne fait rien si le dataset est déjà présent (sauf si force=True).
    Retourne le chemin du dossier extrait.
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    if MAPS_DIR.exists() and any(MAPS_DIR.iterdir()) and not force:
        print(f"Dataset déjà présent : {MAPS_DIR}")
        return MAPS_DIR

    if not MAPS_ARCHIVE.exists() or force:
        print(f"Téléchargement de {MAPS_URL}")
        urllib.request.urlretrieve(MAPS_URL, MAPS_ARCHIVE, reporthook=_progress)
        print()

    print(f"Extraction dans {RAW_DIR}")
    with tarfile.open(MAPS_ARCHIVE, "r:gz") as tar:
        try:
            tar.extractall(RAW_DIR, filter="data")  # Python >= 3.12 : extraction sécurisée
        except TypeError:
            tar.extractall(RAW_DIR)  # versions plus anciennes de Python

    print(f"Terminé : {MAPS_DIR}")
    return MAPS_DIR


if __name__ == "__main__":
    download_maps()
