"""Chargement du dataset maps et séparation sans paires.

Chaque fichier du dataset est une image 1200 x 600 :
la photo aérienne à gauche, la carte correspondante à droite.

Organisation utilisée dans le projet :
- maps/train : sert à construire deux domaines (photos A, cartes B), dans
  deux configurations comparées :
    * "disjoint" : photos d'une moitié, cartes de l'autre moitié ;
    * "full"     : toutes les photos et toutes les cartes (comme l'article).
  Dans les deux cas, aucune paire n'est utilisée (apprentissage non supervisé).
- maps/val : gardé en paires, utilisé UNIQUEMENT pour l'évaluation (test).
"""

import json
import random
from pathlib import Path

import numpy as np
from PIL import Image

from src.config import MAPS_DIR, SEED, SPLITS_DIR


# ---------------------------------------------------------------------------
# Lecture des fichiers
# ---------------------------------------------------------------------------

def list_files(split: str = "train", maps_dir: Path = MAPS_DIR) -> list[Path]:
    """Liste triée des images d'un split ("train" ou "val")."""
    folder = Path(maps_dir) / split
    if not folder.exists():
        raise FileNotFoundError(
            f"{folder} introuvable. Lancez d'abord download_maps()."
        )
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".png"})


def load_pair(path: Path) -> tuple[Image.Image, Image.Image]:
    """Ouvre un fichier du dataset et renvoie (photo, carte)."""
    img = Image.open(path).convert("RGB")
    w, h = img.size
    half = w // 2
    photo = img.crop((0, 0, half, h))
    carte = img.crop((half, 0, w, h))
    return photo, carte


def load_photo(path: Path) -> Image.Image:
    """Renvoie seulement la photo aérienne (moitié gauche)."""
    return load_pair(path)[0]


def load_map(path: Path) -> Image.Image:
    """Renvoie seulement la carte (moitié droite)."""
    return load_pair(path)[1]


# ---------------------------------------------------------------------------
# Séparation sans paires
# ---------------------------------------------------------------------------

SPLIT_MODES = ("disjoint", "full")


def make_unpaired_split(
    mode: str = "disjoint", maps_dir: Path = MAPS_DIR, seed: int = SEED, save: bool = True
) -> dict[str, list[str]]:
    """Prépare les deux domaines d'entraînement à partir de maps/train.

    Deux configurations, que l'on compare dans le projet :
    - mode="disjoint" : train est coupé en deux moitiés sans fichier commun.
        Photos de l'une, cartes de l'autre : la vraie carte d'une photo
        n'existe PAS dans les données d'entraînement (cas d'usage réel).
    - mode="full" : toutes les photos d'un côté, toutes les cartes de l'autre
        (comme l'article CycleGAN). Les paires ne sont jamais utilisées, mais la
        vraie carte de chaque photo est présente quelque part dans le tas.

    Dans les deux cas, l'entraînement tirera une photo et une carte
    indépendamment : aucune paire n'est utilisée.

    Renvoie un dictionnaire :
        "photos" : fichiers dont on utilise uniquement la PHOTO (domaine A)
        "cartes" : fichiers dont on utilise uniquement la CARTE (domaine B)
    """
    if mode not in SPLIT_MODES:
        raise ValueError(f"mode doit être l'un de {SPLIT_MODES}, pas {mode!r}")

    files = [p.name for p in list_files("train", maps_dir)]

    if mode == "disjoint":
        shuffled = files[:]
        random.Random(seed).shuffle(shuffled)
        mid = len(shuffled) // 2
        split = {"photos": sorted(shuffled[:mid]), "cartes": sorted(shuffled[mid:])}
        assert not set(split["photos"]) & set(split["cartes"]), "Les moitiés se recouvrent !"
    else:  # "full"
        split = {"photos": sorted(files), "cartes": sorted(files)}

    if save:
        SPLITS_DIR.mkdir(parents=True, exist_ok=True)
        with open(SPLITS_DIR / f"unpaired_split_{mode}.json", "w") as f:
            json.dump(split, f, indent=2)
    return split


def load_unpaired_split(mode: str = "disjoint", maps_dir: Path = MAPS_DIR) -> dict[str, list[str]]:
    """Relit la séparation sauvegardée pour ce mode, ou la crée si elle n'existe pas."""
    path = SPLITS_DIR / f"unpaired_split_{mode}.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return make_unpaired_split(mode, maps_dir)


# ---------------------------------------------------------------------------
# Petites statistiques pour l'exploration
# ---------------------------------------------------------------------------

def dataset_summary(maps_dir: Path = MAPS_DIR) -> dict:
    """Nombre d'images par split et taille des fichiers."""
    summary = {}
    for split in ("train", "val"):
        files = list_files(split, maps_dir)
        sizes = {Image.open(p).size for p in files[:50]}  # échantillon
        summary[split] = {"nombre": len(files), "tailles (échantillon)": sorted(sizes)}
    return summary


def dominant_colors(images: list[Image.Image], n_colors: int = 8, sample: int = 20000,
                    seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """Trouve les couleurs dominantes d'un ensemble d'images (k-means simple).

    Utile pour repérer les couleurs des cartes (routes, eau, parcs, bâti),
    qui serviront plus tard à définir les classes de l'évaluation.
    Renvoie (couleurs RGB, proportion de chaque couleur), triées par fréquence.
    """
    rng = np.random.default_rng(seed)
    pixels = np.concatenate(
        [np.asarray(img, dtype=np.float32).reshape(-1, 3) for img in images]
    )
    pixels = pixels[rng.choice(len(pixels), size=min(sample, len(pixels)), replace=False)]

    # k-means en quelques itérations (évite une dépendance à scikit-learn)
    centers = pixels[rng.choice(len(pixels), size=n_colors, replace=False)]
    for _ in range(20):
        dists = ((pixels[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
        labels = dists.argmin(1)
        for k in range(n_colors):
            if (labels == k).any():
                centers[k] = pixels[labels == k].mean(0)

    counts = np.bincount(labels, minlength=n_colors) / len(labels)
    order = counts.argsort()[::-1]
    return centers[order].round().astype(int), counts[order]
