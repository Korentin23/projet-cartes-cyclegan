"""Datasets PyTorch communs à tous les modèles.

Ils lisent les dossiers préparés par src/data/prepare.py :
    <root>/trainA, <root>/trainB, <root>/testA, <root>/testB

- UnpairedFolder : entraînement sans paires. Une photo de trainA et une carte
  tirée AU HASARD dans trainB, indépendamment de la photo.
- PairedTest : évaluation. Une photo de testA et SA vraie carte dans testB
  (même nom de fichier). À n'utiliser que pour mesurer les résultats.
"""

import random
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset

_EXTS = {".jpg", ".jpeg", ".png"}


def _list_images(folder: Path) -> list[Path]:
    if not folder.exists():
        raise FileNotFoundError(
            f"{folder} introuvable. Lancez d'abord la préparation des données (notebook 01)."
        )
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in _EXTS)


def _open(path: Path) -> Image.Image:
    return Image.open(path).convert("RGB")


class UnpairedFolder(Dataset):
    """Entraînement sans paires : {"A": photo, "B": carte d'un autre endroit}."""

    def __init__(self, root, transform):
        root = Path(root)
        self.files_A = _list_images(root / "trainA")
        self.files_B = _list_images(root / "trainB")
        self.transform = transform

    def __len__(self):
        return len(self.files_A)

    def __getitem__(self, i):
        A = _open(self.files_A[i])
        B = _open(random.choice(self.files_B))  # carte tirée au hasard, sans lien avec A
        return {"A": self.transform(A), "B": self.transform(B)}


class PairedTest(Dataset):
    """Évaluation : {"A": photo, "B": sa vraie carte, "name": nom du fichier}."""

    def __init__(self, root, transform):
        root = Path(root)
        self.files_A = _list_images(root / "testA")
        self.dir_B = root / "testB"
        self.transform = transform
        missing = [p.name for p in self.files_A if not (self.dir_B / p.name).exists()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} cartes manquantes dans testB, ex. {missing[:3]}")

    def __len__(self):
        return len(self.files_A)

    def __getitem__(self, i):
        path_A = self.files_A[i]
        A = _open(path_A)
        B = _open(self.dir_B / path_A.name)
        return {"A": self.transform(A), "B": self.transform(B), "name": path_A.name}
