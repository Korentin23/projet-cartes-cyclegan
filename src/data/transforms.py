"""Transformations appliquées au chargement des images (communes à tous les modèles).

Deux cas :
- prepared=False : images brutes (data/raw/maps, 600 x 600). On redimensionne ici.
- prepared=True  : images de data/processed (src/data/prepare.py), déjà à la bonne taille.
  On ne fait plus que ce qui doit changer à chaque époque ou dépend du modèle.

Entraînement : recadrage aléatoire, retournement aléatoire, puis pixels ramenés dans [-1, 1]
(sortie tanh des générateurs). Test : uniquement la conversion et la normalisation.
"""

import torchvision.transforms as T

from src.config import LOAD_SCALE

_NORMALIZE = T.Normalize([0.5] * 3, [0.5] * 3)  # [0, 1] -> [-1, 1]


def train_transform(img_size: int = 256, prepared: bool = False) -> T.Compose:
    steps = [] if prepared else [T.Resize(int(img_size * LOAD_SCALE), T.InterpolationMode.BICUBIC)]
    steps += [
        T.RandomCrop(img_size),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        _NORMALIZE,
    ]
    return T.Compose(steps)


def test_transform(img_size: int = 256, prepared: bool = False) -> T.Compose:
    steps = [] if prepared else [T.Resize(img_size, T.InterpolationMode.BICUBIC)]
    steps += [T.ToTensor(), _NORMALIZE]
    return T.Compose(steps)


def denorm(x):
    """Tenseur (3, H, W) dans [-1, 1] -> tableau numpy (H, W, 3) dans [0, 1], pour l'affichage."""
    return (x * 0.5 + 0.5).clamp(0, 1).permute(1, 2, 0).cpu().numpy()
