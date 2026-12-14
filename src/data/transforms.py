"""Transformations appliquées au chargement des images (communes à tous les modèles).

- Entraînement : agrandissement léger, recadrage aléatoire, retournement aléatoire,
  puis normalisation des pixels dans [-1, 1] (sortie tanh des générateurs).
- Test : redimensionnement simple et même normalisation, sans hasard.
Les augmentations restent ici (et non dans les fichiers préparés) pour changer à chaque époque.
"""

import torchvision.transforms as T

_NORMALIZE = T.Normalize([0.5] * 3, [0.5] * 3)  # [0, 1] -> [-1, 1]


def train_transform(img_size: int = 256) -> T.Compose:
    load_size = int(img_size * 1.12)  # 256 -> 286, 128 -> 143
    return T.Compose([
        T.Resize(load_size, T.InterpolationMode.BICUBIC),
        T.RandomCrop(img_size),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        _NORMALIZE,
    ])


def test_transform(img_size: int = 256) -> T.Compose:
    return T.Compose([
        T.Resize(img_size, T.InterpolationMode.BICUBIC),
        T.ToTensor(),
        _NORMALIZE,
    ])


def denorm(x):
    """Tenseur (3, H, W) dans [-1, 1] -> tableau numpy (H, W, 3) dans [0, 1], pour l'affichage."""
    return (x * 0.5 + 0.5).clamp(0, 1).permute(1, 2, 0).cpu().numpy()
