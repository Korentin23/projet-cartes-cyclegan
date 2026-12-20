"""Préparation des données pour tous les modèles, au format standard CycleGAN / CUT.

Tout ce qui est fixe est fait ici, une seule fois :
- séparation photo / carte (chaque fichier brut contient les deux côte à côte) ;
- construction des deux configurations sans paires ("disjoint" et "full") ;
- redimensionnement :
    * entraînement à la taille de chargement (img_size x LOAD_SCALE, ex. 286 pour 256),
      pour pouvoir recadrer au hasard à chaque époque ;
    * test directement à la taille du modèle (ex. 256), puisqu'il n'y a pas d'augmentation.

Ce qui reste au chargement (src/data/transforms.py), car cela change à chaque époque
ou dépend du modèle : recadrage et retournement aléatoires, conversion en tenseur, normalisation.

Dossier créé pour chaque (mode, taille) :

    data/processed/maps_<mode>_<img_size>/
        trainA/  photos d'entraînement (domaine A)
        trainB/  cartes d'entraînement (domaine B), sans lien avec les photos
        testA/   photos de test (dossier val de maps)
        testB/   cartes de test : MÊME NOM DE FICHIER que la photo correspondante
        infos.json

Utilisation :
    from src.data.prepare import prepare_all, processed_dir
    prepare_all()                       # les 2 modes, en 256 et en 128
    processed_dir("disjoint", 256)      # -> data/processed/maps_disjoint_256
En ligne de commande, depuis la racine du projet :
    python -m src.data.prepare
"""

import json
import shutil
from pathlib import Path

from PIL import Image
from tqdm.auto import tqdm

from src.config import LOAD_SCALE, MAPS_DIR, PROCESSED_DIR, SEED
from src.data import maps

JPEG_QUALITY = 95
IMG_SIZES = (256, 128)  # 256 : entraînements finaux ; 128 : tests rapides et premiers essais


def load_size(img_size: int) -> int:
    """Taille de stockage des images d'entraînement (256 -> 286, 128 -> 143)."""
    return int(img_size * LOAD_SCALE)


def processed_dir(mode: str, img_size: int, out_root: Path = PROCESSED_DIR) -> Path:
    """Chemin du dossier préparé pour un mode et une taille."""
    return Path(out_root) / f"maps_{mode}_{img_size}"


def _save(img: Image.Image, path: Path, size: int) -> None:
    img.resize((size, size), Image.BICUBIC).save(path, quality=JPEG_QUALITY)


def _is_ready(out: Path, mode: str, img_size: int) -> bool:
    """Vrai si le dossier existe déjà, complet, pour ce mode et cette taille."""
    infos = out / "infos.json"
    if not infos.exists():
        return False
    with open(infos) as f:
        meta = json.load(f)
    return meta.get("mode") == mode and meta.get("img_size") == img_size


def prepare_dataset(mode: str = "disjoint", img_size: int = 256, maps_dir: Path = MAPS_DIR,
                    out_root: Path = PROCESSED_DIR, overwrite: bool = False) -> Path:
    """Crée data/processed/maps_<mode>_<img_size> à partir de data/raw/maps.

    Ne refait rien si le dossier est déjà prêt, sauf si overwrite=True.
    Renvoie le chemin du dossier.
    """
    out = processed_dir(mode, img_size, out_root)
    if _is_ready(out, mode, img_size) and not overwrite:
        print(f"Déjà prêt : {out}")
        return out

    if out.exists():
        shutil.rmtree(out)  # dossier incomplet ou à refaire : on repart de zéro
    for sub in ("trainA", "trainB", "testA", "testB"):
        (out / sub).mkdir(parents=True)

    split = maps.make_unpaired_split(mode, maps_dir)
    train_dir = Path(maps_dir) / "train"
    train_size = load_size(img_size)
    test_files = maps.list_files("val", maps_dir)
    tag = f"{mode}, {img_size}"

    for name in tqdm(split["photos"], desc=f"[{tag}] trainA (photos)"):
        _save(maps.load_photo(train_dir / name), out / "trainA" / name, train_size)

    for name in tqdm(split["cartes"], desc=f"[{tag}] trainB (cartes)"):
        _save(maps.load_map(train_dir / name), out / "trainB" / name, train_size)

    for path in tqdm(test_files, desc=f"[{tag}] testA / testB (paires)"):
        photo, carte = maps.load_pair(path)
        _save(photo, out / "testA" / path.name, img_size)
        _save(carte, out / "testB" / path.name, img_size)

    infos = {  # écrit en dernier : sa présence signifie que le dossier est complet
        "mode": mode,
        "img_size": img_size,
        "taille_train": train_size,
        "taille_test": img_size,
        "seed": SEED,
        "trainA": len(split["photos"]),
        "trainB": len(split["cartes"]),
        "test": len(test_files),
        "fichiers_communs_trainA_trainB": len(set(split["photos"]) & set(split["cartes"])),
    }
    with open(out / "infos.json", "w") as f:
        json.dump(infos, f, indent=2)

    return out


def prepare_all(img_sizes=IMG_SIZES, modes=maps.SPLIT_MODES, overwrite: bool = False) -> dict:
    """Prépare toutes les combinaisons (mode, taille). Renvoie {(mode, taille): dossier}."""
    return {(mode, size): prepare_dataset(mode, size, overwrite=overwrite)
            for mode in modes for size in img_sizes}


if __name__ == "__main__":
    prepare_all()
