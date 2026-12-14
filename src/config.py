"""Configuration centrale du projet : chemins, URL du dataset, paramètres communs."""

from pathlib import Path

# Racine du projet (le dossier qui contient src/, notebooks/, data/...)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Dossiers de données et de sorties
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"            # archive téléchargée + dataset extrait
MAPS_DIR = RAW_DIR / "maps"           # dossier extrait : maps/train et maps/val
SPLITS_DIR = DATA_DIR / "splits"      # listes de fichiers pour la séparation sans paires
PROCESSED_DIR = DATA_DIR / "processed"  # données prêtes pour les modèles (trainA, trainB, testA, testB)
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"  # poids des modèles entraînés

# Dataset "maps" de pix2pix (paires photo aérienne | carte Google Maps, New York)
MAPS_URL = "http://efrosgans.eecs.berkeley.edu/pix2pix/datasets/maps.tar.gz"
MAPS_ARCHIVE = RAW_DIR / "maps.tar.gz"

# Dans chaque fichier : photo aérienne à gauche, carte à droite (600 x 600 chacune)
PAIR_IMAGE_SIZE = (1200, 600)  # (largeur, hauteur) d'un fichier du dataset
SINGLE_IMAGE_SIZE = 600         # côté d'une photo ou d'une carte

# Les images d'entraînement sont stockées un peu plus grandes que la taille du modèle,
# pour pouvoir recadrer au hasard à chaque époque (256 -> 286, 128 -> 143), comme dans CycleGAN.
LOAD_SCALE = 1.12

# Graine aléatoire commune, pour des résultats reproductibles
SEED = 42
