"""Configuration centrale du projet : chemins, URL du dataset, paramètres communs."""

from pathlib import Path

# Racine du projet (le dossier qui contient src/, notebooks/, data/...)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Dossiers de données et de sorties
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"            # archive téléchargée + dataset extrait
MAPS_DIR = RAW_DIR / "maps"           # dossier extrait : maps/train et maps/val
SPLITS_DIR = DATA_DIR / "splits"      # listes de fichiers pour la séparation sans paires
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"

# Dataset "maps" de pix2pix (paires photo aérienne | carte Google Maps, New York)
MAPS_URL = "http://efrosgans.eecs.berkeley.edu/pix2pix/datasets/maps.tar.gz"
MAPS_ARCHIVE = RAW_DIR / "maps.tar.gz"

# Dans chaque fichier : photo aérienne à gauche, carte à droite (600 x 600 chacune)
PAIR_IMAGE_SIZE = (1200, 600)  # (largeur, hauteur) d'un fichier du dataset
SINGLE_IMAGE_SIZE = 600         # côté d'une photo ou d'une carte

# Graine aléatoire commune, pour des résultats reproductibles
SEED = 42
