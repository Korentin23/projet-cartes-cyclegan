# Photos aériennes vers cartes, sans paires (CycleGAN)

Projet du cours d'apprentissage non supervisé (modèles génératifs profonds).
Objectif : apprendre à transformer une photo aérienne en carte avec un CycleGAN,
sans utiliser de paires photo/carte pendant l'entraînement.

**Étape actuelle : exploration du dataset** (pas encore de modèle).

## Organisation du dossier

```
projet-cartes-cyclegan/
├── README.md
├── requirements.txt
├── src/                     # code Python réutilisable
│   ├── config.py            # chemins, URL du dataset, graine aléatoire
│   ├── visualization.py     # affichage des photos, cartes, couleurs dominantes
│   ├── data/
│   │   ├── download.py      # téléchargement et extraction de "maps"
│   │   └── maps.py          # lecture des paires, séparation sans paires, statistiques
│   ├── models/              # (à venir) générateurs, discriminateurs, CycleGAN
│   └── evaluation/          # (à venir) couleurs → classes, métriques
├── notebooks/
│   └── 01_exploration_donnees.ipynb
├── data/                    # créé automatiquement (non versionné)
│   ├── raw/maps/train       # 1 096 fichiers photo | carte
│   ├── raw/maps/val         # 1 098 fichiers, gardés en paires pour l'évaluation
│   └── splits/              # unpaired_split_disjoint.json, unpaired_split_full.json
└── outputs/figures/         # figures sauvegardées par le notebook
```

Le code de base est dans `src/`, le notebook ne fait qu'appeler ces fonctions.

## Installation

```bash
pip install -r requirements.txt
```

## Utilisation

1. Ouvrir `notebooks/01_exploration_donnees.ipynb` et exécuter les cellules dans l'ordre.
   La première cellule de code télécharge le dataset (environ 250 Mo) dans `data/raw/`.
2. Ou télécharger le dataset en ligne de commande, depuis la racine du projet :

```bash
python -m src.data.download
```

### Sur Google Colab (entraînements longs, GPU)

**Une seule fois** : dans un notebook Colab vide, cloner le dépôt dans Google Drive,
puis télécharger et préparer les données (une dizaine de minutes, une fois par compte Google).

```python
from google.colab import drive
drive.mount('/content/drive')
%cd /content/drive/MyDrive
!git clone https://github.com/Korentin23/projet-cartes-cyclegan.git
%cd /content/drive/MyDrive/projet-cartes-cyclegan
!python -m src.data.download
!python -m src.data.prepare
```

**À chaque entraînement** :

1. Ouvrir `notebooks/02_cycleGAN.ipynb` depuis Drive (clic droit > Ouvrir avec > Google Colaboratory).
2. Exécution > Modifier le type d'exécution > **GPU** (T4). La première cellule doit afficher `Device : cuda`.
3. Pour récupérer la dernière version du code : `!git -C /content/drive/MyDrive/projet-cartes-cyclegan pull`.
4. Régler `SPLIT_MODE`, `IMG_SIZE`, `QUICK_TEST`, puis Exécution > Tout exécuter.

La première cellule monte Drive et se place dans le projet toute seule. Les données sont copiées
sur le disque local de Colab au début (lire les images sur Drive serait très lent) ; les checkpoints
sont écrits dans le projet sur Drive, pour être conservés après la fin de la session.

## Données

Dataset **maps** de pix2pix : chaque fichier est une image 1200 x 600, avec la photo
aérienne à gauche et la carte Google Maps à droite (région de New York).

- `train` sert à construire deux domaines, **photos (A)** et **cartes (B)**, dans deux
  configurations que l'on compare :
  - `disjoint` : photos d'une moitié de `train`, cartes de l'autre moitié. La vraie carte
    d'une photo n'existe pas dans les données d'entraînement (cas d'une zone non cartographiée) ;
  - `full` : toutes les photos et toutes les cartes, comme dans l'article CycleGAN.

  Dans les deux cas, photos et cartes sont tirées indépendamment : **aucune paire n'est utilisée
  à l'entraînement**.
- `val` est gardé en paires et sert **uniquement à l'évaluation**.

Les séparations sont faites avec une graine fixe (`SEED = 42` dans `src/config.py`)
et sauvegardées dans `data/splits/`, pour être reproductibles.
