"""Fonctions d'affichage pour explorer le dataset."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src.config import FIGURES_DIR


def _save(fig, name: str | None) -> None:
    """Sauvegarde la figure dans outputs/figures si un nom est donné."""
    if name:
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIGURES_DIR / f"{name}.png", dpi=120, bbox_inches="tight")


def show_pairs(pairs: list[tuple[Image.Image, Image.Image]], titles: list[str] | None = None,
               save_as: str | None = None) -> None:
    """Affiche des paires côte à côte : une ligne = photo | carte."""
    n = len(pairs)
    fig, axes = plt.subplots(n, 2, figsize=(7, 3.4 * n))
    axes = np.atleast_2d(axes)
    for i, (photo, carte) in enumerate(pairs):
        axes[i, 0].imshow(photo)
        axes[i, 1].imshow(carte)
        label = titles[i] if titles else ""
        axes[i, 0].set_title(f"Photo aérienne {label}".strip(), fontsize=10)
        axes[i, 1].set_title(f"Carte {label}".strip(), fontsize=10)
        for ax in axes[i]:
            ax.axis("off")
    fig.tight_layout()
    _save(fig, save_as)
    plt.show()


def show_grid(images: list[Image.Image], ncols: int = 4, title: str = "",
              save_as: str | None = None) -> None:
    """Affiche une grille d'images (par exemple plusieurs photos ou plusieurs cartes)."""
    n = len(images)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.6 * ncols, 2.6 * nrows))
    axes = np.array(axes).reshape(-1)
    for ax in axes:
        ax.axis("off")
    for ax, img in zip(axes, images):
        ax.imshow(img)
    if title:
        fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    _save(fig, save_as)
    plt.show()


def show_palette(colors: np.ndarray, proportions: np.ndarray, title: str = "",
                 save_as: str | None = None) -> None:
    """Affiche des couleurs dominantes avec leur proportion."""
    fig, ax = plt.subplots(figsize=(8, 1.8))
    left = 0.0
    for color, p in zip(colors, proportions):
        ax.barh(0, p, left=left, color=np.asarray(color) / 255, edgecolor="white")
        if p > 0.08:  # étiquette seulement pour les grandes parts (le détail est affiché par print)
            ax.text(left + p / 2, 0, f"{p:.0%}\n{tuple(int(c) for c in color)}",
                    ha="center", va="center", fontsize=7)
        left += p
    ax.set_xlim(0, 1)
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=11)
    fig.tight_layout()
    _save(fig, save_as)
    plt.show()


def show_zoom(photo: Image.Image, carte: Image.Image, box: tuple[int, int, int, int],
              save_as: str | None = None) -> None:
    """Zoome sur la même zone de la photo et de la carte.

    box = (gauche, haut, droite, bas) en pixels, dans l'image 600 x 600.
    """
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.5))
    axes[0].imshow(photo.crop(box))
    axes[1].imshow(carte.crop(box))
    axes[0].set_title("Photo (zoom)", fontsize=10)
    axes[1].set_title("Carte (zoom)", fontsize=10)
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    _save(fig, save_as)
    plt.show()
