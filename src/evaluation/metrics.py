"""Métriques pour comparer une carte générée à la vraie carte.

Les cartes du dataset maps n'utilisent que quelques couleurs. On ramène donc chaque pixel à une
classe (fond, route, grand axe, eau, végétation) en cherchant la couleur de référence la plus
proche, puis on compare les classes pixel par pixel :

- précision par pixel : part des pixels dont la classe est la bonne ;
- IoU par classe : |prédit ∩ vrai| / |prédit ∪ vrai|, puis leur moyenne (mIoU) ;
- matrice de confusion : quelle classe est prédite à la place de quelle autre.

PSNR et SSIM comparent directement les couleurs, sans passer par les classes.

Sur la vraie carte, les pixels trop loin de toutes les couleurs de référence (texte, bords
adoucis par la compression JPEG) sont ignorés. Sur la carte générée, chaque pixel reçoit
toujours la classe la plus proche : le modèle ne peut pas « s'abstenir ».
"""

import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

# ---------------------------------------------------------------------------- classes (T6)
# Couleurs RGB de référence de chaque classe. Une classe peut avoir plusieurs couleurs.
# Valeurs à vérifier sur les vraies cartes (notebook 03, section 1) et à corriger ici si besoin.
CLASSES = ["fond", "route", "grand axe", "eau", "végétation"]
REF_COLORS = {
    "fond":       [(242, 239, 233), (232, 229, 224)],   # terrain et bâti, gris-beige clair
    "route":      [(255, 255, 255)],                    # rues, blanc
    "grand axe":  [(252, 214, 112), (247, 166, 60)],    # avenues jaunes et autoroutes orange
    "eau":        [(153, 179, 204), (170, 198, 226)],   # bleu
    "végétation": [(202, 223, 170), (200, 230, 180)],   # parcs, vert pâle
}
TOLERANCE = 40      # distance RGB maximale à une couleur de référence (vraie carte uniquement)
IGNORE = 255        # classe donnée aux pixels ignorés


def _ref_arrays(ref=None):
    ref = REF_COLORS if ref is None else ref
    colors, labels = [], []
    for k, name in enumerate(CLASSES):
        for c in ref[name]:
            colors.append(c)
            labels.append(k)
    return np.asarray(colors, dtype=np.float32), np.asarray(labels)


def to_uint8(img) -> np.ndarray:
    """PIL, ou tableau HxWx3 en [0, 1] (sortie de denorm) ou en [0, 255] -> tableau uint8."""
    if isinstance(img, Image.Image):
        return np.asarray(img.convert("RGB"))
    img = np.asarray(img)
    if img.dtype != np.uint8:
        img = np.clip(img * 255 if img.max() <= 1.0 else img, 0, 255).round().astype(np.uint8)
    return img


def to_classes(img, tol=None, ref=None) -> np.ndarray:
    """Carte (HxWx3) -> tableau HxW d'indices de classe (0..len(CLASSES)-1).

    Avec tol (distance RGB), les pixels plus loin que tol de toutes les références valent IGNORE.
    """
    px = to_uint8(img).reshape(-1, 3).astype(np.float32)
    colors, labels = _ref_arrays(ref)
    d2 = ((px[:, None, :] - colors[None, :, :]) ** 2).sum(-1)
    nearest = d2.argmin(1)
    cls = labels[nearest].astype(np.uint8)
    if tol is not None:
        cls[d2[np.arange(len(px)), nearest] > tol ** 2] = IGNORE
    return cls.reshape(to_uint8(img).shape[:2])


def colorize(cls: np.ndarray, ref=None) -> np.ndarray:
    """Indices de classe -> image RGB (première couleur de chaque classe, magenta pour IGNORE)."""
    ref = REF_COLORS if ref is None else ref
    out = np.zeros((*cls.shape, 3), dtype=np.uint8)
    out[:] = (255, 0, 255)
    for k, name in enumerate(CLASSES):
        out[cls == k] = ref[name][0]
    return out


# ---------------------------------------------------------------------------- métriques (T7)
def confusion(pred_cls: np.ndarray, true_cls: np.ndarray) -> np.ndarray:
    """Matrice de confusion n x n : ligne = vraie classe, colonne = classe prédite."""
    n = len(CLASSES)
    keep = true_cls != IGNORE
    idx = true_cls[keep].astype(np.int64) * n + pred_cls[keep].astype(np.int64)
    return np.bincount(idx, minlength=n * n).reshape(n, n)


def scores_from_confusion(cm: np.ndarray) -> dict:
    """Précision par pixel, IoU par classe et mIoU à partir d'une matrice de confusion.

    L'IoU d'une classe absente à la fois de la vérité et de la prédiction n'est pas définie (nan) :
    elle est exclue de la moyenne.
    """
    cm = cm.astype(np.float64)
    tp = np.diag(cm)
    union = cm.sum(0) + cm.sum(1) - tp
    with np.errstate(invalid="ignore", divide="ignore"):
        iou = np.where(union > 0, tp / union, np.nan)
    res = {"PixAcc": float(tp.sum() / cm.sum()) if cm.sum() else float("nan"),
           "mIoU": float(np.nanmean(iou)) if np.isfinite(iou).any() else float("nan")}
    res.update({f"IoU {name}": float(v) for name, v in zip(CLASSES, iou)})
    return res


def psnr(pred, true) -> float:
    return float(peak_signal_noise_ratio(to_uint8(true), to_uint8(pred), data_range=255))


def ssim(pred, true) -> float:
    return float(structural_similarity(to_uint8(true), to_uint8(pred), channel_axis=2, data_range=255))


def compare_maps(pred, true, tol=TOLERANCE, ref=None):
    """Compare une carte générée à la vraie. Renvoie (scores de l'image, matrice de confusion)."""
    cm = confusion(to_classes(pred, ref=ref), to_classes(true, tol=tol, ref=ref))
    scores = scores_from_confusion(cm)
    scores["PSNR"] = psnr(pred, true)
    scores["SSIM"] = ssim(pred, true)
    return scores, cm


def class_proportions(maps, tol=TOLERANCE, ref=None) -> dict:
    """Part de chaque classe (et des pixels ignorés) sur un ensemble de vraies cartes."""
    counts = np.zeros(len(CLASSES) + 1)
    for m in maps:
        cls = to_classes(m, tol=tol, ref=ref)
        counts[:-1] += np.bincount(cls[cls != IGNORE], minlength=len(CLASSES))[:len(CLASSES)]
        counts[-1] += (cls == IGNORE).sum()
    counts /= counts.sum()
    return {**{name: float(c) for name, c in zip(CLASSES, counts[:-1])}, "ignoré": float(counts[-1])}
