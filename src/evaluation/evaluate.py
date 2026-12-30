"""Évaluation d'un générateur photo -> carte sur les paires de test (T8).

    G, cfg = load_generator(CHECKPOINTS_DIR / "cyclegan_disjoint_128" / "G_ep100.pt", device)
    res = evaluate_generator(G, test_ds, device)
    save_results(res, "cyclegan_disjoint_128_ep100")

Les résultats sont enregistrés dans outputs/results/<nom>.json, pour comparer ensuite plusieurs
modèles ou plusieurs époques (T12, T13) sans tout recalculer.
"""

import json

import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm.auto import tqdm

from src.config import OUTPUTS_DIR
from src.data.transforms import denorm
from src.evaluation import metrics
from src.models.cyclegan import Generator

RESULTS_DIR = OUTPUTS_DIR / "results"


def load_generator(path, device, which="G_AB"):
    """Charge un générateur depuis un checkpoint du notebook 02 (G_epXXX.pt ou last.pt).

    Renvoie (générateur en mode eval, réglages de l'expérience).
    """
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ck.get("config", {})
    n_res = 9 if cfg.get("IMG_SIZE", 256) >= 256 else 6   # comme build_cyclegan
    G = Generator(n_res).to(device)
    G.load_state_dict(ck[which])
    G.eval()
    return G, {**cfg, "epoch": ck.get("epoch", -1) + 1}


@torch.no_grad()
def evaluate_generator(G, test_ds, device, max_items=None, tol=metrics.TOLERANCE):
    """Génère la carte de chaque photo de test et la compare à la vraie.

    Renvoie un dict :
      summary   : scores globaux (classes calculées sur tous les pixels du test ; PSNR, SSIM moyens)
      per_image : scores de chaque image (nom, PixAcc, mIoU, IoU par classe, PSNR, SSIM)
      confusion : matrice de confusion globale (liste de listes, ligne = vraie classe)
    """
    G.eval()
    n = len(test_ds) if max_items is None else min(max_items, len(test_ds))
    cm_total = np.zeros((len(metrics.CLASSES),) * 2, dtype=np.int64)
    per_image = []
    for i in tqdm(range(n), desc="Évaluation"):
        s = test_ds[i]
        pred = denorm(G(s["A"].unsqueeze(0).to(device))[0])
        true = denorm(s["B"])
        scores, cm = metrics.compare_maps(pred, true, tol=tol)
        cm_total += cm
        per_image.append({"name": s["name"], **scores})

    summary = metrics.scores_from_confusion(cm_total)
    for k in ("PSNR", "SSIM"):
        summary[k] = float(np.mean([r[k] for r in per_image]))
    summary["n_images"] = n
    return {"summary": summary, "per_image": per_image, "confusion": cm_total.tolist(),
            "classes": metrics.CLASSES}


def save_results(res, name, extra=None):
    """Enregistre les résultats dans outputs/results/<name>.json et renvoie le chemin."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{name}.json"
    with open(path, "w") as f:
        json.dump({"name": name, **(extra or {}), **res}, f, indent=1, ensure_ascii=False)
    return path


def load_results(name):
    with open(RESULTS_DIR / f"{name}.json") as f:
        return json.load(f)


def evaluate_checkpoint(path, test_ds, device, max_items=None, recompute=False):
    """Évalue un checkpoint du notebook 02, ou relit ses résultats s'ils existent déjà.

    Nom des résultats : <dossier de l'expérience>_ep<époque>, suivi de _n<max_items> si on n'évalue
    qu'une partie du test. Renvoie le dict de résultats (summary, per_image, confusion...).
    """
    G, cfg = load_generator(path, device)
    name = f"{path.parent.name}_ep{cfg['epoch']:03d}" + (f"_n{max_items}" if max_items else "")
    if (RESULTS_DIR / f"{name}.json").exists() and not recompute:
        return load_results(name)
    res = evaluate_generator(G, test_ds, device, max_items=max_items)
    save_results(res, name, extra={"checkpoint": f"{path.parent.name}/{path.name}", "config": cfg})
    return {"name": name, **res}


class HiResInput(Dataset):
    """Photo de test en haute résolution (entrée des modèles officiels, 256 px)
    + vraie carte à la taille d'évaluation (128 px). Les deux jeux doivent avoir les mêmes fichiers."""

    def __init__(self, ds_input, ds_eval):
        assert [p.name for p in ds_input.files_A] == [p.name for p in ds_eval.files_A], "fichiers différents"
        self.ds_input, self.ds_eval = ds_input, ds_eval

    def __len__(self):
        return len(self.ds_eval)

    def __getitem__(self, i):
        s = self.ds_eval[i]
        return {"A": self.ds_input[i]["A"], "B": s["B"], "name": s["name"]}
