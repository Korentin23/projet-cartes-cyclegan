"""Modèles officiels pré-entraînés sat2map (photo aérienne -> carte), pour la comparaison (T9).

Ils viennent du dépôt officiel junyanz/pytorch-CycleGAN-and-pix2pix (licence BSD) :
- CycleGAN sat2map : générateur ResNet à 9 blocs, entraîné SANS paires sur maps en 256 px ;
- pix2pix sat2map  : générateur U-Net, entraîné AVEC les paires (supervisé), en 256 px.

Ils ne servent qu'à la comparaison, jamais à l'entraînement :
- CycleGAN officiel : contrôle de notre implémentation (même méthode, réglages de l'article) ;
- pix2pix : borne haute, ce qu'on obtient quand on a le droit d'utiliser les paires.

Le générateur ResNet officiel a exactement la même structure que le nôtre (src/models/cyclegan.py) :
seuls les noms des poids changent ("model.10.conv_block.1" chez eux, "net.10.block.1" chez nous).
Le U-Net de pix2pix est recopié ci-dessous depuis le dépôt officiel, pour garder les mêmes noms de poids.
"""

import urllib.request
from pathlib import Path

import torch
import torch.nn as nn

from src.config import CHECKPOINTS_DIR
from src.models.cyclegan import Generator

OFFICIAL_URLS = {
    "cyclegan": "http://efrosgans.eecs.berkeley.edu/cyclegan/pretrained_models/sat2map.pth",
    "pix2pix": "http://efrosgans.eecs.berkeley.edu/pix2pix/models-pytorch/sat2map.pth",
}
OFFICIAL_DIR = CHECKPOINTS_DIR / "officiels"


# ---------------------------------------------------------------------------- U-Net de pix2pix
# Recopié de models/networks.py du dépôt officiel (UnetGenerator, UnetSkipConnectionBlock),
# avec norm_layer = BatchNorm2d (réglage de pix2pix). Les noms des couches doivent rester identiques.
class UnetSkipConnectionBlock(nn.Module):
    def __init__(self, outer_nc, inner_nc, input_nc=None, submodule=None, outermost=False,
                 innermost=False, norm_layer=nn.BatchNorm2d, use_dropout=False):
        super().__init__()
        self.outermost = outermost
        use_bias = norm_layer == nn.InstanceNorm2d
        if input_nc is None:
            input_nc = outer_nc
        downconv = nn.Conv2d(input_nc, inner_nc, kernel_size=4, stride=2, padding=1, bias=use_bias)
        downrelu = nn.LeakyReLU(0.2, True)
        downnorm = norm_layer(inner_nc)
        uprelu = nn.ReLU(True)
        upnorm = norm_layer(outer_nc)
        if outermost:
            upconv = nn.ConvTranspose2d(inner_nc * 2, outer_nc, kernel_size=4, stride=2, padding=1)
            model = [downconv, submodule, uprelu, upconv, nn.Tanh()]
        elif innermost:
            upconv = nn.ConvTranspose2d(inner_nc, outer_nc, kernel_size=4, stride=2, padding=1, bias=use_bias)
            model = [downrelu, downconv, uprelu, upconv, upnorm]
        else:
            upconv = nn.ConvTranspose2d(inner_nc * 2, outer_nc, kernel_size=4, stride=2, padding=1, bias=use_bias)
            model = [downrelu, downconv, downnorm, submodule, uprelu, upconv, upnorm]
            if use_dropout:
                model += [nn.Dropout(0.5)]
        self.model = nn.Sequential(*model)

    def forward(self, x):
        return self.model(x) if self.outermost else torch.cat([x, self.model(x)], 1)


class UnetGenerator(nn.Module):
    """U-Net à 8 sous-échantillonnages (« unet_256 ») : il faut des images d'au moins 256 px."""

    def __init__(self, input_nc=3, output_nc=3, num_downs=8, ngf=64, norm_layer=nn.BatchNorm2d, use_dropout=True):
        super().__init__()
        block = UnetSkipConnectionBlock(ngf * 8, ngf * 8, norm_layer=norm_layer, innermost=True)
        for _ in range(num_downs - 5):
            block = UnetSkipConnectionBlock(ngf * 8, ngf * 8, submodule=block, norm_layer=norm_layer, use_dropout=use_dropout)
        block = UnetSkipConnectionBlock(ngf * 4, ngf * 8, submodule=block, norm_layer=norm_layer)
        block = UnetSkipConnectionBlock(ngf * 2, ngf * 4, submodule=block, norm_layer=norm_layer)
        block = UnetSkipConnectionBlock(ngf, ngf * 2, submodule=block, norm_layer=norm_layer)
        self.model = UnetSkipConnectionBlock(output_nc, ngf, input_nc=input_nc, submodule=block,
                                             outermost=True, norm_layer=norm_layer)

    def forward(self, x):
        return self.model(x)


# ---------------------------------------------------------------------------- téléchargement et chargement
def download_official(name: str, dest: Path = OFFICIAL_DIR) -> Path:
    """Télécharge les poids officiels sat2map ("cyclegan" ou "pix2pix"), sauf s'ils sont déjà là."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / f"{name}_sat2map.pth"
    if not path.exists():
        print(f"Téléchargement de {OFFICIAL_URLS[name]} ...")
        tmp = path.with_suffix(".tmp")
        urllib.request.urlretrieve(OFFICIAL_URLS[name], tmp)
        tmp.replace(path)
    return path


def _clean(state: dict) -> dict:
    """Retire le préfixe « module. » (poids sauvés avec DataParallel) et les statistiques
    d'InstanceNorm des vieux checkpoints, comme le fait le dépôt officiel."""
    if hasattr(state, "_metadata"):
        del state._metadata
    out = {}
    for k, v in state.items():
        k = k[len("module."):] if k.startswith("module.") else k
        out[k] = v
    return out


def load_official(name: str, device, pix2pix_train_mode: bool = True):
    """Charge le générateur officiel sat2map ("cyclegan" ou "pix2pix"), prêt à générer des cartes.

    pix2pix utilise BatchNorm et Dropout. Le dépôt officiel les laisse en mode entraînement au test
    (statistiques de l'image elle-même, dropout actif) : c'est le comportement par défaut ici aussi.
    """
    state = _clean(torch.load(download_official(name), map_location=device, weights_only=False))
    if name == "cyclegan":
        G = Generator(n_res=9)
        state = {k.replace("model.", "net.", 1).replace(".conv_block.", ".block."): v for k, v in state.items()
                 if not k.endswith(("running_mean", "running_var", "num_batches_tracked"))}
        G.load_state_dict(state)
        G.eval()   # InstanceNorm sans statistiques : eval et train donnent la même chose
    elif name == "pix2pix":
        G = UnetGenerator()
        G.load_state_dict(state)
        G.train(pix2pix_train_mode)
    else:
        raise ValueError(f"Modèle inconnu : {name} (choisir 'cyclegan' ou 'pix2pix')")
    return G.to(device)


class ResizeOutput(nn.Module):
    """Fait tourner un générateur 256 px et réduit sa sortie à `size` px,
    pour le comparer à nos modèles entraînés en 128 px sur les mêmes vraies cartes."""

    def __init__(self, G: nn.Module, size: int):
        super().__init__()
        self.G, self.size = G, size

    def forward(self, x):
        y = self.G(x)
        return nn.functional.interpolate(y, size=(self.size, self.size), mode="bilinear", antialias=True,
                                         align_corners=False)

    def eval(self):   # ne pas forcer pix2pix en mode eval (voir load_official)
        return self
