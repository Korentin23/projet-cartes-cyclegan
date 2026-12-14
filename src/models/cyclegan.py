"""Architecture CycleGAN : générateur ResNet et discriminateur PatchGAN 70x70.

Réglages de l'article CycleGAN (Zhu et al., 2017) :
- générateur : encodeur (2 sous-échantillonnages) + blocs résiduels + décodeur ;
  9 blocs pour des images 256x256, 6 blocs pour 128x128 ;
- discriminateur : PatchGAN, une grille de scores "vrai / faux" sur des morceaux 70x70 ;
- normalisation par image (InstanceNorm) et rembourrage par réflexion.
"""

import torch
import torch.nn as nn


class ResBlock(nn.Module):
    """Bloc résiduel : deux convolutions 3x3, puis on ajoute l'entrée à la sortie."""

    def __init__(self, c: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1), nn.Conv2d(c, c, 3), nn.InstanceNorm2d(c), nn.ReLU(True),
            nn.ReflectionPad2d(1), nn.Conv2d(c, c, 3), nn.InstanceNorm2d(c),
        )

    def forward(self, x):
        return x + self.block(x)


class Generator(nn.Module):
    """Générateur ResNet : image 3 canaux -> image 3 canaux de même taille, valeurs dans [-1, 1]."""

    def __init__(self, n_res: int = 9, ngf: int = 64):
        super().__init__()
        layers = [nn.ReflectionPad2d(3), nn.Conv2d(3, ngf, 7), nn.InstanceNorm2d(ngf), nn.ReLU(True)]
        c = ngf
        for _ in range(2):  # encodeur : on divise la taille par 2, deux fois
            layers += [nn.Conv2d(c, c * 2, 3, 2, 1), nn.InstanceNorm2d(c * 2), nn.ReLU(True)]
            c *= 2
        layers += [ResBlock(c) for _ in range(n_res)]  # transformation photo -> carte
        for _ in range(2):  # décodeur : on multiplie la taille par 2, deux fois
            layers += [nn.ConvTranspose2d(c, c // 2, 3, 2, 1, output_padding=1),
                       nn.InstanceNorm2d(c // 2), nn.ReLU(True)]
            c //= 2
        layers += [nn.ReflectionPad2d(3), nn.Conv2d(c, 3, 7), nn.Tanh()]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class Discriminator(nn.Module):
    """Discriminateur PatchGAN 70x70 : renvoie une grille de scores (30x30 pour une image 256x256)."""

    def __init__(self, ndf: int = 64):
        super().__init__()

        def blk(i, o, s, norm=True):
            layers = [nn.Conv2d(i, o, 4, s, 1)]
            if norm:
                layers.append(nn.InstanceNorm2d(o))
            return layers + [nn.LeakyReLU(0.2, True)]

        self.net = nn.Sequential(
            *blk(3, ndf, 2, norm=False), *blk(ndf, ndf * 2, 2),
            *blk(ndf * 2, ndf * 4, 2), *blk(ndf * 4, ndf * 8, 1),
            nn.Conv2d(ndf * 8, 1, 4, 1, 1),
        )

    def forward(self, x):
        return self.net(x)


def init_weights(m: nn.Module) -> None:
    """Initialisation de l'article : poids gaussiens (écart-type 0,02), biais à 0."""
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(m.weight, 0.0, 0.02)
        if m.bias is not None:
            nn.init.zeros_(m.bias)


def build_cyclegan(device: torch.device, img_size: int = 256):
    """Crée et initialise les 4 réseaux.

    Renvoie (G_AB, G_BA, D_A, D_B) :
        G_AB : photo -> carte,  G_BA : carte -> photo,
        D_A  : juge les photos, D_B  : juge les cartes.
    """
    n_res = 9 if img_size >= 256 else 6
    G_AB, G_BA = Generator(n_res).to(device), Generator(n_res).to(device)
    D_A, D_B = Discriminator().to(device), Discriminator().to(device)
    for net in (G_AB, G_BA, D_A, D_B):
        net.apply(init_weights)
    return G_AB, G_BA, D_A, D_B
