# Projet CycleGAN cartes : liste des tâches

Les tâches sont rangées par étapes : le cœur du projet d’abord (étapes 0 à 5), puis les bonus, à ne commencer qu’une fois l’analyse du cœur terminée. Chaque tâche indique ce qu’il faut avoir fini avant de la commencer.

## Comment utiliser ce fichier

- Pour prendre une tâche : écrire son prénom dans **Pris par** et passer le **Statut** à `En cours`, puis commit + push sur `main` (petit commit qui ne touche que ce fichier : `git commit -m "TASKS: je prends T6"`).
- Quand la PR de la tâche est fusionnée : passer le statut à `Fait`.
- Pour les tâches **C** : chacun ajoute son prénom dans **Pris par** une fois qu'il l'a faite ; la tâche est `Fait` quand les trois prénoms y sont.
- Avant de modifier ce fichier : `git pull`, pour éviter les conflits.

## Règles communes

- **Tout le monde comprend tout.** À la soutenance, chacun peut être interrogé sur n’importe quelle partie. Les tâches C (compréhension) sont à faire par les trois, chacun de son côté.
- **Une tâche de code n’est finie qu’après relecture.** Elle passe par une branche et une Pull Request, relue par un autre membre, puis expliquée en quelques minutes aux deux autres.
- **Une branche par tâche de code,** partie d’un `main` à jour ; on ne modifie pas à plusieurs le même notebook en même temps. Des tâches qui se suivent partagent la même branche.
- **On vide les sorties des notebooks avant chaque commit.**
- **Les bonus attendent** que l’étape 4 (analyse) du cœur soit finie.

## Légende

| Colonne | Valeurs |
|---|---|
| ID | C = compréhension (pour les trois), T = tâche du cœur, B = bonus |
| Durée | Courte (moins d’une demi-journée), Moyenne (une à deux demi-journées), Longue (plusieurs jours, souvent des heures de GPU) |
| Difficulté | Simple, Moyenne, Difficile |
| Prérequis | Les tâches à finir avant de commencer ; « aucun » = on peut commencer tout de suite |
| Branche | La branche Git où faire la tâche ; « aucune » = rien à coder |
| Pris par | Prénom de qui a pris la tâche. Pour les tâches C, chacun ajoute le sien une fois qu’il l’a faite. |
| Statut | À faire, En cours, Fait |

## Vue d'ensemble

Étape 0 → (Étape 1 ∥ Étape 2) → Étape 3 → Étape 4 → Étape 5. Les bonus (A, B, C, D) ne démarrent qu’après l’étape 4 ; leurs résultats peuvent rejoindre la présentation.

## Étape 0 – Bases communes

Ces quatre tâches se font par les trois, chacun de son côté. Elles conditionnent tout le reste : sans elles, impossible de relire le code des autres.

| ID | Tâche | Durée | Difficulté | Prérequis | Branche | Pris par | Statut |
|---|---|---|---|---|---|---|---|
| C1 | Comprendre le projet et les données | Courte | Simple | aucun | aucune |  | À faire |
| T1 | Installer et lancer chez soi | Courte | Simple | aucun | aucune |  | À faire |
| C2 | Comprendre CycleGAN en théorie | Moyenne | Moyenne | aucun | aucune |  | À faire |
| C3 | Lire le code CycleGAN ligne à ligne | Moyenne | Moyenne | C2 | aucune |  | À faire |

<details><summary>Détail des tâches</summary>

- **C1 – Comprendre le projet et les données** : Lire le README et `src/` : `config.py`, `data/download.py`, `data/maps.py` (modes `disjoint` et `full`), `data/prepare.py`, `data/datasets.py`, `data/transforms.py`. Savoir expliquer pourquoi deux modes, ce qui est préparé à l’avance et ce qui reste au chargement.
- **T1 – Installer et lancer chez soi** : Environnement Python, `pip install -r requirements.txt`, notebook 01 en entier (téléchargement, préparation), puis notebook 02 avec `QUICK_TEST = True`.
- **C2 – Comprendre CycleGAN en théorie** : Rappel sur les GAN (générateur contre discriminateur), puis l’article CycleGAN (méthode et expériences) : perte adversariale LSGAN, perte de cycle, perte d’identité, discriminateur PatchGAN. Savoir expliquer en deux minutes pourquoi l’entraînement est non supervisé.
- **C3 – Lire le code CycleGAN ligne à ligne** : `src/models/cyclegan.py` (blocs résiduels, InstanceNorm, rembourrage par réflexion, PatchGAN) et notebook 02 (mémoire de 50 images, pertes, boucle, décroissance du taux d’apprentissage). Noter la taille des tenseurs après chaque couche, pour une image 256 puis 128.

</details>

## Étape 1 – Entraînement sur GPU

Objectif : pouvoir lancer de longs entraînements sur Colab sans risque de tout perdre, avec des réglages choisis en connaissant leur coût. Cette étape peut avancer en parallèle de l’étape 2.

| ID | Tâche | Durée | Difficulté | Prérequis | Branche | Pris par | Statut |
|---|---|---|---|---|---|---|---|
| T2 | Préparer Colab | Courte | Simple | T1 | `feature/colab` |  | À faire |
| T3 | Rendre l’entraînement robuste | Moyenne | Moyenne | C3, T1 | `feature/entrainement-robuste` |  | À faire |
| C4 | Comprendre la reprise d’entraînement | Courte | Simple | T3 | aucune |  | À faire |
| T4 | Mesurer le temps et fixer les réglages | Courte | Simple | T2, T3 | `exp/reglages-gpu` |  | À faire |
| T5 | Premier essai court | Moyenne | Simple | T4 | `exp/reglages-gpu` |  | À faire |

<details><summary>Détail des tâches</summary>

- **T2 – Préparer Colab** : Dépôt cloné sur Google Drive, données préparées disponibles (notebook 01 lancé sur Colab, ou dossier `data/processed` envoyé sur Drive), GPU activé et vérifié, notebook 02 en `QUICK_TEST` sur GPU. Écrire la marche à suivre dans le README.
- **T3 – Rendre l’entraînement robuste** : Reprise après coupure : sauvegarder réseaux, optimiseurs, schedulers, historique des pertes et époque, puis repartir du dernier checkpoint. Un dossier de checkpoints par expérience (mode, taille), avec les réglages en JSON. Enregistrer à chaque époque les cartes générées pour 4 photos de test fixes.
- **C4 – Comprendre la reprise d’entraînement** : Pourquoi il faut sauvegarder les optimiseurs (Adam garde des moyennes des gradients) et les schedulers, et pas seulement les réseaux. Savoir relancer un entraînement interrompu.
- **T4 – Mesurer le temps et fixer les réglages** : Sur GPU, mesurer le temps par itération en 128 et en 256, avec et sans perte d’identité. En déduire la taille d’image, le nombre d’époques et l’usage de l’identité pour les entraînements principaux. Noter la décision et sa justification dans le README.
- **T5 – Premier essai court** : Un entraînement d’environ 10 époques en 128, pour vérifier que le modèle apprend : les sorties doivent commencer à ressembler à des cartes, et les pertes ne doivent pas diverger.

</details>

## Étape 2 – Évaluation et points de comparaison

Objectif : des métriques fiables par classe, prêtes avant la fin des entraînements, et les modèles officiels évalués de la même façon. Cette étape peut avancer en parallèle de l’étape 1 : un checkpoint du mode test rapide suffit pour développer.

| ID | Tâche | Durée | Difficulté | Prérequis | Branche | Pris par | Statut |
|---|---|---|---|---|---|---|---|
| T6 | Définir les classes de couleurs | Moyenne | Moyenne | C1 | `feature/metriques` |  | À faire |
| T7 | Écrire les métriques | Moyenne | Moyenne | T6 | `feature/metriques` |  | À faire |
| C5 | Comprendre les métriques | Courte | Simple | T7 | aucune |  | À faire |
| T8 | Notebook d’évaluation | Moyenne | Moyenne | T7 | `feature/notebook-evaluation` |  | À faire |
| T9 | Modèles officiels pré-entraînés | Moyenne | Difficile | T7 | `feature/modeles-officiels` |  | À faire |
| C6 | Comprendre pix2pix | Courte | Simple | C2 | aucune |  | À faire |

<details><summary>Détail des tâches</summary>

- **T6 – Définir les classes de couleurs** : À partir de la palette du notebook 01, choisir une couleur de référence par classe (route, grand axe, eau, végétation, fond ou bâti) et une tolérance. Ramener chaque pixel de carte à sa classe, vérifier visuellement sur une dizaine de vraies cartes, et mesurer la proportion de chaque classe dans le test.
- **T7 – Écrire les métriques** : `src/evaluation/metrics.py` : précision par pixel, IoU par classe et moyenne, matrice de confusion, PSNR et SSIM. Vérifications de bon sens : une vraie carte comparée à elle-même donne 100 %, comparée à une autre carte un score faible.
- **C5 – Comprendre les métriques** : Ce que mesurent l’IoU, la matrice de confusion, le PSNR et le SSIM, et leurs limites (une carte juste mais décalée de deux pixels, une classe rare qui pèse peu dans la précision globale).
- **T8 – Notebook d’évaluation** : `03_evaluation.ipynb` : charger un checkpoint, générer les cartes du test, calculer les métriques, afficher le tableau, la matrice de confusion, les meilleures et les pires images. Enregistrer les résultats de chaque expérience dans un fichier (CSV ou JSON) pour les comparer ensuite.
- **T9 – Modèles officiels pré-entraînés** : `04_modeles_pretraines.ipynb` : télécharger les générateurs `sat2map` de CycleGAN et de pix2pix (dépôt `junyanz/pytorch-CycleGAN-and-pix2pix`), les charger (les noms des poids diffèrent des nôtres, et pix2pix utilise un U-Net), générer les cartes du test en 256, puis les évaluer avec les mêmes métriques. Ils ne servent qu’à la comparaison, jamais à l’entraînement.
- **C6 – Comprendre pix2pix** : Différences avec CycleGAN : apprentissage supervisé avec les paires, générateur U-Net, perte L1 avec la vraie carte, discriminateur qui voit la photo et la carte. Pourquoi il sert de borne haute.

</details>

## Étape 3 – Entraînements principaux (E1)

Objectif : les deux modèles du projet, entraînés avec les mêmes réglages, puis évalués avec les références. T10 et T11 sont indépendantes : les lancer sur deux comptes Colab différents fait gagner du temps.

| ID | Tâche | Durée | Difficulté | Prérequis | Branche | Pris par | Statut |
|---|---|---|---|---|---|---|---|
| C7 | Savoir lire un entraînement de GAN | Courte | Moyenne | T5 | aucune |  | À faire |
| T10 | Entraîner en `disjoint` | Longue | Simple | T5 | `exp/cyclegan-disjoint` |  | À faire |
| T11 | Entraîner en `full` | Longue | Simple | T5 | `exp/cyclegan-full` |  | À faire |
| T12 | Évaluer et comparer | Moyenne | Simple | T8, T9, T10, T11 | `analyse/comparaison` |  | À faire |
| T13 | Suivre l’évolution pendant l’entraînement | Moyenne | Moyenne | T8, T10 | `analyse/evolution` |  | À faire |

<details><summary>Détail des tâches</summary>

- **C7 – Savoir lire un entraînement de GAN** : Pourquoi les pertes d’un GAN ne descendent pas simplement, à quoi ressemblent une divergence et un effondrement (le générateur produit toujours la même chose), pourquoi les images comptent plus que les courbes.
- **T10 – Entraîner en `disjoint`** : Entraînement complet avec les réglages fixés en T4. Surveiller les courbes et les images fixes, relancer depuis le dernier checkpoint en cas de coupure, sauvegarder les poids finaux sur Drive.
- **T11 – Entraîner en `full`** : Exactement les mêmes réglages que T10, seul `SPLIT_MODE` change.
- **T12 – Évaluer et comparer** : Notebook 03 sur les quatre modèles : CycleGAN `disjoint`, CycleGAN `full`, CycleGAN officiel et pix2pix officiel. Un seul tableau comparatif par classe, et une grille avec les mêmes photos de test pour les quatre.
- **T13 – Suivre l’évolution pendant l’entraînement** : Évaluer plusieurs checkpoints (par exemple toutes les 10 époques) : courbe de l’IoU au fil des époques, planche des images fixes à différentes époques. Repérer si le modèle s’améliore encore à la fin, ou se dégrade.

</details>

## Étape 4 – Analyse

Objectif : répondre aux questions de la proposition, avec des chiffres et des exemples. C’est le cœur de l’évaluation à la soutenance. T14, T15, T16 et T17 sont indépendantes entre elles.

| ID | Tâche | Durée | Difficulté | Prérequis | Branche | Pris par | Statut |
|---|---|---|---|---|---|---|---|
| T14 | Analyse par classe (question 1) | Moyenne | Moyenne | T12 | `analyse/classes` |  | À faire |
| T15 | `disjoint` contre `full` | Moyenne | Moyenne | T12 | `analyse/disjoint-full` |  | À faire |
| T16 | Que perd-on sans paires ? | Courte | Simple | T12 | `analyse/comparaison` |  | À faire |
| T17 | La « triche » du cycle (E4) | Moyenne | Moyenne | T10, C3 | `exp/triche` |  | À faire |
| C8 | Comprendre la triche du cycle | Courte | Moyenne | T17 | aucune |  | À faire |
| T18 | Limites et discussion | Courte | Moyenne | T14, T15, T16, T17 | `docs/limites` |  | À faire |
| C9 | Relire toutes les analyses | Courte | Simple | T18 | aucune |  | À faire |

<details><summary>Détail des tâches</summary>

- **T14 – Analyse par classe (question 1)** : Quelles classes sont bien traduites, lesquelles échouent, quelles confusions reviennent (matrice de confusion). Faire le lien avec la proportion de chaque classe (T6). Classer les erreurs typiques par cause, avec des exemples : arbres qui cachent les rues, ombres, toits proches des routes, eau sombre.
- **T15 – `disjoint` contre `full`** : Comparer les deux classe par classe. Discuter les deux explications possibles de l’écart : deux fois moins de données, ou paires cachées dans `full`. Pour `full`, regarder si les cartes générées à partir de photos d’entraînement ressemblent anormalement à leur vraie carte (signe de mémorisation).
- **T16 – Que perd-on sans paires ?** : Écart avec pix2pix (borne haute supervisée) et avec le CycleGAN officiel (contrôle : un écart important signale un problème de réglages ou de code). Quelles classes souffrent le plus de l’absence de paires.
- **T17 – La « triche » du cycle (E4)** : Trois tests sur le modèle `disjoint` : amplifier fortement le contraste des cartes générées pour révéler un signal caché ; ajouter un bruit de plus en plus fort à G(a) avant F et tracer l’erreur de reconstruction ; comparer F appliqué à G(a) et à la vraie carte. Si F retrouve des détails absents de la vraie carte, G les cache dans la sienne.
- **C8 – Comprendre la triche du cycle** : Pourquoi la perte de cycle pousse G à cacher de l’information : une carte contient moins d’information qu’une photo, alors que le cycle exige de retrouver la photo. Savoir l’expliquer avec les figures de T17.
- **T18 – Limites et discussion** : Synthèse : hypothèse de réversibilité, instabilité des GAN, métriques fondées sur les couleurs, compression JPEG, une seule ville, moitié des données en `disjoint`, calcul limité. Pour chaque limite, une piste d’amélioration.
- **C9 – Relire toutes les analyses** : Chacun sait expliquer chaque chiffre et chaque figure de l’étape 4, même s’il ne les a pas produits.

</details>

## Étape 5 – Livrables et soutenance

Objectif : un rendu reproductible (notebook et instructions, avant la présentation) et une soutenance où chacun peut répondre sur tout. T21 et C10 peuvent commencer dès que l’analyse est bien avancée.

| ID | Tâche | Durée | Difficulté | Prérequis | Branche | Pris par | Statut |
|---|---|---|---|---|---|---|---|
| T19 | Nettoyer le code et les notebooks | Moyenne | Simple | T18 | `rendu/nettoyage` |  | À faire |
| T20 | Tester la reproduction | Courte | Simple | T19 | `rendu/nettoyage` |  | À faire |
| T21 | Figures finales | Moyenne | Simple | T14, T15, T16, T17 | `rendu/figures` |  | À faire |
| T22 | Préparer la présentation (10 min) | Moyenne | Moyenne | T18, T21 | aucune (hors Git) |  | À faire |
| C10 | Préparer les questions | Moyenne | Moyenne | C9 | aucune |  | À faire |
| T23 | Répéter | Courte | Simple | T22, C10 | aucune |  | À faire |
| T24 | Rendre le notebook | Courte | Simple | T20 | aucune |  | À faire |

<details><summary>Détail des tâches</summary>

- **T19 – Nettoyer le code et les notebooks** : Notebooks numérotés et propres, avec en tête les instructions pour reproduire les expériences. Lien vers les poids entraînés (Drive) et cellule qui les charge, pour éviter de réentraîner. README et `requirements.txt` à jour. Indiquer clairement ce qui vient de bibliothèques, du dépôt officiel et d’outils d’IA.
- **T20 – Tester la reproduction** : Un membre qui n’a pas écrit le code clone le dépôt dans un dossier neuf, suit uniquement le README, télécharge les poids et relance l’évaluation. Tout ce qui bloque est corrigé.
- **T21 – Figures finales** : Schéma de CycleGAN avec ses pertes, exemples photo / carte générée / vraie carte, tableau comparatif, matrice de confusion, courbes d’entraînement, figures de la triche. Même style partout, lisibles en projection.
- **T22 – Préparer la présentation (10 min)** : Plan : besoin et contexte, pourquoi le non supervisé, modèle, données et deux modes, protocole d’évaluation, résultats, analyse, limites, conclusion. Les trois membres parlent.
- **C10 – Préparer les questions** : Lister les questions probables (ci-dessous) et y répondre à l’oral, chacun sur tous les sujets.
- **T23 – Répéter** : Au moins deux répétitions chronométrées, puis une séance où chacun pose des questions aux deux autres.
- **T24 – Rendre le notebook** : Déposer le ou les notebooks et les instructions avant la date limite du rendu.

</details>

### Questions probables à préparer (C10)

- Pourquoi un modèle non supervisé, alors que les paires existent dans *maps* ?
- Que compare exactement la perte de cycle, et pourquoi ce n’est pas de la supervision ?
- À quoi servent la perte d’identité, la perte LSGAN et la mémoire de 50 images ?
- Pourquoi un discriminateur PatchGAN plutôt qu’un jugement sur l’image entière ?
- Comment le modèle peut-il savoir ce qui correspond à l’eau ou aux autoroutes sans paires ?
- Pourquoi deux modes, `disjoint` et `full`, et que montre leur comparaison ?
- Comment sont calculées les métriques, et quelles sont leurs limites ?
- Qu’est-ce que la triche du cycle, et comment l’avez-vous mise en évidence ?
- Quelle différence avec pix2pix, et pourquoi l’utiliser seulement comme référence ?
- Que changeriez-vous avec plus de temps ou plus de calcul ?

---

# Bonus

## Bonus A – Autres villes avec l’IGN (E2, E3)

À commencer seulement quand l’étape 4 est finie. C’est le bonus qui répond le mieux au cas d’usage du projet : cartographier une ville sans en avoir les cartes.

| ID | Tâche | Durée | Difficulté | Prérequis | Branche | Pris par | Statut |
|---|---|---|---|---|---|---|---|
| B1 | Explorer la Géoplateforme | Moyenne | Moyenne | T18 | `feature/ign-donnees` |  | À faire |
| B2 | Télécharger les données IGN | Moyenne | Difficile | B1 | `feature/ign-donnees` |  | À faire |
| C11 | Comprendre les données IGN | Courte | Simple | B2 | aucune |  | À faire |
| B3 | Préparer les villes | Moyenne | Moyenne | B2, T6 | `feature/ign-donnees` |  | À faire |
| B4 | E2 : généralisation sans réentraînement | Courte | Simple | B3, T10 | `exp/ign` |  | À faire |
| B5 | E3 : adaptation à la ville | Longue | Simple | B4 | `exp/ign` |  | À faire |
| B6 | Analyser E2 et E3 | Moyenne | Moyenne | B5 | `exp/ign` |  | À faire |

<details><summary>Détail des tâches</summary>

- **B1 – Explorer la Géoplateforme** : Services de tuiles de la BD ORTHO (photos) et de Plan IGN (cartes). Choisir le niveau de zoom qui donne la même échelle que *maps* (mètres par pixel), et un style de carte sans texte.
- **B2 – Télécharger les données IGN** : `src/data/download_ign.py` : pour 2 ou 3 villes, télécharger les tuiles photo et carte alignées, puis les assembler en images au même format que *maps*. Respecter les limites d’usage du service.
- **C11 – Comprendre les données IGN** : Comment fonctionnent les tuiles (niveaux de zoom, coordonnées), et pourquoi l’échelle doit être la même que dans *maps*.
- **B3 – Préparer les villes** : Dossiers préparés par ville (photos d’entraînement, paires de test). Faire correspondre les couleurs de Plan IGN aux mêmes classes que *maps* (T6), pour pouvoir comparer.
- **B4 – E2 : généralisation sans réentraînement** : Appliquer le modèle `disjoint` de New York aux villes IGN et les évaluer par classe.
- **B5 – E3 : adaptation à la ville** : Réentraîner CycleGAN avec les photos de la ville visée et les cartes de New York, avec les mêmes réglages, puis évaluer sur cette ville.
- **B6 – Analyser E2 et E3** : Quelles classes chutent hors de New York, et combien l’adaptation fait regagner. Ajouter une diapositive à la présentation.

</details>

## Bonus B, C et D – Autres méthodes et expériences

Également après l’étape 4. CUT répond directement à la limite du cycle, SDEdit ajoute une méthode par diffusion, et les expériences D creusent CycleGAN. Si le temps manque, mieux vaut un bonus terminé et analysé que trois commencés.

| ID | Tâche | Durée | Difficulté | Prérequis | Branche | Pris par | Statut |
|---|---|---|---|---|---|---|---|
| B7 | Comprendre CUT | Courte | Moyenne | C2 | aucune |  | À faire |
| B8 | Entraîner CUT | Longue | Moyenne | T18, B7 | `exp/cut` |  | À faire |
| B9 | Évaluer CUT | Moyenne | Simple | B8, T8 | `exp/cut` |  | À faire |
| B10 | Comprendre la diffusion et SDEdit | Moyenne | Moyenne | C2 | aucune |  | À faire |
| B11 | Entraîner une diffusion sur les cartes | Longue | Difficile | T18, B10 | `exp/sdedit` |  | À faire |
| B12 | Appliquer SDEdit | Moyenne | Moyenne | B11, T8 | `exp/sdedit` |  | À faire |
| B13 | Effet du poids du cycle | Longue | Simple | T17 | `exp/poids-cycle` |  | À faire |
| B14 | Générateur U-Net contre ResNet | Longue | Moyenne | T17 | `exp/unet` |  | À faire |

<details><summary>Détail des tâches</summary>

- **B7 – Comprendre CUT** : Pour les trois. Traduction dans un seul sens, sans générateur inverse ; perte contrastive qui force chaque morceau de la carte à correspondre au même morceau de la photo. Pourquoi elle évite la triche du cycle.
- **B8 – Entraîner CUT** : Utiliser le dépôt officiel de CUT sur nos dossiers préparés (même format `trainA` / `trainB`), avec la même taille d’image et une durée comparable à CycleGAN.
- **B9 – Évaluer CUT** : Mêmes métriques que les autres modèles, ajout au tableau comparatif, discussion face à CycleGAN.
- **B10 – Comprendre la diffusion et SDEdit** : Pour les trois. Principe d’un modèle de diffusion (ajout de bruit, réseau qui apprend à le retirer), puis SDEdit : partir d’une photo partiellement bruitée et la débruiter avec un modèle qui ne connaît que les cartes.
- **B11 – Entraîner une diffusion sur les cartes** : Petit modèle de diffusion en 128, entraîné uniquement sur `trainB`, avec une génération accélérée (DDIM). Vérifier qu’il produit des cartes plausibles.
- **B12 – Appliquer SDEdit** : Bruiter les photos de test à plusieurs niveaux, les débruiter avec B11, et tracer la fidélité à la photo (IoU) selon le niveau de bruit. Comparer au meilleur réglage de CycleGAN.
- **B13 – Effet du poids du cycle** : Réentraîner CycleGAN en 128 avec plusieurs valeurs de λ (par exemple 1, 10 et 30) ; mesurer la fidélité et refaire le test de triche (T17).
- **B14 – Générateur U-Net contre ResNet** : Remplacer le générateur par un U-Net : les connexions directes facilitent-elles la triche ? Mêmes mesures qu’en B13.

</details>

