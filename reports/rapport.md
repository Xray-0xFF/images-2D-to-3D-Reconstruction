---
title: "Reconstruction 3D d'un objet à partir de plusieurs vues 2D"
subtitle: "Approche hybride : Structure-from-Motion (COLMAP) et champs de radiance neuronaux (Nerfacto)"
author: "[À COMPLÉTER : Nom Prénom] — Master 2 IASD"
date: "[À COMPLÉTER : date]"
lang: fr
---

> **Note de travail (à supprimer avant le rendu).** Les résultats sur données synthétiques (§8.1 à §8.4) ont été mesurés réellement pendant le développement. Pour les mettre à jour sur votre machine, relancez `scripts/run_experiments.py` puis `scripts/make_results_md.py`. Les passages marqués **[À COMPLÉTER]** portent sur votre propre objet et sur l'entraînement Nerfacto. Remplissez-les uniquement avec les valeurs de `reports/results.md` et les figures produites par vos exécutions. Pour exporter : `pandoc reports/rapport.md -o rapport.docx` (ou `-o rapport.pdf` si LaTeX est installé).

# 1. Introduction et problématique

La reconstruction 3D à partir d'images consiste à retrouver la géométrie d'une scène, et la position des caméras qui l'ont observée, en ne disposant que de photographies 2D. Le problème est mal posé : la projection perspective perd l'information de profondeur. On ne peut la retrouver qu'en exploitant la redondance entre plusieurs vues d'un même point.

Deux familles d'approches coexistent aujourd'hui :

- **les méthodes géométriques classiques** : *Structure-from-Motion* (SfM) puis *Multi-View Stereo* (MVS). Elles estiment explicitement les caméras et des points 3D à partir de correspondances entre images ;
- **les représentations neuronales**, dont les *Neural Radiance Fields* (NeRF). Elles apprennent une fonction continue de densité et de couleur qui permet de synthétiser des vues nouvelles, mais elles supposent en général les poses de caméras déjà connues.

La problématique de ce projet est la suivante : *comment reconstruire un objet réel à partir de photographies prises au smartphone, avec des ressources limitées (CPU sans GPU NVIDIA, 8 Go de RAM, une semaine), en combinant ces deux familles, et comment évaluer honnêtement la qualité du résultat ?*

# 2. Objectifs et cahier des charges

**Objectif principal.** Reconstruire un objet statique à partir de 20 à 40 photographies : poses de caméras, nuage de points et surface. Entraîner ensuite une représentation neuronale (Nerfacto) capable de rendre des vues nouvelles.

**Objectif secondaire.** Proposer une application web simple qui démontre la chaîne complète.

**Contraintes.**

| Contrainte | Conséquence de conception |
|---|---|
| Pas de GPU NVIDIA en local | SfM sur CPU (pycolmap) ; MVS dense et entraînement NeRF déportés sur Google Colab |
| 8 Go de RAM | images redimensionnées à 1 600 px maximum ; nombre d'images modéré |
| 7 jours, étudiant seul | réutilisation d'outils documentés (COLMAP, Nerfstudio, Open3D) plutôt qu'un entraînement de réseau depuis zéro |
| GPU gratuit non garanti | le pipeline local est complet et utilisable sans la partie neuronale |
| Reproductibilité | configuration YAML, scripts en ligne de commande, tests automatisés, résultats générés à partir des fichiers de sortie |

**Spécifications fonctionnelles.** Les fonctions réalisées sont : validation des images (flou, exposition, taille, doublons) ; reconstruction éparse ; export PLY/OBJ/GLB ; visualisation 3D ; préparation des données pour Nerfstudio ; import des résultats d'entraînement ; métriques réelles ; application Streamlit non bloquante.

# 3. État de l'art

**Correspondances locales.** SIFT [Lowe 2004] détecte des extrema dans un espace d'échelle de différences de gaussiennes. Il décrit chaque point par des histogrammes d'orientations de gradient (128 dimensions), invariants à l'échelle et à la rotation. ORB est une alternative binaire plus rapide mais moins robuste. Les approches apprises (SuperPoint, SuperGlue, LightGlue) améliorent l'appariement dans les cas difficiles ; elles ne sont pas utilisées ici.

**Structure-from-Motion.** Les systèmes incrémentaux (Bundler, VisualSFM, COLMAP [Schönberger & Frahm 2016]) partent d'une paire initiale, puis ajoutent les images une à une par estimation de pose (PnP). Ils triangulent de nouveaux points et raffinent le tout par ajustement de faisceaux. Les approches globales (Theia, GLOMAP) estiment d'abord toutes les rotations, puis toutes les translations.

**Multi-View Stereo.** PatchMatch Stereo, avec sélection de vues par pixel [Schönberger et al. 2016], estime une carte de profondeur et de normales par image, puis fusionne les cartes en un nuage dense. La surface peut ensuite être obtenue par reconstruction de Poisson [Kazhdan & Hoppe 2013].

**Représentations neuronales.** NeRF [Mildenhall et al. 2020] représente la scène par un MLP $F_\Theta(\mathbf{x}, \mathbf{d}) \mapsto (\sigma, \mathbf{c})$, entraîné par rendu volumique différentiable. Instant-NGP [Müller et al. 2022] accélère fortement l'entraînement grâce à un encodage par grilles de hachage multi-résolution. Mip-NeRF 360 [Barron et al. 2022] traite les scènes non bornées. Nerfacto, la méthode par défaut de Nerfstudio [Tancik et al. 2023], combine ces idées : encodage hashé, échantillonnage par réseaux de proposition, contraction de scène, optimisation des poses et embeddings d'apparence. Le 3D Gaussian Splatting (Kerbl et al. 2023) est une alternative explicite plus récente ; il n'est pas retenu ici.

# 4. Fondements théoriques

## 4.1 Modèle de caméra et calibration

Le modèle sténopé projette un point 3D $\mathbf{X}_w$ en un pixel $\mathbf{x}$ :

$$\lambda \tilde{\mathbf{x}} = \mathbf{K}\,[\mathbf{R} \mid \mathbf{t}]\,\tilde{\mathbf{X}}_w, \qquad \mathbf{K} = \begin{pmatrix} f_x & s & c_x \\ 0 & f_y & c_y \\ 0 & 0 & 1 \end{pmatrix}$$

$\mathbf{K}$ contient les paramètres intrinsèques (focale, point principal). $(\mathbf{R}, \mathbf{t})$ est la pose (monde → caméra) ; le centre optique vaut $\mathbf{C} = -\mathbf{R}^\top \mathbf{t}$. Les objectifs de smartphone ajoutent une distorsion radiale, $\mathbf{x}_d = \mathbf{x}(1 + k_1 r^2 + \dots)$. COLMAP utilise par défaut le modèle `SIMPLE_RADIAL` ($f, c_x, c_y, k_1$). Ici, la calibration n'est pas faite au préalable avec une mire : les intrinsèques sont **auto-calibrés** par l'ajustement de faisceaux, à partir d'une focale initiale (EXIF, ou à défaut $1{,}2 \times \max(w, h)$).

## 4.2 Géométrie épipolaire

Pour deux vues d'un même point, les projections homogènes $\tilde{\mathbf{x}}_1, \tilde{\mathbf{x}}_2$ vérifient la **contrainte épipolaire** :

$$\tilde{\mathbf{x}}_2^\top \mathbf{F}\, \tilde{\mathbf{x}}_1 = 0, \qquad \mathbf{E} = \mathbf{K}_2^\top \mathbf{F} \mathbf{K}_1 = [\mathbf{t}]_\times \mathbf{R}$$

$\mathbf{F}$ (matrice fondamentale, rang 2, 7 degrés de liberté) s'estime à partir de 8 correspondances (algorithme des 8 points normalisé) ou de 7. $\mathbf{E}$ (matrice essentielle, 5 degrés de liberté) s'estime avec l'algorithme des 5 points [Nistér 2004]. Comme les appariements contiennent des erreurs, l'estimation est robuste (RANSAC). Avec un taux d'inliers $w$ et des échantillons de taille $s$, le nombre d'itérations nécessaire pour une confiance $p$ vaut $N = \log(1-p) / \log(1-w^s)$. La décomposition de $\mathbf{E}$ donne quatre solutions $(\mathbf{R}, \pm\mathbf{t})$. On garde celle pour laquelle les points triangulés sont devant les deux caméras (**test de chiralité**). La translation n'est connue qu'à un facteur d'échelle près.

**Cas dégénéré planaire.** Si la scène est (presque) plane, les correspondances sont aussi expliquées par une homographie $\mathbf{H}$. $\mathbf{E}$ devient alors ambiguë (deux solutions physiquement plausibles). Le rapport $\#\text{inliers}(\mathbf{H}) / \#\text{inliers}(\mathbf{F})$ sert de diagnostic ; COLMAP l'utilise pour choisir la paire initiale.

## 4.3 Triangulation

Connaissant $\mathbf{P}_1, \mathbf{P}_2$ et une correspondance, le point $\mathbf{X}$ est la solution au sens des moindres carrés du système linéaire (DLT) $\tilde{\mathbf{x}}_i \times \mathbf{P}_i \tilde{\mathbf{X}} = 0$. On peut ensuite le raffiner en minimisant l'erreur de reprojection. La précision dépend de l'angle de triangulation : une faible base (*baseline*) donne une profondeur mal conditionnée.

## 4.4 Structure-from-Motion incrémental et ajustement de faisceaux

COLMAP procède en plusieurs étapes : (1) extraction SIFT ; (2) appariement (exhaustif ou séquentiel) avec test du ratio de Lowe ; (3) vérification géométrique (F/E/H + RANSAC) ; (4) initialisation sur une paire bien conditionnée ; (5) enregistrement des images suivantes par PnP robuste sur les correspondances 2D-3D ; (6) triangulation de nouveaux points ; (7) **ajustement de faisceaux**, qui minimise l'erreur de reprojection sur toutes les caméras et tous les points :

$$\min_{\{\mathbf{K}_j, \mathbf{R}_j, \mathbf{t}_j\}, \{\mathbf{X}_i\}} \sum_{i,j} \rho\left( \left\| \pi(\mathbf{K}_j, \mathbf{R}_j, \mathbf{t}_j, \mathbf{X}_i) - \mathbf{x}_{ij} \right\|^2 \right)$$

$\rho$ est une fonction de perte robuste. Le résultat est défini **à une similitude près** (échelle, rotation, translation globales).

## 4.5 Multi-View Stereo et surface

Le MVS estime, pour chaque image, une profondeur par pixel en maximisant la cohérence photométrique (NCC) avec les images voisines (PatchMatch). Une étape de fusion ne garde que les points cohérents entre vues. La reconstruction de Poisson cherche ensuite une fonction indicatrice $\chi$ dont le gradient approche le champ de normales orientées, $\min_\chi \| \nabla\chi - \mathbf{V} \|^2$. La surface est une iso-surface de $\chi$.

## 4.6 Champs de radiance neuronaux

Le long d'un rayon $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$, la couleur rendue vaut

$$\hat{C}(\mathbf{r}) = \sum_{k} T_k \left(1 - e^{-\sigma_k \delta_k}\right) \mathbf{c}_k, \qquad T_k = \exp\Big(-\sum_{l<k} \sigma_l \delta_l\Big)$$

L'apprentissage minimise $\sum_\mathbf{r} \|\hat{C}(\mathbf{r}) - C(\mathbf{r})\|^2$ sur les pixels des images d'entraînement. Il faut donc des **poses précises**, fournies ici par COLMAP. Le modèle optimise la qualité des **images rendues**, pas directement la géométrie. Une densité peut produire de bons rendus tout en étant géométriquement imprécise (« flotteurs », surfaces floues, régions peu observées). Les métriques d'image (PSNR, SSIM, LPIPS) ne mesurent donc pas l'exactitude géométrique.

# 5. Architecture du système

Le système est organisé en modules indépendants (`src/`), chacun utilisable en ligne de commande, testé, et appelé par l'application.

| Module | Rôle |
|---|---|
| `preprocessing.py` | validation (lisibilité, taille, flou, exposition, texture, doublons), redimensionnement, renommage, rapport CSV/JSON, planche-contact, masques GrabCut optionnels |
| `feature_matching.py` | expérience pédagogique à deux vues avec OpenCV (SIFT/ORB, F, E, pose, triangulation, diagnostic planaire) |
| `colmap_pipeline.py` | SfM pycolmap, export PLY/JSON, MVS dense (CUDA), export Nerfstudio (`transforms.json`) |
| `mesh_processing.py` | nettoyage (outliers statistiques), maillage de Poisson, diagnostic (variétés, trous, composantes), export PLY/OBJ/GLB |
| `evaluation.py` | alignement de similitude (Umeyama), erreurs de caméras, distance point-surface, lecture `ns-eval` |
| `synthetic.py` | scène synthétique texturée avec vérité terrain exacte |
| `reconstruction.py` | orchestration et exécution en tâche de fond (`status.json`, `log.txt`) |
| `nerf_training.py` | paquet pour Colab, commandes Nerfstudio, import des résultats |
| `app.py` | interface Streamlit |

**Répartition local / distant.** Tout ce qui tourne sur CPU s'exécute en local. L'entraînement Nerfacto et le MVS dense s'exécutent sur Colab, via `notebooks/training.ipynb`. L'échange se fait par deux archives transférées manuellement (`<nom>_nerfstudio.zip` vers Colab, `nerf_results.zip` vers le poste local). L'application locale n'accède jamais au GPU distant.

**Non-blocage de l'interface.** Une reconstruction est lancée dans un processus séparé. L'application lit périodiquement (toutes les 2 s) le fichier d'état, écrit de façon atomique par le processus de calcul.

# 6. Méthodologie

## 6.1 Acquisition

Protocole retenu : un objet mat et texturé, posé sur une surface texturée ; deux cercles de prises de vue (hauteur basse, puis vue plongeante à 30–45°) ; un pas d'environ 10–15° (recouvrement de 60 à 80 %) ; focus et exposition verrouillés ; pas de zoom ; lumière diffuse. Le détail figure dans `docs/capture_guide.md`.

**[À COMPLÉTER : décrire l'objet choisi, le téléphone, le nombre de photos, les conditions d'éclairage ; insérer la planche-contact `reports/figures/<nom>_contact_sheet.jpg`.]**

## 6.2 Contrôle qualité

Pour chaque image, analysée à une résolution fixe de 1 000 px, on calcule plusieurs indicateurs :

- **Netteté** : variance du laplacien, normalisée par le contraste. La variance brute est proportionnelle au carré du contraste ; sans normalisation, une image nette mais sombre serait classée floue. Ce cas a été détecté par les tests unitaires.
- **Exposition** : niveau de gris moyen et fraction de pixels saturés.
- **Texture** : écart-type des niveaux de gris.
- **Doublons** : empreinte SHA-256.

Les images floues, illisibles, trop petites ou dupliquées sont rejetées. Les problèmes d'exposition sont signalés sans rejet.

## 6.3 Reconstruction

Les paramètres sont : SIFT (8 192 points maximum par image), appariement exhaustif, une caméra partagée (`SIMPLE_RADIAL`), reconstruction incrémentale de COLMAP. On garde le modèle qui enregistre le plus d'images. Le maillage est obtenu par Poisson (profondeur 8) sur le nuage nettoyé.

## 6.4 Entraînement neuronal

Nerfstudio (Nerfacto) est entraîné à partir des poses COLMAP, exportées directement en `transforms.json` : matrices caméra→monde, passage des axes OpenCV aux axes OpenGL. La conformité de cette conversion est vérifiée par un test : chaque caméra regarde l'objet. Réglages : 90 % des vues pour l'entraînement et 10 % pour l'évaluation ; facteur de sous-échantillonnage 2 ; prédiction des normales activée pour l'export de Poisson ; 15 000 itérations au plus. On mesure ensuite la durée, la mémoire GPU maximale, les métriques PSNR/SSIM/LPIPS sur les vues tenues à l'écart (`ns-eval`), une vidéo de vues interpolées et les exports de géométrie.

## 6.5 Protocole d'évaluation

1. **Cohérence interne du SfM** : taux d'images enregistrées, nombre de points, erreur de reprojection moyenne, longueur moyenne des pistes.
2. **Exactitude géométrique** (si une référence existe) : alignement de similitude des centres de caméras sur la vérité terrain [Umeyama 1991], puis erreur de rotation des caméras et distance de chaque point à la surface de référence. Le SfM étant défini à l'échelle près, les erreurs sont exprimées dans l'unité de la référence et rapportées à la taille de l'objet.
3. **Qualité de rendu** : PSNR, SSIM et LPIPS sur les vues tenues à l'écart. Ces mesures portent sur les images et ne prouvent rien sur la géométrie.
4. **Coûts** : durée de chaque étape, mémoire maximale (`ru_maxrss` pour le CPU, `nvidia-smi` pour le GPU).

Pour un objet réel, aucun modèle de référence n'est disponible. Son exactitude géométrique n'est donc pas mesurée quantitativement. Seules la cohérence interne et une inspection visuelle sont rapportées.

# 7. Implémentation

- **Environnement local** : Kali Linux, Python 3.13 en environnement virtuel ; pycolmap 4.2.1 (version CPU), OpenCV 5.0, Open3D 0.20, Streamlit 1.68. Versions exactes dans `requirements.lock.txt`. **[À COMPLÉTER : vérifier sur votre machine.]**
- **Environnement distant** : Google Colab, GPU T4, Nerfstudio 1.1.5. La documentation de Nerfstudio cible PyTorch 2.1.2 / CUDA 11.8, plus anciens que l'image Colab actuelle. Le notebook conserve donc le PyTorch de Colab, n'installe pas tiny-cuda-nn (Nerfacto utilise alors son implémentation PyTorch, plus lente) et désactive le chargement « weights_only » des versions récentes de PyTorch. **[À COMPLÉTER : versions réellement utilisées, lues dans `train_info.json`.]**
- **Qualité logicielle** : 26 tests automatisés couvrent le prétraitement, la SfM de bout en bout sur scène synthétique, la géométrie à deux vues, le maillage, l'alignement, le paquet Colab, l'import (y compris le rejet d'archives malveillantes) et le rendu de chaque page de l'application. Tous les chemins sont configurables (`configs/default.yaml`).
- **Application** : six pages (présentation, nouvelle reconstruction, suivi des tâches, résultats avec visualiseur 3D et téléchargements, import des résultats Colab, expériences).

# 8. Expériences et résultats

## 8.1 Validation sur scène synthétique

Pour mesurer l'exactitude, il faut une vérité terrain. On rend donc une boîte texturée (1,0 × 0,7 × 0,8 unités) posée sur un plan texturé, vue par 24 caméras réparties sur deux cercles (image 960 × 720, focale 864 px, bruit gaussien σ = 2). Les mesures suivantes ont été obtenues pendant le développement (CPU 2 cœurs, sans GPU).

| Mesure (24 vues, appariement exhaustif) | Valeur |
|---|---|
| Images enregistrées | 24 / 24 (100 %) |
| Points 3D épars | 4 526 |
| Erreur de reprojection moyenne | 0,288 px |
| Longueur moyenne des pistes | 4,31 vues |
| Focale estimée (vraie : 864 px) | 864,8 px (écart 0,1 %) |
| Erreur de rotation des caméras (moyenne, après alignement) | 0,06° |
| Points à moins de 1 % de la taille de l'objet de la surface vraie | 99,5 % |
| Temps SfM total | 11,2 s |
| Maillage de Poisson | 18 842 triangles, une composante, bords ouverts (136 arêtes de bord) |

![Nuage épars et caméras estimées (scène synthétique)](figures/synthetic_sparse_cloud_cameras.png)

## 8.2 Expérience 1 : nombre d'images

On utilise des sous-ensembles régulièrement espacés des 24 vues.

| Images | Enregistrées | Points 3D | Reproj. (px) | Rot. (°) | Points < 1 % | Temps (s) |
|---|---|---|---|---|---|---|
| 4 | échec | 0 | – | – | – | – |
| 6 | échec | 0 | – | – | – | – |
| 8 | échec | 0 | – | – | – | – |
| 12 | 3 (25 %) | 237 | 0,202 | 0,545 | 0,8 % | 4,5 |
| 16 | 16 (100 %) | 2 988 | 0,237 | 0,081 | 99,8 % | 6,5 |
| 20 | 20 (100 %) | 3 150 | 0,275 | 0,076 | 99,4 % | 9,1 |
| 24 | 24 (100 %) | 4 613 | 0,287 | 0,067 | 99,4 % | 11,8 |

![Taux d'enregistrement et nombre de points en fonction du nombre d'images](figures/exp_n_images_synthetic.png)

On observe un **seuil net**. Avec 8 vues ou moins (pas angulaire de 90° ou plus sur chaque cercle), aucune paire initiale ne s'initialise. Avec 12 vues (60° de pas), seul un petit modèle de 3 images se forme, et ses points sont imprécis : 0,8 % seulement à moins de 1 % de la surface, malgré une erreur de reprojection plus *faible* (0,20 px). C'est la meilleure illustration de la distinction du §6.5 : **une faible erreur de reprojection n'implique pas une bonne géométrie**. Au-delà de 16 vues, tout est enregistré, et les vues supplémentaires augmentent surtout la densité du nuage.

## 8.3 Expérience 2 : résolution

| Taille max. d'extraction | Points 3D | Reproj. (px) | Rot. (°) | Points < 1 % | Temps (s) | Mémoire max. (Mo) |
|---|---|---|---|---|---|---|
| 640 px | 2 838 | 0,362 | 0,060 | 98,9 % | 6,4 | 281 |
| 1 024 px | 4 618 | 0,287 | 0,068 | 99,5 % | 11,7 | 500 |
| 1 600 px | 4 608 | 0,286 | 0,065 | 99,5 % | 11,7 | 501 |

Les images synthétiques font 960 px de large, si bien que 1 024 et 1 600 px correspondent à la même résolution effective. Réduire à 640 px divise par près de deux le temps et la mémoire, au prix de 39 % de points en moins et d'une erreur de reprojection plus élevée. L'exactitude des poses n'est pas dégradée.

## 8.4 Expérience 3 : stratégie d'appariement

| Appariement | Enregistrées | Points 3D | Temps (s) |
|---|---|---|---|
| exhaustif | 24 / 24 | 4 605 | 11,9 |
| séquentiel | 12 / 24 | 944 | 8,9 |

L'appariement séquentiel ne compare chaque image qu'à ses voisines dans l'ordre des fichiers. Les images sont ordonnées cercle par cercle, donc le lien entre les deux cercles n'est pas trouvé et seule la moitié des vues est enregistrée. Pour 20 à 60 photos, l'appariement exhaustif est préférable. Le séquentiel convient aux vidéos.

## 8.5 Géométrie à deux vues (OpenCV)

Sur une paire du cercle supérieur, où la boîte domine l'image, la pose relative est retrouvée à moins de 1° près quand la focale est connue. Avec la focale par défaut ($1{,}2 \times 960 = 1\,152$ px au lieu de 864), la rotation estimée vaut 35,8° au lieu de 30° : **l'erreur de calibration se reporte sur la pose**. Sur une paire du cercle inférieur, dominée par le sol plan, le rapport d'inliers H/F vaut 1,01. Le diagnostic planaire se déclenche alors, et la pose estimée peut être fausse (rotation de 4,4° au lieu de 30°) malgré une erreur de reprojection de 0,15 px. Le choix de la paire initiale par COLMAP, qui pénalise les paires bien expliquées par une homographie, évite précisément ce piège.

![Lignes épipolaires, paire non planaire](figures/epipolar_nonplanar_pair.jpg)

## 8.6 Objet réel

**[À COMPLÉTER à partir de `reports/results.md` : tableau images d'entrée / acceptées / enregistrées / points / erreur de reprojection / temps / mémoire ; figure du nuage épars et des caméras (capture de l'application ou `python -m src.visualization --html`) ; figure du maillage ; liste des images non enregistrées et explication probable.]**

**[À COMPLÉTER : refaire l'expérience 1 (nombre d'images) sur l'objet réel avec `scripts/run_experiments.py --skip resolution,matcher` et commenter.]**

## 8.7 Rendu neuronal (Nerfacto)

**[À COMPLÉTER uniquement si l'entraînement a abouti, à partir de `train_info.json` et `eval.json` : nombre d'itérations, durée, GPU, mémoire maximale, PSNR / SSIM / LPIPS sur les vues tenues à l'écart, captures de la vidéo de rendu, export du nuage de points et du maillage. Si l'entraînement n'a pas abouti, décrire la tentative, l'erreur exacte et la cause probable.]**

## 8.8 Comparaison classique / neuronal

**[À COMPLÉTER : comparer visuellement (i) le nuage épars COLMAP, (ii) le maillage de Poisson issu de ce nuage, (iii) le nuage et le maillage exportés par Nerfacto, (iv) les rendus de vues nouvelles. Remarques attendues, à vérifier sur vos résultats : COLMAP donne une géométrie fiable mais éparse ; Nerfacto donne des rendus réalistes, mais sa géométrie exportée contient des artefacts (flotteurs, surfaces bruitées dans les zones peu vues).]**

# 9. Discussion et limites

- **Exactitude non mesurée sur l'objet réel.** Faute de scan de référence, seules la cohérence interne et l'inspection visuelle sont disponibles. La scène synthétique valide la chaîne, mais son rendu est idéalisé : pas d'éclairage, de reflets ni de flou de mouvement. Ses chiffres sont donc optimistes par rapport à des photos réelles.
- **Échelle arbitraire.** Le SfM monoculaire ne connaît pas l'échelle métrique. Il faudrait un objet de taille connue dans la scène pour mesurer en millimètres.
- **Densité.** Sans GPU local, le MVS dense n'est pas exécuté en local. Le maillage issu du nuage épars ne restitue que la forme globale ; il est ouvert, avec des zones lissées par Poisson là où les points manquent.
- **Neuronal ≠ géométrique.** Nerfacto optimise des images. De bons PSNR/SSIM ne garantissent pas une surface exacte.
- **Matériaux.** Les objets brillants, transparents ou sans texture violent l'hypothèse de cohérence photométrique et font échouer l'appariement.
- **Dépendances logicielles.** Nerfstudio 1.1.5 date de novembre 2024 ; son installation sur l'image Colab actuelle est le point le plus fragile du projet. **[À COMPLÉTER : ce qui s'est réellement passé.]**
- **Seuils empiriques.** Le seuil de flou par défaut a été fixé sur images synthétiques et doit être ajusté sur chaque jeu de photos.

# 10. Conclusion et perspectives

Le projet livre une chaîne reproductible et testée : contrôle qualité des images, reconstruction SfM sur CPU, maillage, évaluation, préparation et import de l'entraînement neuronal, application de démonstration. Sur scène synthétique, les caméras sont retrouvées à moins de 0,1° près et plus de 99 % des points se trouvent à moins de 1 % de la taille de l'objet de la surface vraie. Les expériences mettent en évidence un nombre minimal de vues et l'effet de la résolution et de la stratégie d'appariement. Elles montrent aussi que l'erreur de reprojection seule est un mauvais indicateur de qualité. **[À COMPLÉTER : une phrase sur le résultat de l'objet réel et de Nerfacto.]**

**Perspectives :** MVS dense sur GPU et comparaison avec un scan de référence ; appariement appris (SuperPoint + LightGlue) pour les objets peu texturés ; 3D Gaussian Splatting (`splatfacto`) ; mise à l'échelle métrique par un objet de référence ; masques de segmentation (SAM) pour isoler l'objet ; méthodes de surface neuronale (NeuS, Neuralangelo) pour une meilleure géométrie.

# Références

1. D. G. Lowe. Distinctive Image Features from Scale-Invariant Keypoints. *IJCV*, 2004.
2. R. Hartley, A. Zisserman. *Multiple View Geometry in Computer Vision*. Cambridge University Press, 2004.
3. D. Nistér. An Efficient Solution to the Five-Point Relative Pose Problem. *IEEE TPAMI*, 2004.
4. J. L. Schönberger, J.-M. Frahm. Structure-from-Motion Revisited. *CVPR*, 2016.
5. J. L. Schönberger, E. Zheng, M. Pollefeys, J.-M. Frahm. Pixelwise View Selection for Unstructured Multi-View Stereo. *ECCV*, 2016.
6. M. Kazhdan, H. Hoppe. Screened Poisson Surface Reconstruction. *ACM TOG*, 2013.
7. S. Umeyama. Least-Squares Estimation of Transformation Parameters Between Two Point Patterns. *IEEE TPAMI*, 1991.
8. B. Mildenhall et al. NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis. *ECCV*, 2020.
9. T. Müller, A. Evans, C. Schied, A. Keller. Instant Neural Graphics Primitives with a Multiresolution Hash Encoding. *SIGGRAPH*, 2022.
10. J. T. Barron et al. Mip-NeRF 360: Unbounded Anti-Aliased Neural Radiance Fields. *CVPR*, 2022.
11. M. Tancik et al. Nerfstudio: A Modular Framework for Neural Radiance Field Development. *SIGGRAPH*, 2023.
12. B. Kerbl et al. 3D Gaussian Splatting for Real-Time Radiance Field Rendering. *SIGGRAPH*, 2023.
13. J. L. Pech-Pacheco et al. Diatom Autofocusing in Brightfield Microscopy: a Comparative Study. *ICPR*, 2000.
14. Documentation : COLMAP (https://colmap.github.io/), Nerfstudio (https://docs.nerf.studio/), OpenCV (https://docs.opencv.org/), Open3D (https://www.open3d.org/docs/).
