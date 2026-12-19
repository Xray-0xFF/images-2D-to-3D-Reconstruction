# Mon réseau de neurones — explications et mode d'emploi

## 1. Ce que fait le réseau, en une phrase
À partir des photos d'un objet et des positions des caméras calculées par COLMAP, le réseau **apprend une représentation 3D continue de l'objet**. Il peut ensuite **dessiner l'objet depuis un point de vue où aucune photo n'a été prise**.

## 2. Architecture (`src/tiny_nerf.py`, écrit de zéro en PyTorch)

```
point 3D (x,y,z) ──► encodage positionnel (sin/cos, 10 fréquences) ──► 63 valeurs
                                                                          │
                                   MLP : 6 couches × 128 neurones, ReLU, réinjection de l'entrée à la couche 3
                                                                          │
                                         ┌────────────────────────────────┴───────────┐
                                         ▼                                            ▼
                                   densité σ ≥ 0                       caractéristiques (128)
                                 (« y a-t-il de la matière ? »)                       │
                                                       direction de vue encodée (27) ─┤
                                                                                      ▼
                                                                     2 couches → couleur RVB (0–1)
```
Le réseau compte environ **125 000 paramètres**.

**Pourquoi l'encodage positionnel ?** Un MLP prend naturellement des valeurs lisses. En donnant aussi sin(2ᵏx) et cos(2ᵏx), on lui permet de représenter des détails fins (Tancik et al., 2020).

**Pourquoi séparer densité et couleur ?** La matière (σ) ne dépend que de la position. La couleur peut dépendre de l'angle de vue (reflets).

## 3. Du réseau à l'image : le rendu volumique
Pour chaque pixel, on lance un **rayon** depuis la caméra. On interroge le réseau en **64 points** le long du rayon, puis on additionne les couleurs, pondérées par la probabilité que le rayon s'arrête à chaque point :

$$\hat C(r) = \sum_k T_k\,(1 - e^{-\sigma_k \delta_k})\,c_k, \qquad T_k = e^{-\sum_{l<k}\sigma_l\delta_l}$$

On obtient aussi une **profondeur** (la distance moyenne d'arrêt du rayon), affichée en fausses couleurs.

## 4. Entraînement (une fois, sur GPU — Colab)
- **Données :** les images de l'objet (réduites à 128 px de large) et leurs poses COLMAP (`transforms.json`). **Une image sur 8 est mise de côté** et n'est jamais utilisée pour apprendre.
- **À chaque itération :** 2 048 pixels tirés au hasard → rendu de leurs rayons → **perte = erreur quadratique** entre couleur prédite et couleur réelle → rétropropagation → optimiseur **Adam** (taux d'apprentissage 5·10⁻⁴ → 5·10⁻⁵).
- **Mesures :** courbe de perte, PSNR et SSIM sur les vues mises de côté, durée, mémoire GPU.
- **Sortie :** `my_nerf_model.pt`, qui contient les poids, la configuration, les caméras, les vues de test et l'historique.

## 5. Prédiction (sur votre PC, en direct)
L'application charge `my_nerf_model.pt` une fois. Ensuite, chaque position des curseurs (angle, hauteur, distance) :
1. construit une **nouvelle caméra** autour de l'objet ;
2. génère les rayons de ses pixels ;
3. interroge le réseau (**sans modifier ses poids**) ;
4. affiche l'image et la profondeur, avec le **temps de calcul**.

**Entraînement ≠ prédiction :**

| | Entraînement | Prédiction |
|---|---|---|
| Quand | Une fois, avant la séance | En direct, à chaque demande |
| Où | GPU (Colab) | CPU de votre PC |
| Poids du réseau | Modifiés (apprentissage) | Figés (lecture seule) |
| Durée | Plusieurs minutes | Quelques secondes par image |

## 6. Résultats mesurés pendant le développement (scène de synthèse, CPU)
Ce sont de vrais chiffres, obtenus dans de **mauvaises conditions** : CPU 2 cœurs, images de 64 px, peu d'itérations. Ils montrent seulement que le réseau apprend. **Vos chiffres viendront de Colab.**

| Itérations | Perte | PSNR sur vues de test | SSIM |
|---|---|---|---|
| 1 | 0,027 | — | — |
| 500 | 0,010 | 19,6 dB | — |
| 1 000 | 0,008 | 21,7 dB | — |
| 1 500 | 0,006 | 22,4 dB | 0,62 |

Un second entraînement, prévu pour 6 000 itérations et interrompu faute de temps de calcul, atteignait 23,8 dB à 1 000 itérations et une perte de 0,0031 à 1 500 itérations : la courbe continuait de s'améliorer.

À ce stade, l'image prédite est encore floue, mais la **carte de profondeur montre déjà la forme de la boîte**. Plus d'itérations et une meilleure résolution (sur GPU) améliorent la netteté. **[À COMPLÉTER avec vos résultats Colab : itérations, durée, PSNR/SSIM, captures.]**

## 7. Mode d'emploi

**Sur Colab (entraînement, une fois par objet) :**
1. Importez `notebooks/my_nerf_colab.ipynb` et choisissez le GPU T4.
2. Cellule 2 : envoyez `3d-reconstruction-project.zip`.
3. Cellule 3 : envoyez `<nom>_nerfstudio.zip`, qui se trouve dans `outputs/jobs/<date>_<nom>/` ou dans l'application, onglet Téléchargements → « Données pour Colab (zip) ».
4. Cellule 5 : `ITERS = 2000` d'abord (essai), puis `10000`.
5. Cellules 6 à 8 : évaluation, vidéo, puis téléchargement de `my_nerf_results.zip`.

**Sur votre PC (prédiction) :**
```bash
cd ~/Pictures/3d-reconstruction-project && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu     # une seule fois (~200 Mo)
mkdir -p outputs/models
unzip ~/Downloads/my_nerf_results.zip -d outputs/models/
./demo.sh        # page « Mon réseau de neurones »
```

## 8. Phrases pour l'oral
- *« J'ai conçu un réseau de neurones de type NeRF : un MLP qui, pour chaque point de l'espace, prédit une densité et une couleur. »*
- *« Il apprend à partir des photos et des positions des caméras calculées par COLMAP : la géométrie classique fournit les données d'entraînement du réseau. »*
- *« L'entraînement se fait une fois, sur GPU. Ensuite, sur ce PC, je charge le modèle sauvegardé et il prédit des vues nouvelles en quelques secondes, sans réentraînement. »*
- *« Je l'évalue sur des photos qu'il n'a jamais vues : PSNR de X dB et SSIM de Y. »*
- *« Limites : un modèle par objet, basse résolution, et une bonne image ne garantit pas une géométrie exacte. »*

## 9. Limites
- **Un modèle par objet** : pour un nouvel objet, il faut un nouvel entraînement.
- **Basse résolution** (128 px), donc des images floues comparées à Nerfacto, qui utilise des grilles de hachage, un échantillonnage hiérarchique, etc.
- **Distorsion de l'objectif ignorée** : on utilise un modèle sténopé, et le paramètre k₁ de COLMAP n'est pas utilisé.
- **Arrière-plan :** le réseau apprend aussi la table et le fond ; au-delà de la borne *far*, rien n'est modélisé.

## Références
- B. Mildenhall et al. *NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis*. ECCV 2020.
- M. Tancik et al. *Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional Domains*. NeurIPS 2020.
- Z. Wang et al. *Image Quality Assessment: From Error Visibility to Structural Similarity* (SSIM). IEEE TIP 2004.
