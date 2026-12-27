---
marp: true
paginate: true
theme: default
size: 16:9
style: |
  section { font-size: 26px; }
  h1 { color: #1f4e79; }
  table { font-size: 20px; }
  .note { color: #888; font-size: 18px; }
---

<!-- Export : npx @marp-team/marp-cli reports/presentation.md --pdf   (ou extension VS Code "Marp")
     Durée cible : 12–15 min. Remplacer chaque [À COMPLÉTER] par vos résultats réels. -->

# Reconstruction 3D d'un objet à partir de plusieurs vues 2D

Structure-from-Motion (COLMAP) + champ de radiance neuronal (Nerfacto)

[À COMPLÉTER : Nom] — Master 2 IASD — Vision par ordinateur et traitement d'images

---

# Problème

- Une photo perd la profondeur : il faut **plusieurs vues** d'un même point
- On cherche : poses des caméras, géométrie 3D, rendus de vues nouvelles
- Contraintes : smartphone, **CPU sans GPU NVIDIA**, 8 Go de RAM, 7 jours

Démarche **hybride** : la géométrie classique fournit les caméras, le réseau neuronal le rendu

---

# Architecture

| Étape | Outil | Où |
|---|---|---|
| Contrôle qualité des images | OpenCV | local |
| SIFT → appariement → SfM incrémental → ajustement de faisceaux | COLMAP (pycolmap) | local (CPU) |
| Maillage de Poisson, diagnostic, export PLY/OBJ/GLB | Open3D | local |
| Nerfacto : entraînement, PSNR/SSIM, rendus, export | Nerfstudio | Colab (GPU) |
| Démonstration | Streamlit | local |

Échange local ↔ Colab par deux archives zip : pas d'accès « magique » au GPU distant

---

# Rappels théoriques

- Projection : $\lambda\tilde{x} = K[R\,|\,t]\tilde{X}$ ; intrinsèques auto-calibrés
- Épipolaire : $\tilde{x}_2^\top F \tilde{x}_1 = 0$, $E = K^\top F K = [t]_\times R$, RANSAC, test de chiralité
- Triangulation (DLT), PnP, **ajustement de faisceaux** (minimise l'erreur de reprojection)
- NeRF : $\hat C(r)=\sum_k T_k(1-e^{-\sigma_k\delta_k})c_k$ : optimise des **images**, pas une surface

---

# Validation sur scène synthétique (vérité terrain exacte)

![bg right:45% fit](figures/synthetic_sparse_cloud_cameras.png)

- 24 vues, 2 cercles, focale vraie 864 px
- **24/24** images enregistrées, 4 526 points
- Focale retrouvée : 864,8 px
- Rotation des caméras : **0,06°** d'erreur
- **99,5 %** des points à < 1 % de la taille de l'objet

---

# Expérience 1 : nombre d'images

![w:900](figures/exp_n_images_synthetic.png)

- ≤ 8 vues : échec · 12 vues : 3 images enregistrées, points imprécis **malgré 0,20 px de reprojection**
- **Erreur de reprojection faible ≠ bonne géométrie**

---

# Expériences 2 et 3 : résolution, appariement

| Réglage | Points | Temps | Mémoire |
|---|---|---|---|
| 640 px | 2 838 | 6,4 s | 281 Mo |
| 1 024 px | 4 618 | 11,7 s | 500 Mo |
| Appariement séquentiel | 944 (12/24 images) | 8,9 s | — |
| Appariement exhaustif | 4 605 (24/24 images) | 11,9 s | — |

Séquentiel : le lien entre les deux cercles de prises de vue est perdu

---

# Géométrie à deux vues : le piège planaire

![w:1000](figures/epipolar_nonplanar_pair.jpg)

- Paire dominée par le sol plan : H/F = 1,01 → pose fausse (4,4° au lieu de 30°) avec 0,15 px d'erreur
- Une mauvaise focale (1 152 au lieu de 864 px) donne 35,8° au lieu de 30°

---

# Objet réel

[À COMPLÉTER : planche-contact, nuage épars + caméras, maillage]

| Images | Acceptées | Enregistrées | Points | Reproj. | Temps |
|---|---|---|---|---|---|
| [À COMPLÉTER] | | | | | |

---

# Rendu neuronal (Nerfacto, Colab)

[À COMPLÉTER : image extraite de la vidéo de rendu ; itérations, durée, GPU ; PSNR / SSIM / LPIPS sur les vues tenues à l'écart ; export de géométrie]

<p class="note">PSNR/SSIM mesurent les images rendues, pas l'exactitude de la surface.</p>

---

# Démonstration

Application Streamlit : téléversement → contrôle → reconstruction en tâche de fond → visualiseur 3D → téléchargements → import des résultats Colab

---

# Limites et perspectives

- Pas de référence 3D pour l'objet réel ; échelle arbitraire
- MVS dense et NeRF dépendent d'un GPU distant ; installation de Nerfstudio fragile
- Objets brillants ou sans texture : échec de l'appariement
- Perspectives : MVS dense + scan de référence, SuperPoint/LightGlue, Gaussian Splatting, masques SAM, NeuS

---

# Conclusion

- Chaîne complète, reproductible et testée (26 tests)
- Exactitude mesurée sur vérité terrain ; expériences réelles
- Distinction claire : **cohérence interne ≠ exactitude géométrique ≠ qualité de rendu**

Merci — questions ?
