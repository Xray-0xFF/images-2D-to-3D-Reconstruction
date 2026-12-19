# Une image → 3D avec TripoSR

## L'idée en une phrase
On donne **une seule photo** d'un objet ; le réseau **TripoSR**, **déjà entraîné**
par Stability AI et Tripo AI (2024, licence MIT), **devine** la forme 3D complète,
y compris la face cachée.

## Différence avec COLMAP (à dire au jury)
| | COLMAP (partie principale) | TripoSR (ce module) |
|---|---|---|
| Entrée | plusieurs photos | **une seule** photo |
| Principe | géométrie : triangulation | réseau de neurones pré-entraîné |
| Résultat | **mesuré** | **estimé** (la face cachée est inventée) |
| Entraîné par moi ? | pas d'apprentissage | **non** : modèle existant, utilisé tel quel |
| Matériel | CPU | GPU conseillé (Colab), CPU possible mais plus lent |

## Fichiers ajoutés
- `src/single_image.py` : charge TripoSR, enlève le fond (rembg), lance le réseau,
  extrait le maillage, écrit `mesh.ply / mesh.glb / mesh.obj`, `result.json`, `status.json`.
  Remplace `torchmcubes` (souvent impossible à compiler) par le marching cubes de
  scikit-image si besoin. Importe aussi les résultats de Colab.
- `single_image_page.py` : page « Une image → 3D » de l'application (3 onglets :
  Calculer, Importer depuis Colab, Résultats).
- `notebooks/triposr_colab.ipynb` : calcul sur GPU dans Colab.
- `scripts/install_triposr.sh` + `requirements-triposr.txt` : installation sur le PC.
- `third_party/TripoSR/` : code officiel de TripoSR (licence MIT), sans les poids.
- `tests/test_single_image.py` : 7 tests (marching cubes, import zip, affichage).

## Utilisation A : Colab (recommandé, rapide)
1. Ouvrir `notebooks/triposr_colab.ipynb` dans Colab, GPU T4.
2. Lancer les cellules dans l'ordre, envoyer les photos à l'étape 4.
3. Télécharger `triposr_results.zip`.
4. Sur le PC : `./demo.sh` → page **Une image → 3D** → onglet **Importer depuis Colab**.

## Utilisation B : directement sur le PC (CPU)
```bash
bash scripts/install_triposr.sh     # une seule fois, avec Internet (~2 Go)
./demo.sh                           # page « Une image → 3D » → onglet Calculer
```
En ligne de commande :
```bash
python -m src.single_image --image photo.jpg --mc-resolution 128
```
Après l'installation, les modèles sont en cache : plus besoin d'Internet.

## Ce qui a été vérifié (et ce qui ne l'a pas été)
- Vérifié : le code de TripoSR fonctionne avec transformers 5 ; le modèle construit
  a 419 M de paramètres ; le marching cubes de remplacement donne la bonne géométrie
  (centre, taille, orientation des faces) ; export, import du zip et affichage testés.
- Mesuré avec des poids aléatoires sur une machine à 2 cœurs sans GPU : passage du
  réseau ≈ 12–14 s, extraction du maillage à 128³ ≈ 4 s. Le temps réel sur votre PC
  sera à mesurer au premier essai.
- **Non vérifié ici** : la qualité des maillages avec les vrais poids (le serveur de
  préparation n'avait pas accès à Hugging Face). Faire un essai sur Colab avant la
  soutenance.

## Limites à dire
- La face cachée est **inventée** : plausible, pas mesurée.
- Marche mieux avec **un seul objet**, entier, sur fond simple.
- Pas d'échelle réelle (taille en cm inconnue).
- Ce n'est **pas** mon réseau : c'est un modèle existant que j'intègre et compare.

## Référence
D. Tochilkin et al., *TripoSR: Fast 3D Object Reconstruction from a Single Image*,
arXiv:2403.02151, 2024. Code : https://github.com/VAST-AI-Research/TripoSR
