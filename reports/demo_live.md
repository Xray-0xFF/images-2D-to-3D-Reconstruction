# Démonstration en direct — guide complet

Ce guide sert à préparer et à réaliser seul la démonstration de vendredi.
Lisez-le en entier une fois, puis faites la **répétition générale** (§4) jeudi.

---

## 1. Ce que « temps réel » veut dire pour ce projet

| Exigence du professeur | Comment le projet y répond |
|---|---|
| Une **nouvelle entrée** fournie pendant la séance | Le professeur choisit un objet dans la salle. Vous le filmez 15 à 25 s avec votre téléphone, en tournant autour. |
| Le système **traite** cette entrée | La vidéo est envoyée à l'application (depuis le téléphone par le Wi-Fi local, ou par câble). Le calcul démarre sur votre ordinateur, sans Internet. |
| Le résultat est **affiché clairement** | Nombre de caméras retrouvées, nombre de points 3D, erreur de reprojection, nuage 3D que l'on peut faire tourner, maillage, fichiers téléchargeables. |
| Le fonctionnement est **observable** | Chaque étape s'affiche pendant le calcul, avec sa durée, les images extraites, les points SIFT, les correspondances et le journal du calcul. |
| Rien n'est **simulé** | Chaque affichage lit les fichiers produits par le calcul en cours. Le tableau « Essais de la séance » garde une trace de chaque essai. |

### Pourquoi il n'y a pas de « modèle entraîné » à charger

La partie qui tourne en direct est la reconstruction géométrique (COLMAP). C'est un **algorithme d'optimisation**, pas un réseau de neurones : il n'a besoin d'aucun entraînement préalable. Chaque nouvelle vidéo est traitée directement.

La partie neuronale (Nerfacto) est différente. Un NeRF **n'est pas un modèle qui prédit** : son entraînement *est* la reconstruction d'**une** scène. Pour un nouvel objet, il faut un nouvel entraînement, de plusieurs minutes à plusieurs dizaines de minutes sur un GPU. On ne peut donc pas « charger un modèle entraîné et prédire » un nouvel objet. Ce serait une erreur de le présenter ainsi. Pendant la démonstration :

- la reconstruction COLMAP est faite **en direct** sur l'objet du professeur ;
- si l'entraînement Colab sur votre mug a réussi avant vendredi, montrez-le dans la page « Neural rendering (Colab) » en disant clairement : *« ce résultat a été entraîné avant la séance, sur GPU, pour la scène du mug ; on ne peut pas l'entraîner ici en 2 minutes »* ;
- en bonus seulement, si Internet et Colab fonctionnent : lancez un entraînement court (2 000 itérations) sur la vidéo du jour pendant que vous présentez la suite (§7).

---

## 2. Ce qui a été testé et ce qui reste à vérifier

| Fonction | État |
|---|---|
| Envoi d'une vidéo dans l'application, extraction des images nettes, reconstruction, affichage | ✅ testé dans un vrai navigateur (vidéo de synthèse 1280×720) |
| Vidéo 1080p de 20 s, et vidéo verticale (téléphone tenu droit) | ✅ testé : décodage et rotation corrects |
| Envoi de photos, essais successifs, tableau des essais, essai en échec | ✅ testé |
| Affichage sur un écran de téléphone (390 px de large) | ✅ testé dans un navigateur mobile simulé |
| Script de démarrage `demo.sh` | ✅ testé |
| 41 tests automatiques | ✅ tous passent |
| **Votre vraie vidéo de téléphone** (codec, durée de calcul sur **votre** portable) | ⚠️ à vérifier jeudi (§4) |
| **Connexion téléphone → ordinateur** sur le réseau de la salle | ⚠️ à vérifier sur place ou avec le partage de connexion (§8) |
| Entraînement Nerfacto sur Colab avec les nouveaux réglages mémoire | ⚠️ non testé (pas de GPU ici) |

Temps mesurés pendant le développement, sur une machine cloud à 2 cœurs CPU sans GPU, avec une vidéo de synthèse : 30 images, mode Rapide, environ **16 à 18 s** au total, dont environ 85 % pour COLMAP. **Votre portable et un vrai objet donneront d'autres temps.** Sur votre mug, 24 images en mode « exhaustif » à pleine résolution prenaient 63 s, et 66 images en séquentiel 137 s. Mesurez à la répétition.

---

## 3. Installation et démarrage

### Mettre à jour le projet (sans perdre vos données)

```bash
cd ~/Pictures
unzip -o ~/Downloads/3d-reconstruction-project.zip
cd 3d-reconstruction-project
source .venv/bin/activate
pip install -r requirements.txt        # rien de nouveau à installer normalement
python -m pytest -q                    # attendu : 41 passed
chmod +x demo.sh
```

### Démarrer pour la démonstration

```bash
cd ~/Pictures/3d-reconstruction-project
./demo.sh
```

Le terminal affiche deux adresses :
- **Ordinateur** : `http://localhost:8501`, à ouvrir dans Firefox sur le portable (vidéoprojecteur) ;
- **Téléphone (même Wi-Fi)** : `http://192.168.x.x:8501`, à ouvrir dans le navigateur du téléphone.

La page **« Démo en direct »** s'ouvre en premier.

---

## 4. Répétition générale (jeudi, 30 minutes) — indispensable

1. Lancez `./demo.sh`.
2. Filmez **un objet que vous n'avez jamais utilisé** (une boîte de céréales, une chaussure) pendant 20 s.
3. Sur le téléphone, ouvrez l'adresse affichée, puis envoyez la vidéo : Vidéo → Upload → choisir la vidéo.
4. Sur l'ordinateur, actualisez la page si besoin. Le calcul apparaît dans « Essais de la séance ». Ou bien lancez-le depuis le téléphone : le bouton « Lancer » fonctionne aussi là.
5. **Notez les temps** affichés dans l'onglet « Étapes et temps ». Ce sont les vrais temps de votre machine, à citer à l'oral.
6. Refaites l'essai en mode « Qualité » pour connaître la différence.
7. Faites un essai volontairement raté (un verre transparent, ou une vidéo de 3 s).
8. Copiez **2 ou 3 vidéos réussies** dans `~/demo_backup/` : ce sont vos entrées de secours.

Vous pouvez aussi mesurer sans l'interface :
```bash
python -m src.reconstruction --input ~/demo_backup/boite.mp4 --name repetition \
    --matcher sequential --max-image-size 1024 --n-frames 30
```
La commande affiche la durée de chaque étape (`timings_s`).

Si le mode Rapide dépasse 2 minutes sur votre portable, utilisez **20 images** (curseur « Images extraites ») et/ou ajoutez `fast_max_image_size: 800` dans `configs/default.yaml`.

---

## 5. Scénario de la démonstration (environ 6 minutes)

| Temps | Vous faites | Vous dites |
|---|---|---|
| 0:00 | Page « Démo en direct » à l'écran | « Je vais reconstruire en 3D un objet que vous choisissez, maintenant, sur cet ordinateur sans GPU. » |
| 0:20 | Le professeur choisit un objet ; vous le posez sur une table texturée (journal, livre ouvert) | « L'objet doit être immobile, mat et texturé ; je mets un support texturé pour aider l'appariement. » |
| 0:40 | Vous filmez 20 s en tournant lentement autour, téléphone d'abord bas puis plus haut | « Je fais un tour complet, en changeant de hauteur, pour que chaque point soit vu sous plusieurs angles. » |
| 1:10 | Sur le téléphone : ouvrir l'adresse, Vidéo → Upload → choisir la vidéo | « La vidéo est envoyée par le réseau local, pas par Internet. » |
| 1:40 | Sur l'ordinateur : nom de l'objet, mode **Rapide**, cliquer **▶ Lancer la reconstruction** | — |
| 1:45 | Les étapes s'allument une par une | Expliquer chaque étape au moment où elle apparaît (§9) |
| ~3:00 | Résultat : métriques et nuage 3D | Faire tourner le nuage ; montrer les caméras rouges qui forment le trajet du téléphone |
| 3:30 | Onglet « Étapes et temps » | « COLMAP prend la plus grande partie du temps : extraction, appariement, ajustement de faisceaux. » |
| 4:00 | Onglet « Maillage », puis « Téléchargements » | « Le maillage vient d'un nuage épars : forme globale, avec des trous. » |
| 4:30 | **🔁 Nouvel essai** avec un 2e objet, ou un objet difficile | « Le système traite n'importe quelle nouvelle entrée ; voyons un cas limite. » |
| 6:00 | Tableau « Essais de la séance » | Comparer les essais : caméras retrouvées, points, temps |
| 6:30 | Page **« Mon réseau de neurones »** (modèle entraîné sur Colab avant la séance) | « Voici mon propre réseau, entraîné sur GPU. Je le charge et je lui demande des vues nouvelles en direct » : bougez le curseur d'angle, montrez le temps de calcul, puis l'onglet « Comparaison avec la réalité » (PSNR sur une photo jamais vue). Voir `reports/mon_reseau.md`. |

---

## 6. Exemples d'entrées à tester en direct

Je ne peux pas prédire les chiffres pour un objet donné. Voici seulement ce qu'il faut regarder.

| Entrée | Ce qui devrait se passer | Ce qu'il faut regarder |
|---|---|---|
| **Votre mug** (déjà réussi : 66/66 images, 28 745 points) | Reconstruction réussie | Le nuage a la forme du mug ; les caméras forment un cercle |
| **Boîte imprimée** (céréales, médicament, jeu) | Bonne candidate : très texturée | Les arêtes droites de la boîte sont visibles dans le nuage |
| **Chaussure / sac / livre ouvert** | Bonne candidate | — |
| **Plante en pot** | Possible ; les feuilles fines donnent un nuage bruité | Bon sujet pour parler des limites |
| **Objet uni et brillant** (bouteille en métal, verre, mug blanc uni) | Probablement peu de points, ou échec | Montrer l'échec et l'expliquer : pas de texture, reflets qui changent avec le point de vue |
| **Vidéo de 3 s / trop rapide** | Peu de caméras retrouvées, ou échec | Recouvrement insuffisant entre les vues |
| **15 à 30 photos** au lieu d'une vidéo | Réussite si les photos se recouvrent | Le système accepte les deux types d'entrée |

---

## 7. Bonus facultatif : entraînement neuronal pendant la séance

Seulement si Internet et Colab fonctionnent, et sans compter dessus.

1. Avant la séance, ouvrez `notebooks/training.ipynb` dans Colab (GPU T4) et exécutez les cellules 1 et 2 (installation, environ 5 à 10 min).
2. Après l'essai en direct : onglet « Téléchargements » → **Données pour Colab (zip)**.
3. Dans Colab : cellule 3 (envoyer ce zip), puis cellule 4 avec `ITERS = 2000`.
4. Continuez la présentation. À la fin, montrez la courbe de perte ou la vidéo rendue si l'entraînement est terminé.

Les réglages mémoire ont été corrigés après l'échec de lundi (arrêt au bout de 4 min avec 14,5 Go de mémoire GPU) : 2 048 rayons par lot, rendu d'évaluation par morceaux, résolution divisée par 4. **Non testé.**

---

## 7 bis. Version GPU (Colab ou Kaggle) — plus rapide, si Internet fonctionne

Notebook : **`notebooks/demo_gpu_colab.ipynb`**. Il lance le **même pipeline** sur une machine avec GPU, directement dans le notebook. COLMAP calcule les points SIFT et l'appariement sur le GPU (`pycolmap-cuda12`), et le **nuage dense (MVS)** devient possible.

**Pourquoi dans le notebook et pas dans l'application web ?** Sur Colab gratuit, la FAQ interdit de passer par une interface web externe au lieu du notebook ; la session pourrait être coupée sans prévenir. La démo GPU se fait donc dans les cellules du notebook.

**Avant la présentation (10 min avant)**
1. colab.research.google.com → Fichier → Importer un notebook → `notebooks/demo_gpu_colab.ipynb`.
2. Exécution → Modifier le type d'exécution → **GPU T4**.
3. Exécutez les cellules **1 à 4**. La cellule 2 demande `3d-reconstruction-project.zip` (le même zip que sur votre PC). La cellule 3 doit afficher `colmap_cuda: True`. La cellule 4 fait un auto-test sur une vidéo de synthèse.

**Pendant la démo (pour chaque objet)**
1. Filmez l'objet avec le téléphone.
2. Envoyez la vidéo :
   - soit avec l'appli **Google Drive** du téléphone, dans le dossier `3d_demo/` (créé à l'avance), puis `SOURCE = "drive"` en cellule 5 ;
   - soit en copiant la vidéo sur le PC, puis `SOURCE = "upload"` → bouton « Choisir des fichiers ».
3. Cellules **5 → 6 → 7** : entrée, calcul avec les étapes affichées en direct, puis résultats (images SIFT, correspondances, nuage 3D que l'on fait tourner, maillage).
4. Cellule **8** (GPU uniquement) : nuage dense.
5. Cellule **9** : télécharger le résultat. Sur le PC : `unzip ~/Downloads/<nom>.zip -d outputs/jobs/` pour le revoir dans l'application locale.

**Ce qui est testé :** le notebook entier s'exécute sans erreur (sur CPU, pendant le développement). **Non testé :** l'installation de `pycolmap-cuda12` sur Colab, le gain de vitesse réel et le MVS dense, faute de GPU. Mesurez-les à la répétition. Le gain attendu porte sur l'extraction et l'appariement (les étapes les plus longues sur votre PC). L'envoi de la vidéo vers Colab ajoute du temps selon la connexion.

**Règle de sécurité :** gardez toujours l'application locale (`./demo.sh`) prête. Si Colab n'a pas de GPU disponible, si Internet tombe ou si l'installation échoue, faites la démo en local.

**Kaggle (alternative) :** importez le notebook, activez *GPU* et *Internet* (compte vérifié par téléphone), et ajoutez `3d-reconstruction-project.zip` comme *Dataset*. Pour l'entrée, ajoutez la vidéo comme *Dataset*, puis `SOURCE = "path"` et `INPUT_PATH = "/kaggle/input/.../video.mp4"`.

---

## 8. Erreurs probables et solutions

| Problème | Solution |
|---|---|
| Le téléphone n'ouvre pas `http://192.168.x.x:8501` | Le Wi-Fi de l'école isole souvent les appareils. Activez le **partage de connexion** du téléphone, connectez-y le portable, relancez `./demo.sh` et utilisez la nouvelle adresse affichée. Pas besoin de données mobiles : le trafic reste local. |
| Toujours inaccessible | Pare-feu : `sudo ufw allow 8501/tcp` (si `ufw` est installé). Sinon, câble USB (§10, plan B). |
| « Cannot open video » | Codec non lu (HEVC sur iPhone) : Réglages → Appareil photo → Formats → **Le plus compatible**. Ou filmez en 1080p. |
| L'envoi de la vidéo est long | Filmez en **1080p 30 i/s** et non en 4K ; 20 s suffisent. |
| Taille maximale dépassée | Limite de 500 Mo (`.streamlit/config.toml`). Filmez en 1080p. |
| Échec « aucune paire d'images » | Objet sans texture, trop rapide ou trop court : posez l'objet sur un journal et refilmez plus lentement. Présentez l'échec comme un résultat. |
| Peu de caméras retrouvées (moins de 70 %) | Refilmez plus lentement, avec un tour complet ; ou essayez le mode Qualité. |
| Calcul trop long (plusieurs minutes) | Vidéo : curseur à 20 images. Photos : curseur « Nombre maximal de photos » à 25–30. Le temps d’appariement augmente avec le carré du nombre de photos. Arrêter un calcul : `pkill -f src.reconstruction` |
| La page reste sur « Calcul en cours » | Regardez le terminal de `demo.sh`. Le message « Le processus de calcul s'est arrêté » indique une erreur, détaillée dans `outputs/jobs/<essai>/process.log`. |
| `ModuleNotFoundError` | `source .venv/bin/activate`, puis relancez `./demo.sh`. |
| Port déjà utilisé | `PORT=8502 ./demo.sh` |
| Nuage 3D lent sur le téléphone | Montrez le résultat sur l'ordinateur (vidéoprojecteur) ; le téléphone sert seulement à envoyer la vidéo. |

---

## 9. Plan B

| Si… | Alors… |
|---|---|
| **Pas d'Internet** | Rien ne change : toute la démonstration fonctionne sans Internet. Seuls Colab et le bonus §7 sont perdus. |
| **Pas de réseau entre téléphone et ordinateur** | Partage de connexion du téléphone (§8). Sinon : câble USB, copier la vidéo depuis le téléphone (Android : dossier `DCIM/Camera`), puis l'envoyer depuis l'ordinateur avec le bouton Upload. |
| **Le téléphone ne marche pas** | Le professeur peut filmer avec **son** téléphone et vous envoyer la vidéo par le partage de connexion ou par câble. Sinon : utilisez une vidéo de secours de `~/demo_backup/` (tournée jeudi) et dites-le clairement. |
| **GPU cloud / Colab indisponible** | Faites la démo avec l'application locale : elle n'a pas besoin de GPU. Montrez le notebook et expliquez la différence entraînement / reconstruction (§1). |
| **Une dépendance est cassée le jour J** | Ne lancez **pas** `pip install` vendredi. Jeudi, copiez tout le dossier du projet, `.venv` compris, sur une clé USB. Vendredi, recopiez-le à l'identique. |
| **L'ordinateur tombe en panne** | Clé USB avec le rapport, les diapositives en PDF et un **enregistrement d'écran** de la répétition (outil d'enregistrement d'écran de Kali, ou `ffmpeg -f x11grab`). |
| **La reconstruction en direct échoue** | C'est un résultat valable : expliquez la cause (texture, recouvrement), puis refaites l'essai avec un objet texturé ou une vidéo de secours. |

---

## 10. Explications orales (français simple)

**Comment le système reçoit une nouvelle entrée.**
« Je filme l'objet en tournant autour. La vidéo est envoyée à l'application par le réseau local. Le programme découpe la vidéo en intervalles de temps égaux et garde, dans chaque intervalle, l'image la plus nette. La netteté est mesurée par la variance du laplacien : une image floue a peu de variations brusques d'intensité. J'obtiens ainsi 30 images vues sous des angles différents. »

**Comment l'algorithme la traite.**
« Sur chaque image, SIFT détecte des points caractéristiques : des coins et des taches reconnaissables même si l'échelle ou l'orientation changent. On compare ces points d'une image à l'autre. On garde seulement les correspondances compatibles avec la géométrie à deux vues (contrainte épipolaire, estimée avec RANSAC). Ensuite COLMAP part d'une paire d'images, calcule leurs positions relatives, puis triangule des points 3D. Il ajoute les autres images une par une et corrige le tout par l'ajustement de faisceaux, qui minimise l'écart entre les points 3D reprojetés et les points observés dans les images. »

**Comment le résultat est obtenu et affiché.**
« Le résultat comprend la position et l'orientation de chaque caméra, en rouge, et un nuage de points 3D colorés. L'erreur de reprojection moyenne, environ 0,2 à 0,5 pixel, mesure la cohérence interne. Un maillage est ensuite construit par reconstruction de Poisson. L'application affiche tout pendant le calcul, car le calcul tourne dans un processus séparé qui écrit son état dans un fichier ; l'interface relit ce fichier chaque seconde. »

**Différence entre entraînement et prédiction en temps réel.**
« Dans un réseau de neurones classique, on entraîne une fois sur beaucoup de données, puis on prédit très vite sur de nouvelles entrées. Ici, la reconstruction géométrique n'a pas d'entraînement : c'est une optimisation refaite pour chaque objet, et c'est elle que je montre en direct. Le NeRF est un cas particulier : son entraînement *est* la reconstruction d'une seule scène. Un nouvel objet demande un nouvel entraînement sur GPU, donc ce n'est pas faisable en direct sur ce portable. Le résultat NeRF que je montre a été entraîné avant, sur Colab. Les méthodes qui prédisent la 3D d'un nouvel objet sans réentraînement, comme DUSt3R, sont une perspective. »

**Limites et mesure du temps d'exécution.**
« Le système échoue sur les objets sans texture, brillants ou transparents, et quand les vues ne se recouvrent pas assez. L'échelle n'est pas connue : le modèle est juste à un facteur près. Le maillage issu d'un nuage épars est grossier et troué. Pour le temps, chaque étape est chronométrée avec une horloge précise (`time.perf_counter`) et affichée dans l'onglet « Étapes et temps ». La mémoire maximale est mesurée par le système d'exploitation (`ru_maxrss`). Sur cet ordinateur, l'essai a pris *[votre temps]*, dont l'essentiel dans COLMAP. »

### Questions probables
- *Pourquoi l'appariement séquentiel en mode Rapide ?* Dans une vidéo, les images voisines dans le temps sont aussi voisines dans l'espace : on évite de comparer toutes les paires. Pour des photos dans le désordre, l'application compare toutes les paires.
- *Pourquoi une erreur de reprojection faible ne prouve pas que le résultat est juste ?* Voir l'expérience avec 12 images sur la scène de synthèse : 0,20 px d'erreur, mais une géométrie fausse.
- *Comment obtenir des mesures en centimètres ?* Mettre un objet de taille connue dans la scène et mettre le modèle à l'échelle.
- *Et sur GPU ?* Le MVS dense donnerait un nuage beaucoup plus dense ; le NeRF donnerait des vues nouvelles réalistes.
