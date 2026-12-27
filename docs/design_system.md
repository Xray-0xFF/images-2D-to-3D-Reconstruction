# Système de design de Recon3D : « Planche de laboratoire »

Refonte de l'interface Streamlit, le 27/12/2026. Le fonctionnement n'a pas changé :
mêmes calculs, même format de fichiers (status.json), mêmes téléchargements. Seule la
présentation et l'organisation des pages ont été revues.

## 1. Le produit et ses utilisateurs

- **Usage principal** : une démonstration en direct devant un jury, sur un PC sans GPU,
  parfois pilotée depuis un téléphone. Il faut lire l'écran de loin (vidéoprojecteur) et
  comprendre en un coup d'œil où en est le calcul.
- **Usage secondaire** : le « laboratoire » de l'étudiant (lancer une reconstruction,
  suivre les calculs, comparer les résultats, importer les calculs faits sur Colab).

### Ce qui n'allait pas avant la refonte

- Français et anglais mélangés (Overview, Jobs, Results, Neural rendering…).
- Neuf pages dans une seule liste, sans hiérarchie entre la démo et les outils.
- Un bandeau sombre décoratif (anneau rouge, pastilles) en tête de page, qui prenait
  beaucoup de place sans donner d'information.
- Suivi des étapes en émojis (✅ ⏳ ⬜ ❌), rendus différemment selon le système.
- Encadrés d'information bleus par défaut, hors de la palette.
- Vue d'ensemble encore centrée sur Nerfacto, alors que le projet repose sur COLMAP,
  avec TripoSR et mon réseau en ouverture.
- Nombres au format anglais (0.51 px, 59.7 s).

## 2. Trois directions envisagées

| Direction | Idée | Pour | Contre |
|---|---|---|---|
| **A. Planche de laboratoire** (retenue) | Papier chaud, encre, un seul rouge ; titres en serif, mesures en mono ; filets fins au lieu de cartes, légendes « Fig. » | Identique à la présentation de soutenance, donc une seule identité ; très lisible au vidéoprojecteur ; ton scientifique adapté (on montre des mesures) | Une serif est moins habituelle dans un outil : réservée aux titres et aux chiffres clés |
| B. Instrument sombre | Interface sombre type logiciel 3D | Met en valeur les nuages de points | Contraste faible au vidéoprojecteur dans une salle éclairée ; ressemble à beaucoup de tableaux de bord sombres |
| C. Utilitaire suisse | Blanc, grille stricte, sans-serif seule, noir et rouge | Simple, dense | Neutre, rien ne relie l'appli à la soutenance |

La direction A gagne, parce que l'appli et les diapositives sont montrées à la suite devant
le même jury.

## 3. Jetons

Ils sont définis dans `.streamlit/config.toml`, pour les composants Streamlit, et dans
`ui_theme.py`, pour les composants maison.

**Couleurs**

| Rôle | Valeur | Usage |
|---|---|---|
| Encre | `#1D1F1A` | texte, filets forts, barre latérale |
| Papier | `#F3EEE4` | fond |
| Surface | `#FBF8F2` | zones à remplir, panneau téléphone |
| Creux | `#E9E2D4` | champs, en-têtes de tableau, code |
| Filet | `#D6CDBC` | séparateurs |
| Discret | `#6B675C` | étiquettes, légendes |
| Rouge | `#B42A1F` (survol `#8E2018`) | action principale, sélection, mot accentué du titre |
| Succès | `#4E6B2C` | étape terminée, bibliothèque disponible |
| Avertissement | `#A0611A` | avertissements |
| En cours / info | `#3F5A6B` | calcul en cours, information |

**Règle d'état** (Carbon) : un état n'est jamais indiqué par la couleur seule. Il y a
toujours un symbole et un mot : ✓ Terminé, ✕ Échec, cercle qui tourne + « Étape 3 sur 5 ».

**Typographie** : les polices sont embarquées dans `static/fonts` (licence OFL), donc
l'appli marche sans Internet.

- Titres : Fraunces 500. Titre de page 2,3 rem (1,7 rem sur mobile) ; un mot en italique
  rouge, comme dans les diapositives.
- Texte : DM Sans 400/600, 15 px, lignes de 70 caractères au plus.
- Étiquettes, chiffres, adresses, journal : JetBrains Mono, majuscules espacées pour les
  étiquettes.

**Espacements** (base 4/8, comme Atlassian) : 4, 8, 12, 16, 24, 32, 48 px.
- 4 à 8 px à l'intérieur d'un composant ;
- 12 à 24 px entre éléments ;
- 32 à 48 px entre sections.

**Formes** : rayon 4 px partout. Pas d'ombres, sauf le contour de focus. Filets de 1 px
au lieu de cartes.

**Mise en page** : contenu limité à 1200 px. En dessous de 640 px, les colonnes passent
les unes sous les autres, et les chiffres clés se rangent par deux.

**Mouvement** : seulement le cercle de l'étape en cours, qui tourne en 1,6 s. Il
s'arrête si le système demande moins d'animations (`prefers-reduced-motion`).

## 4. Composants (`ui_theme.py`)

| Composant | Rôle |
|---|---|
| `page_header(run, titre, lead, facts)` | Ligne de section + titre + une phrase + faits utiles pour décider (entrée, méthode, durée) |
| `step(n, titre, aide)` | Étape numérotée d'un formulaire (01, 02, 03) |
| `stage_list(étapes)` | Suivi d'un calcul : symbole, libellé, durée, et « Étape n sur N » (NN/g) |
| `badge(état)` / `state_label(état)` | État court avec symbole, dans le texte ou dans les tableaux |
| `empty_state(titre, texte, page, lien)` | Dit pourquoi la zone est vide, à quoi elle sert, et donne un lien direct pour la remplir (NN/g) |
| `phone_panel(urls, aide)` | Adresse à ouvrir sur le téléphone + QR code (segno), pour la démo |
| `fr_num`, `fr_warning` | Nombres à la française ; traduction des messages du contrôle qualité |

## 5. Navigation

`st.navigation` avec des pages qui ont chacune leur adresse (`/demo`, `/une-image`,
`/calculs`…), regroupées en quatre blocs :

- **Démonstration** : Démo en direct, Une image → 3D
- **Laboratoire** : Nouvelle reconstruction, Calculs, Résultats, Expériences
- **Réseaux** : Mon réseau de neurones, Nerfstudio (Colab)
- **Projet** : Vue d'ensemble

Le QR code de la page « Une image → 3D » ouvre directement `/une-image` sur le téléphone.

## 6. Références consultées

Pages réellement ouvertes et lues pendant la refonte :

- NN/g, *Progress Indicators* : au-delà d'environ 10 s, montrer l'avancement ; afficher
  « étape n sur N » quand la durée de chaque étape est inconnue. D'où `stage_list` et la
  barre de progression de la démo.
- NN/g, *Empty States* : dire l'état, expliquer, donner un chemin direct. D'où
  `empty_state` avec un lien de page.
- Carbon Design System, *Status indicators* : au moins deux indices parmi couleur, forme
  et symbole ; contraste 3:1 ; vert pour le succès, bleu pour la progression.
- Laws of UX, *Goal-Gradient Effect* : montrer clairement la progression vers la fin.
- Atlassian Design System, *Spacing* : échelle 4/8 px et usages par taille.
- Awwwards, collection *Data visualization* : seule la liste des sites était lisible sans
  navigateur. Aucun visuel n'a été examiné, donc aucune décision n'en vient.

Pas consultées, parce qu'elles demandent un compte, un navigateur avec JavaScript ou
qu'elles bloquent la lecture automatique : Dribbble, Behance, Mobbin, Pageflows,
Refero, Savee, Pinterest, Godly, Land-book et les autres galeries de la liste. Elles n'ont
pas servi.

## 7. Limites connues

- Le bouton de dépôt de fichier affiche « Upload » et « 500MB per file ». Ce texte vient
  de Streamlit, qui n'est pas traduit.
- La barre latérale n'a pas de version repliée personnalisée : sur téléphone, on
  l'ouvre avec le bouton » de Streamlit.
- Les messages du journal de calcul (`log.txt`) restent en anglais, parce qu'ils viennent
  du code de calcul (utilisé aussi en ligne de commande).
