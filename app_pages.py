"""Pages de l'application et leur organisation dans la navigation.

app.py ne fait que configurer la page, appliquer le thème et lancer la navigation.
Chaque page est une fonction ; NAV regroupe les pages par usage :

    Démonstration   ce que l'on montre au jury (vidéo / photos, une seule photo)
    Laboratoire     reconstructions complètes, suivi des calculs, résultats, expériences
    Réseaux         mon réseau de neurones, résultats Nerfstudio calculés sur Colab
    Projet          vue d'ensemble et état de l'environnement

Les calculs longs tournent dans un processus séparé (src/reconstruction.py) : les pages
lancent un calcul puis lisent son status.json, l'interface ne se bloque jamais.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path

import streamlit as st

from src.config import load_config, resolve_path
from ui_common import download, viewer, zip_bytes
from ui_theme import badge, empty_state, fr_num, fr_warning, page_header, stage_list, state_label, step

CFG = load_config()
OUT = resolve_path(CFG["paths"]["outputs"])
INPUT = resolve_path(CFG["paths"]["input_images"])
OUT.mkdir(parents=True, exist_ok=True)
logging.basicConfig(filename=OUT / "app.log", level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("app")


# --------------------------------------------------------------------------- #
# Utilitaires
# --------------------------------------------------------------------------- #
@st.cache_data(ttl=300, show_spinner="Vérification de l'environnement…")
def env_status() -> list[tuple[str, str, bool]]:
    """(bibliothèque, version ou problème, disponible ?)."""
    rows = []
    for mod, label in (("cv2", "OpenCV"), ("pycolmap", "COLMAP (pycolmap)"),
                       ("open3d", "Open3D"), ("plotly", "Plotly"), ("torch", "PyTorch")):
        try:
            m = __import__(mod)
            rows.append((label, str(getattr(m, "__version__", "ok")), True))
        except Exception as e:  # noqa: BLE001
            rows.append((label, f"absent ({type(e).__name__})", False))
    try:
        import pycolmap
        cuda = bool(pycolmap.has_cuda)
    except Exception:  # noqa: BLE001
        cuda = False
    rows.append(("Nuage dense (COLMAP CUDA)", "disponible" if cuda else "indisponible : pas de GPU",
                 cuda))
    return rows


def jobs() -> list[dict]:
    from src.reconstruction import list_jobs
    return list_jobs()


def job_label(j: dict) -> str:
    jid = j["job_id"]
    when = f"{jid[6:8]}/{jid[4:6]} {jid[9:11]}:{jid[11:13]}" if len(jid) > 13 else ""
    return f"{j.get('name') or jid} · {when} · {state_label(j.get('state'))}"


def stage_rows(s: dict) -> list[dict]:
    """Transforme un status.json en lignes pour ui_theme.stage_list."""
    import time

    from src.reconstruction import IMAGE_STAGES, STAGE_LABELS_FR, VIDEO_STAGES
    stages = s.get("stages") or (VIDEO_STAGES if s.get("settings", {}).get("input_type") == "video"
                                 else IMAGE_STAGES)
    done, timings, current = s.get("stages_done", []), s.get("timings_s", {}), s.get("stage")
    state = s.get("state")
    rows = []
    for k in stages:
        label = STAGE_LABELS_FR.get(k, k)
        if k in done:
            rows.append({"label": label, "state": "done", "time": fmt_s(timings.get(k))})
        elif k == current and state == "failed":
            rows.append({"label": label, "state": "failed", "time": "échec"})
        elif k == current and state == "running":
            el = time.time() - s.get("stage_started", time.time())
            rows.append({"label": label, "state": "running", "time": fmt_s(el)})
        else:
            rows.append({"label": label, "state": "pending", "time": ""})
    return rows


def fmt_s(seconds: float | None) -> str:
    if seconds is None:
        return "–"
    if seconds < 60:
        return f"{fr_num(seconds)} s"
    return f"{int(seconds // 60)} min {int(seconds % 60):02d} s"


def fmt_int(n) -> str:
    return f"{n:,}".replace(",", " ") if isinstance(n, int) else ("–" if n is None else str(n))


def pick_job(candidates: list[dict], label: str = "Calcul") -> dict:
    ids = [j["job_id"] for j in candidates]
    default = ids.index(st.session_state["job"]) if st.session_state.get("job") in ids else 0
    jid = st.selectbox(label, ids, index=default,
                       format_func=lambda i: job_label(next(j for j in candidates if j["job_id"] == i)))
    st.session_state["job"] = jid
    return next(j for j in candidates if j["job_id"] == jid)


# --------------------------------------------------------------------------- #
# Projet
# --------------------------------------------------------------------------- #
def page_overview() -> None:
    page_header("Projet · Master 2 IASD · Vision par ordinateur",
                "Reconstruction 3D à partir de *plusieurs vues*",
                "Retrouver la forme 3D d'un objet et la position des caméras à partir de photos "
                "ordinaires. La méthode principale est géométrique (COLMAP) et se vérifie ; "
                "deux méthodes neuronales servent d'ouverture.",
                [("Méthode principale", "Structure-from-Motion"), ("Calcul", "CPU, sans GPU"),
                 ("Entrée", "vidéo, photos ou une photo"), ("Sortie", "nuage, caméras, maillage")])

    st.subheader("Trois façons d'obtenir la 3D")
    P = pages()
    methods = [
        ("COLMAP", "Plusieurs photos ou une vidéo",
         "Triangulation des mêmes points vus sous plusieurs angles. La forme est mesurée, "
         "et vérifiable avec la vérité terrain.", "Mesuré", P["live"], "Démo en direct"),
        ("TripoSR", "Une seule photo",
         "Réseau déjà entraîné (Stability AI et Tripo AI, 2024, MIT) : il devine aussi la face "
         "cachée. Rapide, mais le résultat est estimé.", "Estimé", P["single"], "Une image → 3D"),
        ("Mon réseau", "Images + poses COLMAP",
         "NeRF simplifié écrit dans src/tiny_nerf.py, entraîné sur Colab, puis interrogé ici "
         "pour dessiner des vues nouvelles.", "Appris", P["mynerf"], "Mon réseau de neurones"),
    ]
    cols = st.columns(3, gap="large")
    for col, (name, inp, text, kind, page, link) in zip(cols, methods):
        with col:
            st.markdown(f"<div style='border-top:1px solid #1D1F1A;padding-top:8px'>"
                        f"<span style='font-family:var(--mono);font-size:.68rem;letter-spacing:.08em;"
                        f"text-transform:uppercase;color:#6B675C'>{inp}</span>"
                        f"<h3 style='margin:.2rem 0 .4rem'>{name}</h3></div>", unsafe_allow_html=True)
            st.write(text)
            st.caption(f"Résultat : {kind.lower()}")
            st.page_link(page, label=link, icon=":material/arrow_forward:")

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("Chaîne de traitement")
        st.dataframe(
            [{"Étape": "1. Contrôle des images (flou, exposition, taille, doublons)", "Outil": "OpenCV", "Où": "ce PC"},
             {"Étape": "2. Points SIFT, appariement, vérification géométrique", "Outil": "COLMAP", "Où": "ce PC"},
             {"Étape": "3. Poses des caméras + nuage épars (ajustement de faisceaux)", "Outil": "COLMAP", "Où": "ce PC"},
             {"Étape": "4. Surface de Poisson et diagnostic du maillage", "Outil": "Open3D", "Où": "ce PC"},
             {"Étape": "5. Une photo → maillage (réseau pré-entraîné)", "Outil": "TripoSR", "Où": "ce PC ou Colab"},
             {"Étape": "6. Vues nouvelles, PSNR / SSIM", "Outil": "Mon NeRF, Nerfstudio", "Où": "Colab (GPU)"}],
            hide_index=True, width="stretch",
            column_config={"Étape": st.column_config.TextColumn(width="large"),
                           "Outil": st.column_config.TextColumn(width="small"),
                           "Où": st.column_config.TextColumn(width="small")})
        st.caption("PSNR et SSIM mesurent des images, pas la géométrie. La précision géométrique "
                   "n'est mesurée que lorsqu'une vérité terrain existe (jeu de synthèse ou pomme).")
    with right:
        st.subheader("Environnement")
        rows = env_status()
        st.markdown("".join(
            f"<div style='display:flex;justify-content:space-between;gap:12px;padding:7px 0;"
            f"border-bottom:1px solid #D6CDBC'><span>{name}<br><span style='font-family:var(--mono);"
            f"font-size:.74rem;color:#6B675C'>{ver}</span></span>"
            f"{badge('ok') if ok else badge('missing')}</div>"
            for name, ver, ok in rows), unsafe_allow_html=True)
        js = jobs()
        st.metric("Reconstructions enregistrées", len(js))


# --------------------------------------------------------------------------- #
# Laboratoire
# --------------------------------------------------------------------------- #
def page_new() -> None:
    page_header("Laboratoire · Nouvelle reconstruction", "Lancer une *reconstruction complète*",
                "Pour un jeu de photos déjà préparé, avec toutes les options. Le calcul tourne en "
                "arrière-plan : suivez-le sur la page Calculs.",
                [("Entrée", "photos, dossier ou jeu de synthèse"), ("Conseil", "20 à 40 photos"),
                 ("Durée", "≈ 1 à 2 min pour 30 photos")])

    step(1, "Images", "d'où viennent les photos")
    source = st.segmented_control("Source des images", ["Envoyer des photos", "Dossier existant",
                                                        "Jeu de synthèse (test)"],
                                  default="Envoyer des photos", required=True)
    input_dir: Path | None = None
    uploaded = []
    n_views = 24
    if source == "Envoyer des photos":
        uploaded = st.file_uploader("Photos d'un seul objet (JPEG/PNG, 20 à 40 conseillées)",
                                    type=["jpg", "jpeg", "png"], accept_multiple_files=True)
        if uploaded:
            st.caption(f"{len(uploaded)} fichiers sélectionnés")
            cols = st.columns(8)
            for i, f in enumerate(uploaded[:24]):
                cols[i % 8].image(f, width="stretch")
            if len(uploaded) > 24:
                st.caption(f"… et {len(uploaded) - 24} autres")
            if len(uploaded) < CFG["preprocessing"]["min_images"]:
                st.warning(f"Moins de {CFG['preprocessing']['min_images']} images : la "
                           "reconstruction risque d'échouer.", icon=":material/warning:")
    elif source == "Dossier existant":
        folders = sorted(p for p in INPUT.iterdir() if p.is_dir()) if INPUT.is_dir() else []
        if folders:
            choice = st.selectbox("Dossier dans data/input_images", [p.name for p in folders])
            input_dir = INPUT / choice
            n = len([p for p in input_dir.iterdir()
                     if p.suffix.lower() in (".jpg", ".jpeg", ".png")])
            st.caption(f"{n} images dans {input_dir}")
        else:
            empty_state("Aucun dossier pour l'instant",
                        f"Copiez un dossier de photos dans {INPUT}, ou choisissez « Envoyer des "
                        "photos » ci-dessus.")
    else:
        st.write("Une boîte texturée est dessinée depuis des points de vue connus. Utile pour "
                 "tester la chaîne et mesurer la précision par rapport à la géométrie exacte.")
        n_views = st.slider("Nombre de vues", 8, 48, 24, 4)

    step(2, "Réglages", "les valeurs par défaut conviennent presque toujours")
    c1, c2 = st.columns(2)
    name = c1.text_input("Nom du jeu", value="objet_v1",
                         help="Lettres, chiffres, - et _ uniquement").strip()
    matcher = c2.selectbox("Appariement", ["exhaustive", "sequential"],
                           format_func=lambda m: {"exhaustive": "Toutes les paires (< 100 images)",
                                                  "sequential": "Voisines seulement (vidéo)"}[m])
    with st.expander("Options avancées"):
        video = st.checkbox("Les images viennent d'une vidéo : garder la plus nette de chaque groupe",
                            help="La netteté est jugée par rapport aux images voisines : aucun seuil "
                                 "de flou à régler.")
        group = st.slider("Taille des groupes (images)", 2, 10, 3, disabled=not video)
        use_abs = st.checkbox("Utiliser un seuil de flou absolu",
                              help="Par défaut, une image n'est rejetée que si elle est beaucoup "
                                   "moins nette que l'image médiane du jeu.")
        blur_thr = st.number_input("Seuil de flou", 0.0, 10000.0,
                                   float(CFG["preprocessing"]["blur_threshold"]),
                                   disabled=not use_abs)

    step(3, "Lancer")
    if st.button("Lancer la reconstruction", type="primary", disabled=not name,
                 icon=":material/play_arrow:"):
        try:
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            if source == "Envoyer des photos":
                if not uploaded:
                    st.error("Ajoutez d'abord des photos.", icon=":material/error:")
                    return
                input_dir = INPUT / f"{name}_{stamp}"
                input_dir.mkdir(parents=True)
                for f in uploaded:
                    (input_dir / Path(f.name).name).write_bytes(f.getbuffer())
            elif source == "Jeu de synthèse (test)":
                from src.synthetic import make_dataset
                input_dir = INPUT / f"synthetic_{stamp}"
                make_dataset(input_dir, n_views=n_views)
            if input_dir is None:
                st.error("Choisissez un dossier d'images.", icon=":material/error:")
                return
            from src.reconstruction import start_background_job
            job_dir = start_background_job(input_dir, name, matcher,
                                           sharpest_per=group if video else None,
                                           blur_threshold=blur_thr if use_abs else None)
            st.session_state["job"] = job_dir.name
            log.info("Started job %s on %s", job_dir.name, input_dir)
            st.success(f"Calcul lancé : {job_dir.name}", icon=":material/check_circle:")
            st.page_link(pages()["jobs"], label="Suivre le calcul", icon=":material/arrow_forward:")
        except Exception as e:  # noqa: BLE001
            st.error(f"Impossible de lancer le calcul : {e}", icon=":material/error:")
            log.exception("start job")


def page_jobs() -> None:
    page_header("Laboratoire · Calculs", "Suivi des *calculs*",
                "Chaque reconstruction tourne dans son propre processus. Cette page relit son "
                "état toutes les deux secondes.")
    all_jobs = jobs()
    if not all_jobs:
        empty_state("Aucun calcul pour l'instant",
                    "Un calcul apparaît ici dès qu'une reconstruction est lancée, depuis la "
                    "démo en direct ou depuis le laboratoire.", pages()["new"],
                    "Lancer une reconstruction")
        return
    j = pick_job(all_jobs)
    job_status(j["job_id"])
    st.subheader("Tous les calculs")
    from src.reconstruction import STAGE_LABELS_FR
    st.dataframe([{"Nom": x.get("name"), "État": state_label(x.get("state")),
                   "Étape": "—" if x.get("stage") == "done"
                   else STAGE_LABELS_FR.get(x.get("stage"), x.get("stage") or "—"), "Mis à jour": (x.get("updated") or "").replace("T", " "),
                   "Erreur": x.get("error") or ""} for x in all_jobs],
                 width="stretch", hide_index=True)


@st.fragment(run_every="2s")
def job_status(jid: str) -> None:
    from src.reconstruction import jobs_root
    d = jobs_root() / jid
    try:
        s = json.loads((d / "status.json").read_text())
    except (OSError, json.JSONDecodeError):
        st.info("État pas encore lisible…", icon=":material/hourglass_empty:")
        return
    state = s.get("state", "?")
    left, right = st.columns([2, 3], gap="large")
    with left:
        st.markdown(badge(state), unsafe_allow_html=True)
        stage_list(stage_rows(s))
        if state == "failed":
            st.error(f"Échec : {s.get('error')}", icon=":material/error:")
        elif state == "done":
            st.page_link(pages()["results"], label="Voir les résultats",
                         icon=":material/arrow_forward:")
    with right:
        log_path = d / "log.txt"
        if log_path.is_file():
            lines = log_path.read_text(errors="replace").splitlines()
            st.caption("Journal (25 dernières lignes)")
            st.code("\n".join(lines[-25:]) or "(vide)", language=None)


def page_results() -> None:
    page_header("Laboratoire · Résultats", "Résultats d'une *reconstruction*",
                "Chiffres clés, nuage 3D avec les caméras, maillage, et fichiers à télécharger.")
    done = [j for j in jobs() if j.get("state") in ("done", "failed")]
    if not done:
        empty_state("Aucun calcul terminé",
                    "Les résultats apparaissent ici quand une reconstruction est finie.",
                    pages()["new"], "Lancer une reconstruction")
        return
    j = pick_job(done)
    jid = j["job_id"]
    d = Path(j["job_dir"])
    r = j.get("results", {})
    if j.get("state") == "failed":
        st.error(f"Ce calcul a échoué : {j.get('error')}", icon=":material/error:")

    pre, sfm = r.get("preprocess", {}), r.get("sfm", {})
    c = st.columns(5)
    c[0].metric("Images reçues", fmt_int(pre.get("n_input_files")))
    c[1].metric("Images acceptées", fmt_int(pre.get("n_accepted")))
    c[2].metric("Caméras retrouvées", f"{sfm.get('n_registered', '–')}"
                + (f" ({sfm['registration_ratio']:.0%})".replace('%', ' %') if "registration_ratio" in sfm else ""))
    c[3].metric("Points 3D", fmt_int(sfm.get("n_points3D")))
    err = sfm.get("mean_reprojection_error_px")
    c[4].metric("Erreur de reprojection", f"{fr_num(err, 2)} px" if isinstance(err, (int, float)) else "–")
    for w in pre.get("warnings", []):
        st.warning(fr_warning(w), icon=":material/warning:")

    tab3d, tabimg, tabm, tabdl = st.tabs(["Vue 3D", "Images d'entrée", "Mesures", "Téléchargements"])
    with tabimg:
        sheet = d / "figures" / "dataset_contact_sheet.jpg"
        if sheet.is_file():
            st.image(str(sheet), caption="Fig. — vert = acceptée, rouge = rejetée")
        else:
            st.caption("Pas de planche d'images pour ce calcul.")
    with tab3d:
        mode = st.segmented_control("Afficher", ["Nuage + caméras", "Maillage"],
                                    default="Nuage + caméras", key="res_mode", required=True)
        if mode == "Nuage + caméras":
            viewer(d / "colmap" / "sparse_points.ply", d / "colmap" / "cameras.json", key="sp")
            st.caption("Fig. — nuage épars ; chaque pyramide rouge est une caméra retrouvée. "
                       "Faites tourner la vue à la souris.")
        else:
            m = r.get("mesh", {})
            if "files" in m:
                viewer(mesh=m["files"].get("ply"), key="me")
                st.caption("Construit à partir du nuage épars : forme globale seulement. Des trous "
                           "et des zones arrondies sont normaux là où les points manquent.")
            else:
                st.info(f"Pas de maillage : {m.get('error', 'non généré')}",
                        icon=":material/info:")
    with tabm:
        if sfm:
            st.subheader("Structure-from-Motion")
            st.json({k: v for k, v in sfm.items() if not k.endswith(("_dir", "_ply", "_json"))},
                    expanded=1)
        if "mesh" in r and "mesh" in r["mesh"]:
            st.subheader("Diagnostic du maillage")
            st.json(r["mesh"]["mesh"], expanded=1)
        if "geometry" in r:
            st.subheader("Précision géométrique (par rapport à la vérité terrain)")
            st.json(r["geometry"])
    with tabdl:
        cols = st.columns(3)
        with cols[0]:
            st.caption("Structure-from-Motion")
            download("Nuage de points (PLY)", d / "colmap" / "sparse_points.ply", "d1")
            download("Poses des caméras (JSON)", d / "colmap" / "cameras.json", "d2")
            download("Mesures SfM (JSON)", d / "colmap" / "sfm_metrics.json", "d3")
        with cols[1]:
            st.caption("Maillage")
            for fmt in ("ply", "obj", "glb"):
                download(f"Maillage ({fmt.upper()})", d / "mesh" / f"mesh.{fmt}", f"m{fmt}")
        with cols[2]:
            st.caption("Archives")
            download("Données pour Colab (zip)", r.get("colab_zip"), "d4")
            st.download_button("Tout le calcul (zip)", zip_bytes(d), file_name=f"{jid}.zip",
                               width="stretch", key="d5", icon=":material/folder_zip:")
        st.caption("Pour le rendu neuronal : envoyez *Données pour Colab* dans "
                   "notebooks/training.ipynb, puis importez le résultat sur la page "
                   "Nerfstudio (Colab).")


def page_experiments() -> None:
    page_header("Laboratoire · Expériences", "Expériences *mesurées*",
                "Produites par python scripts/run_experiments.py. Chaque ligne est un vrai calcul.")
    csv_path = OUT / "metrics" / "experiments.csv"
    if not csv_path.is_file():
        empty_state("Aucune expérience enregistrée",
                    "Lancez dans un terminal : python scripts/run_experiments.py. Le tableau et "
                    "les graphiques apparaîtront ici.")
        st.code("python scripts/run_experiments.py", language="bash")
        return
    import pandas as pd
    df = pd.read_csv(csv_path)
    st.dataframe(df, width="stretch", hide_index=True)
    for f in sorted((OUT / "metrics").glob("*.png")):
        st.image(str(f), caption=f"Fig. — {f.stem}")
    st.download_button("Télécharger le CSV", csv_path.read_bytes(), file_name="experiments.csv",
                       icon=":material/download:")


# --------------------------------------------------------------------------- #
# Réseaux
# --------------------------------------------------------------------------- #
def page_nerf_colab() -> None:
    from src.nerf_training import import_results, summarize_results
    page_header("Réseaux · Nerfstudio sur Colab", "Rendu neuronal *calculé sur GPU*",
                "L'entraînement Nerfacto tourne sur Colab avec notebooks/training.ipynb. Cette "
                "page importe le nerf_results.zip produit. Rien n'est affiché qui n'ait été "
                "réellement calculé.",
                [("Entraînement", "Colab, GPU"), ("Entrée", "nerf_results.zip"),
                 ("Mesures", "PSNR, SSIM sur vues mises de côté")])
    with st.form("import"):
        c1, c2 = st.columns([1, 2])
        name = c1.text_input("Nom", value="objet_v1")
        up = c2.file_uploader("nerf_results.zip", type=["zip"])
        if st.form_submit_button("Importer", icon=":material/upload:") and up is not None:
            tmp = OUT / "tmp_upload.zip"
            tmp.write_bytes(up.getbuffer())
            try:
                import_results(tmp, name)
                st.success("Importé.", icon=":material/check_circle:")
                log.info("Imported NeRF results %s", name)
            except Exception as e:  # noqa: BLE001
                st.error(f"Import impossible : {e}", icon=":material/error:")
                log.exception("import")
            finally:
                tmp.unlink(missing_ok=True)

    root = OUT / "nerf"
    runs = sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []
    if not runs:
        empty_state("Aucun résultat importé",
                    "Après le notebook Colab, déposez nerf_results.zip dans le formulaire ci-dessus.")
        return
    run = st.selectbox("Résultat importé", [p.name for p in runs])
    s = summarize_results(root / run)
    ti, ev = s.get("train_info") or {}, s.get("eval") or {}
    c = st.columns(5)
    c[0].metric("Itérations", ti.get("iterations", "–"))
    c[1].metric("Entraînement", f"{ti['train_time_s']/60:.1f} min" if "train_time_s" in ti else "–")
    c[2].metric("Mémoire GPU max", f"{ti['peak_gpu_memory_mb']} Mo" if "peak_gpu_memory_mb" in ti else "–")
    c[3].metric("PSNR (vues test)", f"{ev['psnr']:.2f} dB" if "psnr" in ev else "–")
    c[4].metric("SSIM (vues test)", f"{ev['ssim']:.3f}" if "ssim" in ev else "–")
    if ti.get("train_exit_code") not in (None, 0):
        st.error("L'entraînement ne s'est pas terminé normalement (code "
                 f"{ti.get('train_exit_code')}) ; voir train_log.txt.", icon=":material/error:")
    for v in s["videos"]:
        st.video(v)
    if s["point_clouds"] or s["meshes"]:
        opts = s["point_clouds"] + s["meshes"]
        pick = st.selectbox("Géométrie exportée", opts, format_func=lambda p: Path(p).name)
        if pick in s["meshes"]:
            viewer(mesh=pick, key="nm")
        else:
            viewer(cloud=pick, key="nc")
        st.caption("La géométrie extraite d'un champ de radiance est approximative : de belles "
                   "images ne garantissent pas une surface exacte.")
    with st.expander("Informations brutes"):
        st.json({"train_info": ti, "eval": ev})
    st.download_button("Télécharger ce résultat (zip)", zip_bytes(root / run),
                       file_name=f"{run}_nerf.zip", icon=":material/download:")


def page_live() -> None:
    import live_demo
    live_demo.page()


def page_single_image() -> None:
    import single_image_page
    single_image_page.page()


def page_my_nerf() -> None:
    import nerf_page
    nerf_page.page()


# --------------------------------------------------------------------------- #
# Navigation
# --------------------------------------------------------------------------- #
# (groupe, clé, titre, icône, fonction, chemin d'URL)
NAV = [
    ("Démonstration", "live", "Démo en direct", ":material/videocam:", page_live, "demo"),
    ("Démonstration", "single", "Une image → 3D", ":material/photo_camera:", page_single_image, "une-image"),
    ("Laboratoire", "new", "Nouvelle reconstruction", ":material/add_box:", page_new, "nouvelle"),
    ("Laboratoire", "jobs", "Calculs", ":material/pending_actions:", page_jobs, "calculs"),
    ("Laboratoire", "results", "Résultats", ":material/view_in_ar:", page_results, "resultats"),
    ("Laboratoire", "experiments", "Expériences", ":material/monitoring:", page_experiments, "experiences"),
    ("Réseaux", "mynerf", "Mon réseau de neurones", ":material/neurology:", page_my_nerf, "mon-reseau"),
    ("Réseaux", "colab", "Nerfstudio (Colab)", ":material/cloud:", page_nerf_colab, "nerfstudio"),
    ("Projet", "overview", "Vue d'ensemble", ":material/dashboard:", page_overview, "projet"),
]
FUNCS = {key: fn for _, key, _, _, fn, _ in NAV}
_PAGES: dict[str, "st.Page"] = {}


def pages(reset: bool = False) -> dict[str, "st.Page"]:
    """Objets st.Page, pour la navigation et les liens entre pages (recréés à chaque exécution)."""
    if reset or not _PAGES:
        _PAGES.clear()
        for i, (_, key, title, icon, fn, url) in enumerate(NAV):
            _PAGES[key] = st.Page(fn, title=title, icon=icon, url_path=url, default=(i == 0))
    return _PAGES


def render(key: str) -> None:
    """Affiche une page sans la navigation (utilisé par les tests)."""
    pages()
    FUNCS[key]()
