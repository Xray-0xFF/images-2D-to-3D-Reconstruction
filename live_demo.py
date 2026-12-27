"""Page « Démo en direct » de l'application Streamlit.

Déroulement : une nouvelle entrée (vidéo ou photos, éventuellement envoyée depuis le
téléphone sur le même réseau Wi-Fi) -> lancement d'une reconstruction dans un processus
séparé -> suivi en direct de chaque étape (durée, images intermédiaires, journal)
-> résultats (métriques, nuage 3D + caméras, maillage, téléchargements).

Rien n'est simulé : chaque affichage lit les fichiers produits par le calcul en cours.
"""

from __future__ import annotations

import json
import socket
import subprocess
import time
from datetime import datetime
from pathlib import Path

import streamlit as st

from src.config import load_config, resolve_path
from src.reconstruction import (IMAGE_STAGES, STAGE_LABELS_FR, jobs_root,
                                list_jobs, process_alive, start_background_job)
from src.video import VIDEO_EXTENSIONS

CFG = load_config()
LIVE = CFG.get("live", {})
INPUT = resolve_path(CFG["paths"]["input_images"])

MODES = {
    "Rapide (démonstration)": {"matcher": "sequential",
                               "max_image_size": int(LIVE.get("fast_max_image_size", 1024)),
                               "max_features": int(LIVE.get("fast_max_features", 4096))},
    "Qualité (plus lent)": {"matcher": "exhaustive",
                            "max_image_size": int(LIVE.get("quality_max_image_size", 1600)),
                            "max_features": 8192},
}


# --------------------------------------------------------------------------- #
# Utilitaires
# --------------------------------------------------------------------------- #
def lan_addresses() -> list[str]:
    """Adresses IPv4 locales de l'ordinateur (pour ouvrir l'appli depuis le téléphone)."""
    ips: list[str] = []
    try:
        out = subprocess.run(["hostname", "-I"], capture_output=True, text=True, timeout=3).stdout
        ips = [ip for ip in out.split() if "." in ip]
    except (OSError, subprocess.SubprocessError):
        pass
    if not ips:
        try:
            ips = [socket.gethostbyname(socket.gethostname())]
        except OSError:
            pass
    return [ip for ip in ips if not ip.startswith(("127.", "172.17."))]


def read_status(job_id: str) -> dict:
    try:
        return json.loads((jobs_root() / job_id / "status.json").read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def fmt_s(seconds: float | None) -> str:
    if seconds is None:
        return "–"
    from ui_theme import fr_num
    if seconds < 60:
        return f"{fr_num(seconds)} s"
    return f"{int(seconds // 60)} min {int(seconds % 60):02d} s"


def evenly_spaced(files: list, k: int) -> list:
    """Keep k files spread evenly over the list sorted by name (= capture order)."""
    files = sorted(files, key=lambda f: f.name)
    if len(files) <= k:
        return files
    idx = sorted({round(i * (len(files) - 1) / (k - 1)) for i in range(k)})
    return [files[i] for i in idx]


def save_upload(files: list, kind: str, name: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    folder = INPUT / f"live_{stamp}_{name}"
    folder.mkdir(parents=True, exist_ok=True)
    for f in files:
        (folder / Path(f.name).name).write_bytes(f.getbuffer())
    return folder / Path(files[0].name).name if kind == "video" else folder


# --------------------------------------------------------------------------- #
# Panneau de suivi en direct
# --------------------------------------------------------------------------- #
def stage_table(st_: dict) -> None:
    """Liste des étapes : forme + icône + texte + durée, et « Étape n sur N »."""
    from app_pages import stage_rows
    from ui_theme import stage_list
    stage_list(stage_rows(st_))


def intermediate_outputs(job_dir: Path, st_: dict) -> None:
    r = st_.get("results", {})
    fig = job_dir / "figures"
    if "frames" in r:
        v = r["frames"]["video"]
        st.caption(f"Vidéo : {v['width']}×{v['height']}, {v['fps']:.0f} images/s, "
                   f"{v['duration_s']:.1f} s → {r['frames']['n_extracted']} images nettes extraites")
    if (fig / "dataset_contact_sheet.jpg").is_file():
        pre = r.get("preprocess", {})
        st.image(str(fig / "dataset_contact_sheet.jpg"),
                 caption=f"Images utilisées : {pre.get('n_accepted', '?')}/"
                         f"{pre.get('n_input_files', '?')} (vert = acceptée, rouge = rejetée)")
    fd = r.get("features_demo", {})
    if (fig / "keypoints.jpg").is_file() and "keypoints_img1" in fd:
        c1, c2 = st.columns(2)
        c1.image(str(fig / "keypoints.jpg"),
                 caption=f"{fd['keypoints_img1']} points SIFT détectés sur la 1re image")
        if (fig / "matches_sift.jpg").is_file():
            c2.image(str(fig / "matches_sift.jpg"),
                     caption=f"{fd['ratio_matches']} correspondances, dont {fd['f_inliers']} "
                             "cohérentes avec la géométrie épipolaire (RANSAC)")


def live_panel(job_id: str) -> None:
    """Rafraîchi chaque seconde tant que le calcul tourne."""
    job_dir = jobs_root() / job_id
    s = read_status(job_id)
    state = s.get("state", "queued")
    if state in ("queued", "running") and s.get("pid") and not process_alive(s["pid"]):
        time.sleep(1.0)                    # laisser au processus le temps d'écrire l'état final
        s = read_status(job_id)
        state = s.get("state", state)
        if state in ("queued", "running"):
            st.error("Le processus de calcul s'est arrêté sans terminer. "
                     f"Voir {job_dir / 'process.log'}.")
            return
    if state in ("done", "failed"):
        st.rerun()                         # rechargement complet : affichage des résultats
    elapsed = time.time() - s.get("started_ts", time.time())
    stages = s.get("stages") or IMAGE_STAGES
    n_done = len(s.get("stages_done", []))
    st.progress(min(n_done / max(len(stages), 1), 1.0),
                text=f"Calcul en cours sur ce PC · {fmt_s(elapsed)} écoulées")
    left, right = st.columns([2, 3], gap="large")
    with left:
        stage_table(s)
        log = job_dir / "log.txt"
        if log.is_file():
            lines = [ln for ln in log.read_text(errors="replace").splitlines()
                     if "Traceback" not in ln][-8:]
            st.caption("Journal")
            st.code("\n".join(lines), language=None)
    with right:
        intermediate_outputs(job_dir, s)


# --------------------------------------------------------------------------- #
# Résultats
# --------------------------------------------------------------------------- #
def show_results(job_id: str, key: str = "r") -> None:
    from ui_common import download, viewer
    job_dir = jobs_root() / job_id
    s = read_status(job_id)
    r = s.get("results", {})
    if s.get("state") == "failed":
        err = str(s.get("error"))
        if "could not initialise" in err:
            err = ("COLMAP n'a trouvé aucune paire d'images assez bien appariée pour démarrer "
                   "la reconstruction.")
        elif "Fewer than 3 usable images" in err:
            err = "Moins de 3 images utilisables après le contrôle qualité."
        elif "Need at least 3 images" in err:
            err = "Il faut au moins 3 images."
        st.error(f"Échec : {err}", icon=":material/error:")
        st.markdown("**Causes probables :** trop peu de recouvrement entre les vues, objet "
                    "sans texture ou brillant, vidéo trop courte ou trop floue, ou images de "
                    "masques (silhouettes) au lieu des photos en couleur. "
                    "C'est aussi un résultat : il montre les limites de la méthode.")
        stage_table(s)
        with st.expander("Journal complet"):
            log = job_dir / "log.txt"
            st.code(log.read_text(errors="replace") if log.is_file() else "(vide)", language=None)
        return

    sfm, pre = r.get("sfm", {}), r.get("preprocess", {})
    st.success(f"Reconstruction terminée en {fmt_s(r.get('total_time_s'))}",
               icon=":material/check_circle:")
    c = st.columns(5)
    c[0].metric("Images utilisées", pre.get("n_accepted", "–"))
    c[1].metric("Caméras retrouvées",
                f"{sfm.get('n_registered', '–')}/{pre.get('n_accepted', '–')}")
    c[2].metric("Points 3D", f"{sfm.get('n_points3D', 0):,}".replace(",", " "))
    from ui_theme import fr_num, fr_warning
    c[3].metric("Erreur de reprojection", f"{fr_num(sfm.get('mean_reprojection_error_px', 0), 2)} px")
    c[4].metric("Temps total", fmt_s(r.get("total_time_s")))
    for w in pre.get("warnings", []):
        st.warning(fr_warning(w), icon=":material/warning:")

    t3d, tsteps, tdl = st.tabs(["Résultat 3D", "Étapes et temps", "Téléchargements"])
    with t3d:
        what = st.segmented_control("Afficher", ["Nuage de points + caméras", "Maillage"],
                                    default="Nuage de points + caméras",
                                    key=f"{key}_what", required=True)
        if what.startswith("Nuage"):
            viewer(job_dir / "colmap" / "sparse_points.ply", job_dir / "colmap" / "cameras.json",
                   key=f"{key}_cloud")
            st.caption("Fig. — chaque pyramide rouge est une caméra retrouvée (une par image). "
                       "Faites tourner la vue avec la souris ou le doigt.")
        else:
            m = r.get("mesh", {})
            if "files" in m:
                viewer(mesh=m["files"].get("ply"), key=f"{key}_mesh")
                st.caption(f"{m['mesh'].get('triangles', 0)} triangles, construit à partir du "
                           "nuage épars : forme globale seulement, trous possibles.")
            else:
                st.info(f"Pas de maillage : {m.get('error', 'non généré')}",
                        icon=":material/info:")
    with tsteps:
        timings = s.get("timings_s", {})
        if timings:
            total = sum(timings.values()) or 1.0
            order = [k for k in (s.get("stages") or list(timings)) if k in timings]
            st.dataframe(
                [{"Étape": STAGE_LABELS_FR.get(k, k), "Durée (s)": round(timings[k], 2),
                  "Part du temps": timings[k] / total} for k in order],
                hide_index=True, width="stretch",
                column_config={"Part du temps": st.column_config.ProgressColumn(
                    "Part du temps", format="percent", min_value=0.0, max_value=1.0)})
            sub = sfm.get("timings_s", {})
            if sub:
                st.caption("Dans COLMAP : extraction des points "
                           f"{fmt_s(sub.get('features'))}, appariement {fmt_s(sub.get('matching'))}, "
                           f"reconstruction incrémentale {fmt_s(sub.get('mapping'))}.")
        intermediate_outputs(job_dir, s)
        with st.expander("Réglages utilisés"):
            st.json(s.get("settings", {}))
    with tdl:
        c = st.columns(3)
        with c[0]:
            st.caption("Structure-from-Motion")
            download("Nuage de points (PLY)", job_dir / "colmap" / "sparse_points.ply", f"{key}d1")
            download("Poses des caméras (JSON)", job_dir / "colmap" / "cameras.json", f"{key}d2")
        with c[1]:
            st.caption("Maillage")
            download("Maillage (GLB)", job_dir / "mesh" / "mesh.glb", f"{key}d3")
            download("Maillage (PLY)", job_dir / "mesh" / "mesh.ply", f"{key}d4")
        with c[2]:
            st.caption("Archive")
            download("Données pour Colab (zip)", r.get("colab_zip"), f"{key}d5")


def history() -> None:
    runs = [j for j in list_jobs() if "live_" in str(j.get("input_dir", ""))]
    if not runs:
        return
    from ui_theme import state_label
    st.subheader("Essais de la séance")
    rows = []
    for j in runs:
        r = j.get("results", {})
        rows.append({"Heure": f"{j['job_id'][9:11]}:{j['job_id'][11:13]}",
                     "Objet": j.get("name"),
                     "Entrée": {"video": "vidéo", "images": "photos"}.get(
                         j.get("settings", {}).get("input_type"), "–"),
                     "État": state_label(j.get("state")),
                     "Images": r.get("preprocess", {}).get("n_accepted"),
                     "Caméras": r.get("sfm", {}).get("n_registered"),
                     "Points 3D": r.get("sfm", {}).get("n_points3D"),
                     "Temps (s)": r.get("total_time_s")})
    rows = [{k: ("–" if v is None else v) for k, v in r.items()} for r in rows]
    st.dataframe(rows, hide_index=True, width="stretch")
    finished = [j["job_id"] for j in runs if j.get("state") in ("done", "failed")]
    if finished:
        pick = st.selectbox("Revoir un essai", finished,
                            format_func=lambda jid: f"{read_status(jid).get('name')} — {jid[:15]}")
        if st.toggle("Afficher cet essai", key="hist_show"):
            show_results(pick, key="hist")


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #
def page() -> None:
    from ui_theme import page_header, phone_panel, step
    page_header("Démonstration · plusieurs vues", "Reconstruction 3D *d'un objet, en direct*",
                "Filmez l'objet en tournant autour, ou envoyez des photos. COLMAP retrouve la "
                "position de chaque caméra et mesure la forme 3D, ici, sur ce PC.",
                [("Entrée", "vidéo 10–15 s ou ≥ 15 photos"), ("Méthode", "SIFT · RANSAC · COLMAP"),
                 ("Calcul", "ce PC, sans GPU"), ("Durée", "≈ 1 à 2 min")])
    port = st.get_option("server.port") or 8501
    phone_panel([f"http://{ip}:{port}" for ip in lan_addresses()],
                "Scannez le code, puis filmez l'objet avec le téléphone : la vidéo arrive ici.")

    ss = st.session_state
    ss.setdefault("live_run", 0)
    job = ss.get("live_job")

    if job:
        s = read_status(job)
        if s.get("state") in ("queued", "running"):
            st.fragment(live_panel, run_every=1.0)(job)
        else:
            show_results(job)
            if st.button("Nouvel essai avec une autre entrée", type="primary",
                         icon=":material/restart_alt:"):
                ss.pop("live_job", None)
                ss["live_run"] += 1
                st.rerun()
        history()
        return

    step(1, "Nouvelle entrée", "vidéo conseillée : plus rapide à capturer")
    kind = st.segmented_control("Type d'entrée", ["Vidéo (recommandé)", "Photos"],
                                default="Vidéo (recommandé)", required=True)
    if kind.startswith("Vidéo"):
        files = st.file_uploader("Vidéo de l'objet (10 à 30 s, en tournant autour)",
                                 type=[e.strip(".") for e in VIDEO_EXTENSIONS],
                                 key=f"vid_{ss['live_run']}")
        files = [files] if files else []
        if files:
            st.video(files[0])
            mb = files[0].size / 1e6
            st.caption(f"{files[0].name} — {mb:.1f} Mo")
    else:
        files = st.file_uploader("Photos de l'objet (au moins 15, JPEG/PNG)",
                                 type=["jpg", "jpeg", "png"], accept_multiple_files=True,
                                 key=f"img_{ss['live_run']}") or []
        if files:
            cols = st.columns(8)
            for i, f in enumerate(files[:16]):
                cols[i % 8].image(f, width="stretch")
            if len(files) < 15:
                st.warning("Moins de 15 photos : la reconstruction risque d'échouer.",
                           icon=":material/warning:")

    step(2, "Réglages", "le mode Rapide suffit pour la démo")
    c1, c2, c3 = st.columns(3, gap="medium")
    name = c1.text_input("Nom de l'objet", value=f"objet_{datetime.now():%H%M}").strip() or "objet"
    mode = c2.segmented_control("Mode", list(MODES), default=list(MODES)[0], required=True, help="Rapide : images de 1024 px ; pour une vidéo, "
                    "chaque image n'est comparée qu'à ses voisines (ordre de la vidéo). "
                    "Qualité : 1600 px, toutes les paires d'images sont comparées.")
    if kind.startswith("Vidéo"):
        n_frames = c3.slider("Images extraites de la vidéo", 15, 60,
                             int(LIVE.get("n_frames", 30)), 5)
        max_photos = None
    else:
        n_frames = None
        max_photos = c3.slider("Nombre maximal de photos utilisées", 15, 100,
                               int(LIVE.get("max_photos", 40)), 5,
                               help="Toutes les paires de photos sont comparées : le temps "
                                    "augmente avec le carré du nombre de photos.")
        if files and len(files) > max_photos:
            st.info(f"{len(files)} photos envoyées : {max_photos} seront utilisées, réparties "
                    "régulièrement (ordre des noms de fichiers).", icon=":material/info:")

    step(3, "Lancer", "le suivi s'affiche étape par étape")
    if st.button("Lancer la reconstruction", type="primary", disabled=not files,
                 icon=":material/play_arrow:"):
        try:
            if max_photos:
                files = evenly_spaced(files, max_photos)
            src = save_upload(files, "video" if kind.startswith("Vidéo") else "images",
                              "".join(ch for ch in name if ch.isalnum() or ch in "-_") or "objet")
            opts = dict(MODES[mode])
            if not kind.startswith("Vidéo"):
                # Photos have no guaranteed order: compare all pairs (cheap for < 60 photos).
                opts["matcher"] = "exhaustive"
            job_dir = start_background_job(src, name, n_frames=n_frames or 30, **opts)
            ss["live_job"] = job_dir.name
            st.rerun()
        except Exception as e:  # noqa: BLE001
            st.error(f"Impossible de lancer le calcul : {e}", icon=":material/error:")
    history()
