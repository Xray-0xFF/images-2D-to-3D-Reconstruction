"""Page « Une image → 3D (TripoSR) ».

TripoSR est un modèle DÉJÀ ENTRAÎNÉ (Stability AI et Tripo AI, 2024, licence MIT).
On ne l'entraîne pas : on lui donne une seule photo et il devine la forme 3D.

Pour la démo en direct : on clique une fois sur « Préparer le modèle » (chargé en
mémoire), puis chaque photo (prise avec le téléphone sur le même Wi-Fi) est traitée
directement, sans recharger le modèle. Autre possibilité : calculer sur Colab (GPU)
avec notebooks/triposr_colab.ipynb et importer triposr_results.zip.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import streamlit as st

from src import single_image as si
from ui_common import download, zip_bytes


def _show_result(folder: Path, key: str) -> None:
    mesh = si.find_mesh(folder)
    res = {}
    if (folder / "result.json").is_file():
        res = json.loads((folder / "result.json").read_text())
    c1, c2 = st.columns([1, 2])
    with c1:
        if (folder / "input.png").is_file():
            st.image(str(folder / "input.png"), caption="Fig. — image donnée au réseau (fond retiré)")
        if res:
            m1, m2 = st.columns(2)
            m1.metric("Temps total", f"{res.get('total_s', 0):.1f} s")
            m2.metric("Triangles", f"{res.get('n_faces') or 0:,}".replace(",", " "))
            st.markdown(
                f"<dl class='r3-facts' style='margin-bottom:12px'>"
                f"<div><dt>Matériel</dt><dd>{res.get('device')}</dd></div>"
                f"<div><dt>Finesse</dt><dd>{res.get('mc_resolution')}³</dd></div>"
                f"<div><dt>Sommets</dt><dd>{res.get('n_vertices') or 0:,}</dd></div></dl>"
                .replace(",", " "), unsafe_allow_html=True)
            with st.expander("Temps par étape"):
                st.json(res.get("timings_s", {}))
    with c2:
        if mesh:
            try:
                st.plotly_chart(si.mesh_figure(mesh), width="stretch", key=f"fig_{key}")
            except Exception as e:  # noqa: BLE001
                st.error(f"Affichage 3D impossible : {e}")
            st.caption("Fig. — faites tourner l'objet à la souris. La face arrière est "
                       "devinée par le réseau : elle n'était pas sur la photo.")
    views = sorted((folder / "views").glob("*.png")) if (folder / "views").is_dir() else []
    if views:
        st.caption("Vues calculées tout autour")
        step = max(1, len(views) // 6)
        st.image([str(v) for v in views[::step][:6]], width=150)
    d1, d2, d3, d4 = st.columns(4)
    with d1:
        download("mesh.glb", folder / "mesh.glb", f"glb_{key}")
    with d2:
        download("mesh.obj", folder / "mesh.obj", f"obj_{key}")
    with d3:
        download("mesh.ply", folder / "mesh.ply", f"ply_{key}")
    with d4:
        st.download_button("Tout (zip)", zip_bytes(folder), file_name=f"{folder.name}.zip",
                           key=f"zip_{key}", width="stretch", icon=":material/folder_zip:")


def _phone_hint() -> None:
    from ui_theme import phone_panel
    try:
        from live_demo import lan_addresses
        ips = lan_addresses()
    except Exception:  # noqa: BLE001
        ips = []
    port = st.get_option("server.port") or 8501
    phone_panel([f"http://{ip}:{port}/une-image" for ip in ips],
                "Scannez le code, touchez « Browse files » puis « Appareil photo ».")


def _tab_compute() -> None:
    av = si.availability()
    ss = st.session_state
    if not av["ready"]:
        st.warning("TripoSR n'est pas encore installé sur ce PC. Deux solutions :",
                   icon=":material/warning:")
        st.markdown("**1. Installer TripoSR sur ce PC** (une fois, avec Internet) :")
        st.code("bash scripts/install_triposr.sh", language="bash")
        st.markdown("**2. Calculer sur Colab** (GPU) avec `notebooks/triposr_colab.ipynb`, "
                    "puis importer le zip dans l'onglet **Importer depuis Colab**.")
        if not av["code"]:
            st.caption(f"Code TripoSR introuvable dans {av['triposr_dir']}")
        if av["missing"]:
            st.caption("Bibliothèques manquantes : " + ", ".join(av["missing"]))
        return

    # 1. Préparer le modèle AVANT la démo (chargé une seule fois, gardé en mémoire)
    if si.is_loaded():
        st.success("Modèle prêt en mémoire " + ("(GPU)." if av["gpu"] else
                   "(CPU). Chaque photo est traitée sans recharger le modèle."),
                   icon=":material/bolt:")
    else:
        st.info("Avant la démo, cliquez une fois sur **Préparer le modèle** "
                "(≈ 1,7 Go en mémoire, une seule fois).", icon=":material/info:")
        if st.button("Préparer le modèle", type="primary", icon=":material/bolt:"):
            t = time.time()
            with st.spinner("Chargement du modèle et de la suppression du fond…"):
                si.load_model("auto")
                si.rembg_session()
            st.toast(f"Modèle prêt en {time.time() - t:.0f} s")
            st.rerun()

    _phone_hint()

    # 2. Résultat du dernier calcul
    job = ss.get("si_job")
    if job:
        s = si.read_status(job)
        if s.get("state") == "failed":
            st.error(f"Échec : {s.get('error')}", icon=":material/error:")
            with st.expander("Détails techniques"):
                st.code(s.get("traceback", ""))
        else:
            _show_result(Path(job), "live")
        if st.button("Nouvelle photo", type="primary", icon=":material/photo_camera:"):
            ss.pop("si_job", None)
            ss["si_up"] = ss.get("si_up", 0) + 1
            st.rerun()
        return

    # 3. Nouvelle photo
    up = st.file_uploader("Une photo d'un objet (JPG ou PNG)", type=["jpg", "jpeg", "png"],
                          key=f"si_up_{ss.get('si_up', 0)}")
    with st.expander("Réglages"):
        res = st.select_slider("Finesse du maillage", options=[64, 96, 128, 192, 256],
                               value=256 if av["gpu"] else 128,
                               help="Plus fin = plus de détails mais plus lent.")
        remove_bg = st.checkbox("Enlever le fond automatiquement", value=True)
    st.caption("Conseils photo : un seul objet, entier, bien éclairé, vu un peu de "
               "dessus, sur une table dégagée.")
    if up is not None:
        st.image(up, width=260)
        if st.button("Créer le modèle 3D", type="primary", icon=":material/play_arrow:"):
            stamp = time.strftime("%Y%m%d-%H%M%S")
            out = si.RESULTS_ROOT / f"{stamp}_{Path(up.name).stem[:30]}"
            out.mkdir(parents=True, exist_ok=True)
            img = out / f"source{Path(up.name).suffix.lower()}"
            img.write_bytes(up.getvalue())
            t = time.time()
            with st.status("Calcul en cours…", expanded=True) as box:
                if not si.is_loaded():
                    st.write("Chargement du modèle (première fois)…")
                st.write("Suppression du fond → réseau → maillage…")
                try:
                    si.reconstruct(img, out, "auto", res, remove_bg)
                    box.update(label=f"Terminé en {time.time() - t:.1f} s", state="complete")
                except Exception as e:  # noqa: BLE001
                    box.update(label=f"Échec : {e}", state="error")
            ss["si_job"] = str(out)
            st.rerun()


def _tab_import() -> None:
    st.write("Après le notebook `notebooks/triposr_colab.ipynb`, déposez ici "
             "le fichier **triposr_results.zip** téléchargé depuis Colab.")
    up = st.file_uploader("triposr_results.zip", type=["zip"], key="si_zip")
    if up is not None and st.button("Importer", type="primary"):
        try:
            dirs = si.import_zip(up.getvalue(), name="colab")
            st.success(f"{len(dirs)} résultat(s) importé(s). Voir l'onglet **Résultats**.",
                       icon=":material/check_circle:")
        except Exception as e:  # noqa: BLE001
            st.error(f"Import impossible : {e}", icon=":material/error:")


def _tab_results() -> None:
    results = si.list_results()
    if not results:
        from ui_theme import empty_state
        empty_state("Aucun résultat pour l'instant",
                    "Chaque photo traitée dans l'onglet Calculer, ou importée depuis Colab, "
                    "est gardée ici pour la revoir.")
        return
    names = [d.name for d in results]
    pick = st.selectbox("Résultat", names)
    _show_result(si.RESULTS_ROOT / pick, "res")


def page() -> None:
    from ui_theme import page_header
    page_header("Démonstration · une seule photo", "Une image → *modèle 3D*",
                "Prenez une photo avec le téléphone : le réseau pré-entraîné TripoSR devine la "
                "forme complète de l'objet, y compris la face cachée. Le résultat est estimé, "
                "pas mesuré.",
                [("Modèle", "TripoSR · licence MIT"), ("Entraînement", "aucun, déjà entraîné"),
                 ("Calcul", "≈ 30 s par photo sur CPU*"), ("Sortie", "GLB, OBJ, PLY")])
    st.caption("\\* mesuré pendant la préparation sur un processeur à 2 cœurs ; dépend du PC.")
    t1, t2, t3 = st.tabs(["Calculer", "Importer depuis Colab", "Résultats"])
    with t1:
        _tab_compute()
    with t2:
        _tab_import()
    with t3:
        _tab_results()
