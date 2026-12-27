"""Page « Mon réseau de neurones » : prédiction en direct avec le modèle entraîné.

Le modèle (src/tiny_nerf.py) est entraîné une fois sur Colab (notebooks/my_nerf_colab.ipynb),
puis le fichier .pt est copié dans outputs/models/. Ici, on le charge et on calcule des
vues nouvelles sur le CPU, sans réentraîner : c'est la phase de prédiction (inférence).
"""

from __future__ import annotations

import io
import time
from pathlib import Path

import numpy as np
import streamlit as st

from src.config import load_config, resolve_path

MODELS = resolve_path(load_config()["paths"]["outputs"]) / "models"


@st.cache_resource(show_spinner="Chargement du modèle…")
def load_model(path: str, mtime: float):
    from src.tiny_nerf import TrainedNeRF
    return TrainedNeRF(path, device="cpu")


def to_uint8(img: np.ndarray) -> np.ndarray:
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def page() -> None:
    from ui_theme import empty_state, page_header
    page_header("Réseaux · mon réseau de neurones", "Prédire des *vues nouvelles*",
                "NeRF simplifié écrit dans src/tiny_nerf.py (PyTorch). Entraîné une fois sur GPU "
                "avec notebooks/my_nerf_colab.ipynb ; ici, le modèle sauvegardé est seulement "
                "interrogé sur le CPU, sans réentraînement.",
                [("Entraînement", "Colab, GPU, une fois"), ("Prédiction", "ce PC, CPU"),
                 ("Mesures", "PSNR, SSIM sur vues de test")])
    import importlib.util
    if importlib.util.find_spec("torch") is None:
        st.error("PyTorch n'est pas installé sur cet ordinateur. Installez la version CPU :",
                 icon=":material/error:")
        st.code("pip install torch --index-url https://download.pytorch.org/whl/cpu")
        return

    MODELS.mkdir(parents=True, exist_ok=True)
    with st.expander("Ajouter un modèle entraîné (.pt)"):
        up = st.file_uploader("Fichier my_nerf_model.pt téléchargé depuis Colab", type=["pt"])
        if up is not None and st.button("Enregistrer le modèle", icon=":material/save:"):
            (MODELS / Path(up.name).name).write_bytes(up.getbuffer())
            st.success(f"Modèle enregistré dans {MODELS}", icon=":material/check_circle:")
            st.rerun()
    models = sorted(MODELS.glob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not models:
        empty_state("Aucun modèle entraîné sur ce PC",
                    "Entraînez le réseau sur Colab, puis ajoutez le fichier .pt avec « Ajouter un "
                    "modèle entraîné » ci-dessus (ou décompressez my_nerf_results.zip dans "
                    "outputs/models/).")
        return
    path = st.selectbox("Modèle", models, format_func=lambda p: p.name)
    try:
        net = load_model(str(path), path.stat().st_mtime)
    except Exception as e:  # noqa: BLE001
        st.error(f"Impossible de charger ce modèle : {e}", icon=":material/error:")
        return
    m = net.metrics
    c = st.columns(5)
    c[0].metric("PSNR (vues de test)", f"{m.get('psnr_test_mean', 0):.2f} dB")
    c[1].metric("SSIM (vues de test)", f"{m.get('ssim_test_mean', 0):.3f}")
    c[2].metric("Itérations", f"{m.get('iters', '–')}")
    c[3].metric("Entraînement", f"{m.get('train_time_s', 0) / 60:.1f} min")
    c[4].metric("Paramètres", f"{m.get('n_params', 0):,}".replace(",", " "))
    st.caption(f"Entraîné sur {m.get('device')} {m.get('gpu') or ''} — "
               f"{m.get('n_train')} images d'entraînement, {m.get('n_test')} vues mises de côté. "
               f"Résolution du modèle : {net.ck['W']}×{net.ck['H']} px.")

    t_live, t_cmp, t_anim, t_train = st.tabs(["Prédiction en direct", "Comparaison avec la réalité",
                                              "Animation", "Courbes d'entraînement"])
    with t_live:
        lo, hi = net.elev_range
        c1, c2 = st.columns([1, 2])
        with c1:
            theta = st.slider("Angle autour de l'objet (°)", 0, 359, 30)
            elev = st.slider("Hauteur de la caméra (°)", int(lo - 15), int(hi + 15),
                             int(round(net.elev_mean)))
            dist = st.slider("Distance (× distance moyenne)", 0.7, 1.4, 1.0, 0.05)
            quality = st.radio("Résolution", ["Aperçu (×1)", "Fine (×2)"], horizontal=True)
            st.caption("Chaque changement relance une prédiction : le réseau est interrogé "
                       "le long de chaque rayon de pixel.")
        scale = 1.0 if quality.startswith("Aperçu") else 2.0
        rgb, depth, dt = net.render(net.orbit_pose(theta, elev, dist), scale=scale)
        from src.tiny_nerf import depth_to_color
        with c2:
            a, b = st.columns(2)
            a.image(to_uint8(rgb), caption="Couleur prédite", width="stretch")
            b.image(depth_to_color(depth), caption="Profondeur prédite (proche = chaud)",
                    width="stretch")
            n_rays = rgb.shape[0] * rgb.shape[1]
            n_s = net.ck["train_cfg"]["n_samples"]
            st.success(f"Image {rgb.shape[1]}×{rgb.shape[0]} calculée en **{dt:.2f} s** sur CPU "
                       f"({n_rays} rayons × {n_s} points = {n_rays * n_s:,} évaluations du réseau)"
                       .replace(",", " "))
    with t_cmp:
        names = net.ck["test_names"]
        k = st.selectbox("Vue mise de côté (jamais vue pendant l'entraînement)", range(len(names)),
                         format_func=lambda i: names[i])
        from src.tiny_nerf import psnr, ssim
        gt = net.ck["test_images"][k] / 255.0
        pred, _, dt = net.render(net.ck["c2w_test"][k])
        a, b = st.columns(2)
        a.image(to_uint8(gt), caption="Vraie photo", width="stretch")
        b.image(to_uint8(pred), caption=f"Prédiction du réseau ({dt:.2f} s)", width="stretch")
        st.metric("PSNR / SSIM de cette vue", f"{psnr(pred, gt):.2f} dB / {ssim(pred, gt):.3f}")
    with t_anim:
        n = st.slider("Nombre d'images", 8, 36, 16, 4)
        if st.button("▶ Calculer un tour complet"):
            from PIL import Image
            bar = st.progress(0.0)
            frames, t0 = [], time.perf_counter()
            for i in range(n):
                r, _, _ = net.render(net.orbit_pose(360 * i / n))
                frames.append(Image.fromarray(to_uint8(r)).resize((r.shape[1] * 3, r.shape[0] * 3)))
                bar.progress((i + 1) / n, text=f"Vue {i + 1}/{n}")
            buf = io.BytesIO()
            frames[0].save(buf, format="GIF", save_all=True, append_images=frames[1:],
                           duration=120, loop=0)
            st.image(buf.getvalue(), caption=f"{n} vues nouvelles en {time.perf_counter() - t0:.1f} s")
    with t_train:
        h = net.history
        if h:
            import pandas as pd
            df = pd.DataFrame(h)
            st.line_chart(df, x="iter", y="loss", x_label="itération", y_label="perte")
            cols = [c for c in ("psnr_train_batch", "psnr_test_view") if c in df]
            st.line_chart(df, x="iter", y=cols, x_label="itération", y_label="PSNR (dB)")
            st.caption("La perte diminue et le PSNR augmente : le réseau apprend la scène. "
                       "psnr_test_view est mesuré sur une vue que le réseau n'a jamais vue.")
