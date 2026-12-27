"""Application Streamlit Recon3D.

    streamlit run app.py

Ce fichier configure la page, applique le thème et construit la navigation.
Les pages sont dans app_pages.py (laboratoire), live_demo.py (démo en direct),
single_image_page.py (TripoSR) et nerf_page.py (mon réseau de neurones).
"""

from __future__ import annotations

import streamlit as st

st.set_page_config(page_title="Recon3D · Reconstruction 3D", page_icon="static/favicon.svg",
                   layout="wide")

from app_pages import NAV, pages  # noqa: E402
from ui_theme import apply_theme, nav_group, sidebar_brand, sidebar_footer  # noqa: E402

apply_theme()
P = pages(reset=True)
current = st.navigation(list(P.values()), position="hidden")

sidebar_brand()
group = None
for g, key, *_ in NAV:
    if g != group:
        nav_group(g)
        group = g
    st.sidebar.page_link(P[key])
sidebar_footer(["COLMAP · Open3D · TripoSR", "Calcul sur CPU, sans GPU"])

current.run()
