"""Streamlit helpers shared by app.py and live_demo.py."""

from __future__ import annotations

import io
import logging
import zipfile
from pathlib import Path

import streamlit as st

log = logging.getLogger("app")


def download(label: str, path: str | Path | None, key: str) -> None:
    if path and Path(path).is_file():
        p = Path(path)
        st.download_button(label, p.read_bytes(), file_name=p.name, key=key,
                           width="stretch")


def zip_bytes(folder: Path, exclude: tuple[str, ...] = (".db",)) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in folder.rglob("*"):
            if p.is_file() and p.suffix not in exclude and not p.name.endswith(".zip"):
                zf.write(p, p.relative_to(folder))
    return buf.getvalue()


def viewer(cloud=None, cameras=None, mesh=None, key="v") -> None:
    try:
        from src.visualization import plotly_figure
        st.plotly_chart(plotly_figure(cloud, cameras, mesh), width="stretch", key=key)
    except Exception as e:  # noqa: BLE001
        st.error(f"3D viewer failed: {e}")
        log.exception("viewer")
