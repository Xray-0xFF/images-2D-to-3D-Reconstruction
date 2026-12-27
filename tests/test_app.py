"""Smoke tests: the navigation builds and every page renders without an exception."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
import sys  # noqa: E402

sys.path.insert(0, str(ROOT))
from app_pages import NAV  # noqa: E402

KEYS = [key for _, key, *_ in NAV]


def test_app_starts_with_grouped_navigation() -> None:
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    side = " ".join(m.value for m in at.sidebar.markdown)
    for group in ("Démonstration", "Laboratoire", "Réseaux", "Projet"):
        assert group in side


@pytest.mark.parametrize("key", KEYS)
def test_page_renders(key: str) -> None:
    script = (f"import sys; sys.path.insert(0, {str(ROOT)!r})\n"
              "from ui_theme import apply_theme\n"
              "import app_pages\n"
              "apply_theme()\n"
              f"app_pages.render({key!r})\n")
    at = AppTest.from_string(script, default_timeout=60)
    at.run()
    assert not at.exception, [e.value for e in at.exception]


def test_stage_list_counts_steps() -> None:
    from app_pages import stage_rows
    rows = stage_rows({"state": "running", "stage": "sfm", "stages": ["preprocess", "sfm", "mesh"],
                       "stages_done": ["preprocess"], "timings_s": {"preprocess": 1.2}})
    assert [r["state"] for r in rows] == ["done", "running", "pending"]
    assert rows[0]["time"] == "1,2 s"


def test_qr_code_is_svg() -> None:
    from ui_theme import qr_svg
    svg = qr_svg("http://192.168.1.10:8501")
    if svg:  # segno installed
        assert svg.startswith("<svg") and "aria-label" in svg
