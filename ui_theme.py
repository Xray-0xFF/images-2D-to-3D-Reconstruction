"""Thème visuel de l'application (couleurs, typographie, composants)."""

from __future__ import annotations

import html
import re

import streamlit as st

INK = "#15171A"
INK_2 = "#22252A"
PAPER = "#F6F4EF"
CARD = "#FFFFFF"
LINE = "#E4E0D8"
TEXT = "#1D1F1A"
MUTED = "#6B6A63"
ACCENT = "#B42A1F"

CSS = f"""
<style>
:root {{
  --ink:{INK}; --ink2:{INK_2}; --paper:{PAPER}; --card:{CARD}; --line:{LINE};
  --text:{TEXT}; --muted:{MUTED}; --accent:{ACCENT};
  --mono:"Source Code Pro", ui-monospace, "DejaVu Sans Mono", monospace;
}}
/* ---------- base ---------- */
.stApp {{ background: var(--paper); color: var(--text); }}
#MainMenu, footer, [data-testid="stDecoration"] {{ display: none !important; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ max-width: 1240px; padding-top: 1.6rem; padding-bottom: 4rem; }}
h1, h2, h3, h4 {{ color: var(--text); letter-spacing: -0.02em; font-weight: 700 !important; }}
h1 {{ font-size: 2.1rem !important; }}
h2 {{ font-size: 1.5rem !important; }}
h3 {{ font-size: 1.15rem !important; }}
code {{ font-family: var(--mono) !important; background: #EEEAE2 !important;
        color: var(--text) !important; border-radius: 6px; padding: 1px 6px; }}
hr {{ border-color: var(--line) !important; }}
/* ---------- barre latérale ---------- */
section[data-testid="stSidebar"] {{ background: var(--ink); border-right: 0; }}
section[data-testid="stSidebar"] * {{ color: #D9D6CF; }}
section[data-testid="stSidebar"] .stCaption, section[data-testid="stSidebar"] small {{ color: #8E8B84 !important; }}
section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {{
  font-size: .72rem; letter-spacing: .08em; text-transform: uppercase; color: #8E8B84 !important; font-weight: 600;
}}
/* navigation : la liste radio devient un menu */
section[data-testid="stSidebar"] div[role="radiogroup"] {{ gap: 2px; width: 100%; }}
section[data-testid="stSidebar"] div[role="radiogroup"] > div {{ width: 100%; }}
section[data-testid="stSidebar"] div[role="radiogroup"] label {{
  width: 100%; margin: 0; padding: .55rem .75rem; border-radius: 10px;
  transition: background .15s ease; cursor: pointer;
}}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"] > div > div:first-child:not([data-testid]),
section[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child {{ display: none !important; }}
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {{ background: var(--ink2); }}
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {{
  background: var(--ink2); box-shadow: inset 3px 0 0 var(--accent);
}}
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p {{ color: #FFFFFF !important; font-weight: 600; }}
section[data-testid="stSidebar"] div[role="radiogroup"] p {{ font-size: .95rem; }}
section[data-testid="stSidebar"] div[role="radiogroup"] p span[role="img"] {{ margin-right: 6px; color: #A9A59C; }}
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) span[role="img"] {{ color: #E58B80 !important; }}
/* ---------- boutons ---------- */
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {{
  border-radius: 10px; font-weight: 600; padding: .55rem 1.1rem; border: 1px solid var(--line);
  background: var(--card); color: var(--text); transition: all .15s ease;
}}
.stButton > button:hover, .stDownloadButton > button:hover {{ border-color: var(--accent); color: var(--accent); }}
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"] {{
  background: var(--accent); border-color: var(--accent); color: #fff;
  box-shadow: 0 6px 18px -8px rgba(180,42,31,.55);
}}
.stButton > button[kind="primary"]:hover {{ background: #9A2219; color: #fff; }}
.stButton > button:focus-visible, .stDownloadButton > button:focus-visible {{ outline: 3px solid #E9A79F; outline-offset: 2px; }}
/* ---------- cartes ---------- */
[data-testid="stMetric"] {{
  background: var(--card); border: 1px solid var(--line); border-radius: 14px; padding: 14px 16px;
}}
[data-testid="stMetricLabel"] p {{ color: var(--muted); font-size: .8rem; font-weight: 600; text-transform: uppercase; letter-spacing: .05em; }}
[data-testid="stMetricValue"] {{ font-size: 1.7rem; font-weight: 700; color: var(--text); }}
[data-testid="stExpander"] details {{ background: var(--card); border: 1px solid var(--line); border-radius: 12px; }}
[data-testid="stForm"] {{ background: var(--card); border: 1px solid var(--line); border-radius: 14px; }}
[data-testid="stAlert"] {{ border-radius: 12px; }}
/* ---------- onglets ---------- */
.stTabs [data-baseweb="tab-list"] {{ gap: 4px; border-bottom: 1px solid var(--line); }}
.stTabs [data-baseweb="tab"] {{ padding: .6rem 1rem; font-weight: 600; color: var(--muted); }}
.stTabs [aria-selected="true"] {{ color: var(--accent) !important; }}
.stTabs [data-baseweb="tab-highlight"] {{ background: var(--accent) !important; }}
/* ---------- dépôt de fichiers ---------- */
[data-testid="stFileUploaderDropzone"] {{
  background: var(--card); border: 2px dashed #D6CFC3; border-radius: 14px; padding: 1.3rem;
}}
[data-testid="stFileUploaderDropzone"]:hover {{ border-color: var(--accent); background: #FFFDFB; }}
[data-baseweb="select"] > div, [data-baseweb="input"] > div, textarea {{ border-radius: 10px !important; }}
/* ---------- bandeau et logo ---------- */
.r3-hero {{
  background: var(--ink); color: #F2EFE8; border-radius: 18px; padding: 28px 32px 26px;
  margin: 0 0 1.4rem; position: relative; overflow: hidden;
}}
.r3-hero::after {{
  content: ""; position: absolute; right: -60px; top: -60px; width: 240px; height: 240px;
  border-radius: 50%; border: 36px solid rgba(180,42,31,.22);
}}
.r3-kicker {{ font-family: var(--mono); font-size: .78rem; letter-spacing: .12em; text-transform: uppercase; color: #E58B80; }}
.r3-title {{ font-size: 2.05rem; font-weight: 700; letter-spacing: -.025em; line-height: 1.1; margin: .35rem 0 .5rem; color: #fff; }}
.r3-sub {{ font-size: 1.02rem; color: #C9C5BC; max-width: 760px; line-height: 1.55; }}
.r3-chips {{ margin-top: 14px; display: flex; gap: 8px; flex-wrap: wrap; position: relative; z-index: 1; }}
.r3-chip {{ font-size: .8rem; font-weight: 600; padding: 4px 10px; border-radius: 999px;
            background: rgba(255,255,255,.08); color: #EDE9E1; border: 1px solid rgba(255,255,255,.14); }}
.r3-brand {{ display: flex; align-items: center; gap: 12px; padding: 4px 2px 18px; margin-bottom: 8px;
             border-bottom: 1px solid #2C2F34; }}
.r3-brand b {{ display: block; color: #fff !important; font-size: 1.08rem; letter-spacing: -.01em; }}
.r3-brand span {{ font-size: .78rem; color: #8E8B84 !important; }}
</style>
"""

LOGO = """<svg width="34" height="34" viewBox="0 0 34 34" aria-hidden="true">
<rect width="34" height="34" rx="9" fill="#B42A1F"/>
<path d="M17 7 26 12v10l-9 5-9-5V12z" fill="none" stroke="#fff" stroke-width="1.8" stroke-linejoin="round"/>
<path d="M8 12l9 5 9-5M17 17v10" fill="none" stroke="#fff" stroke-width="1.8" stroke-linejoin="round"/>
</svg>"""


def _compact(css: str) -> str:
    """Enlève commentaires et lignes vides (sinon Streamlit affiche le CSS en texte)."""
    css = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
    return "\n".join(line.strip() for line in css.splitlines() if line.strip())


def apply_theme() -> None:
    """Injecte le thème. À appeler une fois, juste après st.set_page_config."""
    st.markdown(_compact(CSS), unsafe_allow_html=True)


def sidebar_brand(title: str = "Recon3D", subtitle: str = "Master 2 IASD · Vision 3D") -> None:
    st.sidebar.markdown(
        f'<div class="r3-brand">{LOGO}<div><b>{html.escape(title)}</b>'
        f'<span>{html.escape(subtitle)}</span></div></div>', unsafe_allow_html=True)


def hero(kicker: str, title: str, subtitle: str = "", chips: list[str] | None = None) -> None:
    """Bandeau d'en-tête d'une page."""
    chips_html = "".join(f'<span class="r3-chip">{html.escape(c)}</span>' for c in (chips or []))
    st.markdown(
        f'<div class="r3-hero"><div class="r3-kicker">{html.escape(kicker)}</div>'
        f'<div class="r3-title">{html.escape(title)}</div>'
        + (f'<div class="r3-sub">{html.escape(subtitle)}</div>' if subtitle else "")
        + (f'<div class="r3-chips">{chips_html}</div>' if chips_html else "")
        + "</div>", unsafe_allow_html=True)