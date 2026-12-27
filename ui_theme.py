"""Système de design « Planche de laboratoire » de Recon3D.

L'essentiel du thème (couleurs, polices, rayons) est dans .streamlit/config.toml.
Ce module ajoute seulement ce que la configuration ne sait pas faire, plus quelques
composants réutilisés par toutes les pages :

    apply_theme()                    juste après st.set_page_config
    sidebar_brand()                  logo + nom, en haut de la barre latérale
    page_header(run, titre, ...)     en-tête de page (remplace l'ancien bandeau « hero »)
    step(n, titre, aide)             titre d'étape numérotée d'un formulaire
    stage_list(étapes)               suivi d'un calcul : forme + icône + texte + durée
    badge(état)                      état court (terminé, en cours, échec…)
    empty_state(titre, texte, ...)   zone vide qui explique quoi faire, avec un lien
    phone_panel(urls)                adresse + QR code pour ouvrir l'appli sur le téléphone

Règles (docs/design_system.md) : filets plutôt que cartes, rayon 4 px, pas d'ombres
décoratives, chiffres en police mono, un état n'est jamais indiqué par la couleur seule.
"""

from __future__ import annotations

import html
import re

import streamlit as st

# --------------------------------------------------------------------------- #
# Jetons (les mêmes valeurs que config.toml et que la présentation)
# --------------------------------------------------------------------------- #
INK = "#1D1F1A"
PAPER = "#F3EEE4"
SURFACE = "#FBF8F2"
SUNK = "#E9E2D4"
RULE = "#D6CDBC"
MUTED = "#6B675C"
RED = "#B42A1F"
RED_DARK = "#8E2018"
GREEN = "#4E6B2C"
AMBER = "#A0611A"
SLATE = "#3F5A6B"

STATE = {  # état -> (libellé, couleur, symbole)
    "done": ("Terminé", GREEN, "✓"),
    "running": ("En cours", SLATE, "…"),
    "queued": ("En attente", MUTED, "○"),
    "failed": ("Échec", RED, "✕"),
    "pending": ("À venir", MUTED, "○"),
    "ok": ("Disponible", GREEN, "✓"),
    "missing": ("Absent", MUTED, "○"),
}

CSS = f"""
<style>
:root {{
  --ink:{INK}; --paper:{PAPER}; --surface:{SURFACE}; --sunk:{SUNK}; --rule:{RULE};
  --muted:{MUTED}; --red:{RED}; --red-dark:{RED_DARK}; --green:{GREEN}; --amber:{AMBER}; --slate:{SLATE};
  --mono:"JetBrains Mono", ui-monospace, monospace; --serif:"Fraunces", Georgia, serif;
  --s1:4px; --s2:8px; --s3:12px; --s4:16px; --s5:24px; --s6:32px; --s7:48px;
}}
#MainMenu, footer, [data-testid="stDecoration"] {{ display:none !important; }}
header[data-testid="stHeader"] {{ background:transparent; }}
.block-container {{ max-width:1200px; padding-top:var(--s6); padding-bottom:var(--s7); }}
h1 {{ letter-spacing:-.015em; }}
h2, h3 {{ letter-spacing:-.01em; }}
code {{ font-size:.86em; }}

/* Barre latérale : marque, groupes, liens de page */
section[data-testid="stSidebar"] {{ border-right:0; }}
section[data-testid="stSidebar"] .block-container, section[data-testid="stSidebarUserContent"] {{ padding-top:var(--s5); }}
.r3-brand {{ display:flex; align-items:center; gap:var(--s3); padding:0 0 var(--s4); margin:0 0 var(--s2);
  border-bottom:1px solid #34362F; }}
.r3-brand b {{ display:block; font-size:1.05rem; color:#FFFFFF; letter-spacing:-.01em; }}
.r3-brand span {{ font-family:var(--mono); font-size:.68rem; letter-spacing:.06em; color:#9C968A; text-transform:uppercase; }}
.r3-navgroup {{ font-family:var(--mono); font-size:.66rem; letter-spacing:.12em; text-transform:uppercase;
  color:#8C8577; margin:var(--s4) 0 6px var(--s2); }}
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] [data-testid="stVerticalBlock"] {{ gap:2px; }}
section[data-testid="stSidebar"] [data-testid="stPageLink"] a {{ border-radius:4px; padding:5px var(--s2); }}
section[data-testid="stSidebar"] [data-testid="stPageLink"] a:hover {{ background:#2A2C27; }}
section[data-testid="stSidebar"] [data-testid="stPageLink"] a[aria-current="page"],
section[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"][aria-current="page"] {{
  background:#2A2C27; box-shadow:inset 2px 0 0 #E0715F; }}
section[data-testid="stSidebar"] [data-testid="stPageLink"] a:focus-visible {{ outline:2px solid #E0715F; outline-offset:1px; }}
.r3-sidefoot {{ font-family:var(--mono); font-size:.66rem; line-height:1.6; color:#8C8577; margin-top:var(--s5);
  padding-top:var(--s3); border-top:1px solid #34362F; }}

/* En-tête de page */
.r3-run {{ display:flex; justify-content:space-between; gap:var(--s4); font-family:var(--mono); font-size:.72rem;
  letter-spacing:.1em; text-transform:uppercase; color:var(--muted); padding-bottom:var(--s2);
  border-bottom:1px solid var(--rule); margin-bottom:var(--s5); }}
.r3-title {{ font-family:var(--serif); font-weight:500; font-size:2.3rem; line-height:1.08; letter-spacing:-.015em;
  color:var(--ink); margin:0 0 var(--s3); }}
.r3-title i {{ color:var(--red); }}
.r3-lead {{ font-size:1.05rem; line-height:1.55; color:#3B3D36; max-width:70ch; margin:0 0 var(--s4); }}
.r3-facts {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:0; margin:0 0 var(--s6);
  border-top:1px solid var(--ink); }}
.r3-facts div {{ padding:var(--s2) var(--s4) 0 0; }}
.r3-facts dt {{ font-family:var(--mono); font-size:.66rem; letter-spacing:.08em; text-transform:uppercase; color:var(--muted); }}
.r3-facts dd {{ margin:2px 0 0; font-size:.92rem; color:var(--ink); }}

/* Étape numérotée */
.r3-step {{ display:flex; gap:var(--s3); align-items:baseline; margin:var(--s6) 0 var(--s3);
  padding-top:var(--s3); border-top:1px solid var(--rule); }}
.r3-step .n {{ font-family:var(--mono); font-size:.8rem; color:var(--red); font-weight:600; min-width:2ch; }}
.r3-step .t {{ font-family:var(--serif); font-size:1.3rem; font-weight:500; color:var(--ink); }}
.r3-step .h {{ font-size:.86rem; color:var(--muted); margin-left:auto; text-align:right; }}

/* Suivi des étapes d'un calcul */
.r3-stages {{ list-style:none; margin:0 !important; padding:0 !important; border-top:1px solid var(--rule); }}
.r3-stages li {{ margin:0 !important; padding-left:0; display:grid; grid-template-columns:22px 1fr auto; gap:var(--s3); align-items:center;
  padding:9px 0; border-bottom:1px solid var(--rule); font-size:.95rem; }}
.r3-stages .ic {{ width:20px; height:20px; border-radius:50%; display:grid; place-items:center;
  font-size:.72rem; font-weight:700; line-height:1; }}
.r3-stages .done .ic {{ background:var(--green); color:#fff; }}
.r3-stages .running .ic {{ border:2px solid var(--slate); color:var(--slate); animation:r3spin 1.6s linear infinite; }}
.r3-stages .failed .ic {{ background:var(--red); color:#fff; }}
.r3-stages .pending .ic {{ border:1.5px solid #B9B1A1; }}
.r3-stages .pending .lb {{ color:var(--muted); }}
.r3-stages .running .lb, .r3-stages .failed .lb {{ font-weight:600; }}
.r3-stages .tm {{ font-family:var(--mono); font-size:.8rem; color:var(--muted); white-space:nowrap; }}
.r3-stages .failed .tm {{ color:var(--red); }}
.r3-count {{ font-family:var(--mono); font-size:.72rem; line-height:1.4; letter-spacing:.06em; text-transform:uppercase;
  color:var(--muted); margin:0 0 var(--s2); }}
@keyframes r3spin {{ to {{ transform:rotate(360deg); }} }}
@media (prefers-reduced-motion: reduce) {{ .r3-stages .running .ic {{ animation:none; }} }}

/* Badge d'état : symbole + texte (jamais la couleur seule) */
.r3-badge {{ display:inline-flex; align-items:center; gap:6px; font-size:.8rem; font-weight:600;
  padding:1px 8px 1px 6px; border:1px solid currentColor; border-radius:4px; white-space:nowrap;
  align-self:center; line-height:1.6; }}

/* Zone vide */
.r3-empty {{ border:1px dashed #BDB4A3; border-radius:4px; padding:var(--s5); background:var(--surface); margin:var(--s3) 0; }}
.r3-empty b {{ display:block; font-family:var(--serif); font-weight:500; font-size:1.15rem; margin-bottom:var(--s1); }}
.r3-empty p {{ margin:0; color:#4A4C44; max-width:68ch; }}

/* Téléphone */
.r3-phone {{ display:flex; gap:var(--s4); align-items:center; border:1px solid var(--rule); background:var(--surface);
  border-radius:4px; padding:var(--s3) var(--s4); margin:0 0 var(--s4); }}
.r3-phone svg {{ flex:none; width:92px; height:92px; }}
.r3-phone .k {{ font-family:var(--mono); font-size:.66rem; letter-spacing:.08em; text-transform:uppercase; color:var(--muted); }}
.r3-phone .u {{ font-family:var(--mono); font-size:1rem; color:var(--ink); word-break:break-all; }}
.r3-phone .t {{ font-size:.86rem; color:#4A4C44; margin-top:2px; }}

/* Composants Streamlit : métriques en « chiffres de planche », filets */
[data-testid="stMetric"] {{ border-top:1px solid var(--ink); padding-top:var(--s2); }}
[data-testid="stMetricValue"] {{ font-family:var(--serif); letter-spacing:-.01em; }}
[data-testid="stMetricLabel"] p {{ font-family:var(--mono); font-size:.68rem !important; letter-spacing:.08em;
  text-transform:uppercase; color:var(--muted); }}
[data-testid="stCaptionContainer"] {{ color:var(--muted); }}
[data-testid="stImageCaption"] {{ font-family:var(--mono); font-size:.72rem; color:var(--muted); text-align:left; }}
.stTabs [data-baseweb="tab-list"] {{ gap:var(--s5); border-bottom:1px solid var(--rule); }}
.stTabs [data-baseweb="tab"] {{ padding-left:0; padding-right:0; }}
[data-testid="stFileUploaderDropzone"] {{ background:var(--surface); border:1px dashed #B9B1A1; }}
[data-testid="stFileUploaderDropzone"]:hover {{ border-color:var(--red); }}
[data-testid="stExpander"] details {{ background:var(--surface); }}
.stButton > button[kind="primary"]:hover {{ background:var(--red-dark); border-color:var(--red-dark); }}

/* Mobile */
@media (max-width: 640px) {{
  .block-container {{ padding-top:var(--s5); padding-left:var(--s4); padding-right:var(--s4); }}
  .r3-title {{ font-size:1.7rem; }}
  .r3-run span:last-child {{ display:none; }}
  .r3-step {{ flex-wrap:wrap; }}
  .r3-step .h {{ margin-left:calc(2ch + var(--s3)); text-align:left; width:100%; }}
  .r3-phone svg {{ display:none; }}
  [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] [data-testid="stMetric"]) {{
    flex-direction:row; flex-wrap:wrap; gap:var(--s4) var(--s4); }}
  [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] [data-testid="stMetric"]) > [data-testid="stColumn"] {{
    min-width:calc(50% - var(--s4)) !important; flex:1 1 calc(50% - var(--s4)) !important; }}
}}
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


def _md(markup: str) -> None:
    st.markdown(_compact(markup) if markup.lstrip().startswith("<style") else markup,
                unsafe_allow_html=True)


def apply_theme() -> None:
    """Injecte la couche CSS. À appeler une fois, juste après st.set_page_config."""
    _md(CSS)


def sidebar_brand(title: str = "Recon3D", subtitle: str = "Master 2 IASD · Vision 3D") -> None:
    st.sidebar.markdown(
        f'<div class="r3-brand">{LOGO}<div><b>{html.escape(title)}</b>'
        f'<span>{html.escape(subtitle)}</span></div></div>', unsafe_allow_html=True)


def nav_group(label: str) -> None:
    st.sidebar.markdown(f'<div class="r3-navgroup">{html.escape(label)}</div>',
                        unsafe_allow_html=True)


def sidebar_footer(lines: list[str]) -> None:
    st.sidebar.markdown('<div class="r3-sidefoot">' + "<br>".join(html.escape(x) for x in lines)
                        + "</div>", unsafe_allow_html=True)


def _rich(text: str) -> str:
    """Échappe le texte ; *mot* devient un mot en italique rouge (comme les titres de la présentation)."""
    return re.sub(r"\*(.+?)\*", r"<i>\1</i>", html.escape(text))


def page_header(run: str, title: str, lead: str = "", facts: list[tuple[str, str]] | None = None,
                ref: str = "") -> None:
    """En-tête de page : ligne de section, titre (serif), phrase d'explication, faits clés.

    facts : paires (étiquette, valeur) utiles pour décider, ex. ("Temps", "≈ 1 min 30").
    """
    facts_html = "".join(f"<div><dt>{html.escape(k)}</dt><dd>{html.escape(v)}</dd></div>"
                         for k, v in (facts or []))
    st.markdown(
        f'<div class="r3-run"><span>{html.escape(run)}</span><span>{html.escape(ref)}</span></div>'
        f'<h1 class="r3-title">{_rich(title)}</h1>'
        + (f'<p class="r3-lead">{html.escape(lead)}</p>' if lead else "")
        + (f'<dl class="r3-facts">{facts_html}</dl>' if facts_html else ""),
        unsafe_allow_html=True)


def hero(kicker: str, title: str, subtitle: str = "", chips: list[str] | None = None) -> None:
    """Ancien nom, gardé pour compatibilité : redirige vers page_header."""
    page_header(kicker, title, subtitle, [("", c) for c in (chips or [])])


def step(n: int | str, title: str, hint: str = "") -> None:
    st.markdown(
        f'<div class="r3-step"><span class="n">{html.escape(str(n)).zfill(2)}</span>'
        f'<span class="t">{html.escape(title)}</span>'
        + (f'<span class="h">{html.escape(hint)}</span>' if hint else "") + "</div>",
        unsafe_allow_html=True)


def stage_list(stages: list[dict]) -> None:
    """stages : [{"label": str, "state": done|running|failed|pending, "time": str}, …]."""
    n = len(stages)
    done = sum(s["state"] == "done" for s in stages)
    cur = next((i for i, s in enumerate(stages) if s["state"] in ("running", "failed")), None)
    if cur is not None:
        count = f"Étape {cur + 1} sur {n}"
    elif done == n:
        count = f"{n} étapes terminées"
    else:
        count = f"{done} sur {n} étapes"
    icons = {"done": "✓", "running": "", "failed": "✕", "pending": ""}
    names = {"done": "terminée", "running": "en cours", "failed": "échec", "pending": "à venir"}
    rows = "".join(
        f'<li class="{s["state"]}"><span class="ic" aria-hidden="true">{icons[s["state"]]}</span>'
        f'<span class="lb">{html.escape(s["label"])}<span class="sr-only" style="position:absolute;'
        f'left:-9999px"> — {names[s["state"]]}</span></span>'
        f'<span class="tm">{html.escape(s.get("time", ""))}</span></li>' for s in stages)
    st.markdown(f'<div class="r3-count">{count}</div><ol class="r3-stages">{rows}</ol>',
                unsafe_allow_html=True)


def fr_num(x: float, digits: int = 1) -> str:
    """Nombre à la française : virgule décimale, espace pour les milliers."""
    s = f"{x:,.{digits}f}".replace(",", " ").replace(".", ",")
    return s


FR_WARNINGS = [  # messages du contrôle qualité (src/preprocessing.py, en anglais pour le terminal)
    (r"Accepted images have (\d+) different sizes.*",
     r"Les images acceptées ont \1 tailles différentes : utilisez si possible un seul appareil "
     r"et une seule orientation."),
    (r"Only (\d+) accepted images \(< (\d+)\).*",
     r"Seulement \1 images acceptées (moins de \2) : COLMAP risque d'échouer. Prenez plus de vues."),
    (r"(\d+) images have >(\d+%) saturated pixels.*",
     r"\1 images ont plus de \2 de pixels saturés (souvent un fond blanc) : ces zones ne donnent "
     r"aucun point. Baissez l'exposition ou utilisez un fond texturé."),
    (r"(\d+)/(\d+) images are below blur_threshold.*",
     r"\1 images sur \2 sont sous le seuil de flou : le seuil est sans doute trop strict pour cet "
     r"appareil. Vérifiez la planche d'images, puis passez en mode relatif."),
]


def fr_warning(text: str) -> str:
    for pat, rep in FR_WARNINGS:
        if re.match(pat, text, flags=re.S):
            return re.sub(pat, rep, text, flags=re.S)
    return text


def badge(state: str) -> str:
    """Renvoie le HTML d'un badge d'état (à insérer dans st.markdown)."""
    label, color, sym = STATE.get(state, (state, MUTED, "•"))
    return (f'<span class="r3-badge" style="color:{color}"><span aria-hidden="true">{sym}</span>'
            f'{html.escape(label)}</span>')


def state_label(state: str | None) -> str:
    """Libellé français d'un état, pour les tableaux (symbole + texte)."""
    label, _, sym = STATE.get(state or "", (state or "–", MUTED, ""))
    return f"{sym} {label}".strip()


def empty_state(title: str, text: str, page=None, link_label: str = "", icon: str | None = None) -> None:
    """Zone vide : ce qui manque, à quoi sert la zone, et un lien direct pour la remplir."""
    st.markdown(f'<div class="r3-empty"><b>{html.escape(title)}</b><p>{html.escape(text)}</p></div>',
                unsafe_allow_html=True)
    if page is not None and link_label:
        st.page_link(page, label=link_label, icon=icon or ":material/arrow_forward:")


def qr_svg(url: str) -> str:
    """QR code en SVG (segno). Chaîne vide si segno n'est pas installé."""
    try:
        import io

        import segno
    except ImportError:
        return ""
    buf = io.BytesIO()
    segno.make(url, error="m").save(buf, kind="svg", scale=4, border=1, dark=INK, light=SURFACE,
                                    xmldecl=False, svgns=True, title=None)
    svg = buf.getvalue().decode()
    return re.sub(r'(width|height)="\d+(\.\d+)?"', "", svg, count=2).replace(
        "<svg", '<svg role="img" aria-label="QR code de l\'adresse"', 1)


def phone_panel(urls: list[str], hint: str) -> None:
    """Adresse à ouvrir depuis le téléphone (même Wi-Fi), avec un QR code à scanner."""
    if not urls:
        return
    qr = qr_svg(urls[0])
    st.markdown(
        f'<div class="r3-phone">{qr}<div><div class="k">Depuis le téléphone · même Wi-Fi</div>'
        + "".join(f'<div class="u">{html.escape(u)}</div>' for u in urls)
        + f'<div class="t">{html.escape(hint)}</div></div></div>', unsafe_allow_html=True)
