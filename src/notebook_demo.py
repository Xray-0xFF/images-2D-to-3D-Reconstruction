"""Live demo inside a notebook (Google Colab / Kaggle), with GPU when available.

The same pipeline as the Streamlit app (src/reconstruction.py) is run directly in the
notebook: input upload, live log of each stage, results displayed in the cells.
Everything stays inside the notebook UI (no tunnel, no external web UI), which is how
Colab expects free runtimes to be used.

On a CUDA runtime with `pycolmap-cuda12`, COLMAP's SIFT extraction and matching run on
the GPU automatically (Device.auto); dense Multi-View Stereo becomes available too.
"""

from __future__ import annotations

import json
import logging
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from src.config import load_config
from src.reconstruction import STAGE_LABELS_FR, run_pipeline
from src.video import VIDEO_EXTENSIONS

IMAGE_EXT = (".jpg", ".jpeg", ".png")


def environment() -> dict[str, Any]:
    """What this runtime offers: GPU, CUDA build of COLMAP."""
    info: dict[str, Any] = {"python": sys.version.split()[0]}
    try:
        import pycolmap
        info["pycolmap"] = pycolmap.__version__
        info["colmap_cuda"] = bool(getattr(pycolmap, "has_cuda", False))
    except ImportError:
        info["pycolmap"] = None
        info["colmap_cuda"] = False
    info["gpu"] = None
    if shutil.which("nvidia-smi"):
        import subprocess
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total",
                                  "--format=csv,noheader"], capture_output=True, text=True,
                                 timeout=10)
            info["gpu"] = out.stdout.strip() or None
        except (OSError, subprocess.SubprocessError):
            pass
    return info


def _log_to_cell() -> None:
    """Print pipeline progress in the notebook cell (and silence COLMAP's own logs)."""
    root = logging.getLogger()
    for h in list(root.handlers):
        root.removeHandler(h)
    h = logging.StreamHandler(sys.stdout)
    h.setFormatter(logging.Formatter("%(asctime)s  %(message)s", "%H:%M:%S"))
    root.addHandler(h)
    root.setLevel(logging.WARNING)
    logging.getLogger("job").setLevel(logging.INFO)
    try:
        import pycolmap
        pycolmap.logging.minloglevel = 2      # COLMAP: errors only
    except Exception:  # noqa: BLE001
        pass


def collect_input(paths: list[str | Path], inputs_root: Path, name: str,
                  max_photos: int = 40) -> tuple[Path, str]:
    """Copy uploaded files into a fresh input folder. Returns (input path, kind).

    One video -> that video. Photos -> at most max_photos, evenly spaced by file name.
    """
    paths = [Path(p) for p in paths]
    vids = [p for p in paths if p.suffix.lower() in VIDEO_EXTENSIONS]
    imgs = sorted(p for p in paths if p.suffix.lower() in IMAGE_EXT)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    folder = Path(inputs_root) / f"live_{stamp}_{name}"
    folder.mkdir(parents=True, exist_ok=True)
    if vids:
        dst = folder / vids[0].name
        shutil.copy2(vids[0], dst)
        return dst, "video"
    if len(imgs) < 3:
        raise ValueError("Envoyez une vidéo, ou au moins 3 photos (15 ou plus recommandées).")
    if len(imgs) > max_photos:
        idx = sorted({round(i * (len(imgs) - 1) / (max_photos - 1)) for i in range(max_photos)})
        print(f"{len(imgs)} photos reçues : {len(idx)} utilisées, réparties régulièrement.")
        imgs = [imgs[i] for i in idx]
    for p in imgs:
        shutil.copy2(p, folder / p.name)
    return folder, "images"


def run_live(input_path: Path, name: str, jobs_root: Path, mode: str = "rapide",
             n_frames: int = 30, kind: str | None = None) -> dict[str, Any]:
    """Run the full pipeline now and print each stage as it happens."""
    _log_to_cell()
    cfg = load_config()
    fast = mode.lower().startswith("rap")
    kind = kind or ("video" if Path(input_path).suffix.lower() in VIDEO_EXTENSIONS else "images")
    matcher = "sequential" if (fast and kind == "video") else "exhaustive"
    env = environment()
    print(f"GPU : {env.get('gpu') or 'aucun'} | COLMAP CUDA : {env['colmap_cuda']} | "
          f"mode {'Rapide' if fast else 'Qualité'} | appariement {matcher}")
    job_dir = Path(jobs_root) / f"{datetime.now():%Y%m%d-%H%M%S}_{name}"
    t0 = time.perf_counter()
    st = run_pipeline(Path(input_path), name, job_dir, cfg, matcher=matcher,
                      n_frames=n_frames, max_image_size=1024 if fast else 1600,
                      max_features=4096 if fast else 8192)
    st["job_dir"] = str(job_dir)
    st["wall_time_s"] = round(time.perf_counter() - t0, 1)
    st["environment"] = env
    (job_dir / "environment.json").write_text(json.dumps(env, indent=2))
    print(f"\n=> {st['state'].upper()} en {st['wall_time_s']} s")
    if st["state"] == "failed":
        print("Erreur :", st.get("error"))
    return st


def summary_table(st: dict[str, Any]) -> list[tuple[str, str]]:
    r = st.get("results", {})
    sfm, pre = r.get("sfm", {}), r.get("preprocess", {})
    rows = [("Images utilisées", str(pre.get("n_accepted", "–"))),
            ("Caméras retrouvées", f"{sfm.get('n_registered', '–')}/{pre.get('n_accepted', '–')}"),
            ("Points 3D", str(sfm.get("n_points3D", "–"))),
            ("Erreur de reprojection (px)", str(sfm.get("mean_reprojection_error_px", "–"))),
            ("Temps total (s)", str(r.get("total_time_s", "–")))]
    for k, v in st.get("timings_s", {}).items():
        rows.append((f"  {STAGE_LABELS_FR.get(k, k)} (s)", f"{v:.1f}"))
    sub = sfm.get("timings_s", {})
    for k in ("features", "matching", "mapping"):
        if k in sub:
            rows.append((f"    COLMAP {k} (s)", f"{sub[k]:.1f}"))
    if "sfm_fallback" in r:
        rows.append(("Remarque", "séquentiel insuffisant → relancé en exhaustif"))
    return rows


def show_results(st: dict[str, Any]) -> None:
    """Display metrics, intermediate figures and interactive 3D views in the notebook."""
    from IPython.display import Image, Markdown, display

    from src.visualization import plotly_figure
    job = Path(st["job_dir"])
    display(Markdown("\n".join(["| Mesure | Valeur |", "|---|---|"]
                               + [f"| {a} | {b} |" for a, b in summary_table(st)])))
    if st.get("state") != "done":
        return
    fig = job / "figures"
    for f, title in (("keypoints.jpg", "Points SIFT (1re image)"),
                     ("matches_sift.jpg", "Correspondances entre deux vues"),
                     ("dataset_contact_sheet.jpg", "Images utilisées")):
        if (fig / f).is_file():
            display(Markdown(f"**{title}**"))
            display(Image(filename=str(fig / f), width=900))
    display(Markdown("**Nuage de points 3D et caméras** (faites tourner avec la souris)"))
    plotly_figure(job / "colmap" / "sparse_points.ply", job / "colmap" / "cameras.json").show()
    mesh = job / "mesh" / "mesh.ply"
    if mesh.is_file():
        display(Markdown("**Maillage de Poisson** (construit depuis le nuage épars)"))
        plotly_figure(mesh=mesh).show()


def dense(st: dict[str, Any]) -> Path | None:
    """GPU only: dense MVS on the job's sparse model, then display the dense cloud."""
    from src.colmap_pipeline import dense_available, run_dense
    if not dense_available():
        print("MVS dense indisponible : COLMAP sans CUDA (installez pycolmap-cuda12 sur un GPU).")
        return None
    job = Path(st["job_dir"])
    t0 = time.perf_counter()
    fused = run_dense(job / "dataset" / "images", job / "colmap", max_image_size=1024,
                      progress=print)
    dt = time.perf_counter() - t0
    import open3d as o3d
    n = len(o3d.io.read_point_cloud(str(fused)).points)
    print(f"MVS dense : {n} points en {dt:.1f} s -> {fused}")
    from src.visualization import plotly_figure
    plotly_figure(fused, job / "colmap" / "cameras.json", point_size=1.0).show()
    return fused


def pack(st: dict[str, Any], out_dir: Path) -> Path:
    """Zip the job folder (without the large COLMAP database) for local import."""
    import zipfile
    job = Path(st["job_dir"])
    out = Path(out_dir) / f"{job.name}.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in job.rglob("*"):
            if f.is_file() and f.suffix != ".db":
                zf.write(f, Path(job.name) / f.relative_to(job))
    return out
