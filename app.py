"""Streamlit demo application.

    streamlit run app.py

Long operations run in a separate process (src/reconstruction.py); the app only
starts jobs and reads their status.json, so the interface never blocks.
Neural training is NOT run here: results trained on Colab are imported as a zip.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path

import streamlit as st

from src.config import PROJECT_ROOT, load_config, resolve_path
from ui_common import download, viewer, zip_bytes

CFG = load_config()
OUT = resolve_path(CFG["paths"]["outputs"])
INPUT = resolve_path(CFG["paths"]["input_images"])
OUT.mkdir(parents=True, exist_ok=True)
logging.basicConfig(filename=OUT / "app.log", level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("app")

st.set_page_config(page_title="Recon3D · Reconstruction 3D", page_icon="🧊", layout="wide")
from ui_theme import apply_theme, sidebar_brand  # noqa: E402
apply_theme()

PAGES = ["Démo en direct", "Une image → 3D", "Mon réseau de neurones", "Overview", "New reconstruction", "Jobs", "Results", "Neural rendering (Colab)",
         "Experiments"]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def env_status() -> dict[str, str]:
    status = {}
    for mod in ("cv2", "pycolmap", "open3d", "plotly"):
        try:
            m = __import__(mod)
            status[mod] = getattr(m, "__version__", "ok")
        except Exception as e:  # noqa: BLE001
            status[mod] = f"missing ({type(e).__name__})"
    try:
        import pycolmap
        status["dense MVS (CUDA)"] = "available" if pycolmap.has_cuda else "not available (CPU build)"
    except Exception:  # noqa: BLE001
        status["dense MVS (CUDA)"] = "not available"
    return status


def jobs():
    from src.reconstruction import list_jobs
    return list_jobs()


# --------------------------------------------------------------------------- #
# Pages
# --------------------------------------------------------------------------- #
def page_overview() -> None:
    st.title("3D object reconstruction from multiple 2D views")
    st.write("Master 2 IASD — Computer Vision and Image Processing. A hybrid pipeline: "
             "classical Structure-from-Motion recovers the cameras and a sparse 3D point cloud; "
             "a neural radiance field (Nerfacto) trained on a GPU synthesises novel views.")
    c1, c2 = st.columns([3, 2])
    with c1:
        st.subheader("Pipeline")
        st.markdown("""
| Step | Tool | Where |
|---|---|---|
| 1. Image validation (blur, exposure, size, duplicates) | OpenCV | this machine |
| 2. SIFT features, matching, geometric verification | COLMAP (pycolmap) | this machine |
| 3. Camera poses + sparse point cloud (incremental SfM, bundle adjustment) | COLMAP | this machine |
| 4. Surface (Poisson) and mesh diagnostics | Open3D | this machine |
| 5. Neural radiance field, novel views, PSNR/SSIM | Nerfstudio (Nerfacto) | Colab GPU |
| 6. Dense MVS (optional) | COLMAP CUDA | Colab GPU |
""")
        st.markdown('<p class="small">Novel-view quality (PSNR/SSIM) measures images, not '
                    'geometry. Geometric accuracy is only measured when a reference model '
                    'exists (synthetic dataset).</p>', unsafe_allow_html=True)
    with c2:
        st.subheader("Environment")
        for k, v in env_status().items():
            st.markdown(f"- **{k}**: {v}")
        js = jobs()
        st.metric("Reconstruction jobs", len(js))


def page_new() -> None:
    st.title("New reconstruction")
    name = st.text_input("Dataset name", value="object_v1",
                         help="Letters, digits, - and _ only").strip()
    source = st.radio("Images", ["Upload photos", "Existing folder", "Synthetic demo dataset"],
                      horizontal=True)
    input_dir: Path | None = None
    uploaded = []
    if source == "Upload photos":
        uploaded = st.file_uploader("Photos of one object (JPEG/PNG, 20–40 recommended)",
                                    type=["jpg", "jpeg", "png"], accept_multiple_files=True)
        if uploaded:
            st.caption(f"{len(uploaded)} files selected")
            cols = st.columns(8)
            for i, f in enumerate(uploaded[:24]):
                cols[i % 8].image(f, width="stretch")
            if len(uploaded) > 24:
                st.caption(f"… and {len(uploaded) - 24} more")
            if len(uploaded) < CFG["preprocessing"]["min_images"]:
                st.warning(f"Fewer than {CFG['preprocessing']['min_images']} images: "
                           "reconstruction will probably fail.")
    elif source == "Existing folder":
        folders = sorted(p for p in INPUT.iterdir() if p.is_dir()) if INPUT.is_dir() else []
        if folders:
            choice = st.selectbox("Folder in data/input_images", [p.name for p in folders])
            input_dir = INPUT / choice
            n = len([p for p in input_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")])
            st.caption(f"{n} images in {input_dir}")
        else:
            st.info("No folders in data/input_images yet.")
    else:
        st.write("Renders a textured box from 24 known viewpoints. Useful to test the pipeline "
                 "and to measure geometric accuracy against the exact ground truth.")
        n_views = st.slider("Number of views", 8, 48, 24, 4)

    with st.expander("Options"):
        matcher = st.selectbox("Matcher", ["exhaustive", "sequential"],
                               help="Exhaustive: all pairs (best for < 100 images). "
                                    "Sequential: neighbours only (video-like captures).")
        video = st.checkbox("Images are video frames: keep the sharpest frame of each group",
                            help="Sharpness is judged relative to neighbouring frames, so no "
                                 "blur threshold has to be tuned.")
        group = st.slider("Group size (frames)", 2, 10, 3, disabled=not video)
        use_abs = st.checkbox("Use an absolute blur threshold",
                              help="Default: an image is rejected only if it is much less "
                                   "sharp than the median image of the set.")
        blur_thr = st.number_input("Blur threshold", 0.0, 10000.0,
                                   float(CFG["preprocessing"]["blur_threshold"]),
                                   disabled=not use_abs)

    if st.button("Start reconstruction", type="primary", disabled=not name):
        try:
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            if source == "Upload photos":
                if not uploaded:
                    st.error("Upload images first.")
                    return
                input_dir = INPUT / f"{name}_{stamp}"
                input_dir.mkdir(parents=True)
                for f in uploaded:
                    (input_dir / Path(f.name).name).write_bytes(f.getbuffer())
            elif source == "Synthetic demo dataset":
                from src.synthetic import make_dataset
                input_dir = INPUT / f"synthetic_{stamp}"
                make_dataset(input_dir, n_views=n_views)
            if input_dir is None:
                st.error("Choose an input folder.")
                return
            from src.reconstruction import start_background_job
            job_dir = start_background_job(input_dir, name, matcher,
                                           sharpest_per=group if video else None,
                                           blur_threshold=blur_thr if use_abs else None)
            st.session_state["job"] = job_dir.name
            log.info("Started job %s on %s", job_dir.name, input_dir)
            st.success(f"Job started: {job_dir.name}. Follow it on the **Jobs** page.")
        except Exception as e:  # noqa: BLE001
            st.error(f"Could not start the job: {e}")
            log.exception("start job")


def page_jobs() -> None:
    st.title("Jobs")
    all_jobs = jobs()
    if not all_jobs:
        st.info("No jobs yet.")
        return
    ids = [j["job_id"] for j in all_jobs]
    default = ids.index(st.session_state["job"]) if st.session_state.get("job") in ids else 0
    jid = st.selectbox("Job", ids, index=default)
    st.session_state["job"] = jid
    job_status(jid)
    st.divider()
    st.dataframe([{k: j.get(k) for k in ("job_id", "name", "state", "stage", "updated", "error")}
                  for j in all_jobs], width="stretch", hide_index=True)


@st.fragment(run_every="2s")
def job_status(jid: str) -> None:
    from src.reconstruction import STAGES, jobs_root
    d = jobs_root() / jid
    try:
        s = json.loads((d / "status.json").read_text())
    except (OSError, json.JSONDecodeError):
        st.warning("Status not readable yet…")
        return
    state = s.get("state", "?")
    done = len(s.get("stages_done", []))
    st.progress(min(done / len(STAGES), 1.0),
                text=f"State: {state} — stage: {s.get('stage')} ({done}/{len(STAGES)})")
    if state == "failed":
        st.error(f"Failed: {s.get('error')}")
    elif state == "done":
        st.success("Finished. Open the **Results** page.")
    log_path = d / "log.txt"
    if log_path.is_file():
        lines = log_path.read_text(errors="replace").splitlines()
        st.code("\n".join(lines[-25:]) or "(empty)", language=None)


def page_results() -> None:
    st.title("Results")
    done = [j for j in jobs() if j.get("state") in ("done", "failed")]
    if not done:
        st.info("No finished job yet.")
        return
    ids = [j["job_id"] for j in done]
    default = ids.index(st.session_state["job"]) if st.session_state.get("job") in ids else 0
    jid = st.selectbox("Job", ids, index=default)
    j = next(x for x in done if x["job_id"] == jid)
    d = Path(j["job_dir"])
    r = j.get("results", {})
    if j.get("state") == "failed":
        st.error(f"This job failed: {j.get('error')}")

    pre, sfm = r.get("preprocess", {}), r.get("sfm", {})
    c = st.columns(5)
    c[0].metric("Input images", pre.get("n_input_files", "–"))
    c[1].metric("Accepted", pre.get("n_accepted", "–"))
    c[2].metric("Registered", f"{sfm.get('n_registered', '–')}"
                + (f" ({sfm['registration_ratio']:.0%})" if "registration_ratio" in sfm else ""))
    c[3].metric("3D points", sfm.get("n_points3D", "–"))
    c[4].metric("Reproj. error (px)", sfm.get("mean_reprojection_error_px", "–"))
    if pre.get("warnings"):
        for w in pre["warnings"]:
            st.warning(w)

    tab3d, tabimg, tabm, tabdl = st.tabs(["3D viewer", "Input images", "Metrics", "Downloads"])
    with tabimg:
        sheet = d / "figures" / "dataset_contact_sheet.jpg"
        if sheet.is_file():
            st.image(str(sheet), caption="Green = accepted, red = rejected")
    with tab3d:
        mode = st.radio("Show", ["Sparse cloud + cameras", "Mesh (Poisson from sparse cloud)"],
                        horizontal=True)
        if mode.startswith("Sparse"):
            viewer(d / "colmap" / "sparse_points.ply", d / "colmap" / "cameras.json", key="sp")
        else:
            m = r.get("mesh", {})
            if "files" in m:
                viewer(mesh=m["files"].get("ply"), key="me")
                st.caption("Built from the sparse cloud: global shape only. Holes and blobby "
                           "areas are expected where points are missing.")
            else:
                st.info(f"No mesh: {m.get('error', 'not generated')}")
    with tabm:
        if sfm:
            st.subheader("Structure-from-Motion")
            st.json({k: v for k, v in sfm.items() if not k.endswith(("_dir", "_ply", "_json"))})
        if "mesh" in r and "mesh" in r["mesh"]:
            st.subheader("Mesh diagnostics")
            st.json(r["mesh"]["mesh"])
        if "geometry" in r:
            st.subheader("Geometric accuracy (vs. ground truth)")
            st.json(r["geometry"])
    with tabdl:
        cols = st.columns(3)
        with cols[0]:
            download("Sparse point cloud (PLY)", d / "colmap" / "sparse_points.ply", "d1")
            download("Camera poses (JSON)", d / "colmap" / "cameras.json", "d2")
            download("SfM metrics (JSON)", d / "colmap" / "sfm_metrics.json", "d3")
        with cols[1]:
            for fmt in ("ply", "obj", "glb"):
                download(f"Mesh ({fmt.upper()})", d / "mesh" / f"mesh.{fmt}", f"m{fmt}")
        with cols[2]:
            download("Dataset for Colab (zip)", r.get("colab_zip"), "d4")
            st.download_button("Everything (zip)", zip_bytes(d), file_name=f"{jid}.zip",
                               width="stretch", key="d5")
        st.caption("Next step for neural rendering: upload the *Dataset for Colab* zip in "
                   "notebooks/training.ipynb, then import the results on the "
                   "**Neural rendering (Colab)** page.")


def page_nerf() -> None:
    from src.nerf_training import import_results, summarize_results
    st.title("Neural rendering (Colab results)")
    st.write("Training runs on a Colab GPU with `notebooks/training.ipynb`. This page imports "
             "the `nerf_results.zip` it produces. Nothing is shown unless it was actually "
             "produced by a training run.")
    with st.form("import"):
        name = st.text_input("Name", value="object_v1")
        up = st.file_uploader("nerf_results.zip", type=["zip"])
        if st.form_submit_button("Import") and up is not None:
            tmp = OUT / "tmp_upload.zip"
            tmp.write_bytes(up.getbuffer())
            try:
                import_results(tmp, name)
                st.success("Imported.")
                log.info("Imported NeRF results %s", name)
            except Exception as e:  # noqa: BLE001
                st.error(f"Import failed: {e}")
                log.exception("import")
            finally:
                tmp.unlink(missing_ok=True)

    root = OUT / "nerf"
    runs = sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []
    if not runs:
        st.info("No imported results yet.")
        return
    run = st.selectbox("Imported run", [p.name for p in runs])
    s = summarize_results(root / run)
    ti, ev = s.get("train_info") or {}, s.get("eval") or {}
    c = st.columns(5)
    c[0].metric("Iterations", ti.get("iterations", "–"))
    c[1].metric("Training time", f"{ti['train_time_s']/60:.1f} min" if "train_time_s" in ti else "–")
    c[2].metric("Peak GPU memory", f"{ti['peak_gpu_memory_mb']} MB" if "peak_gpu_memory_mb" in ti else "–")
    c[3].metric("PSNR (held-out)", f"{ev['psnr']:.2f} dB" if "psnr" in ev else "–")
    c[4].metric("SSIM (held-out)", f"{ev['ssim']:.3f}" if "ssim" in ev else "–")
    if ti.get("train_exit_code") not in (None, 0):
        st.error("Training did not finish normally (exit code "
                 f"{ti.get('train_exit_code')}); see train_log.txt.")
    for v in s["videos"]:
        st.video(v)
    if s["point_clouds"] or s["meshes"]:
        opts = s["point_clouds"] + s["meshes"]
        pick = st.selectbox("Exported geometry", opts, format_func=lambda p: Path(p).name)
        if pick in s["meshes"]:
            viewer(mesh=pick, key="nm")
        else:
            viewer(cloud=pick, key="nc")
        st.caption("Geometry extracted from a radiance field is approximate: good renders do "
                   "not imply an accurate surface.")
    with st.expander("Raw information"):
        st.json({"train_info": ti, "eval": ev})
    st.download_button("Download this run (zip)", zip_bytes(root / run), file_name=f"{run}_nerf.zip")


def page_experiments() -> None:
    st.title("Experiments")
    csv_path = OUT / "metrics" / "experiments.csv"
    st.write("Generated by `python scripts/run_experiments.py`. Each row is a real run.")
    if not csv_path.is_file():
        st.info("No experiments yet.")
        return
    import pandas as pd
    df = pd.read_csv(csv_path)
    st.dataframe(df, width="stretch", hide_index=True)
    figs = sorted((OUT / "metrics").glob("*.png"))
    for f in figs:
        st.image(str(f), caption=f.name)
    st.download_button("Download CSV", csv_path.read_bytes(), file_name="experiments.csv")


LABELS = {
    "Démo en direct": ":material/videocam: Démo en direct",
    "Une image → 3D": ":material/photo_camera: Une image → 3D",
    "Mon réseau de neurones": ":material/neurology: Mon réseau de neurones",
    "Overview": ":material/dashboard: Vue d'ensemble",
    "New reconstruction": ":material/add_box: Nouvelle reconstruction",
    "Jobs": ":material/pending_actions: Calculs",
    "Results": ":material/view_in_ar: Résultats",
    "Neural rendering (Colab)": ":material/cloud: Rendu neuronal (Colab)",
    "Experiments": ":material/monitoring: Expériences",
}
sidebar_brand()
page = st.sidebar.radio("Navigation", PAGES, format_func=lambda p: LABELS.get(p, p))
st.sidebar.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
st.sidebar.caption("COLMAP · Open3D · TripoSR · Streamlit")


def page_live() -> None:
    import live_demo
    live_demo.page()


def page_single_image() -> None:
    import single_image_page
    single_image_page.page()


def page_my_nerf() -> None:
    import nerf_page
    nerf_page.page()


{"Démo en direct": page_live, "Une image → 3D": page_single_image, "Mon réseau de neurones": page_my_nerf, "Overview": page_overview, "New reconstruction": page_new, "Jobs": page_jobs,
 "Results": page_results, "Neural rendering (Colab)": page_nerf,
 "Experiments": page_experiments}[page]()