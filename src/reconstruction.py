"""End-to-end local pipeline and background job runner.

One "job" = one input (a folder of photos OR one video file) processed in
outputs/jobs/<job_id>/:

    [frames]  video -> sharpest frames                      (only for a video)
    preprocess        validation, resize, contact sheet
    features_demo     SIFT keypoints + matches on one pair  (figures shown live)
    sfm               COLMAP: features, matching, poses, sparse cloud
    mesh              Poisson mesh (Open3D)
    export            Nerfstudio dataset + zip for Colab [+ accuracy if ground truth]

Progress, per-stage durations and results are written to status.json (atomically)
and log.txt, so the Streamlit app can follow the job live without blocking.

    python -m src.reconstruction --input data/input_images/mug_v1 --name mug_v1
    python -m src.reconstruction --input mug.mp4 --name mug_live --n-frames 30 \
        --matcher sequential --max-image-size 1024
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import time
import traceback
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

from src.config import PROJECT_ROOT, load_config, resolve_path

IMAGE_STAGES = ["preprocess", "features_demo", "sfm", "mesh", "export"]
VIDEO_STAGES = ["frames"] + IMAGE_STAGES
STAGES = IMAGE_STAGES  # backwards compatibility

STAGE_LABELS_FR = {
    "frames": "Extraction des images de la vidéo",
    "preprocess": "Contrôle qualité des images",
    "features_demo": "Points SIFT et appariement (une paire)",
    "sfm": "Structure-from-Motion (COLMAP)",
    "mesh": "Maillage de Poisson (Open3D)",
    "export": "Export (PLY, Nerfstudio, zip)",
}


def jobs_root(cfg: dict[str, Any] | None = None) -> Path:
    cfg = cfg or load_config()
    return resolve_path(cfg["paths"]["outputs"]) / "jobs"


def new_job_id(name: str) -> str:
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name)[:40] or "job"
    return f"{datetime.now():%Y%m%d-%H%M%S}_{safe}"


class Job:
    """Status/log bookkeeping for one pipeline run."""

    def __init__(self, job_dir: Path):
        self.dir = Path(job_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.status_path = self.dir / "status.json"
        self.log_path = self.dir / "log.txt"
        self.status: dict[str, Any] = (json.loads(self.status_path.read_text())
                                       if self.status_path.is_file() else {})
        self._t_stage = 0.0

    def update(self, **kw: Any) -> None:
        self.status.update(kw)
        self.status["updated"] = datetime.now().isoformat(timespec="seconds")
        tmp = self.status_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.status, indent=2))
        os.replace(tmp, self.status_path)        # atomic: the app never reads half a file

    def log(self, msg: str) -> None:
        line = f"{datetime.now():%H:%M:%S} {msg}"
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        logging.getLogger("job").info(msg)

    def begin(self, stage: str) -> None:
        self._t_stage = time.perf_counter()
        self.update(stage=stage, stage_started=time.time())
        self.log(f"--- {STAGE_LABELS_FR.get(stage, stage)}")

    def end(self, stage: str, results: dict[str, Any]) -> None:
        dt = round(time.perf_counter() - self._t_stage, 2)
        timings = dict(self.status.get("timings_s", {}))
        timings[stage] = dt
        done = list(self.status.get("stages_done", [])) + [stage]
        self.update(stages_done=done, timings_s=timings, results=results)
        self.log(f"    done in {dt:.1f} s")


def find_video(input_path: Path) -> Path | None:
    """Return the video to process: the path itself, or the only video in a folder
    that contains no images."""
    from src.video import VIDEO_EXTENSIONS, is_video
    p = Path(input_path)
    if is_video(p):
        return p
    if p.is_dir():
        vids = [f for f in p.iterdir() if f.suffix.lower() in VIDEO_EXTENSIONS]
        imgs = [f for f in p.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png")]
        if len(vids) == 1 and not imgs:
            return vids[0]
    return None


def run_pipeline(input_path: Path, name: str, job_dir: Path, cfg: dict[str, Any],
                 matcher: str = "exhaustive", mesh: bool = True, gt_dir: Path | None = None,
                 n_frames: int = 30, max_image_size: int | None = None,
                 relative_blur: float | None = None,
                 max_features: int = 8192) -> dict[str, Any]:
    """Run all local stages; never raises, failure is recorded in status.json.

    relative_blur: for photo input, reject only images whose sharpness is below this
    fraction of the median sharpness of the set (no absolute threshold to tune).
    """
    from src import colmap_pipeline, mesh_processing, preprocessing

    job = Job(job_dir)
    t_start = time.perf_counter()
    video = find_video(Path(input_path))
    stages = VIDEO_STAGES if video else IMAGE_STAGES
    max_size = int(max_image_size or cfg["preprocessing"]["max_side_px"])
    job.update(name=name, input_dir=str(input_path), state="running", stage=stages[0],
               stages=stages, stages_done=[], timings_s={}, error=None, results={},
               started=datetime.now().isoformat(timespec="seconds"),
               started_ts=time.time(),
               settings={"matcher": matcher, "max_image_size": max_size,
                         "max_features": max_features,
                         "n_frames": n_frames if video else None,
                         "input_type": "video" if video else "images"})
    results: dict[str, Any] = {}
    try:
        # 0. Video -> frames ----------------------------------------------
        image_source = Path(input_path)
        if video:
            from src.video import extract_frames
            job.begin("frames")
            ex = extract_frames(video, job.dir / "frames", n_frames=n_frames, candidates=3,
                                max_side=max_size, progress=job.log)
            results["frames"] = {"video": ex.video.__dict__, "n_extracted": ex.n_extracted,
                                 "frame_indices": ex.frame_indices, "time_s": ex.time_s}
            job.end("frames", results)
            image_source = job.dir / "frames"
            # Frames were already selected as the sharpest of their window: do not
            # reject them again with an absolute blur threshold.
            cfg = json.loads(json.dumps(cfg))
            cfg["preprocessing"]["reject_blurry"] = False
            cfg["preprocessing"]["blur_threshold"] = 0.0     # no misleading "blurry" flag
            cfg["preprocessing"]["relative_blur_factor"] = 0.0
            # The frame size is fixed by the video (e.g. 854x480): accept small frames.
            cfg["preprocessing"]["min_side_px"] = min(cfg["preprocessing"]["min_side_px"], 240)
            cfg["preprocessing"]["sharpest_per_window"] = 0
        elif relative_blur:
            cfg = json.loads(json.dumps(cfg))
            cfg["preprocessing"]["relative_blur_factor"] = float(relative_blur)

        # 1. Preprocess ---------------------------------------------------
        job.begin("preprocess")
        summary = preprocessing.prepare_dataset(image_source, "dataset", cfg, job.dir,
                                                figures_dir=job.dir / "figures", overwrite=True)
        results["preprocess"] = {k: summary[k] for k in ("n_input_files", "n_accepted",
                                                          "n_rejected", "warnings")}
        job.log(f"Accepted {summary['n_accepted']}/{summary['n_input_files']} images")
        job.end("preprocess", results)
        if summary["n_accepted"] < 3:
            raise RuntimeError("Fewer than 3 usable images after preprocessing "
                               "(see the contact sheet and the warnings)")
        img_dir = job.dir / "dataset" / "images"
        masks = job.dir / "dataset" / "masks"

        # 2. Illustration: keypoints and matches on one pair ---------------
        job.begin("features_demo")
        try:
            results["features_demo"] = _features_demo(img_dir, job.dir / "figures")
            job.log(f"{results['features_demo']['keypoints_img1']} SIFT keypoints, "
                    f"{results['features_demo']['ratio_matches']} matches, "
                    f"{results['features_demo']['f_inliers']} geometric inliers")
        except Exception as e:  # noqa: BLE001 - illustration only
            results["features_demo"] = {"error": str(e)}
            job.log(f"Illustration skipped: {e}")
        job.end("features_demo", results)

        # 3. SfM ----------------------------------------------------------
        job.begin("sfm")
        sfm_args = dict(max_image_size=max_size, max_num_features=max_features,
                        mask_dir=masks if masks.is_dir() else None, progress=job.log)
        try:
            sfm = colmap_pipeline.run_sfm(img_dir, job.dir / "colmap", matcher=matcher, **sfm_args)
        except colmap_pipeline.ReconstructionError:
            if matcher != "sequential":
                raise
            sfm = None
        # Sequential matching only compares neighbouring frames: if it leaves images
        # unregistered (or fails), retry once with exhaustive matching (all pairs).
        if matcher == "sequential" and (sfm is None or sfm.registration_ratio < 0.8):
            first = "failed" if sfm is None else f"{sfm.n_registered}/{sfm.n_input_images}"
            job.log(f"Sequential matching registered {first} images: retrying with "
                    "exhaustive matching")
            sfm = colmap_pipeline.run_sfm(img_dir, job.dir / "colmap", matcher="exhaustive",
                                          **sfm_args)
            results["sfm_fallback"] = {"first_try": first, "matcher_used": "exhaustive"}
        results["sfm"] = {k: v for k, v in sfm.__dict__.items() if k != "workspace"}
        job.end("sfm", results)

        # 4. Mesh (best effort) -------------------------------------------
        job.begin("mesh")
        if mesh:
            try:
                rep = mesh_processing.cloud_to_mesh(Path(sfm.sparse_ply), job.dir / "mesh", depth=8)
                results["mesh"] = rep
                job.log(f"Mesh: {rep['mesh'].get('triangles', 0)} triangles")
            except Exception as e:  # noqa: BLE001 - a mesh failure must not lose the SfM result
                results["mesh"] = {"error": str(e)}
                job.log(f"Mesh step failed (SfM result kept): {e}")
        job.end("mesh", results)

        # 5. Export -------------------------------------------------------
        job.begin("export")
        colmap_pipeline.export_nerfstudio(Path(sfm.sparse_model_dir), img_dir, job.dir / "nerfstudio")
        results["nerfstudio_export"] = str(job.dir / "nerfstudio")
        gt = gt_dir or (Path(input_path) / "ground_truth")
        if gt.is_dir() and (gt / "cameras.json").is_file():
            from src.evaluation import evaluate_geometry
            job.log("Ground truth found: evaluating geometric accuracy")
            results["geometry"] = _evaluate_with_manifest(job.dir, gt, evaluate_geometry)
        from src.nerf_training import package_for_colab
        zip_path = package_for_colab(job.dir / "nerfstudio", job.dir / f"{name}_nerfstudio.zip",
                                     Path(sfm.sparse_model_dir))
        results["colab_zip"] = str(zip_path)
        job.end("export", results)

        results["total_time_s"] = round(time.perf_counter() - t_start, 2)
        job.update(state="done", stage="done", results=results)
        job.log(f"Finished in {results['total_time_s']} s")
    except Exception as e:  # noqa: BLE001
        job.log("ERROR: " + str(e))
        job.log(traceback.format_exc())
        results["total_time_s"] = round(time.perf_counter() - t_start, 2)
        job.update(state="failed", error=str(e), results=results)
    return job.status


def _features_demo(img_dir: Path, fig_dir: Path) -> dict[str, Any]:
    """SIFT keypoints on the first image and matches between two neighbouring views."""
    import cv2

    from src.feature_matching import run_pair
    imgs = sorted(img_dir.glob("*.jpg"))
    if len(imgs) < 2:
        raise ValueError("need two images")
    fig_dir.mkdir(parents=True, exist_ok=True)
    img = cv2.imread(str(imgs[0]))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    kps = cv2.SIFT_create(nfeatures=4000).detect(gray, None)
    vis = cv2.drawKeypoints(img, kps, None, color=(0, 200, 255),
                            flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    cv2.imwrite(str(fig_dir / "keypoints.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 85])
    second = imgs[min(2, len(imgs) - 1)]           # a slightly wider baseline than i+1
    r = run_pair(imgs[0], second, fig_dir, "sift")
    return {"pair": [imgs[0].name, second.name], "keypoints_img1": r.keypoints_1,
            "ratio_matches": r.ratio_matches, "f_inliers": r.f_inliers,
            "inlier_ratio": r.inlier_ratio, "rotation_deg": r.rotation_deg,
            "planar_warning": r.planar_warning}


def _evaluate_with_manifest(job_dir: Path, gt_dir: Path, evaluate) -> dict[str, Any]:
    manifest = json.loads((job_dir / "dataset" / "manifest.json").read_text())
    rename = {q["output_name"]: q["source"] for q in manifest["images"] if q["accepted"]}
    cams = json.loads((job_dir / "colmap" / "cameras.json").read_text())
    for c in cams["cameras"]:
        c["name"] = rename.get(c["name"], c["name"])
    tmp = job_dir / "colmap_eval"
    tmp.mkdir(exist_ok=True)
    (tmp / "cameras.json").write_text(json.dumps(cams))
    shutil.copy2(job_dir / "colmap" / "sparse_points.ply", tmp / "sparse_points.ply")
    res = evaluate(tmp, gt_dir)
    (job_dir / "geometry_eval.json").write_text(json.dumps(res, indent=2))
    return res


def start_background_job(input_path: Path, name: str, matcher: str = "exhaustive",
                         config: str | None = None, sharpest_per: int | None = None,
                         blur_threshold: float | None = None, n_frames: int | None = None,
                         max_image_size: int | None = None,
                         max_features: int | None = None) -> Path:
    """Launch the pipeline in a separate process and return the job folder immediately."""
    job_dir = jobs_root() / new_job_id(name)
    Job(job_dir).update(name=name, state="queued", stage="queued", input_dir=str(input_path),
                        started_ts=time.time())
    cmd = [sys.executable, "-m", "src.reconstruction", "--input", str(input_path),
           "--name", name, "--job-dir", str(job_dir), "--matcher", matcher]
    if config:
        cmd += ["--config", config]
    if sharpest_per:
        cmd += ["--sharpest-per", str(sharpest_per)]
    if blur_threshold is not None:
        cmd += ["--blur-threshold", str(blur_threshold)]
    if n_frames:
        cmd += ["--n-frames", str(n_frames)]
    if max_image_size:
        cmd += ["--max-image-size", str(max_image_size)]
    if max_features:
        cmd += ["--max-features", str(max_features)]
    with open(job_dir / "process.log", "w") as out:
        proc = subprocess.Popen(cmd, cwd=PROJECT_ROOT, stdout=out, stderr=subprocess.STDOUT,
                                start_new_session=True)
    Job(job_dir).update(pid=proc.pid)
    return job_dir


def process_alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
    except (OSError, ValueError):
        return False
    try:  # a finished child that was not reaped is a zombie: treat as dead
        with open(f"/proc/{int(pid)}/stat") as f:
            return f.read().split()[2] != "Z"
    except OSError:
        return True


def list_jobs() -> list[dict[str, Any]]:
    root = jobs_root()
    if not root.is_dir():
        return []
    out = []
    for d in sorted(root.iterdir(), reverse=True):
        s = d / "status.json"
        if s.is_file():
            try:
                st = json.loads(s.read_text())
            except json.JSONDecodeError:
                continue
            st["job_dir"] = str(d)
            st["job_id"] = d.name
            out.append(st)
    return out


def zip_dir(folder: Path, zip_path: Path, exclude_ext: tuple[str, ...] = (".db",)) -> Path:
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in Path(folder).rglob("*"):
            if p.is_file() and p.suffix not in exclude_ext and p != zip_path:
                zf.write(p, p.relative_to(folder))
    return zip_path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run the full local pipeline")
    ap.add_argument("--input", required=True, help="Folder of photos, or one video file")
    ap.add_argument("--name", required=True)
    ap.add_argument("--job-dir", default=None)
    ap.add_argument("--matcher", choices=["exhaustive", "sequential"], default="exhaustive")
    ap.add_argument("--config", default=None)
    ap.add_argument("--no-mesh", action="store_true")
    ap.add_argument("--gt", default=None, help="Ground-truth folder (cameras.json + scene.ply)")
    ap.add_argument("--sharpest-per", type=int, default=None, metavar="N",
                    help="Photo folder of video frames: keep the sharpest of every N frames")
    ap.add_argument("--blur-threshold", type=float, default=None)
    ap.add_argument("--n-frames", type=int, default=30, help="Frames to extract from a video")
    ap.add_argument("--max-image-size", type=int, default=None,
                    help="Longest image side used for SfM (smaller = faster)")
    ap.add_argument("--max-features", type=int, default=8192,
                    help="SIFT features per image (fewer = much faster matching)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(args.config)
    if args.sharpest_per is not None:
        cfg["preprocessing"]["sharpest_per_window"] = args.sharpest_per
    if args.blur_threshold is not None:
        cfg["preprocessing"]["blur_threshold"] = args.blur_threshold
        cfg["preprocessing"]["relative_blur_factor"] = 0.0   # explicit => absolute mode
    if args.max_image_size:
        cfg["preprocessing"]["max_side_px"] = args.max_image_size
    job_dir = Path(args.job_dir) if args.job_dir else jobs_root(cfg) / new_job_id(args.name)
    st = run_pipeline(resolve_path(args.input), args.name, job_dir, cfg, args.matcher,
                      not args.no_mesh, resolve_path(args.gt) if args.gt else None,
                      n_frames=args.n_frames, max_image_size=args.max_image_size,
                      max_features=args.max_features)
    print(json.dumps({"job_dir": str(job_dir), "state": st["state"], "error": st.get("error"),
                      "timings_s": st.get("timings_s"),
                      "total_time_s": st.get("results", {}).get("total_time_s")}, indent=2))
    return 0 if st["state"] == "done" else 1


if __name__ == "__main__":
    raise SystemExit(main())
