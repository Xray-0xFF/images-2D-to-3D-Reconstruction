"""Structure-from-Motion (and optional Multi-View Stereo) with pycolmap.

Steps (COLMAP terminology):
  1. feature extraction  : SIFT keypoints + descriptors per image      -> database.db
  2. feature matching    : exhaustive or sequential pairs, ratio test,
                           geometric verification (F / E / H + RANSAC) -> database.db
  3. incremental mapping : initial pair, image registration (PnP),
                           triangulation, bundle adjustment            -> sparse/<k>/
  4. export              : sparse point cloud (PLY), camera poses (JSON), metrics
  5. dense MVS (optional): undistortion, PatchMatch stereo, fusion     -> dense/fused.ply
                           ** requires pycolmap built with CUDA ** (e.g. Colab).

    python -m src.colmap_pipeline --images data/processed_images/mug_v1/images \
        --workspace outputs/colmap/mug_v1
"""

from __future__ import annotations

import argparse
import json
import logging
import resource
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

log = logging.getLogger(__name__)

try:
    import pycolmap
except ImportError:  # pragma: no cover - reported by check_env / app
    pycolmap = None


class ReconstructionError(RuntimeError):
    """Raised when SfM produces no usable model."""


@dataclass
class SfMResult:
    workspace: str
    n_input_images: int = 0
    n_registered: int = 0
    registration_ratio: float = 0.0
    n_points3D: int = 0
    mean_reprojection_error_px: float = 0.0
    mean_track_length: float = 0.0
    mean_observations_per_image: float = 0.0
    n_models: int = 0
    camera_model: str = ""
    camera_params: list[float] = field(default_factory=list)
    timings_s: dict[str, float] = field(default_factory=dict)
    peak_rss_mb: float = 0.0
    success: bool = False
    unregistered_images: list[str] = field(default_factory=list)
    sparse_model_dir: str = ""
    sparse_ply: str = ""
    cameras_json: str = ""


def peak_rss_mb() -> float:
    """Peak resident memory of this process (Linux reports KiB)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _require_pycolmap() -> None:
    if pycolmap is None:
        raise ImportError("pycolmap is not installed: pip install pycolmap")


def cam_from_world(image: Any) -> Any:
    """pycolmap >= 3.12 exposes a method, older versions a property."""
    cfw = image.cam_from_world
    return cfw() if callable(cfw) else cfw


def pose_matrices(image: Any) -> tuple[np.ndarray, np.ndarray]:
    """Return (R_world_to_cam 3x3, t 3) for a registered pycolmap image."""
    m = np.asarray(cam_from_world(image).matrix())  # 3x4 [R|t]
    return m[:, :3], m[:, 3]


def run_sfm(image_dir: Path, workspace: Path, matcher: str = "exhaustive",
            camera_model: str = "SIMPLE_RADIAL", single_camera: bool = True,
            max_image_size: int = 1600, max_num_features: int = 8192,
            num_threads: int = -1, mask_dir: Path | None = None,
            overwrite: bool = True,
            progress: Callable[[str], None] | None = None) -> SfMResult:
    """Run feature extraction, matching and incremental mapping; export results."""
    _require_pycolmap()
    say = progress or (lambda msg: log.info(msg))
    image_dir = Path(image_dir)
    workspace = Path(workspace)
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Image folder not found: {image_dir}")
    images = sorted(p.name for p in image_dir.iterdir()
                    if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if len(images) < 3:
        raise ReconstructionError(f"Need at least 3 images, found {len(images)} in {image_dir}")
    if workspace.exists() and overwrite:
        shutil.rmtree(workspace)
    workspace.mkdir(parents=True, exist_ok=True)
    db = workspace / "database.db"
    sparse_root = workspace / "sparse"
    sparse_root.mkdir(exist_ok=True)

    res = SfMResult(workspace=str(workspace), n_input_images=len(images))
    t0 = time.perf_counter()

    # 1. Features ---------------------------------------------------------
    say(f"[1/4] Extracting SIFT features from {len(images)} images")
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = camera_model
    if mask_dir is not None and Path(mask_dir).is_dir():
        reader.mask_path = str(mask_dir)
    ext = pycolmap.FeatureExtractionOptions()
    ext.max_image_size = max_image_size
    ext.num_threads = num_threads
    ext.sift.max_num_features = max_num_features
    pycolmap.extract_features(
        db, image_dir,
        camera_mode=pycolmap.CameraMode.SINGLE if single_camera else pycolmap.CameraMode.AUTO,
        reader_options=reader, extraction_options=ext, device=pycolmap.Device.auto)
    res.timings_s["features"] = round(time.perf_counter() - t0, 2)

    # 2. Matching ---------------------------------------------------------
    t1 = time.perf_counter()
    say(f"[2/4] Matching features ({matcher})")
    mopts = pycolmap.FeatureMatchingOptions()
    mopts.num_threads = num_threads
    if matcher == "sequential":
        pycolmap.match_sequential(db, matching_options=mopts)
    elif matcher == "exhaustive":
        pycolmap.match_exhaustive(db, matching_options=mopts)
    else:
        raise ValueError("matcher must be 'exhaustive' or 'sequential'")
    res.timings_s["matching"] = round(time.perf_counter() - t1, 2)

    # 3. Mapping ----------------------------------------------------------
    t2 = time.perf_counter()
    say("[3/4] Incremental mapping (registration, triangulation, bundle adjustment)")
    opts = pycolmap.IncrementalPipelineOptions()
    opts.num_threads = num_threads
    maps = pycolmap.incremental_mapping(db, image_dir, sparse_root, options=opts)
    res.timings_s["mapping"] = round(time.perf_counter() - t2, 2)
    res.n_models = len(maps)
    if not maps:
        res.timings_s["total"] = round(time.perf_counter() - t0, 2)
        res.peak_rss_mb = round(peak_rss_mb(), 1)
        _write_json(workspace / "sfm_metrics.json", asdict(res))
        raise ReconstructionError(
            "COLMAP could not initialise a model. Typical causes: too little overlap, "
            "textureless or reflective object, too few images. See docs/capture_guide.md.")

    best_id = max(maps, key=lambda k: maps[k].num_reg_images())
    rec = maps[best_id]

    # 4. Export -----------------------------------------------------------
    say("[4/4] Exporting sparse model, point cloud and camera poses")
    best_dir = workspace / "sparse_best"
    best_dir.mkdir(exist_ok=True)
    rec.write(best_dir)                       # binary COLMAP model
    ply = workspace / "sparse_points.ply"
    rec.export_PLY(str(ply))
    cams = export_cameras(rec, workspace / "cameras.json")

    registered = {img.name for img in rec.images.values() if img.has_pose}
    cam = next(iter(rec.cameras.values()))
    res.n_registered = len(registered)
    res.registration_ratio = round(len(registered) / len(images), 3)
    res.n_points3D = rec.num_points3D()
    res.mean_reprojection_error_px = round(float(rec.compute_mean_reprojection_error()), 4)
    res.mean_track_length = round(float(rec.compute_mean_track_length()), 3)
    res.mean_observations_per_image = round(float(rec.compute_mean_observations_per_reg_image()), 1)
    res.camera_model = cam.model.name
    res.camera_params = [round(float(v), 4) for v in cam.params]
    res.unregistered_images = sorted(set(images) - registered)
    res.sparse_model_dir = str(best_dir)
    res.sparse_ply = str(ply)
    res.cameras_json = str(cams)
    res.success = res.n_registered >= 3 and res.n_points3D > 0
    res.timings_s["total"] = round(time.perf_counter() - t0, 2)
    res.peak_rss_mb = round(peak_rss_mb(), 1)
    _write_json(workspace / "sfm_metrics.json", asdict(res))
    say(f"Registered {res.n_registered}/{res.n_input_images} images, "
        f"{res.n_points3D} points, reprojection error {res.mean_reprojection_error_px:.3f} px")
    return res


def export_cameras(rec: Any, path: Path) -> Path:
    """Write camera centres and orientations (world frame) for plotting/evaluation."""
    out = []
    for img in sorted(rec.images.values(), key=lambda i: i.name):
        if not img.has_pose:
            continue
        R, t = pose_matrices(img)
        out.append({"name": img.name, "center": (-R.T @ t).tolist(),
                    "R_world_to_cam": R.tolist(), "camera_id": int(img.camera_id)})
    _write_json(path, {"cameras": out})
    return path


def load_reconstruction(model_dir: Path) -> Any:
    _require_pycolmap()
    return pycolmap.Reconstruction(str(model_dir))


# --------------------------------------------------------------------------- #
# Dense reconstruction (CUDA only)
# --------------------------------------------------------------------------- #
def dense_available() -> bool:
    return pycolmap is not None and bool(getattr(pycolmap, "has_cuda", False))


def run_dense(image_dir: Path, workspace: Path, max_image_size: int = 1200,
              progress: Callable[[str], None] | None = None) -> Path:
    """Undistort -> PatchMatch stereo -> stereo fusion. Returns fused.ply.

    Raises RuntimeError when pycolmap has no CUDA (the case on a CPU laptop):
    use the Colab notebook, or rely on the sparse cloud / Nerfstudio export.
    """
    _require_pycolmap()
    say = progress or (lambda msg: log.info(msg))
    if not dense_available():
        raise RuntimeError("Dense MVS needs pycolmap with CUDA (PatchMatch stereo is GPU-only). "
                           "Run it on Colab (notebooks/training.ipynb, optional section).")
    workspace = Path(workspace)
    dense = workspace / "dense"
    say("[dense 1/3] Undistorting images")
    pycolmap.undistort_images(dense, workspace / "sparse_best", image_dir)
    say("[dense 2/3] PatchMatch stereo (GPU)")
    pm = pycolmap.PatchMatchOptions()
    pm.max_image_size = max_image_size
    pycolmap.patch_match_stereo(dense, options=pm)
    say("[dense 3/3] Stereo fusion")
    fused = dense / "fused.ply"
    pycolmap.stereo_fusion(fused, dense)
    return fused


# --------------------------------------------------------------------------- #
# Export to Nerfstudio (transforms.json)
# --------------------------------------------------------------------------- #
def export_nerfstudio(model_dir: Path, image_dir: Path, out_dir: Path,
                      copy_images: bool = True) -> Path:
    """Write a Nerfstudio dataset (images/ + transforms.json + sparse_pc.ply).

    Follows the conversion used by Nerfstudio's own COLMAP import: camera-to-world
    matrices, OpenCV -> OpenGL camera axes, and a world-axis permutation recorded
    in "applied_transform". Nerfstudio then re-centres and re-orients the scene.
    Only one shared camera is supported here (single_camera=True in run_sfm).
    """
    rec = load_reconstruction(model_dir)
    out_dir = Path(out_dir)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    if len(rec.cameras) != 1:
        raise ValueError("export_nerfstudio expects a single shared camera model")
    cam = next(iter(rec.cameras.values()))
    data: dict[str, Any] = {"w": int(cam.width), "h": int(cam.height), "camera_model": "OPENCV"}
    data.update(_intrinsics(cam.model.name, [float(v) for v in cam.params]))

    applied = np.eye(4)[:3, :][[0, 2, 1], :]
    applied[2, :] *= -1
    frames = []
    for img in sorted(rec.images.values(), key=lambda i: i.name):
        if not img.has_pose:
            continue
        R, t = pose_matrices(img)
        w2c = np.eye(4)
        w2c[:3, :3], w2c[:3, 3] = R, t
        c2w = np.linalg.inv(w2c)
        c2w[0:3, 1:3] *= -1            # OpenCV (y down, z fwd) -> OpenGL (y up, z back)
        c2w = c2w[[0, 2, 1, 3], :]     # world axis permutation (== applied_transform)
        c2w[2, :] *= -1
        src = Path(image_dir) / img.name
        dst = out_dir / "images" / img.name
        if copy_images and not dst.exists():
            shutil.copy2(src, dst)
        frames.append({"file_path": f"images/{img.name}", "transform_matrix": c2w.tolist(),
                       "colmap_im_id": int(img.image_id)})
    data["frames"] = frames
    data["applied_transform"] = applied.tolist()

    # Sparse points in the same (transformed) world frame, for optional initialisation.
    pts = np.array([p.xyz for p in rec.points3D.values()])
    cols = np.array([p.color for p in rec.points3D.values()], dtype=np.uint8)
    if len(pts):
        pts_t = (applied[:, :3] @ pts.T).T + applied[:, 3]
        _write_ply_points(out_dir / "sparse_pc.ply", pts_t, cols)
        data["ply_file_path"] = "sparse_pc.ply"
    _write_json(out_dir / "transforms.json", data)
    return out_dir / "transforms.json"


def _intrinsics(model: str, p: list[float]) -> dict[str, float]:
    """Map COLMAP camera parameters to Nerfstudio's OPENCV keys."""
    if model == "SIMPLE_PINHOLE":
        f, cx, cy = p
        return {"fl_x": f, "fl_y": f, "cx": cx, "cy": cy, "k1": 0, "k2": 0, "p1": 0, "p2": 0}
    if model == "PINHOLE":
        fx, fy, cx, cy = p
        return {"fl_x": fx, "fl_y": fy, "cx": cx, "cy": cy, "k1": 0, "k2": 0, "p1": 0, "p2": 0}
    if model == "SIMPLE_RADIAL":
        f, cx, cy, k = p
        return {"fl_x": f, "fl_y": f, "cx": cx, "cy": cy, "k1": k, "k2": 0, "p1": 0, "p2": 0}
    if model == "RADIAL":
        f, cx, cy, k1, k2 = p
        return {"fl_x": f, "fl_y": f, "cx": cx, "cy": cy, "k1": k1, "k2": k2, "p1": 0, "p2": 0}
    if model == "OPENCV":
        fx, fy, cx, cy, k1, k2, p1, p2 = p
        return {"fl_x": fx, "fl_y": fy, "cx": cx, "cy": cy, "k1": k1, "k2": k2, "p1": p1, "p2": p2}
    raise ValueError(f"Unsupported camera model for Nerfstudio export: {model}")


def _write_ply_points(path: Path, pts: np.ndarray, cols: np.ndarray) -> None:
    header = ["ply", "format ascii 1.0", f"element vertex {len(pts)}",
              "property float x", "property float y", "property float z",
              "property uchar red", "property uchar green", "property uchar blue", "end_header"]
    body = [f"{x:.6f} {y:.6f} {z:.6f} {r} {g} {b}" for (x, y, z), (r, g, b) in zip(pts, cols)]
    path.write_text("\n".join(header + body) + "\n")


def _write_json(path: Path, obj: Any) -> None:
    Path(path).write_text(json.dumps(obj, indent=2))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="COLMAP SfM with pycolmap")
    ap.add_argument("--images", required=True)
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--matcher", choices=["exhaustive", "sequential"], default="exhaustive")
    ap.add_argument("--camera-model", default="SIMPLE_RADIAL")
    ap.add_argument("--max-image-size", type=int, default=1600)
    ap.add_argument("--max-features", type=int, default=8192)
    ap.add_argument("--masks", default=None, help="COLMAP mask folder (optional)")
    ap.add_argument("--dense", action="store_true", help="Also run dense MVS (CUDA only)")
    ap.add_argument("--nerfstudio-out", default=None, help="Write a Nerfstudio dataset here")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    from src.config import resolve_path
    imgs, ws = resolve_path(args.images), resolve_path(args.workspace)
    try:
        res = run_sfm(imgs, ws, args.matcher, args.camera_model,
                      max_image_size=args.max_image_size, max_num_features=args.max_features,
                      mask_dir=resolve_path(args.masks) if args.masks else None)
    except (ReconstructionError, FileNotFoundError) as e:
        log.error("%s", e)
        return 1
    print(json.dumps({k: v for k, v in asdict(res).items() if k != "unregistered_images"}, indent=2))
    if args.dense:
        try:
            print("Dense point cloud:", run_dense(imgs, ws))
        except RuntimeError as e:
            log.warning("%s", e)
    if args.nerfstudio_out:
        print("Nerfstudio dataset:", export_nerfstudio(Path(res.sparse_model_dir), imgs,
                                                       resolve_path(args.nerfstudio_out)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
