"""Evaluation: SfM metrics, geometric accuracy against a reference, NeRF metrics.

What each metric does and does NOT show:
  * registration ratio / #points / reprojection error -> internal consistency of SfM,
    not accuracy (a wrong model can have low reprojection error);
  * camera-centre error and point-to-surface distance after a similarity alignment
    -> geometric accuracy, only when a reference exists (synthetic dataset or a scan);
    SfM is defined up to scale, so errors are reported after scale alignment, and in
    units of the reference (e.g. % of the object size);
  * PSNR / SSIM / LPIPS from ns-eval -> image quality on held-out views, NOT geometry.

    python -m src.evaluation geometry --workspace outputs/colmap/synthetic_box \
        --gt data/input_images/synthetic_box/ground_truth
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np


# --------------------------------------------------------------------------- #
# Alignment
# --------------------------------------------------------------------------- #
def umeyama(src: np.ndarray, dst: np.ndarray, with_scale: bool = True
            ) -> tuple[float, np.ndarray, np.ndarray]:
    """Least-squares similarity (s, R, t) with dst ≈ s R src + t (Umeyama, 1991)."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    if src.shape != dst.shape or src.shape[0] < 3:
        raise ValueError("need >= 3 corresponding points with identical shapes")
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    var_s = (xs ** 2).sum() / len(src)
    s = float(np.trace(np.diag(D) @ S) / var_s) if with_scale else 1.0
    t = mu_d - s * R @ mu_s
    return s, R, t


def apply_similarity(pts: np.ndarray, s: float, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    return s * (R @ np.asarray(pts, float).T).T + t


# --------------------------------------------------------------------------- #
# Geometry evaluation against ground truth
# --------------------------------------------------------------------------- #
def evaluate_geometry(workspace: Path, gt_dir: Path) -> dict[str, Any]:
    """Align SfM cameras to reference cameras, then measure camera and surface errors.

    gt_dir must contain cameras.json (names + centres) and scene.ply (reference mesh),
    as produced by src/synthetic.py.
    """
    import open3d as o3d

    workspace, gt_dir = Path(workspace), Path(gt_dir)
    est = json.loads((workspace / "cameras.json").read_text())["cameras"]
    gt = json.loads((gt_dir / "cameras.json").read_text())
    gt_centers = {c["name"]: np.array(c["center"]) for c in gt["cameras"]}
    common = [c for c in est if c["name"] in gt_centers]
    if len(common) < 3:
        raise ValueError("fewer than 3 cameras in common with the ground truth")
    src = np.array([c["center"] for c in common])
    dst = np.array([gt_centers[c["name"]] for c in common])
    s, R, t = umeyama(src, dst)
    cam_err = np.linalg.norm(apply_similarity(src, s, R, t) - dst, axis=1)

    # Rotation error per camera (degrees), after alignment.
    gt_R = {c["name"]: np.array(c["R_world_to_cam"]) for c in gt["cameras"]}
    rot_err = []
    for c in common:
        R_est_aligned = np.array(c["R_world_to_cam"]) @ R.T
        dR = R_est_aligned @ gt_R[c["name"]].T
        rot_err.append(np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1))))

    pcd = o3d.io.read_point_cloud(str(workspace / "sparse_points.ply"))
    pts = apply_similarity(np.asarray(pcd.points), s, R, t)
    mesh = o3d.io.read_triangle_mesh(str(gt_dir / "scene.ply"))
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    d = scene.compute_distance(o3d.core.Tensor(pts.astype(np.float32))).numpy()
    scale_ref = float(np.linalg.norm(gt.get("box_size", [1, 1, 1])))

    return {
        "n_cameras_compared": len(common),
        "similarity_scale": round(s, 6),
        "camera_center_error": {"mean": float(cam_err.mean()), "median": float(np.median(cam_err)),
                                "max": float(cam_err.max())},
        "camera_rotation_error_deg": {"mean": float(np.mean(rot_err)),
                                      "max": float(np.max(rot_err))},
        "point_to_surface": {"n_points": int(len(d)), "mean": float(d.mean()),
                             "median": float(np.median(d)), "p90": float(np.quantile(d, 0.9)),
                             "within_1pct_object_size": float((d < 0.01 * scale_ref).mean())},
        "reference_object_diagonal": scale_ref,
        "units": "ground-truth units (object diagonal given for scale)",
    }


# --------------------------------------------------------------------------- #
# Nerfstudio metrics
# --------------------------------------------------------------------------- #
def load_ns_eval(path: Path) -> dict[str, Any]:
    """Read the JSON written by `ns-eval --output-path`. Returns {} if absent."""
    path = Path(path)
    if not path.is_file():
        return {}
    data = json.loads(path.read_text())
    res = data.get("results", data)
    keep = {k: v for k, v in res.items() if any(m in k for m in ("psnr", "ssim", "lpips", "fps"))}
    return {"experiment": data.get("experiment_name"), "method": data.get("method_name"),
            "checkpoint": data.get("checkpoint"), **keep}


# --------------------------------------------------------------------------- #
# Results table
# --------------------------------------------------------------------------- #
def append_results_row(csv_path: Path, row: dict[str, Any]) -> None:
    """Append one experiment row; new columns are added automatically."""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    if csv_path.is_file():
        with open(csv_path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    rows.append({k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in row.items()})
    fields: list[str] = []
    for r in rows:
        fields += [k for k in r if k not in fields]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluation utilities")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("geometry", help="Compare an SfM workspace with a ground truth folder")
    g.add_argument("--workspace", required=True)
    g.add_argument("--gt", required=True)
    n = sub.add_parser("nerf", help="Summarise an ns-eval JSON file")
    n.add_argument("--file", required=True)
    args = ap.parse_args(argv)
    from src.config import resolve_path
    if args.cmd == "geometry":
        res = evaluate_geometry(resolve_path(args.workspace), resolve_path(args.gt))
        out = resolve_path(args.workspace) / "geometry_eval.json"
        out.write_text(json.dumps(res, indent=2))
    else:
        res = load_ns_eval(resolve_path(args.file))
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
