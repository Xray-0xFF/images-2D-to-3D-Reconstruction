"""Reproducible SfM experiments (Day 6).

Exp. 1 — number of input images: evenly spaced subsets of the dataset.
Exp. 2 — image resolution: max_image_size used by SIFT extraction.
Exp. 3 — matcher: exhaustive vs sequential.
Every run appends a row to outputs/metrics/experiments.csv (nothing is estimated:
failed runs are recorded as failures). If the input folder has ground_truth/,
geometric accuracy is measured too.

    python scripts/run_experiments.py --images data/processed_images/mug_v1/images --tag mug_v1
    python scripts/run_experiments.py --images data/input_images/synthetic_box --tag synthetic \
        --gt data/input_images/synthetic_box/ground_truth
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.colmap_pipeline import ReconstructionError, run_sfm  # noqa: E402
from src.config import resolve_path  # noqa: E402
from src.evaluation import append_results_row, evaluate_geometry  # noqa: E402


def subset(images: list[Path], k: int) -> list[Path]:
    if k >= len(images):
        return images
    idx = [round(i * (len(images) - 1) / (k - 1)) for i in range(k)]
    return [images[i] for i in sorted(set(idx))]


def one_run(images: list[Path], tag: str, exp: str, setting: str, out_csv: Path,
            gt: Path | None, **sfm_kwargs) -> dict:
    """Run in a fresh child process so peak memory (ru_maxrss) is measured per run."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn")) as ex:
        row = ex.submit(_run_child, images, tag, exp, setting, gt, sfm_kwargs).result()
    append_results_row(out_csv, row)
    print(json.dumps(row))
    return row


def _run_child(images: list[Path], tag: str, exp: str, setting: str, gt: Path | None,
               sfm_kwargs: dict) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        img_dir = Path(tmp) / "images"
        img_dir.mkdir()
        for p in images:
            shutil.copy2(p, img_dir / p.name)
        row = {"dataset": tag, "experiment": exp, "setting": setting, "n_images": len(images)}
        try:
            res = run_sfm(img_dir, Path(tmp) / "ws", **sfm_kwargs)
            row.update({"success": res.success, "n_registered": res.n_registered,
                        "registration_ratio": res.registration_ratio,
                        "n_points3D": res.n_points3D,
                        "reproj_error_px": res.mean_reprojection_error_px,
                        "mean_track_length": res.mean_track_length,
                        "time_s": res.timings_s.get("total"), "peak_rss_mb": res.peak_rss_mb})
            if gt is not None:
                g = evaluate_geometry(Path(tmp) / "ws", gt)
                row.update({"cam_center_err_mean": round(g["camera_center_error"]["mean"], 5),
                            "rot_err_deg_mean": round(g["camera_rotation_error_deg"]["mean"], 4),
                            "pt_surface_median": round(g["point_to_surface"]["median"], 5),
                            "pts_within_1pct": round(g["point_to_surface"]["within_1pct_object_size"], 4)})
        except (ReconstructionError, ValueError) as e:
            row.update({"success": False, "n_registered": 0, "registration_ratio": 0.0,
                        "n_points3D": 0, "error": str(e)[:120]})
    return row


def plot(csv_path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import pandas as pd
    except ImportError:
        print("matplotlib/pandas not installed: skipping plots")
        return
    df = pd.read_csv(csv_path)
    for tag in df["dataset"].unique():
        d = df[(df["dataset"] == tag) & (df["experiment"] == "n_images")].sort_values("n_images")
        if len(d) < 2:
            continue
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
        ax[0].plot(d["n_images"], d["registration_ratio"] * 100, "o-", color="#1f4e79")
        ax[0].set(xlabel="input images", ylabel="registered (%)", ylim=(0, 105),
                  title="Registration vs. number of images")
        ax[1].plot(d["n_images"], d["n_points3D"], "o-", color="#1f4e79")
        ax[1].set(xlabel="input images", ylabel="sparse 3D points", title="Sparse points")
        for a in ax:
            a.grid(alpha=0.3)
            a.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(csv_path.parent / f"exp_n_images_{tag}.png", dpi=150)
        plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--images", required=True, help="Folder of images (processed or raw)")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--gt", default=None)
    ap.add_argument("--counts", default="8,12,16,24,all")
    ap.add_argument("--sizes", default="640,1024,1600")
    ap.add_argument("--skip", default="", help="comma list of experiments to skip: n_images,resolution,matcher")
    ap.add_argument("--out", default="outputs/metrics/experiments.csv")
    args = ap.parse_args()

    img_dir = resolve_path(args.images)
    images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if len(images) < 3:
        print(f"Not enough images in {img_dir}")
        return 1
    out = resolve_path(args.out)
    gt = resolve_path(args.gt) if args.gt else None
    skip = set(filter(None, args.skip.split(",")))

    if "n_images" not in skip:
        for c in args.counts.split(","):
            k = len(images) if c == "all" else int(c)
            if k <= len(images):
                one_run(subset(images, k), args.tag, "n_images", str(k), out, gt)
    if "resolution" not in skip:
        for s in args.sizes.split(","):
            one_run(images, args.tag, "resolution", f"max_image_size={s}", out, gt,
                    max_image_size=int(s))
    if "matcher" not in skip:
        for m in ("exhaustive", "sequential"):
            one_run(images, args.tag, "matcher", m, out, gt, matcher=m)
    plot(out)
    print(f"\nResults: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
