"""Build reports/results.md from real outputs (no manual copying of numbers).

Collects:
  * outputs/metrics/experiments.csv            (scripts/run_experiments.py)
  * outputs/jobs/*/status.json                 (reconstruction jobs: SfM, mesh, geometry)
  * outputs/nerf/*/import_summary.json         (Colab training results imported locally)

    python scripts/make_results_md.py
"""

from __future__ import annotations

import csv
import json
import platform
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def md_table(rows: list[dict], cols: list[str]) -> str:
    if not rows:
        return "_none_\n"
    out = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    for r in rows:
        out += "| " + " | ".join(str(r.get(c, "") if r.get(c, "") != "" else "–") for c in cols) + " |\n"
    return out


def main() -> int:
    out = ROOT / "reports" / "results.md"
    lines = [f"# Results (generated {datetime.now():%Y-%m-%d %H:%M})\n",
             f"Machine: {platform.platform()}, Python {platform.python_version()}\n",
             "All values below come from runs on this machine; regenerate after each new run.\n"]

    jobs = []
    for s in sorted((ROOT / "outputs" / "jobs").glob("*/status.json")):
        st = json.loads(s.read_text())
        r = st.get("results", {})
        sfm, pre = r.get("sfm", {}), r.get("preprocess", {})
        mesh = r.get("mesh", {}).get("mesh", {})
        geo = r.get("geometry", {})
        jobs.append({
            "job": s.parent.name, "state": st.get("state"),
            "input": pre.get("n_input_files"), "accepted": pre.get("n_accepted"),
            "registered": sfm.get("n_registered"),
            "ratio": sfm.get("registration_ratio"), "points": sfm.get("n_points3D"),
            "reproj_px": sfm.get("mean_reprojection_error_px"),
            "track_len": sfm.get("mean_track_length"),
            "sfm_time_s": sfm.get("timings_s", {}).get("total"),
            "peak_mb": sfm.get("peak_rss_mb"),
            "mesh_tris": mesh.get("triangles"), "holes_edges": mesh.get("boundary_or_nonmanifold_edges"),
            "rot_err_deg": round(geo["camera_rotation_error_deg"]["mean"], 4) if geo else "",
            "pts_within_1pct": round(geo["point_to_surface"]["within_1pct_object_size"], 4) if geo else "",
            "error": st.get("error") or ""})
    lines += ["\n## Reconstruction jobs\n",
              md_table(jobs, ["job", "state", "input", "accepted", "registered", "ratio", "points",
                              "reproj_px", "track_len", "sfm_time_s", "peak_mb", "mesh_tris",
                              "holes_edges", "rot_err_deg", "pts_within_1pct", "error"])]

    exp_csv = ROOT / "outputs" / "metrics" / "experiments.csv"
    if exp_csv.is_file():
        rows = list(csv.DictReader(open(exp_csv, encoding="utf-8")))
        for exp in ("n_images", "resolution", "matcher"):
            sub = [r for r in rows if r["experiment"] == exp]
            if sub:
                lines += [f"\n## Experiment: {exp}\n",
                          md_table(sub, ["dataset", "setting", "n_images", "success", "n_registered",
                                         "registration_ratio", "n_points3D", "reproj_error_px",
                                         "time_s", "peak_rss_mb", "rot_err_deg_mean",
                                         "pts_within_1pct"])]
        for png in sorted((ROOT / "outputs" / "metrics").glob("*.png")):
            dest = ROOT / "reports" / "figures" / png.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(png.read_bytes())
            lines.append(f"\n![{png.stem}](figures/{png.name})\n")

    nerf = []
    for s in sorted((ROOT / "outputs" / "nerf").glob("*/import_summary.json")):
        d = json.loads(s.read_text())
        ti, ev = d.get("train_info") or {}, d.get("eval") or {}
        nerf.append({"run": s.parent.name, "iters": ti.get("iterations"),
                     "frames": ti.get("n_frames"), "exit": ti.get("train_exit_code"),
                     "train_min": round(ti["train_time_s"] / 60, 1) if "train_time_s" in ti else "",
                     "gpu": ti.get("gpu"), "peak_gpu_mb": ti.get("peak_gpu_memory_mb"),
                     "psnr": ev.get("psnr"), "ssim": ev.get("ssim"), "lpips": ev.get("lpips"),
                     "videos": len(d.get("videos", [])),
                     "exports": len(d.get("point_clouds", [])) + len(d.get("meshes", []))})
    lines += ["\n## Neural rendering (Nerfacto, Colab)\n",
              md_table(nerf, ["run", "iters", "frames", "exit", "train_min", "gpu", "peak_gpu_mb",
                              "psnr", "ssim", "lpips", "videos", "exports"]),
              "\nPSNR/SSIM/LPIPS are computed on held-out views and measure image quality, "
              "not geometric accuracy.\n"]
    out.write_text("".join(x if x.endswith("\n") else x + "\n" for x in lines))
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
