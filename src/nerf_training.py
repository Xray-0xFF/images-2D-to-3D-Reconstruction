"""Bridge between the local pipeline and Nerfstudio training on a remote GPU (Colab).

The laptop has no CUDA GPU, so training is *not* launched from here. The workflow is:

  local:  reconstruction job -> <name>_nerfstudio.zip  (images + transforms.json)
  Colab:  notebooks/training.ipynb  -> ns-train nerfacto, ns-eval, ns-render, ns-export
          -> nerf_results.zip  (config.yml, eval.json, renders/*.mp4, exports/*, train_info.json)
  local:  import_results(nerf_results.zip) -> outputs/nerf/<name>/  -> shown in the app

    python -m src.nerf_training commands --data data/nerf/mug_v1 --iters 15000
    python -m src.nerf_training import --zip ~/Downloads/nerf_results.zip --name mug_v1
"""

from __future__ import annotations

import argparse
import json
import shlex
import zipfile
from pathlib import Path
from typing import Any

from src.config import load_config, resolve_path

REQUIRED_DATASET_FILES = ("transforms.json",)


def package_for_colab(ns_dir: Path, zip_path: Path, sparse_model_dir: Path | None = None) -> Path:
    """Zip a Nerfstudio dataset folder (transforms.json, images/, sparse_pc.ply).

    If sparse_model_dir is given, the binary COLMAP model is added as colmap_sparse/
    so the optional dense-MVS cell of the notebook can use it on a CUDA GPU.
    """
    ns_dir = Path(ns_dir)
    for f in REQUIRED_DATASET_FILES:
        if not (ns_dir / f).is_file():
            raise FileNotFoundError(f"{f} missing in {ns_dir}; run the SfM stage first")
    tf = json.loads((ns_dir / "transforms.json").read_text())
    missing = [fr["file_path"] for fr in tf["frames"] if not (ns_dir / fr["file_path"]).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images referenced by transforms.json are missing")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(ns_dir.rglob("*")):
            if p.is_file():
                zf.write(p, Path("dataset") / p.relative_to(ns_dir))
        if sparse_model_dir is not None and Path(sparse_model_dir).is_dir():
            for p in sorted(Path(sparse_model_dir).iterdir()):
                if p.is_file():
                    zf.write(p, Path("dataset") / "colmap_sparse" / p.name)
    return Path(zip_path)


def build_commands(data_dir: str, exp_name: str, iters: int = 15000, downscale: int = 4,
                   train_split: float = 0.9, predict_normals: bool = True,
                   output_dir: str = "ns_outputs") -> dict[str, str]:
    """Exact Nerfstudio commands used in the notebook (kept here so they are versioned).

    nerfstudio-data dataparser options:
      --eval-mode fraction / --train-split-fraction  -> held-out views for PSNR/SSIM
      --downscale-factor                              -> training resolution
    --pipeline.model.predict-normals True is needed for `ns-export poisson`.
    """
    q = shlex.quote
    train = (f"ns-train nerfacto --data {q(data_dir)} --output-dir {q(output_dir)} "
             f"--experiment-name {q(exp_name)} --timestamp run "
             f"--max-num-iterations {iters} --vis tensorboard "
             f"--steps-per-eval-image 5000 --steps-per-save 2000 "
             f"--pipeline.datamanager.train-num-rays-per-batch 2048 "
             f"--pipeline.datamanager.eval-num-rays-per-batch 2048 "
             f"--pipeline.model.eval-num-rays-per-chunk 4096 "
             f"--pipeline.model.predict-normals {predict_normals} "
             f"nerfstudio-data --eval-mode fraction --train-split-fraction {train_split} "
             f"--downscale-factor {downscale}")
    cfg = f"{output_dir}/{exp_name}/nerfacto/run/config.yml"
    return {
        "train": train,
        "config_path": cfg,
        "eval": f"ns-eval --load-config {q(cfg)} --output-path results/eval.json",
        "render": (f"ns-render interpolate --load-config {q(cfg)} "
                   f"--output-path results/renders/interpolate.mp4 --frame-rate 24 "
                   f"--interpolation-steps 10 --downscale-factor 2"),
        "export_pointcloud": (f"ns-export pointcloud --load-config {q(cfg)} "
                              f"--output-dir results/exports --num-points 300000 "
                              f"--remove-outliers True --normal-method open3d"),
        "export_poisson": (f"ns-export poisson --load-config {q(cfg)} "
                           f"--output-dir results/exports --target-num-faces 200000"),
    }


def import_results(zip_path: Path, name: str, dest_root: Path | None = None) -> dict[str, Any]:
    """Unpack nerf_results.zip from Colab and summarise what it contains.

    Nothing is assumed: missing parts (e.g. no mesh export) are reported, not invented.
    """
    zip_path = Path(zip_path)
    if not zipfile.is_zipfile(zip_path):
        raise ValueError(f"Not a zip file: {zip_path}")
    cfg = load_config()
    dest = (dest_root or resolve_path(cfg["paths"]["outputs"]) / "nerf") / name
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.namelist():                  # guard against path traversal
            target = (dest / member).resolve()
            if not str(target).startswith(str(dest.resolve())):
                raise ValueError(f"Unsafe path in zip: {member}")
        zf.extractall(dest)
    return summarize_results(dest)


def summarize_results(dest: Path) -> dict[str, Any]:
    from src.evaluation import load_ns_eval

    dest = Path(dest)
    find = lambda pat: sorted(str(p) for p in dest.rglob(pat))  # noqa: E731
    info_file = next(iter(sorted(dest.rglob("train_info.json"))), None)
    eval_file = next(iter(sorted(dest.rglob("eval.json"))), None)
    summary = {
        "folder": str(dest),
        "train_info": json.loads(info_file.read_text()) if info_file else None,
        "eval": load_ns_eval(eval_file) if eval_file else None,
        "videos": find("*.mp4"),
        "images": find("*.png")[:50],
        "point_clouds": [p for p in find("*.ply") if "mesh" not in Path(p).name.lower()],
        "meshes": find("*.obj") + [p for p in find("*.ply") if "mesh" in Path(p).name.lower()],
        "configs": find("config.yml"),
    }
    (dest / "import_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Nerfstudio / Colab helpers")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("commands", help="Print the Nerfstudio commands")
    c.add_argument("--data", required=True)
    c.add_argument("--name", default="object")
    c.add_argument("--iters", type=int, default=15000)
    c.add_argument("--downscale", type=int, default=4)
    p = sub.add_parser("package", help="Zip a Nerfstudio dataset folder for upload")
    p.add_argument("--dataset", required=True)
    p.add_argument("--out", required=True)
    i = sub.add_parser("import", help="Import nerf_results.zip downloaded from Colab")
    i.add_argument("--zip", required=True)
    i.add_argument("--name", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "commands":
        for k, v in build_commands(args.data, args.name, args.iters, args.downscale).items():
            print(f"# {k}\n{v}\n")
    elif args.cmd == "package":
        print(package_for_colab(resolve_path(args.dataset), resolve_path(args.out)))
    else:
        print(json.dumps(import_results(resolve_path(args.zip), args.name), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
