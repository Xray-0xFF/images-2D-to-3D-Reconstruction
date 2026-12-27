"""Image acquisition checks and dataset preparation (Day 1).

Pipeline:
    raw photos  ->  load + validate  ->  quality metrics (blur, exposure, size)
                ->  accept / reject  ->  resize  ->  reproducible dataset folder
                ->  quality report (CSV + JSON) + contact sheet preview
                ->  optional GrabCut masks (COLMAP mask format)

Usage:
    python -m src.preprocessing --input data/input_images/my_object --name my_object
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.config import load_config, resolve_path

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Data structures
# --------------------------------------------------------------------------- #
@dataclass
class ImageQuality:
    """Quality metrics and decision for one input image."""

    source: str
    width: int = 0
    height: int = 0
    readable: bool = False
    blur_score: float = 0.0          # variance of Laplacian (higher = sharper)
    mean_intensity: float = 0.0      # 0..255
    contrast_std: float = 0.0        # grey-level standard deviation
    clipped_dark: float = 0.0        # fraction of pixels <= 5
    clipped_bright: float = 0.0      # fraction of pixels >= 250
    sha256: str = ""
    flags: list[str] = field(default_factory=list)
    accepted: bool = False
    output_name: str = ""


# --------------------------------------------------------------------------- #
# Loading and metrics
# --------------------------------------------------------------------------- #
def list_images(folder: Path, allowed_extensions: list[str]) -> list[Path]:
    """Return image files in a folder (non-recursive), sorted by name."""
    if not folder.is_dir():
        raise FileNotFoundError(f"Input folder does not exist: {folder}")
    allowed = {e.lower() for e in allowed_extensions}
    files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in allowed)
    skipped = [p.name for p in folder.iterdir()
               if p.is_file() and p.suffix.lower() not in allowed and not p.name.startswith(".")]
    if skipped:
        heic = [s for s in skipped if s.lower().endswith((".heic", ".heif"))]
        if heic:
            log.warning("HEIC/HEIF files are not readable by OpenCV; convert them to JPEG "
                        "(e.g. `heif-convert`): %s", ", ".join(heic[:5]))
        log.info("Skipped %d non-image file(s): %s", len(skipped), ", ".join(skipped[:5]))
    return files


def load_image(path: Path) -> np.ndarray | None:
    """Load a BGR image. OpenCV applies the EXIF orientation by default."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        log.warning("Unreadable or corrupted image: %s", path.name)
    return img


def resize_max_side(img: np.ndarray, max_side: int) -> np.ndarray:
    """Downscale so the longest side is <= max_side (never upscales)."""
    if max_side <= 0:
        return img
    h, w = img.shape[:2]
    scale = max_side / max(h, w)
    if scale >= 1.0:
        return img
    new_size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return cv2.resize(img, new_size, interpolation=cv2.INTER_AREA)


def blur_score(gray: np.ndarray, reference_mean: float = 128.0) -> float:
    """Exposure-normalised variance of the Laplacian (focus measure, Pech-Pacheco et al., 2000).

    The raw Laplacian variance scales with the square of the exposure, so a sharp but
    dark photo would look "blurry". Dividing by the squared mean intensity removes that
    effect, and blur does not change the mean, so the score still decreases
    monotonically with blur. (Normalising by the standard deviation instead is NOT
    monotonic: strong blur also lowers the deviation and the score rises again.)
    """
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean = max(float(gray.mean()), 5.0)
    return lap_var * (reference_mean / mean) ** 2


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def assess_image(path: Path, cfg: dict[str, Any]) -> tuple[ImageQuality, np.ndarray | None]:
    """Compute quality metrics and flags for a single image."""
    q = ImageQuality(source=path.name, sha256=file_sha256(path))
    img = load_image(path)
    if img is None:
        q.flags.append("unreadable")
        return q, None

    q.readable = True
    q.height, q.width = img.shape[:2]
    if min(q.width, q.height) < cfg["min_side_px"]:
        q.flags.append("too_small")

    # Analyse at a fixed resolution so thresholds are resolution independent.
    small = resize_max_side(img, cfg["analysis_side_px"])
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    q.blur_score = round(blur_score(gray), 2)
    q.mean_intensity = round(float(gray.mean()), 2)
    q.contrast_std = round(float(gray.std()), 2)
    q.clipped_dark = round(float((gray <= 5).mean()), 4)
    q.clipped_bright = round(float((gray >= 250).mean()), 4)

    if q.blur_score < cfg["blur_threshold"]:
        q.flags.append("blurry")
    if q.contrast_std < cfg["low_texture_std"]:
        q.flags.append("low_texture")   # few features expected -> SfM may fail on this view
    if q.mean_intensity < cfg["dark_mean_threshold"] or q.clipped_dark > cfg["clipped_fraction_threshold"]:
        q.flags.append("underexposed")
    if q.mean_intensity > cfg["bright_mean_threshold"] or q.clipped_bright > cfg["clipped_fraction_threshold"]:
        q.flags.append("overexposed")
    return q, img


def decide(q: ImageQuality, cfg: dict[str, Any]) -> bool:
    """Accept/reject rule. Hard failures always reject; soft ones depend on config."""
    if "unreadable" in q.flags or "too_small" in q.flags:
        return False
    if "blurry" in q.flags and cfg["reject_blurry"]:
        return False
    if {"underexposed", "overexposed"} & set(q.flags) and cfg["reject_badly_exposed"]:
        return False
    return True


# --------------------------------------------------------------------------- #
# Optional background removal (masks)
# --------------------------------------------------------------------------- #
def grabcut_mask(img: np.ndarray, rect_margin: float = 0.10, iterations: int = 5) -> np.ndarray:
    """Foreground mask with GrabCut, assuming the object is inside a central rectangle.

    Returns a uint8 mask (255 = keep, 0 = ignore), the convention COLMAP uses for
    ImageReader.mask_path. Experimental: works best with a plain background.
    """
    h, w = img.shape[:2]
    mx, my = int(w * rect_margin), int(h * rect_margin)
    rect = (mx, my, w - 2 * mx, h - 2 * my)
    mask = np.zeros((h, w), np.uint8)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(img, mask, rect, bgd, fgd, iterations, cv2.GC_INIT_WITH_RECT)
    fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    return cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))


# --------------------------------------------------------------------------- #
# Preview
# --------------------------------------------------------------------------- #
def contact_sheet(images: list[tuple[np.ndarray, ImageQuality]], thumb: int = 240,
                  cols: int = 6) -> np.ndarray:
    """Grid of thumbnails annotated with name, blur score and accept/reject status."""
    if not images:
        return np.full((thumb, thumb, 3), 255, np.uint8)
    rows = math.ceil(len(images) / cols)
    sheet = np.full((rows * (thumb + 40), cols * thumb, 3), 255, np.uint8)
    for i, (img, q) in enumerate(images):
        t = resize_max_side(img, thumb)
        th, tw = t.shape[:2]
        r, c = divmod(i, cols)
        y0, x0 = r * (thumb + 40), c * thumb
        sheet[y0:y0 + th, x0:x0 + tw] = t
        colour = (40, 140, 40) if q.accepted else (30, 30, 200)  # BGR green / red
        cv2.rectangle(sheet, (x0, y0), (x0 + tw - 1, y0 + th - 1), colour, 3)
        label = f"{q.source[:22]}"
        info = f"blur {q.blur_score:.0f} " + (",".join(q.flags) if q.flags else "ok")
        cv2.putText(sheet, label, (x0 + 4, y0 + thumb + 15), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(sheet, info[:34], (x0 + 4, y0 + thumb + 32), cv2.FONT_HERSHEY_SIMPLEX,
                    0.40, colour, 1, cv2.LINE_AA)
    return sheet


# --------------------------------------------------------------------------- #
# Dataset preparation
# --------------------------------------------------------------------------- #
def prepare_dataset(input_dir: Path, name: str, cfg: dict[str, Any], output_root: Path,
                    figures_dir: Path | None = None, overwrite: bool = False) -> dict[str, Any]:
    """Validate, filter, resize and copy images into output_root/name/.

    Output layout:
        <output_root>/<name>/images/img_0001.jpg ...   (input for COLMAP / Nerfstudio)
        <output_root>/<name>/masks/img_0001.jpg.png    (only if background removal is on)
        <output_root>/<name>/quality_report.csv
        <output_root>/<name>/manifest.json
    """
    pcfg = cfg["preprocessing"]
    out_dir = output_root / name
    if out_dir.exists():
        if not overwrite:
            raise FileExistsError(f"{out_dir} already exists; use --overwrite to rebuild it.")
        shutil.rmtree(out_dir)
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True)
    bg = pcfg["background_removal"]
    mask_dir = out_dir / "masks"
    if bg["enabled"]:
        mask_dir.mkdir()

    files = list_images(input_dir, pcfg["allowed_extensions"])
    if not files:
        raise ValueError(f"No supported images found in {input_dir}")

    # Video-frame mode: keep only the sharpest frame of each window of N consecutive
    # frames. Sharpness is then judged relative to the neighbours, so no absolute
    # blur threshold has to be tuned (video frames are usually softer than photos).
    window = int(pcfg.get("sharpest_per_window", 0) or 0)
    acfg = dict(pcfg)
    if window > 1:
        acfg["blur_threshold"] = float(pcfg.get("min_blur_score", 0.0))

    # Pass 1: metrics only (images are not kept in memory, except small previews).
    results: list[ImageQuality] = []
    previews: list[tuple[np.ndarray, ImageQuality]] = []
    seen_hashes: dict[str, str] = {}
    for path in files:
        q, img = assess_image(path, acfg)
        if q.sha256 in seen_hashes:
            q.flags.append(f"duplicate_of:{seen_hashes[q.sha256]}")
        else:
            seen_hashes[q.sha256] = q.source
        q.accepted = decide(q, acfg) and not any(f.startswith("duplicate_of") for f in q.flags)
        if img is not None:
            previews.append((resize_max_side(img, 400), q))
        results.append(q)

    # Relative blur mode (photos of unknown camera): an image is "blurry" only if it is
    # much less sharp than the median image of the same set. No absolute threshold to tune.
    rel = float(pcfg.get("relative_blur_factor", 0) or 0)
    blur_thr_used = float(acfg["blur_threshold"])
    if rel > 0 and window <= 1:
        scores = [q.blur_score for q in results if q.readable]
        if scores:
            blur_thr_used = rel * float(np.median(scores))
            log.info("Relative blur threshold: %.1f (%.2f x median %.1f)", blur_thr_used, rel,
                     float(np.median(scores)))
            for q in results:
                q.flags = [f for f in q.flags if f != "blurry"]
                if q.readable and q.blur_score < blur_thr_used:
                    q.flags.append("blurry")
                q.accepted = (decide(q, acfg)
                              and not any(f.startswith("duplicate_of") for f in q.flags))

    if window > 1:
        for start in range(0, len(results), window):
            group = [q for q in results[start:start + window] if q.accepted]
            if not group:
                continue
            best = max(group, key=lambda q: q.blur_score)
            for q in group:
                if q is not best:
                    q.accepted = False
                    q.flags.append("not_sharpest_in_window")

    # Pass 2: write the accepted images.
    sizes: set[tuple[int, int]] = set()
    idx = 0
    by_name = {p.name: p for p in files}
    for q in results:
        if q.accepted:
            img = load_image(by_name[q.source])
            idx += 1
            q.output_name = f"img_{idx:04d}.jpg"
            out = resize_max_side(img, pcfg["max_side_px"])
            sizes.add(out.shape[:2])
            cv2.imwrite(str(img_dir / q.output_name), out,
                        [cv2.IMWRITE_JPEG_QUALITY, int(pcfg["jpeg_quality"])])
            if bg["enabled"]:
                m = grabcut_mask(out, bg["rect_margin"], bg["iterations"])
                cv2.imwrite(str(mask_dir / f"{q.output_name}.png"), m)  # COLMAP naming
        log.info("%-30s %s blur=%7.1f mean=%5.1f %s", q.source,
                 "ACCEPT" if q.accepted else "REJECT", q.blur_score, q.mean_intensity,
                 ",".join(q.flags))

    # Reports
    with open(out_dir / "quality_report.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(results[0]).keys()))
        writer.writeheader()
        for q in results:
            row = asdict(q)
            row["flags"] = ";".join(q.flags)
            writer.writerow(row)

    n_acc = sum(q.accepted for q in results)
    warnings: list[str] = []
    if n_acc < pcfg["min_images"]:
        warnings.append(f"Only {n_acc} accepted images (< {pcfg['min_images']}); "
                        "SfM will probably fail. Capture more views.")
    n_blurry = sum("blurry" in q.flags for q in results)
    if n_acc < pcfg["min_images"] and n_blurry > 0.8 * len(results):
        scores = sorted(q.blur_score for q in results if q.readable)
        if scores:
            warnings.append(
                f"{n_blurry}/{len(results)} images are below blur_threshold="
                f"{acfg['blur_threshold']}; scores range {scores[0]:.1f}-{scores[-1]:.1f}. "
                "The threshold is probably too strict for this camera: check the contact "
                "sheet, then remove --blur-threshold (relative mode) or, for video "
                "frames, use --sharpest-per 3.")
    n_over = sum("overexposed" in q.flags for q in results)
    if n_over > 0.5 * len(results):
        warnings.append(f"{n_over} images have >{pcfg['clipped_fraction_threshold']:.0%} "
                        "saturated pixels (often a white background). Saturated areas give "
                        "no features: lower the exposure or use a textured background.")
    if len(sizes) > 1:
        warnings.append(f"Accepted images have {len(sizes)} different sizes; "
                        "use a single camera/orientation if possible.")
    summary = {
        "dataset": name,
        "input_dir": str(input_dir),
        "n_input_files": len(files),
        "n_accepted": n_acc,
        "n_rejected": len(results) - n_acc,
        "output_sizes_hw": sorted(list(s) for s in sizes),
        "blur_threshold_used": round(blur_thr_used, 2),
        "warnings": warnings,
        "config": pcfg,
        "images": [asdict(q) for q in results],
    }
    with open(out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    if figures_dir is not None:
        figures_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(figures_dir / f"{name}_contact_sheet.jpg"), contact_sheet(previews),
                    [cv2.IMWRITE_JPEG_QUALITY, 90])
    for w in warnings:
        log.warning(w)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate and prepare a multi-view image dataset.")
    parser.add_argument("--input", required=True, help="Folder of raw photos of ONE object")
    parser.add_argument("--name", required=True, help="Dataset name, e.g. mug_v1")
    parser.add_argument("--config", default=None, help="Optional YAML overriding configs/default.yaml")
    parser.add_argument("--max-side", type=int, default=None, help="Override max_side_px")
    parser.add_argument("--blur-threshold", type=float, default=None)
    parser.add_argument("--keep-blurry", action="store_true", help="Do not reject blurry images")
    parser.add_argument("--sharpest-per", type=int, default=None, metavar="N",
                        help="Video frames: keep only the sharpest of every N consecutive frames")
    parser.add_argument("--masks", action="store_true", help="Generate GrabCut masks (experimental)")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(args.config)
    p = cfg["preprocessing"]
    if args.max_side is not None:
        p["max_side_px"] = args.max_side
    if args.blur_threshold is not None:
        p["blur_threshold"] = args.blur_threshold
        p["relative_blur_factor"] = 0.0          # explicit threshold => absolute mode
    if args.keep_blurry:
        p["reject_blurry"] = False
    if args.sharpest_per is not None:
        p["sharpest_per_window"] = args.sharpest_per
    if args.masks:
        p["background_removal"]["enabled"] = True

    try:
        summary = prepare_dataset(
            input_dir=resolve_path(args.input),
            name=args.name,
            cfg=cfg,
            output_root=resolve_path(cfg["paths"]["processed_images"]),
            figures_dir=resolve_path(cfg["paths"]["figures"]),
            overwrite=args.overwrite,
        )
    except (FileNotFoundError, FileExistsError, ValueError) as e:
        log.error("%s", e)
        return 1
    print(f"\nAccepted {summary['n_accepted']}/{summary['n_input_files']} images -> "
          f"{resolve_path(cfg['paths']['processed_images']) / args.name / 'images'}")
    return 0 if not summary["warnings"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
