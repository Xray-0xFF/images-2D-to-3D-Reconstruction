"""Video input: turn a short orbit video of an object into a set of sharp frames.

Why: during a live demo the fastest way to capture 20-40 views is a 15-30 s video
filmed with a phone while walking around the object. Frames are extracted at evenly
spaced times; in each time window several candidate frames are decoded and only the
sharpest one is kept (relative sharpness, so no blur threshold has to be tuned).

    python -m src.video --video mug.mp4 --out data/input_images/mug_frames --n-frames 30
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

VIDEO_EXTENSIONS = (".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm", ".3gp")


@dataclass
class VideoInfo:
    path: str
    width: int
    height: int
    fps: float
    n_frames: int
    duration_s: float


@dataclass
class ExtractionResult:
    video: VideoInfo
    n_requested: int
    n_extracted: int
    candidates_per_frame: int
    frame_indices: list[int] = field(default_factory=list)
    sharpness: list[float] = field(default_factory=list)
    output_size_hw: list[int] = field(default_factory=list)
    time_s: float = 0.0


def is_video(path: Path) -> bool:
    return Path(path).is_file() and Path(path).suffix.lower() in VIDEO_EXTENSIONS


def probe(path: Path) -> VideoInfo:
    """Read basic properties. Raises ValueError if OpenCV cannot open the file."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video {Path(path).name} (unsupported codec?). "
                         "On iPhone choose Settings > Camera > Formats > Most Compatible.")
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if n <= 0:
        n = _count_frames(path)
    return VideoInfo(str(path), w, h, round(fps, 3), n, round(n / fps, 2))


def _count_frames(path: Path) -> int:
    cap = cv2.VideoCapture(str(path))
    n = 0
    while cap.grab():
        n += 1
    cap.release()
    return n


def sharpness(img: np.ndarray, side: int = 640) -> float:
    """Exposure-normalised Laplacian variance on a downscaled grey copy (same measure
    as preprocessing.blur_score, cheaper)."""
    h, w = img.shape[:2]
    s = side / max(h, w)
    small = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA) \
        if s < 1 else img
    g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    lap = float(cv2.Laplacian(g, cv2.CV_64F).var())
    return lap * (128.0 / max(float(g.mean()), 5.0)) ** 2


def extract_frames(video: Path, out_dir: Path, n_frames: int = 30, candidates: int = 3,
                   max_side: int = 1280, trim_s: float = 0.3,
                   progress=None) -> ExtractionResult:
    """Extract n_frames sharp frames evenly spread over the video.

    The usable time range (minus trim_s at both ends) is split into n_frames windows;
    `candidates` frames are decoded per window and the sharpest is written as JPEG.
    Frames are read sequentially (grab = decode without conversion), which is much
    faster than seeking in compressed video.
    """
    t0 = time.perf_counter()
    say = progress or (lambda m: log.info(m))
    info = probe(video)
    if info.n_frames < 2:
        raise ValueError("Video has fewer than 2 frames")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    first = min(int(trim_s * info.fps), info.n_frames // 10)
    last = max(first + 1, info.n_frames - 1 - min(int(trim_s * info.fps), info.n_frames // 10))
    n_frames = max(2, min(n_frames, last - first + 1))
    edges = np.linspace(first, last + 1, n_frames + 1)
    wanted: dict[int, int] = {}                   # frame index -> window id
    for wi in range(n_frames):
        a, b = int(edges[wi]), max(int(edges[wi]) + 1, int(edges[wi + 1]))
        for idx in np.unique(np.linspace(a, b - 1, candidates).round().astype(int)):
            wanted[int(idx)] = wi

    best: dict[int, tuple[float, int, np.ndarray]] = {}
    cap = cv2.VideoCapture(str(video))
    idx = 0
    max_idx = max(wanted)
    say(f"Decoding video: {info.width}x{info.height}, {info.fps:.0f} fps, "
        f"{info.duration_s:.1f} s ({info.n_frames} frames)")
    while idx <= max_idx and cap.grab():
        if idx in wanted:
            ok, img = cap.retrieve()
            if ok and img is not None:
                sc = sharpness(img)
                wi = wanted[idx]
                if wi not in best or sc > best[wi][0]:
                    h, w = img.shape[:2]
                    s = max_side / max(h, w)
                    if s < 1:
                        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
                    best[wi] = (sc, idx, img)
        idx += 1
    cap.release()
    if not best:
        raise ValueError("No frame could be decoded from the video")

    res = ExtractionResult(video=info, n_requested=n_frames, n_extracted=len(best),
                           candidates_per_frame=candidates)
    for k, wi in enumerate(sorted(best)):
        sc, fidx, img = best[wi]
        cv2.imwrite(str(out_dir / f"frame_{k + 1:04d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        res.frame_indices.append(fidx)
        res.sharpness.append(round(sc, 1))
        res.output_size_hw = list(img.shape[:2])
    res.time_s = round(time.perf_counter() - t0, 2)
    (out_dir / "extraction.json").write_text(json.dumps(asdict(res), indent=2))
    say(f"Extracted {res.n_extracted} frames in {res.time_s:.1f} s")
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Extract sharp frames from an orbit video")
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-frames", type=int, default=30)
    ap.add_argument("--candidates", type=int, default=3)
    ap.add_argument("--max-side", type=int, default=1280)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    from src.config import resolve_path
    r = extract_frames(resolve_path(args.video), resolve_path(args.out), args.n_frames,
                       args.candidates, args.max_side)
    print(json.dumps({k: v for k, v in asdict(r).items() if k not in ("sharpness",)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
