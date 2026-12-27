"""Synthetic multi-view dataset with known ground truth.

Renders a textured box standing on a textured ground plane from cameras placed on
two rings around it (the same capture pattern recommended for real photos).
Because the geometry and the cameras are known exactly, this dataset is used to:
  * test the SfM pipeline automatically (tests/test_colmap_pipeline.py);
  * measure geometric accuracy (no reference model exists for phone captures).

    python -m src.synthetic --output data/input_images/synthetic_box --n-views 32

Writes the images, plus ground_truth/{scene.ply, cameras.json} next to them.
The renderer is a plain planar warp (no lighting), so it is a sanity check, not
a photorealistic benchmark.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def make_texture(size: int, seed: int) -> np.ndarray:
    """Multi-scale coloured noise with blobs: rich in SIFT features."""
    rng = np.random.default_rng(seed)
    tex = np.zeros((size, size, 3), np.float32)
    for cells, weight in ((4, 0.45), (16, 0.35), (64, 0.20)):
        small = rng.random((cells, cells, 3)).astype(np.float32)
        tex += weight * cv2.resize(small, (size, size), interpolation=cv2.INTER_CUBIC)
    tex = np.clip(tex * 255, 0, 255).astype(np.uint8)
    for _ in range(60):
        c = tuple(int(v) for v in rng.integers(0, size, 2))
        cv2.circle(tex, c, int(rng.integers(4, size // 20)),
                   tuple(int(v) for v in rng.integers(0, 255, 3)), -1, cv2.LINE_AA)
    return tex


def box_faces(sx: float, sy: float, sz: float) -> list[np.ndarray]:
    """Faces of an axis-aligned box on z=0, corners counter-clockwise seen from outside."""
    x, y = sx / 2, sy / 2
    v = np.array([[-x, -y, 0], [x, -y, 0], [x, y, 0], [-x, y, 0],
                  [-x, -y, sz], [x, -y, sz], [x, y, sz], [-x, y, sz]], float)
    idx = [(4, 5, 6, 7),  # top
           (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]  # sides
    return [v[list(f)] for f in idx]


def look_at(cam_pos: np.ndarray, target: np.ndarray) -> np.ndarray:
    """World-to-camera rotation (OpenCV convention: x right, y down, z forward)."""
    z = target - cam_pos
    z /= np.linalg.norm(z)
    x = np.cross(z, np.array([0.0, 0.0, 1.0]))
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z])


def render(quads: list[tuple[np.ndarray, np.ndarray]], K: np.ndarray, R: np.ndarray,
           t: np.ndarray, w: int, h: int, bg: int = 90) -> np.ndarray:
    """Paint textured quads (painter's order: as given) with back-face culling."""
    img = np.full((h, w, 3), bg, np.uint8)
    cam_center = -R.T @ t
    for corners, tex in quads:
        normal = np.cross(corners[1] - corners[0], corners[2] - corners[0])
        if np.dot(normal, cam_center - corners[0]) <= 0:
            continue  # facing away
        pc = (R @ corners.T).T + t
        if np.any(pc[:, 2] <= 0.05):
            continue
        uv = (K @ pc.T).T
        uv = (uv[:, :2] / uv[:, 2:]).astype(np.float32)
        ts = tex.shape[0] - 1
        src = np.float32([[0, ts], [ts, ts], [ts, 0], [0, 0]])
        H = cv2.getPerspectiveTransform(src, uv)
        warped = cv2.warpPerspective(tex, H, (w, h), flags=cv2.INTER_LINEAR)
        mask = cv2.warpPerspective(np.full(tex.shape[:2], 255, np.uint8), H, (w, h))
        img[mask > 127] = warped[mask > 127]
    return img


def make_dataset(output: Path, n_views: int = 32, width: int = 960, height: int = 720,
                 seed: int = 0, noise_sigma: float = 2.0) -> dict:
    """Render n_views images on two rings; save images and ground truth."""
    output.mkdir(parents=True, exist_ok=True)
    gt_dir = output / "ground_truth"
    gt_dir.mkdir(exist_ok=True)
    rng = np.random.default_rng(seed)

    box = (1.0, 0.7, 0.8)
    ground = np.array([[-2.2, -2.2, 0], [2.2, -2.2, 0], [2.2, 2.2, 0], [-2.2, 2.2, 0]], float)
    quads = [(ground, make_texture(1024, seed + 100))]
    quads += [(f, make_texture(512, seed + i)) for i, f in enumerate(box_faces(*box))]

    f = 0.9 * width
    K = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]])
    target = np.array([0, 0, box[2] / 2])
    cams = []
    n_low = n_views // 2
    for i in range(n_views):
        low = i < n_low
        k = i if low else i - n_low
        n_ring = n_low if low else n_views - n_low
        ang = 2 * np.pi * k / n_ring + (0 if low else np.pi / n_ring)
        radius, z = (3.2, 1.3) if low else (2.6, 2.6)
        pos = np.array([radius * np.cos(ang), radius * np.sin(ang), z])
        R = look_at(pos, target)
        t = -R @ pos
        img = render(quads, K, R, t, width, height)
        if noise_sigma > 0:
            img = cv2.add(img.astype(np.int16),
                          rng.normal(0, noise_sigma, img.shape).astype(np.int16),
                          dtype=cv2.CV_8U)
        name = f"view_{i:03d}.jpg"
        cv2.imwrite(str(output / name), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cams.append({"name": name, "center": pos.tolist(), "R_world_to_cam": R.tolist()})

    gt = {"K": K.tolist(), "width": width, "height": height, "box_size": box, "cameras": cams}
    (gt_dir / "cameras.json").write_text(json.dumps(gt, indent=2))
    _write_gt_mesh(gt_dir / "scene.ply", box, ground)
    return gt


def make_video(path: Path, seconds: float = 12.0, fps: int = 30, width: int = 1280,
               height: int = 720, seed: int = 0, shake_blur: bool = True) -> dict:
    """Orbit video around the synthetic box, like a handheld phone video.

    The camera makes one full turn while rising from a low to a high viewpoint
    (spiral), so one video covers both "rings". With shake_blur, two frames out of
    three get a small motion blur, which exercises the sharpest-frame selection.
    Ground truth (scene.ply + per-frame cameras) is written next to the video.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    box = (1.0, 0.7, 0.8)
    ground = np.array([[-2.2, -2.2, 0], [2.2, -2.2, 0], [2.2, 2.2, 0], [-2.2, 2.2, 0]], float)
    quads = [(ground, make_texture(1024, seed + 100))]
    quads += [(f, make_texture(512, seed + i)) for i, f in enumerate(box_faces(*box))]
    f = 0.9 * width
    K = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]])
    target = np.array([0, 0, box[2] / 2])
    n = int(seconds * fps)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError("OpenCV cannot write mp4 video on this system")
    cams = []
    for i in range(n):
        u = i / max(1, n - 1)
        ang = 2 * np.pi * u
        radius, z = 3.2 - 0.6 * u, 1.3 + 1.3 * u
        pos = np.array([radius * np.cos(ang), radius * np.sin(ang), z])
        R = look_at(pos, target)
        img = render(quads, K, R, -R @ pos, width, height)
        if shake_blur and i % 3:
            k = np.zeros((9, 9), np.float32)
            k[4, :] = 1 / 9
            img = cv2.filter2D(img, -1, k)
        img = cv2.add(img.astype(np.int16), rng.normal(0, 2, img.shape).astype(np.int16),
                      dtype=cv2.CV_8U)
        writer.write(img)
        cams.append({"frame": i, "center": pos.tolist(), "R_world_to_cam": R.tolist()})
    writer.release()
    gt_dir = path.parent / (path.stem + "_ground_truth")
    gt_dir.mkdir(exist_ok=True)
    (gt_dir / "video_cameras.json").write_text(json.dumps({"K": K.tolist(), "fps": fps,
                                                           "cameras": cams}))
    _write_gt_mesh(gt_dir / "scene.ply", box, ground)
    return {"path": str(path), "frames": n, "fps": fps}


def _write_gt_mesh(path: Path, box: tuple[float, float, float], ground: np.ndarray) -> None:
    """Ground-truth surface (box + ground plane) as an ASCII PLY triangle mesh."""
    verts, tris = [], []
    for quad in [ground[::-1]] + box_faces(*box):  # orientation irrelevant for distances
        base = len(verts)
        verts.extend(quad.tolist())
        tris += [(base, base + 1, base + 2), (base, base + 2, base + 3)]
    lines = ["ply", "format ascii 1.0", f"element vertex {len(verts)}",
             "property float x", "property float y", "property float z",
             f"element face {len(tris)}", "property list uchar int vertex_indices", "end_header"]
    lines += [f"{x} {y} {z}" for x, y, z in verts]
    lines += [f"3 {a} {b} {c}" for a, b, c in tris]
    path.write_text("\n".join(lines) + "\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--output", default="data/input_images/synthetic_box")
    ap.add_argument("--n-views", type=int, default=32)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--video", default=None,
                    help="Write an orbit video (mp4) at this path instead of still images")
    args = ap.parse_args(argv)
    from src.config import resolve_path
    if args.video:
        info = make_video(resolve_path(args.video), seed=args.seed)
        print(f"Wrote {info['frames']} frames to {info['path']}")
        return 0
    out = resolve_path(args.output)
    make_dataset(out, args.n_views, args.width, args.height, args.seed)
    print(f"Wrote {args.n_views} views and ground truth to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
