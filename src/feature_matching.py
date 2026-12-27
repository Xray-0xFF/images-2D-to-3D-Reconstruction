"""Two-view geometry with OpenCV: an educational experiment (Day 2).

Shows the building blocks that COLMAP automates:
  keypoints (SIFT/ORB) -> descriptor matching + Lowe ratio test
  -> fundamental matrix F with RANSAC (epipolar constraint x2^T F x1 = 0)
  -> essential matrix E = K^T F K, relative pose (R, t) by cheirality check
  -> two-view triangulation (DLT) and reprojection error.

    python -m src.feature_matching --img1 .../img_0001.jpg --img2 .../img_0002.jpg \
        --out-dir outputs/matching/pair_01_02

If the focal length is unknown, f ≈ 1.2 * max(width, height) is used (same prior as COLMAP).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class TwoViewResult:
    detector: str
    keypoints_1: int
    keypoints_2: int
    raw_matches: int
    ratio_matches: int
    f_inliers: int
    inlier_ratio: float
    mean_epipolar_distance_px: float
    e_inliers: int
    triangulated_points: int
    points_in_front_ratio: float
    mean_reprojection_error_px: float
    rotation_deg: float
    focal_px_used: float
    homography_to_f_inlier_ratio: float   # > ~0.8 => near-planar scene, pose ambiguous
    planar_warning: bool


def detect(gray: np.ndarray, method: str = "sift", n_features: int = 4000):
    if method == "sift":
        det = cv2.SIFT_create(nfeatures=n_features)
    elif method == "orb":
        det = cv2.ORB_create(nfeatures=n_features)
    else:
        raise ValueError("method must be 'sift' or 'orb'")
    return det.detectAndCompute(gray, None)


def match(d1: np.ndarray, d2: np.ndarray, method: str, ratio: float = 0.75):
    norm = cv2.NORM_L2 if method == "sift" else cv2.NORM_HAMMING
    knn = cv2.BFMatcher(norm).knnMatch(d1, d2, k=2)
    good = [m for m, n in (p for p in knn if len(p) == 2) if m.distance < ratio * n.distance]
    return knn, good


def epipolar_distance(F: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    """Symmetric point-to-epipolar-line distance in pixels."""
    h1, h2 = cv2.convertPointsToHomogeneous(p1)[:, 0], cv2.convertPointsToHomogeneous(p2)[:, 0]
    l2, l1 = (F @ h1.T).T, (F.T @ h2.T).T
    d2 = np.abs(np.sum(l2 * h2, 1)) / np.linalg.norm(l2[:, :2], axis=1)
    d1 = np.abs(np.sum(l1 * h1, 1)) / np.linalg.norm(l1[:, :2], axis=1)
    return (d1 + d2) / 2


def draw_epipolar(img1, img2, F, p1, p2, n: int = 15, seed: int = 0) -> np.ndarray:
    """Side-by-side figure: points in image 1, their epipolar lines in image 2."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(p1), size=min(n, len(p1)), replace=False)
    a, b = img1.copy(), img2.copy()
    lines = cv2.computeCorrespondEpilines(p1[idx].reshape(-1, 1, 2), 1, F).reshape(-1, 3)
    w = b.shape[1]
    for (x1, y1), (x2, y2), (la, lb, lc) in zip(p1[idx], p2[idx], lines):
        col = tuple(int(v) for v in rng.integers(0, 255, 3))
        cv2.circle(a, (int(x1), int(y1)), 7, col, -1)
        if abs(lb) > 1e-9:
            cv2.line(b, (0, int(-lc / lb)), (w, int(-(lc + la * w) / lb)), col, 2)
        cv2.circle(b, (int(x2), int(y2)), 7, col, -1)
    return np.hstack([a, b])


def two_view(img1: np.ndarray, img2: np.ndarray, method: str = "sift",
             focal: float | None = None, ratio: float = 0.75
             ) -> tuple[TwoViewResult, dict[str, np.ndarray]]:
    g1, g2 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY), cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    k1, d1 = detect(g1, method)
    k2, d2 = detect(g2, method)
    if d1 is None or d2 is None or len(k1) < 8 or len(k2) < 8:
        raise ValueError("Not enough keypoints (textureless images?)")
    knn, good = match(d1, d2, method, ratio)
    if len(good) < 8:
        raise ValueError(f"Only {len(good)} matches after the ratio test; need >= 8")
    p1 = np.float32([k1[m.queryIdx].pt for m in good])
    p2 = np.float32([k2[m.trainIdx].pt for m in good])

    F, mask = cv2.findFundamentalMat(p1, p2, cv2.FM_RANSAC, 1.0, 0.999)
    if F is None or F.shape != (3, 3):
        raise ValueError("RANSAC could not estimate a fundamental matrix")
    inl = mask.ravel().astype(bool)
    p1i, p2i = p1[inl], p2[inl]

    # Planarity diagnostic: if a homography explains (almost) as many matches as F,
    # the scene is dominated by a plane and the essential matrix is ambiguous.
    _, hmask = cv2.findHomography(p1, p2, cv2.RANSAC, 2.0)
    h_over_f = float(hmask.sum()) / max(1, int(inl.sum())) if hmask is not None else 0.0

    h, w = g1.shape
    f = focal or 1.2 * max(w, h)
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
    # Several robust estimators / seeds; keep the pose with the most points passing
    # the cheirality test (in front of both cameras). This mitigates the two-fold
    # ambiguity of near-planar scenes.
    best = None
    for est in (cv2.RANSAC, cv2.LMEDS, cv2.USAC_MAGSAC, cv2.USAC_ACCURATE):
        for seed in range(3):
            cv2.setRNGSeed(seed)
            E_all, emask = cv2.findEssentialMat(p1, p2, K, est, 0.999, 1.0)
            if E_all is None or emask is None:
                continue
            for E_c in E_all.reshape(-1, 3, 3):
                n_ok, R_c, t_c, pm = cv2.recoverPose(E_c, p1, p2, K, mask=emask.copy())
                if best is None or n_ok > best[0]:
                    best = (n_ok, E_c, R_c, t_c, pm)
    if best is None:
        raise ValueError("Essential matrix estimation failed")
    _, E, R, t, pmask = best
    p1i, p2i = p1, p2                      # cheirality mask refers to all ratio matches
    sel = pmask.ravel() > 0

    P1 = K @ np.hstack([np.eye(3), np.zeros((3, 1))])
    P2 = K @ np.hstack([R, t])
    X = cv2.triangulatePoints(P1, P2, p1i[sel].T, p2i[sel].T)
    X = (X[:3] / X[3]).T
    front = (X[:, 2] > 0) & (((R @ X.T).T + t.ravel())[:, 2] > 0)
    proj = (P2 @ np.hstack([X, np.ones((len(X), 1))]).T).T
    reproj = np.linalg.norm(proj[:, :2] / proj[:, 2:] - p2i[sel], axis=1) if len(X) else np.array([0.0])
    angle = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))

    res = TwoViewResult(
        detector=method, keypoints_1=len(k1), keypoints_2=len(k2), raw_matches=len(knn),
        ratio_matches=len(good), f_inliers=int(inl.sum()),
        inlier_ratio=round(float(inl.mean()), 3),
        mean_epipolar_distance_px=round(float(epipolar_distance(F, p1[inl], p2[inl]).mean()), 3),
        e_inliers=int(sel.sum()), triangulated_points=int(len(X)),
        points_in_front_ratio=round(float(front.mean()) if len(X) else 0.0, 3),
        mean_reprojection_error_px=round(float(reproj.mean()), 3),
        rotation_deg=round(angle, 2), focal_px_used=round(f, 1),
        homography_to_f_inlier_ratio=round(h_over_f, 3), planar_warning=h_over_f > 0.8)
    extras = {"F": F, "E": E, "R": R, "t": t, "K": K, "p1": p1[inl], "p2": p2[inl], "X": X,
              "kp1": k1, "kp2": k2, "good": good, "inlier_mask": inl}
    return res, extras


def run_pair(path1: Path, path2: Path, out_dir: Path, method: str = "sift",
             focal: float | None = None) -> TwoViewResult:
    img1, img2 = cv2.imread(str(path1)), cv2.imread(str(path2))
    if img1 is None or img2 is None:
        raise FileNotFoundError("Could not read one of the images")
    if img1.shape != img2.shape:
        img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))
    res, ex = two_view(img1, img2, method, focal)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    inlier_matches = [m for m, keep in zip(ex["good"], ex["inlier_mask"]) if keep][:200]
    vis = cv2.drawMatches(img1, ex["kp1"], img2, ex["kp2"], inlier_matches, None,
                          flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    cv2.imwrite(str(out_dir / f"matches_{method}.jpg"), vis)
    cv2.imwrite(str(out_dir / f"epipolar_{method}.jpg"),
                draw_epipolar(img1, img2, ex["F"], ex["p1"], ex["p2"]))
    (out_dir / f"two_view_{method}.json").write_text(json.dumps(asdict(res), indent=2))
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Two-view geometry experiment (OpenCV)")
    ap.add_argument("--img1", required=True)
    ap.add_argument("--img2", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--method", choices=["sift", "orb", "both"], default="both")
    ap.add_argument("--focal", type=float, default=None, help="Focal length in pixels, if known")
    args = ap.parse_args(argv)
    from src.config import resolve_path
    methods = ["sift", "orb"] if args.method == "both" else [args.method]
    for m in methods:
        try:
            r = run_pair(resolve_path(args.img1), resolve_path(args.img2),
                         resolve_path(args.out_dir), m, args.focal)
            print(json.dumps(asdict(r), indent=2))
        except (ValueError, FileNotFoundError) as e:
            print(f"[{m}] failed: {e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
