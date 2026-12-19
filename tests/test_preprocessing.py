"""Unit tests for src/preprocessing.py using synthetic images (no real photos needed).

Run: python -m pytest -q
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.config import load_config
from src.preprocessing import (
    assess_image,
    grabcut_mask,
    list_images,
    prepare_dataset,
    resize_max_side,
)


def textured(h: int = 900, w: int = 1200, seed: int = 0, brightness: int = 0) -> np.ndarray:
    """Sharp, textured synthetic image (random blocks + edges)."""
    rng = np.random.default_rng(seed)
    small = rng.integers(30, 225, (h // 15, w // 15, 3), dtype=np.uint8)
    img = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    return cv2.add(img, np.full_like(img, brightness)) if brightness > 0 else img


@pytest.fixture()
def cfg() -> dict:
    return copy.deepcopy(load_config())


@pytest.fixture()
def raw_dir(tmp_path: Path) -> Path:
    d = tmp_path / "raw"
    d.mkdir()
    for i in range(10):
        cv2.imwrite(str(d / f"photo_{i:02d}.jpg"), textured(seed=i))
    cv2.imwrite(str(d / "blurry.jpg"), cv2.GaussianBlur(textured(seed=99), (0, 0), 8))
    cv2.imwrite(str(d / "dark.jpg"), (textured(seed=98) * 0.1).astype(np.uint8))
    cv2.imwrite(str(d / "tiny.jpg"), textured(200, 300, seed=97))
    (d / "corrupt.jpg").write_bytes(b"not an image")
    (d / "notes.txt").write_text("ignore me")
    (d / "photo_dup.jpg").write_bytes((d / "photo_00.jpg").read_bytes())
    return d


def test_list_images_filters_extensions(raw_dir: Path, cfg: dict) -> None:
    names = [p.name for p in list_images(raw_dir, cfg["preprocessing"]["allowed_extensions"])]
    assert "notes.txt" not in names
    assert "photo_00.jpg" in names


def test_list_images_missing_folder(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        list_images(tmp_path / "nope", [".jpg"])


def test_resize_keeps_aspect_and_never_upscales() -> None:
    img = np.zeros((1000, 2000, 3), np.uint8)
    out = resize_max_side(img, 500)
    assert out.shape[:2] == (250, 500)
    assert resize_max_side(img, 4000).shape == img.shape


def test_blur_detection_separates_sharp_and_blurred(tmp_path: Path, cfg: dict) -> None:
    sharp, blurred = tmp_path / "s.png", tmp_path / "b.png"
    cv2.imwrite(str(sharp), textured())
    cv2.imwrite(str(blurred), cv2.GaussianBlur(textured(), (0, 0), 8))
    qs, _ = assess_image(sharp, cfg["preprocessing"])
    qb, _ = assess_image(blurred, cfg["preprocessing"])
    assert qs.blur_score > qb.blur_score * 10
    assert "blurry" not in qs.flags and "blurry" in qb.flags


def test_dark_but_sharp_is_not_blurry(tmp_path: Path, cfg: dict) -> None:
    dark = tmp_path / "d.png"
    cv2.imwrite(str(dark), (textured() * 0.25).astype(np.uint8))
    q, _ = assess_image(dark, cfg["preprocessing"])
    assert "blurry" not in q.flags and "underexposed" in q.flags


def test_exposure_flags(tmp_path: Path, cfg: dict) -> None:
    dark, bright = tmp_path / "d.png", tmp_path / "w.png"
    cv2.imwrite(str(dark), (textured() * 0.1).astype(np.uint8))
    cv2.imwrite(str(bright), textured(brightness=200))
    assert "underexposed" in assess_image(dark, cfg["preprocessing"])[0].flags
    assert "overexposed" in assess_image(bright, cfg["preprocessing"])[0].flags


def test_prepare_dataset_end_to_end(raw_dir: Path, tmp_path: Path, cfg: dict) -> None:
    out_root, figs = tmp_path / "processed", tmp_path / "figs"
    summary = prepare_dataset(raw_dir, "obj", cfg, out_root, figs)
    by_name = {q["source"]: q for q in summary["images"]}

    assert summary["n_input_files"] == 15          # notes.txt excluded
    assert summary["n_accepted"] == 11             # 10 sharp + dark (exposure only reported)
    assert not by_name["blurry.jpg"]["accepted"]
    assert not by_name["tiny.jpg"]["accepted"]
    assert not by_name["corrupt.jpg"]["accepted"]
    assert "unreadable" in by_name["corrupt.jpg"]["flags"]
    assert not by_name["photo_dup.jpg"]["accepted"]
    assert by_name["dark.jpg"]["accepted"] and "underexposed" in by_name["dark.jpg"]["flags"]

    imgs = sorted((out_root / "obj" / "images").glob("*.jpg"))
    assert len(imgs) == 11 and imgs[0].name == "img_0001.jpg"
    assert max(cv2.imread(str(imgs[0])).shape[:2]) <= cfg["preprocessing"]["max_side_px"]
    manifest = json.loads((out_root / "obj" / "manifest.json").read_text())
    assert manifest["n_accepted"] == 11
    assert (out_root / "obj" / "quality_report.csv").is_file()
    assert (figs / "obj_contact_sheet.jpg").is_file()


def test_prepare_dataset_refuses_overwrite(raw_dir: Path, tmp_path: Path, cfg: dict) -> None:
    prepare_dataset(raw_dir, "obj", cfg, tmp_path / "p")
    with pytest.raises(FileExistsError):
        prepare_dataset(raw_dir, "obj", cfg, tmp_path / "p")
    prepare_dataset(raw_dir, "obj", cfg, tmp_path / "p", overwrite=True)


def test_grabcut_mask_finds_central_object() -> None:
    img = np.full((300, 400, 3), 230, np.uint8)
    cv2.circle(img, (200, 150), 80, (20, 60, 160), -1)
    m = grabcut_mask(img, rect_margin=0.1, iterations=3)
    assert m.dtype == np.uint8 and m[150, 200] == 255 and m[5, 5] == 0


def test_sharpest_per_window_selects_one_frame_per_group(tmp_path: Path, cfg: dict) -> None:
    """Video mode: one frame per window (the sharpest), whatever the absolute threshold."""
    src = tmp_path / "frames"
    src.mkdir()
    sigmas = [3.0, 1.0, 2.0, 0.0, 2.5, 3.0, 1.5, 2.0, 3.0]   # 0 = sharpest of its window
    for i, sg in enumerate(sigmas):
        img = textured(seed=i)
        if sg > 0:
            img = cv2.GaussianBlur(img, (0, 0), sg)
        cv2.imwrite(str(src / f"frame_{i:05d}.png"), img)
    cfg["preprocessing"]["blur_threshold"] = 1e9        # would reject everything
    cfg["preprocessing"]["relative_blur_factor"] = 0.0
    cfg["preprocessing"]["sharpest_per_window"] = 3
    s = prepare_dataset(src, "vid", cfg, tmp_path / "out")
    kept = [q["source"] for q in s["images"] if q["accepted"]]
    assert kept == ["frame_00001.png", "frame_00003.png", "frame_00006.png"]


def test_all_blurry_gives_actionable_warning(tmp_path: Path, cfg: dict) -> None:
    src = tmp_path / "soft"
    src.mkdir()
    for i in range(5):
        cv2.imwrite(str(src / f"f{i}.png"), cv2.GaussianBlur(textured(seed=i), (0, 0), 6))
    cfg["preprocessing"]["relative_blur_factor"] = 0.0   # absolute mode
    s = prepare_dataset(src, "soft", cfg, tmp_path / "out")
    assert s["n_accepted"] == 0
    assert any("--sharpest-per" in w for w in s["warnings"])


def test_relative_blur_accepts_soft_camera_and_rejects_outlier(tmp_path: Path, cfg: dict) -> None:
    """Photos from a soft camera: absolute threshold rejects all, relative mode keeps them."""
    src = tmp_path / "soft"
    src.mkdir()
    for i in range(10):
        img = cv2.GaussianBlur(textured(seed=i), (0, 0), 6 if i == 4 else 2)
        cv2.imwrite(str(src / f"p{i}.png"), img)
    cfg["preprocessing"]["blur_threshold"] = 1e6       # absolute mode would reject everything
    cfg["preprocessing"]["relative_blur_factor"] = 0.6
    s = prepare_dataset(src, "soft", cfg, tmp_path / "out")
    rejected = [q["source"] for q in s["images"] if not q["accepted"]]
    assert rejected == ["p4.png"]
    assert s["n_accepted"] == 9
