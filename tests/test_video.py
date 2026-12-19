"""Video input tests: sharp-frame extraction and the full pipeline on a video."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.synthetic import make_video
from src.video import extract_frames, is_video, probe


@pytest.fixture(scope="module")
def orbit(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("video")
    make_video(d / "orbit.mp4", seconds=8, fps=30, width=800, height=450, seed=2)
    return d / "orbit.mp4"


def test_probe(orbit: Path) -> None:
    info = probe(orbit)
    assert (info.width, info.height) == (800, 450)
    assert info.n_frames == 240 and abs(info.duration_s - 8.0) < 0.1
    assert is_video(orbit)


def test_extraction_keeps_sharp_frames(orbit: Path, tmp_path: Path) -> None:
    r = extract_frames(orbit, tmp_path / "frames", n_frames=20, candidates=3)
    assert r.n_extracted == 20
    assert len(list((tmp_path / "frames").glob("frame_*.jpg"))) == 20
    # In the synthetic video, frames i % 3 != 0 are motion-blurred.
    sharp = sum(i % 3 == 0 for i in r.frame_indices)
    assert sharp >= 18, r.frame_indices
    assert r.frame_indices == sorted(r.frame_indices)


def test_unreadable_video_raises(tmp_path: Path) -> None:
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    with pytest.raises(ValueError):
        probe(bad)


def test_find_video(orbit: Path, tmp_path: Path) -> None:
    from src.reconstruction import find_video
    assert find_video(orbit) == orbit
    d = tmp_path / "upload"
    d.mkdir()
    (d / "clip.mov").write_bytes(b"x")
    assert find_video(d) == d / "clip.mov"
    (d / "a.jpg").write_bytes(b"x")
    assert find_video(d) is None            # photos present: treat as a photo folder


def test_pipeline_on_video(orbit: Path, tmp_path: Path) -> None:
    pytest.importorskip("pycolmap")
    from src.config import load_config
    from src.reconstruction import VIDEO_STAGES, run_pipeline
    st = run_pipeline(orbit, "vid", tmp_path / "job", load_config(), matcher="sequential",
                      n_frames=24, max_image_size=800)
    assert st["state"] == "done", st.get("error")
    assert st["stages_done"] == VIDEO_STAGES
    assert set(st["timings_s"]) == set(VIDEO_STAGES)
    r = st["results"]
    assert r["frames"]["n_extracted"] == 24
    assert r["sfm"]["n_registered"] >= 20
    assert (tmp_path / "job" / "figures" / "keypoints.jpg").is_file()
    assert (tmp_path / "job" / "figures" / "matches_sift.jpg").is_file()
    # video frames must not be labelled "blurry" (they were chosen as the sharpest)
    manifest = (tmp_path / "job" / "dataset" / "quality_report.csv").read_text()
    assert "blurry" not in manifest


def test_notebook_collect_input(orbit: Path, tmp_path: Path) -> None:
    from src.notebook_demo import collect_input, environment
    src = tmp_path / "many"
    src.mkdir()
    for i in range(55):
        (src / f"p{i:03d}.jpg").write_bytes(b"x")
    folder, kind = collect_input(sorted(src.glob("*.jpg")), tmp_path / "in", "obj", max_photos=40)
    assert kind == "images" and len(list(folder.glob("*.jpg"))) == 40
    vid, kind = collect_input([orbit], tmp_path / "in", "obj")
    assert kind == "video" and vid.is_file()
    assert "colmap_cuda" in environment()
