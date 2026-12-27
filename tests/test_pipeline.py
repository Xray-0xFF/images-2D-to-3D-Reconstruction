"""Integration tests on the synthetic dataset (known ground truth).

Run: python -m pytest -q            (the SfM tests take ~30 s on a laptop CPU)
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.synthetic import make_dataset

pycolmap = pytest.importorskip("pycolmap")
o3d = pytest.importorskip("open3d")


@pytest.fixture(scope="module")
def synth(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("synth")
    make_dataset(d, n_views=20, width=800, height=600, seed=1)
    return d


@pytest.fixture(scope="module")
def sfm(synth: Path, tmp_path_factory):
    from src.colmap_pipeline import run_sfm
    ws = tmp_path_factory.mktemp("ws")
    return run_sfm(synth, ws, max_image_size=800), ws


def test_sfm_registers_all_views(sfm) -> None:
    res, ws = sfm
    assert res.success
    assert res.registration_ratio >= 0.9
    assert res.n_points3D > 1000
    assert res.mean_reprojection_error_px < 1.0
    for f in ("sparse_points.ply", "cameras.json", "sfm_metrics.json"):
        assert (ws / f).is_file()


def test_sfm_geometry_matches_ground_truth(sfm, synth: Path) -> None:
    from src.evaluation import evaluate_geometry
    _, ws = sfm
    g = evaluate_geometry(ws, synth / "ground_truth")
    assert g["camera_rotation_error_deg"]["mean"] < 0.5
    assert g["point_to_surface"]["within_1pct_object_size"] > 0.9


def test_focal_length_recovered(sfm) -> None:
    res, _ = sfm
    assert abs(res.camera_params[0] - 0.9 * 800) / (0.9 * 800) < 0.02


def test_nerfstudio_export_cameras_look_at_object(sfm, synth: Path, tmp_path: Path) -> None:
    from src.colmap_pipeline import export_nerfstudio
    res, _ = sfm
    tf_path = export_nerfstudio(Path(res.sparse_model_dir), synth, tmp_path / "ns")
    tf = json.loads(tf_path.read_text())
    assert tf["camera_model"] == "OPENCV" and len(tf["frames"]) == res.n_registered
    pts = np.asarray(o3d.io.read_point_cloud(str(tmp_path / "ns" / "sparse_pc.ply")).points)
    centre = np.median(pts, axis=0)
    for fr in tf["frames"]:
        M = np.array(fr["transform_matrix"])
        to_obj = centre - M[:3, 3]
        assert (-M[:3, 2]) @ to_obj / np.linalg.norm(to_obj) > 0.95  # OpenGL: camera looks along -Z
        assert (tmp_path / "ns" / fr["file_path"]).is_file()


def test_sfm_fails_cleanly_with_too_few_images(synth: Path, tmp_path: Path) -> None:
    from src.colmap_pipeline import ReconstructionError, run_sfm
    few = tmp_path / "few"
    few.mkdir()
    for p in sorted(synth.glob("*.jpg"))[:2]:
        (few / p.name).write_bytes(p.read_bytes())
    with pytest.raises(ReconstructionError):
        run_sfm(few, tmp_path / "ws")


def test_two_view_pose_on_non_planar_pair(synth: Path) -> None:
    from src.feature_matching import two_view
    gt = json.loads((synth / "ground_truth" / "cameras.json").read_text())
    a, b = 10, 11                       # upper ring: the box dominates the view
    R = [np.array(gt["cameras"][i]["R_world_to_cam"]) for i in (a, b)]
    img = [cv2.imread(str(synth / f"view_{i:03d}.jpg")) for i in (a, b)]
    res, ex = two_view(img[0], img[1], "sift", focal=gt["K"][0][0])
    dR = ex["R"] @ (R[1] @ R[0].T).T
    err = np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1)))
    assert err < 3.0
    assert res.points_in_front_ratio > 0.95


def test_mesh_from_sphere(tmp_path: Path) -> None:
    from src.mesh_processing import cloud_to_mesh
    pcd = o3d.geometry.TriangleMesh.create_sphere(1.0).sample_points_uniformly(5000)
    o3d.io.write_point_cloud(str(tmp_path / "s.ply"), pcd)
    rep = cloud_to_mesh(tmp_path / "s.ply", tmp_path / "mesh", depth=6)
    assert rep["mesh"]["triangles"] > 500
    assert rep["mesh"]["connected_components"] == 1
    for fmt in ("ply", "obj", "glb"):
        assert Path(rep["files"][fmt]).is_file()


def test_umeyama_recovers_similarity() -> None:
    from src.evaluation import apply_similarity, umeyama
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 3))
    Rt, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    Rt *= np.sign(np.linalg.det(Rt))
    Y = apply_similarity(X, 2.5, Rt, np.array([1.0, -2.0, 0.5]))
    s, R, t = umeyama(X, Y)
    assert abs(s - 2.5) < 1e-9 and np.allclose(R, Rt) and np.allclose(apply_similarity(X, s, R, t), Y)


def test_results_csv_adds_columns(tmp_path: Path) -> None:
    from src.evaluation import append_results_row
    p = tmp_path / "r.csv"
    append_results_row(p, {"a": 1})
    append_results_row(p, {"a": 2, "b": 3})
    lines = p.read_text().strip().splitlines()
    assert lines[0] == "a,b" and len(lines) == 3


def test_colab_package_and_import(sfm, synth: Path, tmp_path: Path) -> None:
    from src.colmap_pipeline import export_nerfstudio
    from src.nerf_training import build_commands, import_results, package_for_colab
    res, _ = sfm
    export_nerfstudio(Path(res.sparse_model_dir), synth, tmp_path / "ns")
    z = package_for_colab(tmp_path / "ns", tmp_path / "ds.zip", Path(res.sparse_model_dir))
    names = zipfile.ZipFile(z).namelist()
    assert "dataset/transforms.json" in names
    assert any(n.startswith("dataset/colmap_sparse/") for n in names)

    cmds = build_commands("/content/data/dataset", "obj")
    assert "--pipeline.model.predict-normals True" in cmds["train"]
    assert "nerfstudio-data" in cmds["train"]

    # Structure of a results zip (content is a placeholder: this tests the importer only)
    rz = tmp_path / "nerf_results.zip"
    with zipfile.ZipFile(rz, "w") as zf:
        zf.writestr("train_info.json", json.dumps({"iterations": 10, "train_exit_code": 0}))
        zf.writestr("eval.json", json.dumps({"experiment_name": "obj", "method_name": "nerfacto",
                                             "results": {"psnr": 1.0, "ssim": 0.1}}))
    s = import_results(rz, "obj", dest_root=tmp_path / "nerf")
    assert s["eval"]["psnr"] == 1.0 and s["train_info"]["iterations"] == 10

    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as zf:
        zf.writestr("../../evil.txt", "x")
    with pytest.raises(ValueError):
        import_results(bad, "evil", dest_root=tmp_path / "nerf")


def test_full_job_pipeline(synth: Path, tmp_path: Path) -> None:
    from src.config import load_config
    from src.reconstruction import run_pipeline
    st = run_pipeline(synth, "synth", tmp_path / "job", load_config())
    assert st["state"] == "done", st.get("error")
    r = st["results"]
    assert r["sfm"]["n_registered"] >= 18
    assert "geometry" in r and Path(r["colab_zip"]).is_file()
