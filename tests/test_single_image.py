"""Tests de src/single_image.py (sans télécharger le modèle TripoSR)."""

from __future__ import annotations

import io
import zipfile

import numpy as np
import pytest

from src import single_image as si


def test_availability_keys() -> None:
    a = si.availability()
    assert {"code", "missing", "gpu", "ready", "triposr_dir"} <= set(a)


def test_marching_cubes_fallback_geometry() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("skimage")
    n = 48
    x = torch.linspace(0, 1, n)
    X, Y, Z = torch.meshgrid(x, x, x, indexing="ij")
    d = ((X - 0.4) / 0.3) ** 2 + ((Y - 0.5) / 0.2) ** 2 + ((Z - 0.6) / 0.25) ** 2
    v, f = si._skimage_marching_cubes(-(1 - d), 0.0)      # négatif à l'intérieur
    v = v[..., [2, 1, 0]].numpy() / (n - 1)                 # comme TripoSR
    assert np.allclose(v.mean(0), [0.4, 0.5, 0.6], atol=0.01)
    assert np.allclose(v.max(0) - v.min(0), [0.6, 0.4, 0.5], atol=0.03)
    vol = si._signed_volume(v, f.numpy())
    assert vol == pytest.approx(4 / 3 * np.pi * 0.3 * 0.2 * 0.25, rel=0.05)  # faces vers l'extérieur


def test_marching_cubes_empty_field() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("skimage")
    v, f = si._skimage_marching_cubes(torch.ones(8, 8, 8), 0.0)
    assert v.shape == (0, 3) and f.shape == (0, 3)


def _sphere_mesh(path):
    trimesh = pytest.importorskip("trimesh")
    m = trimesh.creation.icosphere(subdivisions=2)
    m.visual.vertex_colors = np.tile([180, 40, 30, 255], (len(m.vertices), 1))
    m.export(str(path))


def test_mesh_arrays_and_figure(tmp_path) -> None:
    pytest.importorskip("plotly")
    p = tmp_path / "mesh.ply"
    _sphere_mesh(p)
    v, f, c = si.load_mesh_arrays(p)
    assert v.shape[1] == 3 and f.shape[1] == 3 and c is not None
    assert tuple(c[0]) == (180, 40, 30)
    fig = si.mesh_figure(p)
    assert len(fig.data) == 1


def test_import_zip_from_colab(tmp_path) -> None:
    src = tmp_path / "src"
    src.mkdir()
    _sphere_mesh(src / "mesh.ply")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:     # même structure que le notebook
        for name in ("00_chaise", "01_tasse"):
            z.write(src / "mesh.ply", f"{name}/mesh.ply")
            z.writestr(f"{name}/result.json", "{}")
    dirs = si.import_zip(buf.getvalue(), tmp_path / "res", "colab")
    assert len(dirs) == 2 and all(si.find_mesh(d) for d in dirs)
    assert len(si.list_results(tmp_path / "res")) == 2


def test_import_zip_refuses_escape(tmp_path) -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("../evil.txt", "x")
    with pytest.raises(ValueError):
        si.import_zip(buf.getvalue(), tmp_path / "res", "bad")


def test_import_zip_without_mesh(tmp_path) -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("readme.txt", "rien")
    with pytest.raises(ValueError):
        si.import_zip(buf.getvalue(), tmp_path / "res", "vide")


def test_adapt_vit_keys_old_to_new() -> None:
    old = {f"image_tokenizer.model.encoder.layer.0.{a}.weight": 1 for a in (
        "attention.attention.query", "attention.attention.key", "attention.attention.value",
        "attention.output.dense", "intermediate.dense", "output.dense",
        "layernorm_before", "layernorm_after")}
    old["image_tokenizer.model.embeddings.cls_token"] = 0
    old["backbone.x.weight"] = 2
    new_names = {f"image_tokenizer.model.layers.0.{a}.weight" for a in (
        "attention.q_proj", "attention.k_proj", "attention.v_proj", "attention.o_proj",
        "mlp.fc1", "mlp.fc2", "layernorm_before", "layernorm_after")}
    expected = new_names | {"image_tokenizer.model.embeddings.cls_token", "backbone.x.weight"}
    assert set(si.adapt_vit_keys(old, expected)) == expected
    # transformers 4 : les noms sont déjà bons, rien ne change
    assert si.adapt_vit_keys(old, set(old)) == old
