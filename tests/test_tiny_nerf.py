"""My neural network (src/tiny_nerf.py): it must learn, save, reload and predict."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("pycolmap")

from src.tiny_nerf import (ModelConfig, TinyNeRF, TrainConfig, TrainedNeRF,  # noqa: E402
                           positional_encoding, psnr, render_rays, ssim, train)


@pytest.fixture(scope="module")
def ns_dataset(tmp_path_factory) -> Path:
    from src.colmap_pipeline import export_nerfstudio, run_sfm
    from src.synthetic import make_dataset
    d = tmp_path_factory.mktemp("nerf")
    make_dataset(d / "imgs", n_views=16, width=640, height=480, seed=4)
    res = run_sfm(d / "imgs", d / "ws", max_image_size=640)
    export_nerfstudio(Path(res.sparse_model_dir), d / "imgs", d / "ns")
    return d / "ns"


def test_positional_encoding_shape() -> None:
    x = torch.zeros(5, 3)
    assert positional_encoding(x, 4).shape == (5, 3 + 3 * 2 * 4)


def test_volume_rendering_outputs_are_valid() -> None:
    model = TinyNeRF(ModelConfig(width=32, depth=2, skip=1))
    ro, rd = torch.zeros(10, 3), torch.nn.functional.normalize(torch.randn(10, 3), dim=-1)
    out = render_rays(model, ro, rd, 0.1, 2.0, n_samples=16, perturb=True)
    assert out["rgb"].shape == (10, 3)
    assert torch.all((out["acc"] >= 0) & (out["acc"] <= 1.0 + 1e-5))


def test_metrics() -> None:
    a = np.random.default_rng(0).random((32, 32, 3))
    assert psnr(a, a) == float("inf")
    assert abs(ssim(a, a) - 1.0) < 1e-6
    assert psnr(a, np.clip(a + 0.1, 0, 1)) < 25


def test_network_learns_saves_and_predicts(ns_dataset: Path, tmp_path: Path) -> None:
    cfg = TrainConfig(iters=200, width=24, batch_rays=256, n_samples=24, log_every=20,
                      eval_every=200, model=ModelConfig(width=64, depth=4, skip=2))
    m = train(ns_dataset, tmp_path / "m.pt", cfg, device="cpu")
    hist = m and __import__("json").loads((tmp_path / "m.json").read_text())["history"]
    first = np.mean([h["loss"] for h in hist[:2]])
    last = np.mean([h["loss"] for h in hist[-2:]])
    assert last < 0.8 * first, (first, last)          # the loss goes down: it learns
    assert m["n_test"] >= 1 and np.isfinite(m["psnr_test_mean"])
    net = TrainedNeRF(tmp_path / "m.pt")              # reload without retraining
    pose = net.orbit_pose(45.0)
    assert np.allclose(pose[:3, :3] @ pose[:3, :3].T, np.eye(3), atol=1e-5)
    rgb, depth, dt = net.render(pose)
    assert rgb.shape == (net.ck["H"], net.ck["W"], 3) and depth.shape == rgb.shape[:2]
    assert 0.0 <= rgb.min() and rgb.max() <= 1.0 and dt > 0
