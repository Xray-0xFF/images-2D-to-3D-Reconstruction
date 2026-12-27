"""Mon réseau de neurones : un NeRF simplifié, écrit de zéro en PyTorch.

Idée (Mildenhall et al., 2020) : un réseau F(x, d) -> (densité σ, couleur c) représente
la scène. Pour un pixel, on lance un rayon depuis la caméra, on interroge le réseau en
N points du rayon, puis on combine les couleurs par rendu volumique :

    C(r) = Σ_k T_k · (1 - exp(-σ_k δ_k)) · c_k ,   T_k = exp(-Σ_{l<k} σ_l δ_l)

L'entraînement minimise l'écart entre C(r) et la couleur réelle du pixel, sur les
images d'entraînement. Les poses des caméras viennent de COLMAP (transforms.json
exporté par le pipeline). Un modèle = UNE scène : un nouvel objet demande un nouvel
entraînement. La prédiction (rendu d'une nouvelle vue) se fait ensuite sans réentraîner.

    # entraînement (GPU conseillé, Colab)
    python -m src.tiny_nerf train --data outputs/jobs/<job>/<nom>_nerfstudio.zip \
        --out outputs/models/mug.pt --iters 10000
    # prédiction (CPU suffit)
    python -m src.tiny_nerf render --model outputs/models/mug.pt --theta 45 --out vue.png
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
import time
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# 1. Données : images + caméras (poses COLMAP)
# --------------------------------------------------------------------------- #
@dataclass
class SceneData:
    images: np.ndarray          # (N, H, W, 3) float32 dans [0, 1]
    c2w: np.ndarray             # (N, 4, 4) caméra -> monde, convention OpenGL (regarde vers -Z)
    focal: tuple[float, float]  # fx, fy en pixels (à la résolution réduite)
    center: tuple[float, float] # cx, cy
    H: int
    W: int
    near: float
    far: float
    names: list[str]
    norm_center: list[float]    # translation appliquée pour centrer la scène
    norm_scale: float           # facteur d'échelle appliqué


def _closest_point_to_axes(origins: np.ndarray, dirs: np.ndarray) -> np.ndarray:
    """Point 3D le plus proche de tous les axes optiques (≈ l'objet regardé)."""
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for o, d in zip(origins, dirs):
        d = d / np.linalg.norm(d)
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ o
    return np.linalg.lstsq(A, b, rcond=None)[0]


def _read_ply_points(path: Path) -> np.ndarray | None:
    try:
        import open3d as o3d
        pts = np.asarray(o3d.io.read_point_cloud(str(path)).points)
        return pts if len(pts) else None
    except Exception:  # noqa: BLE001 - optional
        return None


def load_scene(data: str | Path, width: int = 128) -> SceneData:
    """Lit un jeu Nerfstudio (dossier ou zip produit par le pipeline) et réduit les images.

    La scène est recentrée sur le point regardé par les caméras et mise à l'échelle
    pour que les caméras soient à une distance ≤ 1 : les mêmes hyperparamètres
    marchent alors pour n'importe quel objet.
    """
    data = Path(data)
    if data.suffix == ".zip":
        tmp = Path(tempfile.mkdtemp(prefix="nerfdata_"))
        zipfile.ZipFile(data).extractall(tmp)
        cands = list(tmp.rglob("transforms.json"))
        if not cands:
            raise FileNotFoundError("transforms.json absent du zip")
        data = cands[0].parent
    tf = json.loads((data / "transforms.json").read_text())
    w0, h0 = int(tf["w"]), int(tf["h"])
    s = width / w0
    W, H = width, int(round(h0 * s))
    fx, fy = tf["fl_x"] * s, tf["fl_y"] * s
    cx, cy = tf["cx"] * s, tf["cy"] * s

    imgs, poses, names = [], [], []
    for fr in tf["frames"]:
        p = data / fr["file_path"]
        im = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if im is None:
            continue
        im = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
        imgs.append(cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0)
        poses.append(np.array(fr["transform_matrix"], dtype=np.float64))
        names.append(Path(fr["file_path"]).name)
    if len(imgs) < 3:
        raise ValueError("Il faut au moins 3 images avec une pose")
    c2w = np.stack(poses)

    # Normalisation : centre = point regardé par toutes les caméras ; échelle = caméras à ≤ 1.
    origins, fwd = c2w[:, :3, 3], -c2w[:, :3, 2]
    center = _closest_point_to_axes(origins, fwd)
    scale = 1.0 / np.max(np.linalg.norm(origins - center, axis=1))
    c2w[:, :3, 3] = (origins - center) * scale

    # Bornes near/far à partir du nuage COLMAP (profondeurs des points vus), sinon défaut.
    near, far = 0.05, 2.2
    pts = _read_ply_points(data / tf.get("ply_file_path", "sparse_pc.ply"))
    if pts is not None:
        pts = (pts - center) * scale
        pts = pts[np.linalg.norm(pts, axis=1) < 3.0]
        depths = []
        for m in c2w:
            z = -((pts - m[:3, 3]) @ m[:3, :3])[:, 2]          # profondeur le long de -Z
            depths.append(z[z > 0])
        if depths and sum(len(d) for d in depths) > 50:
            dd = np.concatenate(depths)
            near = float(max(0.02, np.percentile(dd, 1) * 0.7))
            far = float(np.percentile(dd, 99) * 1.3)
    return SceneData(np.stack(imgs), c2w.astype(np.float32), (fx, fy), (cx, cy), H, W,
                     near, far, names, center.tolist(), float(scale))


def get_rays(H: int, W: int, focal: tuple[float, float], center: tuple[float, float],
             c2w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Origine et direction (normalisée) du rayon de chaque pixel (convention OpenGL)."""
    dev = c2w.device
    j, i = torch.meshgrid(torch.arange(H, device=dev, dtype=torch.float32) + 0.5,
                          torch.arange(W, device=dev, dtype=torch.float32) + 0.5, indexing="ij")
    dirs = torch.stack([(i - center[0]) / focal[0], -(j - center[1]) / focal[1],
                        -torch.ones_like(i)], dim=-1)
    rd = dirs @ c2w[:3, :3].T
    rd = rd / rd.norm(dim=-1, keepdim=True)
    ro = c2w[:3, 3].expand_as(rd)
    return ro.reshape(-1, 3), rd.reshape(-1, 3)


# --------------------------------------------------------------------------- #
# 2. Le réseau
# --------------------------------------------------------------------------- #
def positional_encoding(x: torch.Tensor, n_freq: int) -> torch.Tensor:
    """[x, sin(2^k x), cos(2^k x)] : permet au MLP d'apprendre des détails fins."""
    out = [x]
    for k in range(n_freq):
        out += [torch.sin((2.0 ** k) * x), torch.cos((2.0 ** k) * x)]
    return torch.cat(out, dim=-1)


@dataclass
class ModelConfig:
    freq_xyz: int = 10       # fréquences de l'encodage de la position
    freq_dir: int = 4        # fréquences de l'encodage de la direction
    width: int = 128         # neurones par couche
    depth: int = 6           # couches du tronc
    skip: int = 3            # couche où l'on réinjecte l'entrée (comme le NeRF original)


class TinyNeRF(nn.Module):
    """MLP : (position encodée) -> densité σ ; (+ direction encodée) -> couleur RVB."""

    def __init__(self, cfg: ModelConfig = ModelConfig()):
        super().__init__()
        self.cfg = cfg
        in_x = 3 + 6 * cfg.freq_xyz
        in_d = 3 + 6 * cfg.freq_dir
        layers = []
        for i in range(cfg.depth):
            n_in = in_x if i == 0 else cfg.width + (in_x if i == cfg.skip else 0)
            layers.append(nn.Linear(n_in, cfg.width))
        self.layers = nn.ModuleList(layers)
        self.sigma = nn.Linear(cfg.width, 1)
        self.feature = nn.Linear(cfg.width, cfg.width)
        self.rgb = nn.Sequential(nn.Linear(cfg.width + in_d, cfg.width // 2), nn.ReLU(),
                                 nn.Linear(cfg.width // 2, 3))

    def forward(self, x: torch.Tensor, d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ex = positional_encoding(x, self.cfg.freq_xyz)
        ed = positional_encoding(d, self.cfg.freq_dir)
        h = ex
        for i, layer in enumerate(self.layers):
            if i == self.cfg.skip:
                h = torch.cat([h, ex], dim=-1)
            h = F.relu(layer(h))
        sigma = F.softplus(self.sigma(h).squeeze(-1) - 1.0)       # densité ≥ 0
        rgb = torch.sigmoid(self.rgb(torch.cat([self.feature(h), ed], dim=-1)))
        return sigma, rgb


# --------------------------------------------------------------------------- #
# 3. Rendu volumique
# --------------------------------------------------------------------------- #
def render_rays(model: TinyNeRF, ro: torch.Tensor, rd: torch.Tensor, near: float, far: float,
                n_samples: int = 64, perturb: bool = False) -> dict[str, torch.Tensor]:
    """Couleur, profondeur et opacité de chaque rayon."""
    n = ro.shape[0]
    t = torch.linspace(near, far, n_samples, device=ro.device).expand(n, n_samples)
    if perturb:                                     # échantillonnage stratifié (entraînement)
        mids = 0.5 * (t[:, 1:] + t[:, :-1])
        upper = torch.cat([mids, t[:, -1:]], -1)
        lower = torch.cat([t[:, :1], mids], -1)
        t = lower + (upper - lower) * torch.rand_like(t)
    pts = ro[:, None, :] + rd[:, None, :] * t[..., None]          # (n, S, 3)
    dirs = rd[:, None, :].expand_as(pts)
    sigma, rgb = model(pts.reshape(-1, 3), dirs.reshape(-1, 3))
    sigma, rgb = sigma.view(n, n_samples), rgb.view(n, n_samples, 3)
    delta = torch.cat([t[:, 1:] - t[:, :-1], torch.full_like(t[:, :1], 1e10)], -1)
    alpha = 1.0 - torch.exp(-sigma * delta)                       # opacité de chaque segment
    trans = torch.cumprod(torch.cat([torch.ones_like(alpha[:, :1]),
                                     1.0 - alpha + 1e-10], -1), -1)[:, :-1]
    w = alpha * trans                                             # contribution de chaque point
    return {"rgb": (w[..., None] * rgb).sum(1), "depth": (w * t).sum(1), "acc": w.sum(1)}


@torch.no_grad()
def render_image(model: TinyNeRF, c2w: np.ndarray | torch.Tensor, H: int, W: int,
                 focal: tuple[float, float], center: tuple[float, float], near: float,
                 far: float, n_samples: int = 64, chunk: int = 8192,
                 device: str | torch.device = "cpu") -> tuple[np.ndarray, np.ndarray]:
    """Prédit une image entière (RVB + profondeur) pour une pose donnée."""
    c2w_t = torch.as_tensor(np.asarray(c2w, dtype=np.float32), device=device)
    ro, rd = get_rays(H, W, focal, center, c2w_t)
    rgbs, depths = [], []
    for i in range(0, ro.shape[0], chunk):
        out = render_rays(model, ro[i:i + chunk], rd[i:i + chunk], near, far, n_samples)
        rgbs.append(out["rgb"])
        depths.append(out["depth"])
    rgb = torch.cat(rgbs).view(H, W, 3).clamp(0, 1).cpu().numpy()
    depth = torch.cat(depths).view(H, W).cpu().numpy()
    return rgb, depth


# --------------------------------------------------------------------------- #
# 4. Mesures
# --------------------------------------------------------------------------- #
def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return float("inf") if mse == 0 else -10.0 * math.log10(mse)


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    """SSIM (Wang et al., 2004), fenêtre gaussienne 11×11, σ = 1,5, moyenne sur RVB."""
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    vals = []
    for c in range(3):
        x, y = a[..., c].astype(np.float64), b[..., c].astype(np.float64)
        blur = lambda z: cv2.GaussianBlur(z, (11, 11), 1.5)  # noqa: E731
        mx, my = blur(x), blur(y)
        sxx, syy, sxy = blur(x * x) - mx ** 2, blur(y * y) - my ** 2, blur(x * y) - mx * my
        m = ((2 * mx * my + C1) * (2 * sxy + C2)) / ((mx ** 2 + my ** 2 + C1) * (sxx + syy + C2))
        vals.append(m.mean())
    return float(np.mean(vals))


# --------------------------------------------------------------------------- #
# 5. Entraînement
# --------------------------------------------------------------------------- #
@dataclass
class TrainConfig:
    iters: int = 10000
    batch_rays: int = 2048
    lr: float = 5e-4
    lr_final: float = 5e-5
    n_samples: int = 64
    width: int = 128              # largeur des images d'entraînement (pixels)
    holdout_every: int = 8        # 1 image sur 8 est mise de côté pour l'évaluation
    log_every: int = 100
    eval_every: int = 1000
    seed: int = 0
    model: ModelConfig = field(default_factory=ModelConfig)


def train(data: str | Path, out: str | Path, cfg: TrainConfig = TrainConfig(),
          device: str | None = None,
          progress: Callable[[dict[str, Any]], None] | None = None) -> dict[str, Any]:
    """Entraîne le réseau sur une scène et sauvegarde le modèle (.pt)."""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    scene = load_scene(data, cfg.width)
    n = len(scene.images)
    test_ids = list(range(0, n, cfg.holdout_every))
    if len(test_ids) == n:
        test_ids = [0]
    train_ids = [i for i in range(n) if i not in test_ids]

    # Tous les rayons d'entraînement, calculés une fois.
    ros, rds, cols = [], [], []
    for i in train_ids:
        ro, rd = get_rays(scene.H, scene.W, scene.focal, scene.center,
                          torch.as_tensor(scene.c2w[i], device=dev))
        ros.append(ro)
        rds.append(rd)
        cols.append(torch.as_tensor(scene.images[i], device=dev).reshape(-1, 3))
    ros, rds, cols = torch.cat(ros), torch.cat(rds), torch.cat(cols)

    model = TinyNeRF(cfg.model).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    gamma = (cfg.lr_final / cfg.lr) ** (1.0 / max(1, cfg.iters))
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma)
    n_params = sum(p.numel() for p in model.parameters())
    history: list[dict[str, Any]] = []
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for it in range(1, cfg.iters + 1):
        idx = torch.randint(0, ros.shape[0], (cfg.batch_rays,), device=dev)
        outp = render_rays(model, ros[idx], rds[idx], scene.near, scene.far,
                           cfg.n_samples, perturb=True)
        loss = F.mse_loss(outp["rgb"], cols[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if it % cfg.log_every == 0 or it == 1:
            rec: dict[str, Any] = {"iter": it, "loss": loss.item(),
                                   "psnr_train_batch": -10 * math.log10(max(loss.item(), 1e-10)),
                                   "time_s": round(time.perf_counter() - t0, 1)}
            if it % cfg.eval_every == 0 or it == cfg.iters:
                model.eval()
                i = test_ids[0]
                pred, _ = render_image(model, scene.c2w[i], scene.H, scene.W, scene.focal,
                                       scene.center, scene.near, scene.far, cfg.n_samples,
                                       device=dev)
                rec["psnr_test_view"] = psnr(pred, scene.images[i])
                model.train()
            history.append(rec)
            if progress:
                progress(rec)
    train_time = time.perf_counter() - t0

    # Évaluation finale sur TOUTES les vues mises de côté (jamais vues à l'entraînement).
    model.eval()
    evals = []
    for i in test_ids:
        pred, _ = render_image(model, scene.c2w[i], scene.H, scene.W, scene.focal, scene.center,
                               scene.near, scene.far, cfg.n_samples, device=dev)
        evals.append({"image": scene.names[i], "psnr": psnr(pred, scene.images[i]),
                      "ssim": ssim(pred, scene.images[i])})
    metrics = {"psnr_test_mean": float(np.mean([e["psnr"] for e in evals])),
               "ssim_test_mean": float(np.mean([e["ssim"] for e in evals])),
               "per_view": evals, "n_train": len(train_ids), "n_test": len(test_ids),
               "train_time_s": round(train_time, 1), "iters": cfg.iters,
               "n_params": n_params, "device": str(dev),
               "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else None,
               "peak_gpu_memory_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1)
               if dev.type == "cuda" else None,
               "torch": torch.__version__}
    ckpt = {"model_state": {k: v.cpu() for k, v in model.state_dict().items()},
            "model_cfg": asdict(cfg.model), "train_cfg": {k: v for k, v in asdict(cfg).items()
                                                          if k != "model"},
            "H": scene.H, "W": scene.W, "focal": scene.focal, "center": scene.center,
            "near": scene.near, "far": scene.far, "norm_center": scene.norm_center,
            "norm_scale": scene.norm_scale,
            "c2w_train": scene.c2w[train_ids], "c2w_test": scene.c2w[test_ids],
            "test_images": (scene.images[test_ids] * 255).astype(np.uint8),
            "test_names": [scene.names[i] for i in test_ids],
            "history": history, "metrics": metrics}
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, out)
    (out.with_suffix(".json")).write_text(json.dumps({"metrics": metrics, "history": history},
                                                     indent=2))
    return metrics


# --------------------------------------------------------------------------- #
# 6. Prédiction (inférence) avec un modèle sauvegardé
# --------------------------------------------------------------------------- #
class TrainedNeRF:
    """Charge un modèle entraîné et calcule des vues nouvelles (sans réentraîner)."""

    def __init__(self, path: str | Path, device: str = "cpu"):
        ck = torch.load(str(path), map_location=device, weights_only=False)
        self.ck = ck
        self.device = device
        self.model = TinyNeRF(ModelConfig(**ck["model_cfg"])).to(device)
        self.model.load_state_dict(ck["model_state"])
        self.model.eval()
        c2w = np.asarray(ck["c2w_train"])
        pos = c2w[:, :3, 3]
        self.radius = float(np.mean(np.linalg.norm(pos, axis=1)))
        up = c2w[:, :3, 1].mean(0)
        self.up = up / np.linalg.norm(up)
        ref = pos[0] - (pos[0] @ self.up) * self.up
        self.e1 = ref / np.linalg.norm(ref)
        self.e2 = np.cross(self.up, self.e1)
        elev = np.degrees(np.arcsin(np.clip((pos / np.linalg.norm(pos, axis=1, keepdims=True))
                                            @ self.up, -1, 1)))
        self.elev_range = (float(elev.min()), float(elev.max()))
        self.elev_mean = float(elev.mean())

    @property
    def metrics(self) -> dict[str, Any]:
        return self.ck.get("metrics", {})

    @property
    def history(self) -> list[dict[str, Any]]:
        return self.ck.get("history", [])

    def orbit_pose(self, theta_deg: float, elev_deg: float | None = None,
                   radius_factor: float = 1.0) -> np.ndarray:
        """Caméra sur une sphère autour de l'objet, qui regarde le centre."""
        th = math.radians(theta_deg)
        el = math.radians(self.elev_mean if elev_deg is None else elev_deg)
        r = self.radius * radius_factor
        pos = r * (math.cos(el) * (math.cos(th) * self.e1 + math.sin(th) * self.e2)
                   + math.sin(el) * self.up)
        z = pos / np.linalg.norm(pos)                       # la caméra regarde vers -Z
        x = np.cross(self.up, z)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        m = np.eye(4, dtype=np.float32)
        m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = x, y, z, pos
        return m

    def render(self, c2w: np.ndarray, scale: float = 1.0,
               n_samples: int | None = None) -> tuple[np.ndarray, np.ndarray, float]:
        """Rendu d'une vue ; scale < 1 pour un aperçu plus rapide. Retourne (rgb, prof., s)."""
        ck = self.ck
        H, W = max(8, int(ck["H"] * scale)), max(8, int(ck["W"] * scale))
        f = (ck["focal"][0] * W / ck["W"], ck["focal"][1] * H / ck["H"])
        c = (ck["center"][0] * W / ck["W"], ck["center"][1] * H / ck["H"])
        t0 = time.perf_counter()
        rgb, depth = render_image(self.model, c2w, H, W, f, c, ck["near"], ck["far"],
                                  n_samples or ck["train_cfg"]["n_samples"], device=self.device)
        return rgb, depth, time.perf_counter() - t0


def depth_to_color(depth: np.ndarray) -> np.ndarray:
    d = depth.copy()
    lo, hi = np.percentile(d, 2), np.percentile(d, 98)
    d = np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1)
    return cv2.cvtColor(cv2.applyColorMap((255 * (1 - d)).astype(np.uint8), cv2.COLORMAP_TURBO),
                        cv2.COLOR_BGR2RGB)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Mon NeRF (PyTorch)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True, help="Dossier ou zip Nerfstudio (transforms.json)")
    t.add_argument("--out", required=True)
    t.add_argument("--iters", type=int, default=10000)
    t.add_argument("--width", type=int, default=128, help="Largeur des images d'entraînement")
    t.add_argument("--batch", type=int, default=2048)
    t.add_argument("--samples", type=int, default=64)
    r = sub.add_parser("render")
    r.add_argument("--model", required=True)
    r.add_argument("--theta", type=float, default=0.0)
    r.add_argument("--elev", type=float, default=None)
    r.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "train":
        cfg = TrainConfig(iters=args.iters, width=args.width, batch_rays=args.batch,
                          n_samples=args.samples)
        m = train(args.data, args.out, cfg, progress=lambda rec: print(json.dumps(rec)))
        print(json.dumps({k: v for k, v in m.items() if k != "per_view"}, indent=2))
    else:
        net = TrainedNeRF(args.model)
        rgb, _, dt = net.render(net.orbit_pose(args.theta, args.elev))
        cv2.imwrite(args.out, cv2.cvtColor((rgb * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
        print(f"Vue rendue en {dt:.2f} s -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
