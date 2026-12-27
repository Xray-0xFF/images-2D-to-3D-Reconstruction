"""Une seule image -> un modèle 3D, avec TripoSR (modèle pré-entraîné).

TripoSR (Stability AI et Tripo AI, 2024, licence MIT) est un réseau déjà
entraîné sur un très grand nombre d'objets 3D. Il prend UNE photo et devine
la forme complète de l'objet, y compris la face qu'on ne voit pas. Ce module
ne l'entraîne pas : il l'utilise (inférence).

Ce que fait ce fichier :
  * charge le code officiel de TripoSR (dossier third_party/TripoSR) ;
  * remplace, si besoin, la bibliothèque torchmcubes (difficile à compiler)
    par la version de scikit-image (marching cubes) ;
  * enlève le fond de la photo (rembg), lance le modèle, extrait le maillage ;
  * écrit mesh.obj / mesh.glb / mesh.ply + result.json + status.json ;
  * peut tourner en arrière-plan (comme src/reconstruction.py) ;
  * importe les résultats calculés sur Colab (zip).

Utilisation :
  python -m src.single_image --image photo.jpg --out outputs/single_image/test
"""

from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import sys
import time
import traceback
import types
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRIPOSR_DIR = ROOT / "third_party" / "TripoSR"
RESULTS_ROOT = ROOT / "outputs" / "single_image"
MODEL_ID = "stabilityai/TripoSR"
REMBG_MODEL = "u2net"   # ~170 Mo ; le modèle par défaut récent (bria) fait ~1 Go
MESH_FILES = ("mesh.ply", "mesh.glb", "mesh.obj")


# --------------------------------------------------------------------------
# Installation / disponibilité
# --------------------------------------------------------------------------
def triposr_dir() -> Path:
    return Path(os.environ.get("TRIPOSR_DIR", DEFAULT_TRIPOSR_DIR))


def _add_to_path() -> None:
    d = str(triposr_dir())
    if d not in sys.path:
        sys.path.insert(0, d)


def availability() -> dict:
    """Ce qui manque pour lancer TripoSR sur cette machine (sans rien charger)."""
    import importlib.util as iu
    _add_to_path()
    missing = [m for m in ("torch", "transformers", "omegaconf", "einops",
                           "trimesh", "rembg", "skimage", "huggingface_hub")
               if iu.find_spec(m) is None]
    code_ok = (triposr_dir() / "tsr" / "system.py").is_file()
    gpu = False
    if "torch" not in missing:
        import torch
        gpu = bool(torch.cuda.is_available())
    return {"code": code_ok, "missing": missing, "gpu": gpu,
            "ready": code_ok and not missing, "triposr_dir": str(triposr_dir())}


# --------------------------------------------------------------------------
# Marching cubes de secours (scikit-image) à la place de torchmcubes
# --------------------------------------------------------------------------
def _signed_volume(verts, faces) -> float:
    import numpy as np
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def _skimage_marching_cubes(volume, threshold: float):
    """Même entrée/sortie que torchmcubes.marching_cubes.

    torchmcubes renvoie les sommets dans l'ordre (x, y, z) = (axe 2, axe 1,
    axe 0) ; TripoSR les remet ensuite dans l'ordre des axes. On fait pareil,
    et on oriente les faces vers l'extérieur (volume signé positif).
    """
    import numpy as np
    import torch
    from skimage.measure import marching_cubes
    vol = volume.detach().float().cpu().numpy()
    if not (vol.min() < threshold < vol.max()):
        return (torch.zeros((0, 3), dtype=torch.float32),
                torch.zeros((0, 3), dtype=torch.long))
    verts, faces, _, _ = marching_cubes(vol, level=threshold)
    faces = faces.astype(np.int64)
    if len(faces) and _signed_volume(verts, faces) < 0:
        faces = faces[:, ::-1].copy()
    verts = verts[:, ::-1].copy()          # (axe0, axe1, axe2) -> (x, y, z)
    return (torch.from_numpy(verts.astype(np.float32)),
            torch.from_numpy(faces))


def install_mcubes_fallback() -> str:
    """Utilise torchmcubes s'il est installé, sinon scikit-image."""
    try:
        import torchmcubes
        if getattr(torchmcubes, "_is_fallback", False):
            return "scikit-image"
        return "torchmcubes"
    except Exception:  # noqa: BLE001
        shim = types.ModuleType("torchmcubes")
        shim.marching_cubes = _skimage_marching_cubes
        shim._is_fallback = True
        sys.modules["torchmcubes"] = shim
        return "scikit-image"


# --------------------------------------------------------------------------
# Modèle
# --------------------------------------------------------------------------

# Noms des couches du ViT (DINO) : transformers 4 -> transformers 5.
# Les poids de TripoSR (2024) utilisent les anciens noms ; transformers >= 5
# a renommé les couches. Même calcul, seuls les noms changent.
_VIT_RENAMES = [
    (".encoder.layer.", ".layers."),
    (".attention.attention.query.", ".attention.q_proj."),
    (".attention.attention.key.", ".attention.k_proj."),
    (".attention.attention.value.", ".attention.v_proj."),
    (".attention.output.dense.", ".attention.o_proj."),
    (".intermediate.dense.", ".mlp.fc1."),
    (".output.dense.", ".mlp.fc2."),
]


def adapt_vit_keys(state: dict, expected: set) -> dict:
    """Renomme les clés anciennes -> nouvelles seulement si le modèle les attend."""
    if all(k in expected for k in state):
        return state
    out = {}
    for k, v in state.items():
        nk = k
        if k not in expected and k.startswith("image_tokenizer.model.encoder.layer."):
            for a, b in _VIT_RENAMES:
                nk = nk.replace(a, b)
        out[nk] = v
    return out

_MODEL = None
_MODEL_KEY = None


def pick_device(device: str = "auto") -> str:
    import torch
    if device == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    return device


def load_model(device: str = "auto", chunk_size: int = 8192,
               model_id: str = MODEL_ID):
    """Charge TripoSR une seule fois (téléchargement ~1,7 Go au premier lancement)."""
    global _MODEL, _MODEL_KEY
    _add_to_path()
    install_mcubes_fallback()
    device = pick_device(device)
    key = (device, model_id)
    if _MODEL is not None and _MODEL_KEY == key:
        _MODEL.renderer.set_chunk_size(chunk_size)
        return _MODEL, device
    import torch
    from huggingface_hub import hf_hub_download
    from omegaconf import OmegaConf
    from tsr.system import TSR
    if os.path.isdir(model_id):
        cfg_path = os.path.join(model_id, "config.yaml")
        ckpt_path = os.path.join(model_id, "model.ckpt")
    else:
        cfg_path = hf_hub_download(repo_id=model_id, filename="config.yaml")
        ckpt_path = hf_hub_download(repo_id=model_id, filename="model.ckpt")
    cfg = OmegaConf.load(cfg_path)
    OmegaConf.resolve(cfg)
    model = TSR(cfg)
    try:   # mmap : évite d'avoir les 1,7 Go deux fois en mémoire (PC à 8 Go)
        state = torch.load(ckpt_path, map_location="cpu", mmap=True)
    except Exception:  # noqa: BLE001
        state = torch.load(ckpt_path, map_location="cpu")
    state = adapt_vit_keys(state, set(model.state_dict()))
    model.load_state_dict(state)
    del state
    model.renderer.set_chunk_size(chunk_size)
    model.to(device)
    model.eval()
    if device == "cpu":
        torch.set_num_threads(max(1, os.cpu_count() or 1))
    _MODEL, _MODEL_KEY = model, key
    return model, device


def is_loaded() -> bool:
    """Vrai si le modèle est déjà en mémoire (démo rapide)."""
    return _MODEL is not None


_REMBG_SESSION = None


def rembg_session():
    """Modèle de suppression du fond, chargé une seule fois."""
    global _REMBG_SESSION
    if _REMBG_SESSION is None:
        import rembg
        _REMBG_SESSION = rembg.new_session(REMBG_MODEL)
    return _REMBG_SESSION


def prepare_image(image_path: str | Path, remove_bg: bool = True,
                  foreground_ratio: float = 0.85):
    """Photo -> image carrée, objet centré sur fond gris (ce qu'attend TripoSR)."""
    import numpy as np
    from PIL import Image, ImageOps
    _add_to_path()
    img = ImageOps.exif_transpose(Image.open(image_path))
    if not remove_bg:
        return img.convert("RGB")
    from tsr.utils import remove_background, resize_foreground
    img.thumbnail((1024, 1024))            # photo de téléphone : plus rapide
    rgba = remove_background(img, rembg_session())
    rgba = resize_foreground(rgba, foreground_ratio)
    a = np.asarray(rgba).astype(np.float32) / 255.0
    rgb = a[:, :, :3] * a[:, :, 3:4] + (1 - a[:, :, 3:4]) * 0.5
    return Image.fromarray((rgb * 255.0).astype(np.uint8))


def export_mesh(mesh, out_dir: Path) -> dict:
    """trimesh.Trimesh -> PLY (couleurs), GLB et OBJ."""
    out = {}
    for name, fmt in (("mesh.ply", "ply"), ("mesh.glb", "glb"), ("mesh.obj", "obj")):
        p = out_dir / name
        mesh.export(str(p), file_type=fmt)
        out[fmt] = str(p)
    return out


# --------------------------------------------------------------------------
# Suivi (status.json), comme src/reconstruction.py
# --------------------------------------------------------------------------
class Status:
    def __init__(self, out_dir: Path, image: str, params: dict):
        self.path = out_dir / "status.json"
        self.data = {"state": "running", "stage": "start", "image": image,
                     "params": params, "timings_s": {}, "started": time.time(),
                     "error": None}
        self.save()

    def save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=2, ensure_ascii=False))
        os.replace(tmp, self.path)

    def stage(self, name: str) -> None:
        self.data["stage"] = name
        self.save()

    def timing(self, name: str, seconds: float) -> None:
        self.data["timings_s"][name] = round(seconds, 2)
        self.save()


def reconstruct(image_path: str | Path, out_dir: str | Path, device: str = "auto",
                mc_resolution: int | None = None, remove_bg: bool = True,
                foreground_ratio: float = 0.85, chunk_size: int = 8192,
                render_views: int = 0, threshold: float = 25.0) -> dict:
    """Pipeline complet pour une image. Écrit tout dans out_dir."""
    import torch
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    params = {"device": device, "mc_resolution": mc_resolution,
              "remove_bg": remove_bg, "foreground_ratio": foreground_ratio,
              "render_views": render_views}
    st = Status(out_dir, str(image_path), params)
    try:
        t0 = time.time()
        st.stage("Chargement du modèle")
        model, dev = load_model(device, chunk_size)
        if mc_resolution is None:
            mc_resolution = 256 if dev.startswith("cuda") else 128
        st.data["params"].update(device=dev, mc_resolution=mc_resolution,
                                 marching_cubes=install_mcubes_fallback())
        st.timing("chargement_modele", time.time() - t0)

        t = time.time()
        st.stage("Préparation de l'image (suppression du fond)")
        image = prepare_image(image_path, remove_bg, foreground_ratio)
        image.save(out_dir / "input.png")
        st.timing("preparation", time.time() - t)

        t = time.time()
        st.stage("Réseau : image -> représentation 3D (triplan)")
        with torch.no_grad():
            scene_codes = model([image], device=dev)
        st.timing("reseau", time.time() - t)

        t = time.time()
        st.stage(f"Extraction du maillage (grille {mc_resolution}³)")
        empty_msg = ("Le maillage est vide : l'objet n'a pas été trouvé. "
                     "Essayez une photo avec un seul objet bien visible.")
        try:
            with torch.no_grad():
                meshes = model.extract_mesh(scene_codes, True, resolution=mc_resolution,
                                            threshold=threshold)
        except RuntimeError as e:
            if "0 elements" in str(e):
                raise RuntimeError(empty_msg) from e
            raise
        mesh = meshes[0]
        if len(mesh.faces) == 0:
            raise RuntimeError(empty_msg)
        files = export_mesh(mesh, out_dir)
        st.timing("maillage", time.time() - t)

        if render_views:
            t = time.time()
            st.stage(f"Rendu de {render_views} vues autour de l'objet")
            with torch.no_grad():
                views = model.render(scene_codes, n_views=render_views,
                                     return_type="pil")[0]
            vdir = out_dir / "views"
            vdir.mkdir(exist_ok=True)
            for i, v in enumerate(views):
                v.save(vdir / f"view_{i:03d}.png")
            st.timing("rendu_vues", time.time() - t)

        result = {
            "model": MODEL_ID, "device": dev, "mc_resolution": mc_resolution,
            "marching_cubes": st.data["params"]["marching_cubes"],
            "n_vertices": int(len(mesh.vertices)), "n_faces": int(len(mesh.faces)),
            "watertight": bool(mesh.is_watertight),
            "timings_s": st.data["timings_s"],
            "total_s": round(time.time() - t0, 2),
            "files": files, "source_image": Path(image_path).name,
        }
        (out_dir / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
        st.data.update(state="done", stage="Terminé", result=result)
        st.save()
        return result
    except Exception as e:  # noqa: BLE001
        st.data.update(state="failed", error=f"{type(e).__name__}: {e}",
                       traceback=traceback.format_exc())
        st.save()
        raise


def start_background(image_path: str | Path, out_dir: str | Path, **kw) -> subprocess.Popen:
    """Lance reconstruct() dans un autre processus (l'interface ne se bloque pas)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "src.single_image", "--image", str(image_path),
           "--out", str(out_dir), "--device", kw.get("device", "auto")]
    if kw.get("mc_resolution"):
        cmd += ["--mc-resolution", str(kw["mc_resolution"])]
    if not kw.get("remove_bg", True):
        cmd += ["--no-remove-bg"]
    if kw.get("render_views"):
        cmd += ["--render-views", str(kw["render_views"])]
    (out_dir / "status.json").write_text(json.dumps(
        {"state": "running", "stage": "Démarrage", "image": str(image_path),
         "timings_s": {}, "started": time.time()}, ensure_ascii=False))
    log = open(out_dir / "process.log", "w")
    return subprocess.Popen(cmd, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT)


def read_status(out_dir: str | Path) -> dict:
    p = Path(out_dir) / "status.json"
    try:
        return json.loads(p.read_text())
    except Exception:  # noqa: BLE001
        return {"state": "unknown"}


# --------------------------------------------------------------------------
# Résultats : liste, import depuis Colab, affichage
# --------------------------------------------------------------------------
def find_mesh(folder: str | Path) -> Path | None:
    folder = Path(folder)
    for name in MESH_FILES:
        p = folder / name
        if p.is_file():
            return p
    for p in sorted(folder.rglob("*")):
        if p.suffix.lower() in (".ply", ".glb", ".obj"):
            return p
    return None


def list_results(root: str | Path = RESULTS_ROOT) -> list[Path]:
    root = Path(root)
    if not root.is_dir():
        return []
    dirs = [d for d in root.iterdir() if d.is_dir() and find_mesh(d)]
    return sorted(dirs, key=lambda d: d.stat().st_mtime, reverse=True)


def import_zip(data: bytes, dest_root: str | Path = RESULTS_ROOT,
               name: str = "colab") -> list[Path]:
    """Décompresse triposr_results.zip (un dossier par image) en sécurité."""
    dest_root = Path(dest_root)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    base = (dest_root / f"{stamp}_{name}").resolve()
    base.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        for m in zf.infolist():
            target = (base / m.filename).resolve()
            if not str(target).startswith(str(base) + os.sep) and target != base:
                raise ValueError(f"Chemin refusé dans le zip : {m.filename}")
            if m.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(zf.read(m))
    found = sorted({p.parent for p in base.rglob("*")
                    if p.name in MESH_FILES})
    if not found:
        raise ValueError("Aucun maillage (mesh.ply / mesh.glb / mesh.obj) dans ce zip.")
    out = []
    for i, d in enumerate(found):
        if d == base:
            out.append(base)
            continue
        target = dest_root / f"{stamp}_{name}_{i:02d}_{d.name}"
        d.rename(target)
        out.append(target)
    if base not in out and base.exists() and not any(base.rglob("*.*")):
        import shutil
        shutil.rmtree(base, ignore_errors=True)
    return out


def load_mesh_arrays(path: str | Path, max_faces: int = 120_000):
    """Sommets, faces et couleurs (0-255) d'un maillage, pour l'affichage."""
    import numpy as np
    import trimesh
    m = trimesh.load(str(path), force="mesh", process=False)
    v = np.asarray(m.vertices, dtype=float)
    f = np.asarray(m.faces, dtype=int)
    cols = None
    try:
        vc = np.asarray(m.visual.vertex_colors)
        if vc.shape[0] == len(v):
            cols = vc[:, :3].astype(int)
    except Exception:  # noqa: BLE001
        cols = None
    if len(f) > max_faces:      # allège l'affichage (le fichier reste complet)
        try:
            import open3d as o3d
            om = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v),
                                           o3d.utility.Vector3iVector(f))
            if cols is not None:
                om.vertex_colors = o3d.utility.Vector3dVector(cols / 255.0)
            om = om.simplify_quadric_decimation(max_faces)
            v = np.asarray(om.vertices)
            f = np.asarray(om.triangles)
            if cols is not None and om.has_vertex_colors():
                cols = (np.clip(np.asarray(om.vertex_colors), 0, 1) * 255).astype(int)
        except Exception:  # noqa: BLE001
            pass
    return v, f, cols


def mesh_figure(path: str | Path, title: str = ""):
    """Figure Plotly interactive (couleurs par sommet si disponibles)."""
    import plotly.graph_objects as go
    v, f, cols = load_mesh_arrays(path)
    kw = {}
    if cols is not None:
        kw["vertexcolor"] = [f"rgb({r},{g},{b})" for r, g, b in cols]
    else:
        kw["color"] = "#B42A1F"
    fig = go.Figure(go.Mesh3d(x=v[:, 0], y=v[:, 1], z=v[:, 2],
                              i=f[:, 0], j=f[:, 1], k=f[:, 2],
                              flatshading=False, lighting=dict(ambient=0.6, diffuse=0.7),
                              name="mesh", **kw))
    fig.update_layout(title=title, margin=dict(l=0, r=0, t=30 if title else 0, b=0),
                      height=560, scene=dict(aspectmode="data",
                                             xaxis_visible=False, yaxis_visible=False,
                                             zaxis_visible=False))
    return fig


# --------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Une image -> modèle 3D (TripoSR)")
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="auto", help="auto, cpu ou cuda:0")
    ap.add_argument("--mc-resolution", type=int, default=None,
                    help="Finesse du maillage (128 sur CPU, 256 sur GPU par défaut)")
    ap.add_argument("--no-remove-bg", action="store_true")
    ap.add_argument("--foreground-ratio", type=float, default=0.85)
    ap.add_argument("--render-views", type=int, default=0)
    a = ap.parse_args(argv)
    out = a.out or RESULTS_ROOT / f"{time.strftime('%Y%m%d-%H%M%S')}_{Path(a.image).stem}"
    try:
        r = reconstruct(a.image, out, a.device, a.mc_resolution, not a.no_remove_bg,
                        a.foreground_ratio, render_views=a.render_views)
    except Exception as e:  # noqa: BLE001
        print(f"ÉCHEC : {e}", file=sys.stderr)
        return 1
    print(json.dumps(r, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
