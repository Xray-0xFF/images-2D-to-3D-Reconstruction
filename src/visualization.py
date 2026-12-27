"""3D visualisation: Plotly figures (for Streamlit / reports) and the Open3D viewer.

    python -m src.visualization --cloud outputs/colmap/mug_v1/sparse_points.ply \
        --cameras outputs/colmap/mug_v1/cameras.json            # Open3D window
    python -m src.visualization ... --html reports/figures/mug_v1_sparse.html
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def read_points(path: Path, max_points: int = 60000, seed: int = 0
                ) -> tuple[np.ndarray, np.ndarray | None]:
    """Load a PLY/PCD point cloud with Open3D; subsample for display."""
    import open3d as o3d

    pcd = o3d.io.read_point_cloud(str(path))
    pts = np.asarray(pcd.points)
    cols = np.asarray(pcd.colors) if pcd.has_colors() else None
    if len(pts) > max_points:
        idx = np.random.default_rng(seed).choice(len(pts), max_points, replace=False)
        pts = pts[idx]
        cols = cols[idx] if cols is not None else None
    return pts, cols


def read_mesh(path: Path, max_triangles: int = 150000):
    import open3d as o3d

    mesh = o3d.io.read_triangle_mesh(str(path))
    if len(mesh.triangles) > max_triangles:
        mesh = mesh.simplify_quadric_decimation(max_triangles)
    return mesh


def camera_frustums(cameras: list[dict], size: float) -> tuple[list, list, list]:
    """Line segments (x, y, z with None separators) drawing a small pyramid per camera."""
    xs, ys, zs = [], [], []
    corners_cam = np.array([[-1, -0.75, 1.5], [1, -0.75, 1.5], [1, 0.75, 1.5], [-1, 0.75, 1.5]]) * size
    for c in cameras:
        R = np.array(c["R_world_to_cam"])
        C = np.array(c["center"])
        world = (R.T @ corners_cam.T).T + C
        segs = [(C, w) for w in world] + [(world[i], world[(i + 1) % 4]) for i in range(4)]
        for a, b in segs:
            xs += [a[0], b[0], None]
            ys += [a[1], b[1], None]
            zs += [a[2], b[2], None]
    return xs, ys, zs


def plotly_figure(cloud: Path | None = None, cameras_json: Path | None = None,
                  mesh: Path | None = None, point_size: float = 2.0, title: str = ""):
    """Interactive figure combining point cloud, camera poses and/or a mesh."""
    import plotly.graph_objects as go

    fig = go.Figure()
    extent = 1.0
    if cloud is not None and Path(cloud).is_file():
        pts, cols = read_points(Path(cloud))
        if len(pts) > 50:
            # Display only: drop isolated far-away points (background, mismatches) that
            # would otherwise shrink the object to a dot. The files are not modified.
            lo, hi = np.percentile(pts, 2, axis=0), np.percentile(pts, 98, axis=0)
            margin = 0.25 * (hi - lo)
            keep = np.all((pts >= lo - margin) & (pts <= hi + margin), axis=1)
            pts = pts[keep]
            cols = cols[keep] if cols is not None else None
        if len(pts):
            lo, hi = np.percentile(pts, 2, axis=0), np.percentile(pts, 98, axis=0)
            extent = float(np.linalg.norm(hi - lo)) or 1.0
            colour = ([f"rgb({int(r*255)},{int(g*255)},{int(b*255)})" for r, g, b in cols]
                      if cols is not None else "steelblue")
            fig.add_trace(go.Scatter3d(x=pts[:, 0], y=pts[:, 1], z=pts[:, 2], mode="markers",
                                       marker=dict(size=point_size, color=colour),
                                       name=f"points 3D ({len(pts)})", hoverinfo="skip"))
    if mesh is not None and Path(mesh).is_file():
        m = read_mesh(Path(mesh))
        v, f = np.asarray(m.vertices), np.asarray(m.triangles)
        if len(f):
            extent = max(extent, float(np.linalg.norm(v.max(0) - v.min(0))))
            vc = np.asarray(m.vertex_colors)
            kw = dict(vertexcolor=vc) if len(vc) == len(v) else dict(color="lightgray")
            fig.add_trace(go.Mesh3d(x=v[:, 0], y=v[:, 1], z=v[:, 2], i=f[:, 0], j=f[:, 1],
                                    k=f[:, 2], name="maillage", flatshading=True,
                                    lighting=dict(ambient=0.5, diffuse=0.7), **kw))
    if cameras_json is not None and Path(cameras_json).is_file():
        cams = json.loads(Path(cameras_json).read_text())["cameras"]
        xs, ys, zs = camera_frustums(cams, size=0.03 * extent)
        fig.add_trace(go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", line=dict(color="#B42A1F", width=2),
                                   name=f"caméras ({len(cams)})", hoverinfo="skip"))
    fig.update_layout(title=title, margin=dict(l=0, r=0, t=30 if title else 0, b=0), height=600,
                      scene=dict(aspectmode="data", xaxis_visible=False, yaxis_visible=False,
                                 zaxis_visible=False,
                                 camera=dict(eye=dict(x=0.9, y=0.9, z=0.6))),
                      legend=dict(orientation="h", y=0.02),
                      paper_bgcolor="rgba(0,0,0,0)", font=dict(family="DM Sans, sans-serif", color="#1D1F1A"))
    return fig


def show_open3d(cloud: Path | None = None, mesh: Path | None = None,
                cameras_json: Path | None = None) -> None:
    """Native Open3D window (needs a display; not usable on Colab)."""
    import open3d as o3d

    geoms = []
    if cloud:
        geoms.append(o3d.io.read_point_cloud(str(cloud)))
    if mesh:
        m = o3d.io.read_triangle_mesh(str(mesh))
        m.compute_vertex_normals()
        geoms.append(m)
    if cameras_json:
        for c in json.loads(Path(cameras_json).read_text())["cameras"]:
            frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1)
            T = np.eye(4)
            T[:3, :3] = np.array(c["R_world_to_cam"]).T
            T[:3, 3] = c["center"]
            geoms.append(frame.transform(T))
    if not geoms:
        raise ValueError("Nothing to display")
    o3d.visualization.draw_geometries(geoms, mesh_show_back_face=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Display or export 3D results")
    ap.add_argument("--cloud")
    ap.add_argument("--mesh")
    ap.add_argument("--cameras")
    ap.add_argument("--html", help="Write an interactive HTML file instead of opening a window")
    args = ap.parse_args(argv)
    from src.config import resolve_path
    rp = lambda p: resolve_path(p) if p else None  # noqa: E731
    if args.html:
        out = resolve_path(args.html)
        out.parent.mkdir(parents=True, exist_ok=True)
        plotly_figure(rp(args.cloud), rp(args.cameras), rp(args.mesh)).write_html(
            str(out), include_plotlyjs=True)
        print(f"Wrote {out}")
    else:
        show_open3d(rp(args.cloud), rp(args.mesh), rp(args.cameras))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
