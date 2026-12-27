"""Point-cloud cleaning, surface reconstruction and mesh inspection with Open3D.

    python -m src.mesh_processing --cloud outputs/colmap/mug_v1/sparse_points.ply \
        --out-dir outputs/meshes/mug_v1 --poisson-depth 8

Important: a mesh built from a *sparse* SfM cloud is coarse (few thousand points).
It shows the global shape; fine detail needs a dense cloud (MVS on GPU) or a
Nerfstudio export.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import open3d as o3d

log = logging.getLogger(__name__)


def load_cloud(path: Path) -> o3d.geometry.PointCloud:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Point cloud not found: {path}")
    pcd = o3d.io.read_point_cloud(str(path))
    if pcd.is_empty():
        raise ValueError(f"Point cloud is empty or unreadable: {path}")
    return pcd


def clean_cloud(pcd: o3d.geometry.PointCloud, nb_neighbors: int = 20, std_ratio: float = 2.0,
                voxel_size: float | None = None) -> tuple[o3d.geometry.PointCloud, dict[str, int]]:
    """Statistical outlier removal (+ optional voxel downsampling)."""
    n0 = len(pcd.points)
    if voxel_size:
        pcd = pcd.voxel_down_sample(voxel_size)
    if len(pcd.points) > nb_neighbors:
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=nb_neighbors, std_ratio=std_ratio)
    return pcd, {"points_before": n0, "points_after": len(pcd.points)}


def crop_to_object(pcd: o3d.geometry.PointCloud, keep_fraction: float = 0.6
                   ) -> o3d.geometry.PointCloud:
    """Keep points closest to the cloud's median: a crude way to drop the background.

    The background (table, room) is useful for SfM but usually unwanted in the mesh.
    """
    pts = np.asarray(pcd.points)
    if len(pts) == 0:
        return pcd
    d = np.linalg.norm(pts - np.median(pts, axis=0), axis=1)
    idx = np.where(d <= np.quantile(d, keep_fraction))[0]
    return pcd.select_by_index(idx.tolist())


def estimate_normals(pcd: o3d.geometry.PointCloud, k: int = 30) -> o3d.geometry.PointCloud:
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(knn=k))
    pcd.orient_normals_consistent_tangent_plane(min(k, max(3, len(pcd.points) - 1)))
    return pcd


def poisson_mesh(pcd: o3d.geometry.PointCloud, depth: int = 8,
                 density_quantile: float = 0.05) -> o3d.geometry.TriangleMesh:
    """Screened Poisson reconstruction (Kazhdan & Hoppe 2013), trimming low-density areas."""
    if not pcd.has_normals():
        pcd = estimate_normals(pcd)
    mesh, dens = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=depth)
    dens = np.asarray(dens)
    if density_quantile > 0 and len(dens):
        mesh.remove_vertices_by_mask(dens < np.quantile(dens, density_quantile))
    # Poisson closes the surface far beyond the data: crop to the cloud's bounding box.
    bbox = pcd.get_axis_aligned_bounding_box().scale(1.05, pcd.get_center())
    mesh = mesh.crop(bbox)
    mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    return mesh


def mesh_stats(mesh: o3d.geometry.TriangleMesh) -> dict[str, Any]:
    """Geometry diagnostics: size, manifoldness, holes (boundary edges), components."""
    n_tri = len(mesh.triangles)
    stats: dict[str, Any] = {"vertices": len(mesh.vertices), "triangles": n_tri}
    if n_tri == 0:
        return stats
    clusters, counts, _ = mesh.cluster_connected_triangles()
    boundary = mesh.get_non_manifold_edges(allow_boundary_edges=False)
    nm_edges = mesh.get_non_manifold_edges(allow_boundary_edges=True)
    stats.update({
        "connected_components": int(len(counts)),
        "largest_component_triangles": int(np.max(counts)),
        "edge_manifold": bool(mesh.is_edge_manifold()),
        "vertex_manifold": bool(mesh.is_vertex_manifold()),
        "watertight": bool(mesh.is_watertight()),
        "boundary_or_nonmanifold_edges": int(len(boundary)),  # >0 => holes / open borders
        "nonmanifold_edges": int(len(nm_edges)),
        "surface_area": round(float(mesh.get_surface_area()), 6),
        "bbox_extent": [round(float(v), 4) for v in mesh.get_axis_aligned_bounding_box().get_extent()],
    })
    return stats


def keep_largest_component(mesh: o3d.geometry.TriangleMesh) -> o3d.geometry.TriangleMesh:
    clusters, counts, _ = mesh.cluster_connected_triangles()
    if len(counts) <= 1:
        return mesh
    clusters = np.asarray(clusters)
    mesh.remove_triangles_by_mask(clusters != int(np.argmax(counts)))
    mesh.remove_unreferenced_vertices()
    return mesh


def export_mesh(mesh: o3d.geometry.TriangleMesh, out_dir: Path, stem: str = "mesh",
                formats: tuple[str, ...] = ("ply", "obj", "glb")) -> dict[str, str]:
    """Write the mesh in several formats. GLB is what browser viewers load best."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for fmt in formats:
        p = out_dir / f"{stem}.{fmt}"
        ok = o3d.io.write_triangle_mesh(str(p), mesh, write_vertex_colors=True)
        if ok:
            paths[fmt] = str(p)
        else:
            log.warning("Open3D could not write %s", p)
    return paths


def cloud_to_mesh(cloud_path: Path, out_dir: Path, depth: int = 8, crop_fraction: float = 0.0,
                  voxel_size: float | None = None) -> dict[str, Any]:
    """Full chain used by the pipeline and the app."""
    pcd = load_cloud(cloud_path)
    pcd, clean_info = clean_cloud(pcd, voxel_size=voxel_size)
    if crop_fraction > 0:
        pcd = crop_to_object(pcd, crop_fraction)
    if len(pcd.points) < 100:
        raise ValueError(f"Only {len(pcd.points)} points after cleaning: too few for a mesh")
    mesh = keep_largest_component(poisson_mesh(pcd, depth=depth))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    o3d.io.write_point_cloud(str(out_dir / "cleaned_points.ply"), pcd)
    paths = export_mesh(mesh, out_dir)
    report = {"source": str(cloud_path), "cleaning": clean_info, "poisson_depth": depth,
              "mesh": mesh_stats(mesh), "files": paths,
              "cleaned_cloud": str(out_dir / "cleaned_points.ply")}
    (out_dir / "mesh_report.json").write_text(json.dumps(report, indent=2))
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Clean a point cloud and build a Poisson mesh")
    ap.add_argument("--cloud", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--poisson-depth", type=int, default=8)
    ap.add_argument("--crop-fraction", type=float, default=0.0,
                    help="Keep this fraction of points nearest the centre (0 = no crop)")
    ap.add_argument("--voxel", type=float, default=None)
    ap.add_argument("--show", action="store_true", help="Open the Open3D viewer")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    from src.config import resolve_path
    try:
        rep = cloud_to_mesh(resolve_path(args.cloud), resolve_path(args.out_dir),
                            args.poisson_depth, args.crop_fraction, args.voxel)
    except (FileNotFoundError, ValueError) as e:
        log.error("%s", e)
        return 1
    print(json.dumps(rep, indent=2))
    if args.show:
        mesh = o3d.io.read_triangle_mesh(rep["files"]["ply"])
        mesh.compute_vertex_normals()
        o3d.visualization.draw_geometries([mesh], mesh_show_back_face=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
