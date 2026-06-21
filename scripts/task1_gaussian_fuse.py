#!/usr/bin/env python3
"""Fuse Task 1 assets into a Gaussian Splatting point cloud.

This script is for the "real Gaussian renderer" path: keep the 2DGS background
as the base Gaussian cloud, convert mesh assets into simple colored Gaussian
splats, then render the merged model with the 2DGS renderer.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement

SH_C0 = 0.28209479177387814


def inverse_sigmoid(x: float) -> float:
    x = float(np.clip(x, 1e-4, 1 - 1e-4))
    return math.log(x / (1 - x))


def parse_vec3(text: str) -> np.ndarray:
    values = np.array([float(v) for v in text.split(",")], dtype=np.float32)
    if values.shape != (3,):
        raise argparse.ArgumentTypeError(f"Expected x,y,z, got {text!r}")
    return values


def parse_color(text: str) -> np.ndarray:
    color = parse_vec3(text)
    if np.any(color > 1):
        color = color / 255.0
    return np.clip(color, 0, 1).astype(np.float32)


def load_vertex_ply(path: Path) -> np.ndarray:
    ply = PlyData.read(path)
    if "vertex" not in ply:
        raise ValueError(f"No vertex element in {path}")
    return ply["vertex"].data


def write_vertex_ply(path: Path, vertices: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    PlyData([PlyElement.describe(vertices, "vertex")], text=False).write(path)


def xyz_array(vertices: np.ndarray) -> np.ndarray:
    return np.stack([vertices["x"], vertices["y"], vertices["z"]], axis=1).astype(np.float32)


def scene_stats(vertices: np.ndarray) -> dict[str, np.ndarray | float]:
    xyz = xyz_array(vertices)
    lo = np.percentile(xyz, 2, axis=0).astype(np.float32)
    hi = np.percentile(xyz, 98, axis=0).astype(np.float32)
    center = ((lo + hi) * 0.5).astype(np.float32)
    span = np.maximum(hi - lo, 1e-6).astype(np.float32)
    return {
        "lo": lo,
        "hi": hi,
        "center": center,
        "span": span,
        "unit": float(np.max(span)),
    }


def empty_like_template(template: np.ndarray, count: int) -> np.ndarray:
    out = np.zeros(count, dtype=template.dtype)
    names = template.dtype.names or ()
    for name in names:
        if name.startswith("rot_"):
            out[name] = 0
        elif name.startswith("scale_"):
            out[name] = math.log(0.002)
        elif name == "opacity":
            out[name] = inverse_sigmoid(0.9)
    if "rot_0" in names:
        out["rot_0"] = 1
    return out


def set_color_fields(out: np.ndarray, rgb: np.ndarray) -> None:
    names = out.dtype.names or ()
    sh = (np.clip(rgb, 0, 1) - 0.5) / SH_C0
    for i in range(3):
        name = f"f_dc_{i}"
        if name in names:
            out[name] = sh[:, i] if sh.ndim == 2 else sh[i]
    for name in names:
        if name.startswith("f_rest_"):
            out[name] = 0


def set_splat_size(out: np.ndarray, radius: float) -> None:
    radius = max(float(radius), 1e-6)
    names = out.dtype.names or ()
    for name in names:
        if name.startswith("scale_"):
            out[name] = math.log(radius)


def set_normals(out: np.ndarray, normals: np.ndarray | None) -> None:
    names = out.dtype.names or ()
    if normals is None:
        normals = np.zeros((len(out), 3), dtype=np.float32)
    for i, name in enumerate(("nx", "ny", "nz")):
        if name in names:
            out[name] = normals[:, i]


def normalize_points(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    lo = points.min(axis=0)
    hi = points.max(axis=0)
    center = (lo + hi) * 0.5
    extent = float(np.max(hi - lo))
    if extent <= 1e-8:
        extent = 1.0
    return (points - center) / extent, center.astype(np.float32), extent


def mesh_vertex_colors(mesh, fallback: np.ndarray, count: int, face_ids: np.ndarray) -> np.ndarray:
    visual = getattr(mesh, "visual", None)
    if visual is not None and getattr(visual, "kind", None) == "face" and hasattr(visual, "face_colors"):
        colors = np.asarray(visual.face_colors)[face_ids, :3].astype(np.float32) / 255.0
        return np.clip(colors, 0, 1)
    if visual is not None and getattr(visual, "kind", None) == "vertex" and hasattr(visual, "vertex_colors"):
        colors = np.asarray(visual.vertex_colors)[:, :3].astype(np.float32) / 255.0
        if len(colors):
            return np.repeat(np.mean(colors, axis=0, keepdims=True), count, axis=0)
    return np.repeat(fallback.reshape(1, 3), count, axis=0)


def mesh_to_gaussians(
    mesh_path: Path,
    template: np.ndarray,
    center: np.ndarray,
    scale: float,
    count: int,
    radius: float,
    color: np.ndarray,
) -> np.ndarray:
    import trimesh

    mesh = trimesh.load(mesh_path, force="mesh")
    if mesh.is_empty:
        raise ValueError(f"Empty mesh: {mesh_path}")

    samples, face_ids = trimesh.sample.sample_surface(mesh, count)
    samples, _, _ = normalize_points(samples.astype(np.float32))
    samples = samples * float(scale) + center.reshape(1, 3)

    normals = None
    if getattr(mesh, "face_normals", None) is not None and len(mesh.face_normals):
        normals = np.asarray(mesh.face_normals)[face_ids].astype(np.float32)

    out = empty_like_template(template, len(samples))
    names = out.dtype.names or ()
    out["x"], out["y"], out["z"] = samples[:, 0], samples[:, 1], samples[:, 2]
    set_normals(out, normals)
    set_color_fields(out, mesh_vertex_colors(mesh, color, len(samples), face_ids))
    set_splat_size(out, radius)
    if "opacity" in names:
        out["opacity"] = inverse_sigmoid(0.95)
    return out


def transform_gaussians(
    source: np.ndarray,
    template: np.ndarray,
    center: np.ndarray,
    scale: float,
    keep_count: int,
) -> np.ndarray:
    if keep_count > 0 and len(source) > keep_count:
        rng = np.random.default_rng(2026)
        source = source[rng.choice(len(source), keep_count, replace=False)]

    out = np.zeros(len(source), dtype=template.dtype)
    names = template.dtype.names or ()
    for name in names:
        if name in source.dtype.names:
            out[name] = source[name]

    pts, _, _ = normalize_points(xyz_array(source))
    pts = pts * float(scale) + center.reshape(1, 3)
    out["x"], out["y"], out["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
    for name in names:
        if name.startswith("scale_") and name in source.dtype.names:
            out[name] = source[name] + math.log(max(float(scale), 1e-6))
    return out


def make_center(stats: dict[str, np.ndarray | float], rel: np.ndarray) -> np.ndarray:
    return stats["center"] + rel * stats["span"]  # type: ignore[operator]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a fused Gaussian point cloud for Task 1.")
    parser.add_argument("--background-ply", required=True)
    parser.add_argument("--output-ply", required=True)
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--object-a-ply")
    parser.add_argument("--object-a-mesh")
    parser.add_argument("--object-b-mesh")
    parser.add_argument("--object-c-mesh")
    parser.add_argument("--object-a-rel-loc", type=parse_vec3, default=parse_vec3("-0.16,0.00,0.04"))
    parser.add_argument("--object-b-rel-loc", type=parse_vec3, default=parse_vec3("0.00,0.00,0.04"))
    parser.add_argument("--object-c-rel-loc", type=parse_vec3, default=parse_vec3("0.16,0.00,0.04"))
    parser.add_argument("--object-a-scale", type=float, default=0.08, help="Fraction of scene max span.")
    parser.add_argument("--object-b-scale", type=float, default=0.08, help="Fraction of scene max span.")
    parser.add_argument("--object-c-scale", type=float, default=0.08, help="Fraction of scene max span.")
    parser.add_argument("--object-a-count", type=int, default=50000)
    parser.add_argument("--object-b-count", type=int, default=60000)
    parser.add_argument("--object-c-count", type=int, default=60000)
    parser.add_argument("--mesh-radius", type=float, default=0.0025, help="Fraction of scene max span.")
    parser.add_argument("--object-a-color", type=parse_color, default=parse_color("0.78,0.78,0.78"))
    parser.add_argument("--object-b-color", type=parse_color, default=parse_color("0.72,0.18,0.70"))
    parser.add_argument("--object-c-color", type=parse_color, default=parse_color("0.92,0.88,0.78"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    background_ply = Path(args.background_ply)
    output_ply = Path(args.output_ply)

    background = load_vertex_ply(background_ply)
    template = background[:1]
    stats = scene_stats(background)
    unit = float(stats["unit"])
    chunks = [background]
    assets: list[dict[str, object]] = []

    if args.object_a_ply:
        src = load_vertex_ply(Path(args.object_a_ply))
        loc = make_center(stats, args.object_a_rel_loc)
        chunks.append(transform_gaussians(src, template, loc, args.object_a_scale * unit, args.object_a_count))
        assets.append({"name": "object_a", "center": loc.tolist(), "scale": args.object_a_scale * unit})

    if args.object_a_mesh:
        loc = make_center(stats, args.object_a_rel_loc)
        chunks.append(
            mesh_to_gaussians(
                Path(args.object_a_mesh),
                template,
                loc,
                args.object_a_scale * unit,
                args.object_a_count,
                args.mesh_radius * unit,
                args.object_a_color,
            )
        )
        assets.append({"name": "object_a_mesh", "center": loc.tolist(), "scale": args.object_a_scale * unit})

    if args.object_b_mesh:
        loc = make_center(stats, args.object_b_rel_loc)
        chunks.append(
            mesh_to_gaussians(
                Path(args.object_b_mesh),
                template,
                loc,
                args.object_b_scale * unit,
                args.object_b_count,
                args.mesh_radius * unit,
                args.object_b_color,
            )
        )
        assets.append({"name": "object_b", "center": loc.tolist(), "scale": args.object_b_scale * unit})

    if args.object_c_mesh:
        loc = make_center(stats, args.object_c_rel_loc)
        chunks.append(
            mesh_to_gaussians(
                Path(args.object_c_mesh),
                template,
                loc,
                args.object_c_scale * unit,
                args.object_c_count,
                args.mesh_radius * unit,
                args.object_c_color,
            )
        )
        assets.append({"name": "object_c", "center": loc.tolist(), "scale": args.object_c_scale * unit})

    merged = np.concatenate(chunks)
    write_vertex_ply(output_ply, merged)

    manifest = {
        "background_ply": str(background_ply),
        "output_ply": str(output_ply),
        "background_gaussians": int(len(background)),
        "merged_gaussians": int(len(merged)),
        "scene_lo": stats["lo"].tolist(),  # type: ignore[union-attr]
        "scene_hi": stats["hi"].tolist(),  # type: ignore[union-attr]
        "scene_center": stats["center"].tolist(),  # type: ignore[union-attr]
        "scene_span": stats["span"].tolist(),  # type: ignore[union-attr]
        "scene_unit": unit,
        "assets": assets,
    }
    manifest_path = Path(args.manifest) if args.manifest else output_ply.with_suffix(".json")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    model_root = output_ply.parents[2] if output_ply.parent.name.startswith("iteration_") else output_ply.parent
    source_cfg = background_ply.parents[2] if background_ply.parent.name.startswith("iteration_") else None
    if source_cfg and source_cfg != model_root:
        for name in ("cameras.json", "cfg_args"):
            src = source_cfg / name
            dst = model_root / name
            if src.exists() and not dst.exists():
                shutil.copy2(src, dst)

    print(f"Wrote {output_ply}")
    print(f"Wrote {manifest_path}")
    print(f"Merged gaussians: {len(background)} -> {len(merged)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
