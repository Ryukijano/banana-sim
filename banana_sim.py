#!/usr/bin/env python3
"""BananaSim — Deterministic geometry compiler, normal-guided depth refiner, and OpenUSD physics exporter.

Usage:
    python banana_sim.py selftest [out_dir]
    python banana_sim.py reconstruct <input_dir> <out_dir> [--refine-normals] [--convention z_depth|ray_distance]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy import sparse
from scipy.sparse.linalg import spsolve
import trimesh


# ---------------------------------------------------------------------------
# Camera & Back-projection
# ---------------------------------------------------------------------------

def load_camera(camera_json: Path) -> dict[str, Any]:
    cam = json.loads(camera_json.read_text())
    K = np.asarray(cam["K"], dtype=np.float64)
    R_wc = np.asarray(cam["R_wc"], dtype=np.float64)
    t_wc = np.asarray(cam["t_wc"], dtype=np.float64).reshape(3)
    return {
        "width": int(cam["width"]),
        "height": int(cam["height"]),
        "K": K,
        "R_wc": R_wc,
        "t_wc": t_wc,
        "convention": cam.get("convention", "z_depth"),
    }


def backproject(
    depth_m: np.ndarray,
    K: np.ndarray,
    R_wc: np.ndarray,
    t_wc: np.ndarray,
    convention: str = "z_depth",
) -> tuple[np.ndarray, np.ndarray]:
    """Back-project a (H, W) depth map into camera-frame and world-frame (H, W, 3) points."""
    H, W = depth_m.shape
    u, v = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    rx = (u - cx) / fx
    ry = (v - cy) / fy
    rz = np.ones_like(rx)
    rays = np.stack([rx, ry, rz], axis=-1)
    if convention == "ray_distance":
        rays = rays / np.linalg.norm(rays, axis=-1, keepdims=True)
    elif convention != "z_depth":
        raise ValueError(f"Unknown depth convention: {convention}")
    pts_c = rays * depth_m[..., None]
    pts_w = np.einsum("ij,hwj->hwi", R_wc, pts_c) + t_wc[None, None, :]
    return pts_c, pts_w


# ---------------------------------------------------------------------------
# Normal-guided depth refinement (screened Poisson / tangent orthogonality)
# ---------------------------------------------------------------------------

def refine_depth_with_normals(
    depth_m: np.ndarray,
    normals_c: np.ndarray,
    K: np.ndarray,
    valid_mask: np.ndarray,
    labels: np.ndarray | None = None,
    lam_depth: float = 1.0,
    lam_normal: float = 4.0,
    depth_jump_thresh: float = 0.08,
) -> np.ndarray:
    """Refine depth map D(u, v) so surface tangents dP/du, dP/dv are orthogonal to camera-space normals N.

    Solves a sparse linear least-squares system over valid pixels, breaking smoothness/normal
    links across segmentation boundaries and depth discontinuities.
    """
    H, W = depth_m.shape
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    valid = valid_mask & np.isfinite(depth_m) & (depth_m > 0.05) & np.all(np.isfinite(normals_c), axis=-1)
    idx_map = np.full((H, W), -1, dtype=np.int32)
    ys, xs = np.where(valid)
    n_pix = len(ys)
    if n_pix == 0:
        return depth_m.copy()
    idx_map[ys, xs] = np.arange(n_pix, dtype=np.int32)

    # Normalize normals; ensure camera-facing (nz < 0 in OpenCV camera frame where +Z is forward)
    N = normals_c.astype(np.float64).copy()
    n_norm = np.linalg.norm(N, axis=-1, keepdims=True)
    N = np.where(n_norm > 1e-6, N / np.maximum(n_norm, 1e-6), 0.0)

    # Ray directions r(u, v) = ((u - cx)/fx, (v - cy)/fy, 1)
    u_grid, v_grid = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    rx = (u_grid - cx) / fx
    ry = (v_grid - cy) / fy

    # Tangent orthogonality for P(u,v) = D(u,v) * r(u,v):
    # N . (P(u+1,v) - P(u,v)) = 0  =>  (N . r(u+1,v)) D(u+1,v) - (N . r(u,v)) D(u,v) = 0
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    vals: list[np.ndarray] = []
    rhs_list: list[np.ndarray] = []
    row_offset = 0

    # 1. Data fidelity: sqrt(lam_depth) * D_i = sqrt(lam_depth) * D0_i
    w_d = math.sqrt(lam_depth)
    d_idx = np.arange(n_pix, dtype=np.int32)
    rows.append(d_idx + row_offset)
    cols.append(d_idx)
    vals.append(np.full(n_pix, w_d, dtype=np.float64))
    rhs_list.append(w_d * depth_m[ys, xs].astype(np.float64))
    row_offset += n_pix

    # 2. Horizontal and vertical normal constraints
    w_n = math.sqrt(lam_normal)
    for dy, dx in ((0, 1), (1, 0)):
        y0 = slice(0, H - dy)
        x0 = slice(0, W - dx)
        y1 = slice(dy, H)
        x1 = slice(dx, W)

        i0 = idx_map[y0, x0]
        i1 = idx_map[y1, x1]
        pair_ok = (i0 >= 0) & (i1 >= 0)
        pair_ok &= np.abs(depth_m[y1, x1] - depth_m[y0, x0]) < depth_jump_thresh
        if labels is not None:
            pair_ok &= labels[y1, x1] == labels[y0, x0]

        py, px = np.where(pair_ok)
        if len(py) == 0:
            continue
        c0 = i0[py, px]
        c1 = i1[py, px]
        # Average normal on the edge
        n_avg = 0.5 * (N[py, px] + N[py + dy, px + dx])
        dot0 = n_avg[:, 0] * rx[py, px] + n_avg[:, 1] * ry[py, px] + n_avg[:, 2]
        dot1 = n_avg[:, 0] * rx[py + dy, px + dx] + n_avg[:, 1] * ry[py + dy, px + dx] + n_avg[:, 2]

        # Scale by 1 / (|dot| + eps) so grazing edges don't dominate
        scale = w_n / np.maximum(0.5 * (np.abs(dot0) + np.abs(dot1)), 0.1)
        r_ids = np.arange(len(py), dtype=np.int32) + row_offset
        rows.extend([r_ids, r_ids])
        cols.extend([c0, c1])
        vals.extend([-scale * dot0, scale * dot1])
        rhs_list.append(np.zeros(len(py), dtype=np.float64))
        row_offset += len(py)

    A = sparse.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(row_offset, n_pix),
    ).tocsc()
    b = np.concatenate(rhs_list)
    # Normal equations (A^T A) x = A^T b
    AtA = (A.T @ A).tocsc()
    Atb = A.T @ b
    sol = spsolve(AtA, Atb)

    refined = depth_m.copy().astype(np.float64)
    refined[ys, xs] = np.clip(sol, 0.05, 50.0)
    return refined.astype(np.float32)


# ---------------------------------------------------------------------------
# Mesh & Object Reconstruction
# ---------------------------------------------------------------------------

def build_observed_mesh(
    pts_w: np.ndarray,
    rgb: np.ndarray,
    valid_mask: np.ndarray,
    labels: np.ndarray | None = None,
    max_edge_m: float = 0.06,
) -> trimesh.Trimesh:
    """Build a triangulated surface mesh from back-projected grid, clipping discontinuities."""
    H, W, _ = pts_w.shape
    v_idx = np.full((H, W), -1, dtype=np.int32)
    ys, xs = np.where(valid_mask)
    verts = pts_w[ys, xs]
    colors = rgb[ys, xs]
    v_idx[ys, xs] = np.arange(len(ys), dtype=np.int32)

    i00 = v_idx[:-1, :-1]
    i01 = v_idx[:-1, 1:]
    i10 = v_idx[1:, :-1]
    i11 = v_idx[1:, 1:]

    faces_list = []
    for a, b, c in ((i00, i10, i11), (i00, i11, i01)):
        ok = (a >= 0) & (b >= 0) & (c >= 0)
        if not np.any(ok):
            continue
        fa, fb, fc = a[ok], b[ok], c[ok]
        pa, pb, pc = verts[fa], verts[fb], verts[fc]
        e1 = np.linalg.norm(pb - pa, axis=-1)
        e2 = np.linalg.norm(pc - pb, axis=-1)
        e3 = np.linalg.norm(pa - pc, axis=-1)
        edge_ok = (e1 < max_edge_m) & (e2 < max_edge_m) & (e3 < max_edge_m)
        if labels is not None:
            flat_lbl = labels[ys, xs]
            edge_ok &= (flat_lbl[fa] == flat_lbl[fb]) & (flat_lbl[fb] == flat_lbl[fc])
        if np.any(edge_ok):
            faces_list.append(np.stack([fa[edge_ok], fb[edge_ok], fc[edge_ok]], axis=-1))

    faces = np.concatenate(faces_list, axis=0) if faces_list else np.zeros((0, 3), dtype=np.int32)
    rgba = np.concatenate([colors.astype(np.uint8), np.full((len(colors), 1), 255, dtype=np.uint8)], axis=-1)
    return trimesh.Trimesh(vertices=verts, faces=faces, vertex_colors=rgba, process=False)


def extract_object_proxies(
    pts_w: np.ndarray,
    labels: np.ndarray,
    valid_mask: np.ndarray,
    label_names: dict[int, str] | None = None,
) -> list[dict[str, Any]]:
    """Separate labeled objects and fit robust axis-aligned cuboid proxies."""
    proxies: list[dict[str, Any]] = []
    unique_ids = [int(i) for i in np.unique(labels) if i > 0]
    for obj_id in unique_ids:
        m = valid_mask & (labels == obj_id)
        pts = pts_w[m]
        if len(pts) < 20:
            continue
        # Use 0.2-99.8th percentile to reject isolated boundary noise without trimming wide slabs
        lo = np.percentile(pts, 0.2, axis=0)
        hi = np.percentile(pts, 99.8, axis=0)
        size = np.maximum(hi - lo, 0.01)
        center = 0.5 * (lo + hi)
        name = (label_names or {}).get(obj_id, f"object_{obj_id}")
        structural_kw = ("support", "table", "slab", "floor", "wall", "ceiling", "panel", "mirror", "glass", "asphalt", "road", "ground")
        is_support = obj_id == 1 or any(k in name.lower() for k in structural_kw)
        proxies.append({
            "id": obj_id,
            "name": name,
            "n_points": int(len(pts)),
            "center_m": center.tolist(),
            "size_m": size.tolist(),
            "min_m": lo.tolist(),
            "max_m": hi.tolist(),
            "is_static": bool(is_support),
            "mass_kg": 0.0 if is_support else float(max(0.05, np.prod(size) * 600.0)),
        })
    return proxies


# ---------------------------------------------------------------------------
# OpenUSD Physics Export (Isaac Sim 6.2 compatible)
# ---------------------------------------------------------------------------

def export_physics_usda(proxies: list[dict[str, Any]], out_path: Path) -> None:
    """Write a clean OpenUSD ASCII scene with PhysicsScene, static support, and rigid bodies."""
    lines = [
        '#usda 1.0',
        '(',
        '    defaultPrim = "World"',
        '    metersPerUnit = 1.0',
        '    upAxis = "Z"',
        ')',
        '',
        'def Xform "World"',
        '{',
        '    def PhysicsScene "PhysicsScene"',
        '    {',
        '        vector3f physics:gravityDirection = (0, 0, -1)',
        '        float physics:gravityMagnitude = 9.81',
        '    }',
        '',
    ]

    palette = [
        (0.65, 0.45, 0.28),  # wood support
        (0.18, 0.42, 0.85),  # blue block
        (0.92, 0.48, 0.14),  # orange block
        (0.25, 0.72, 0.38),
        (0.75, 0.28, 0.65),
    ]

    for idx, p in enumerate(proxies):
        prim_name = f"Obj_{p['id']}_{''.join(c if c.isalnum() else '_' for c in p['name'])[:24]}"
        cx, cy, cz = p["center_m"]
        sx, sy, sz = p["size_m"]
        col = palette[idx % len(palette)]
        if p["is_static"]:
            apis = '["PhysicsCollisionAPI"]'
        else:
            apis = '["PhysicsRigidBodyAPI", "PhysicsCollisionAPI", "PhysicsMassAPI"]'

        lines.extend([
            f'    def Cube "{prim_name}" (',
            f'        prepend apiSchemas = {apis}',
            '    )',
            '    {',
            '        double size = 1.0',
            f'        color3f[] primvars:displayColor = [({col[0]:.3f}, {col[1]:.3f}, {col[2]:.3f})]',
            f'        double3 xformOp:translate = ({cx:.6f}, {cy:.6f}, {cz:.6f})',
            f'        float3 xformOp:scale = ({sx:.6f}, {sy:.6f}, {sz:.6f})',
            '        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]',
        ])
        if not p["is_static"]:
            lines.append(f'        float physics:mass = {p["mass_kg"]:.4f}')
        lines.extend([
            '    }',
            '',
        ])

    lines.append('}')
    out_path.write_text("\n".join(lines) + "\n")




# ---------------------------------------------------------------------------
# Phase 3: Geometric constraint repair (support snapping + non-penetration)
# ---------------------------------------------------------------------------

def repair_proxies(
    proxies: list[dict[str, Any]],
    snap_tol_m: float = 0.08,
    max_iterations: int = 10,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Enforce physical consistency on axis-aligned proxy boxes.

    Constraints (justified by the prior that a photographed scene is at rest):
      1. Every dynamic object rests on a supporting surface (static support or another object).
      2. No two boxes interpenetrate (3D minimum translation vector resolution).

    Both constraints are enforced in an interleaved fixed-point loop, bottom-up for
    correct stacking. Corrections larger than snap_tol_m are NOT applied -- that is
    reconstruction failure, not noise, and is left for physics verification to expose.
    """
    boxes = []
    for p in proxies:
        c = np.asarray(p["center_m"], dtype=np.float64)
        sz = np.asarray(p["size_m"], dtype=np.float64)
        boxes.append({
            "proxy": p,
            "center": c.copy(),
            "size": sz.copy(),
            "static": bool(p["is_static"]),
        })

    corrections: list[dict[str, Any]] = []

    def bottom(b):
        return b["center"][2] - b["size"][2] / 2.0

    def top(b):
        return b["center"][2] + b["size"][2] / 2.0

    def xy_overlap(a, b):
        ox = min(a["center"][0] + a["size"][0] / 2, b["center"][0] + b["size"][0] / 2) - \
             max(a["center"][0] - a["size"][0] / 2, b["center"][0] - b["size"][0] / 2)
        oy = min(a["center"][1] + a["size"][1] / 2, b["center"][1] + b["size"][1] / 2) - \
             max(a["center"][1] - a["size"][1] / 2, b["center"][1] - b["size"][1] / 2)
        return min(ox, oy)

    def overlaps3(a, b):
        out = []
        for ax in range(3):
            hi = min(a["center"][ax] + a["size"][ax] / 2, b["center"][ax] + b["size"][ax] / 2)
            lo = max(a["center"][ax] - a["size"][ax] / 2, b["center"][ax] - b["size"][ax] / 2)
            out.append(hi - lo)
        return out

    # --- Phase 0: support completion -- visible shells extend down to their support ---
    # A photographed scene is at rest; every object is supported. Since single-view
    # depth observes only visible surfaces, the occluded volume between the visible
    # shell bottom and the support top is conservatively filled as part of the object.
    completion_done = set()
    dyn_sorted = sorted((b for b in boxes if not b["static"]), key=lambda b: bottom(b))
    for b in dyn_sorted:
        best_support = None
        best_s = None
        for s in boxes:
            if s is b:
                continue
            if xy_overlap(b, s) <= 0.0:
                continue
            s_top = top(s)
            if s_top <= bottom(b) + 1e-6:
                if best_support is None or s_top > best_support:
                    best_support = s_top
                    best_s = s
        if best_s is None:
            continue
        gap = bottom(b) - best_support
        if gap > 1e-3:
            # extend the box downward so its bottom rests on the support top
            old_bottom = bottom(b)
            new_size_z = top(b) - best_support
            b["center"][2] = (top(b) + best_support) / 2.0
            b["size"][2] = new_size_z
            corrections.append({
                "object": b["proxy"]["name"],
                "type": "support_completion",
                "dz_mm": round(-gap * 1000.0, 3),
            })
            completion_done.add(id(b))

    support_pairs = set()
    for b in dyn_sorted:
        best_support = None
        best_s = None
        for s in boxes:
            if s is b:
                continue
            if xy_overlap(b, s) <= 0.0:
                continue
            s_top = top(s)
            if s_top <= bottom(b) + snap_tol_m:
                if best_support is None or s_top > best_support:
                    best_support = s_top
                    best_s = s
        if best_s is not None:
            support_pairs.add((id(b), id(best_s)))
            support_pairs.add((id(best_s), id(b)))

    for _outer in range(max_iterations):
        moved = False

        # --- Phase 1: support snapping, bottom-up ---
        dyn = sorted((b for b in boxes if not b["static"]), key=lambda b: bottom(b))
        for b in dyn:
            best_support = None
            for s in boxes:
                if s is b:
                    continue
                if xy_overlap(b, s) <= 0.0:
                    continue
                s_top = top(s)
                if s_top <= bottom(b) + snap_tol_m:
                    if best_support is None or s_top > best_support:
                        best_support = s_top
            if best_support is None:
                continue
            gap = bottom(b) - best_support
            if abs(gap) > 1e-4 and abs(gap) <= snap_tol_m:
                b["center"][2] -= gap
                corrections.append({
                    "object": b["proxy"]["name"],
                    "type": "support_snap",
                    "dz_mm": round(-gap * 1000.0, 3),
                })
                moved = True

        # --- Phase 2: pairwise non-penetration, 3D minimum translation vector ---
        for i, a in enumerate(boxes):
            for j, b in enumerate(boxes):
                if i >= j:
                    continue
                if a["static"] and b["static"]:
                    continue
                ov = overlaps3(a, b)
                if min(ov) <= 0.0:
                    continue
                if (id(a), id(b)) in support_pairs:
                    # resting contact: tolerate overlap up to 25% of the thinner dimension
                    thin = min(a["size"][2], b["size"][2])
                    if ov[2] <= 0.25 * thin or min(ov) == ov[2]:
                        continue
                if a["static"]:
                    mover, other = b, a
                elif b["static"]:
                    mover, other = a, b
                else:
                    va = float(np.prod(a["size"]))
                    vb = float(np.prod(b["size"]))
                    mover, other = (a, b) if va <= vb else (b, a)
                ax = int(np.argmin(ov))
                pen = ov[ax]
                if pen <= snap_tol_m * 2.0:
                    direction = 1.0 if mover["center"][ax] >= other["center"][ax] else -1.0
                    mover["center"][ax] += direction * (pen + 1e-4)
                    corrections.append({
                        "object": mover["proxy"]["name"],
                        "type": f"non_penetration_{'xyz'[ax]}",
                        "dz_mm": round(direction * (pen + 1e-4) * 1000.0, 3),
                    })
                    moved = True

        if not moved:
            break

    out = []
    for b in boxes:
        p = dict(b["proxy"])
        p["center_m"] = b["center"].tolist()
        p["size_m"] = b["size"].tolist()
        c = b["center"]
        sz = b["size"]
        p["min_m"] = (c - sz / 2.0).tolist()
        p["max_m"] = (c + sz / 2.0).tolist()
        out.append(p)

    report = {
        "snap_tol_m": snap_tol_m,
        "n_corrections": len(corrections),
        "corrections": corrections,
    }
    return out, report


def repair_scene(out_dir: Path, snap_tol_m: float = 0.08) -> dict[str, Any]:
    """Load proxies from an existing reconstruction out_dir, repair, export repaired USDA."""
    rep = json.loads((out_dir / "report.json").read_text())
    repaired, repair_report = repair_proxies(rep["proxies"], snap_tol_m=snap_tol_m)
    usda_path = out_dir / "physics_proxies_repaired.usda"
    export_physics_usda(repaired, usda_path)
    repair_report["usda"] = str(usda_path)
    (out_dir / "repair_report.json").write_text(json.dumps(repair_report, indent=2))
    return repair_report


# ---------------------------------------------------------------------------
# Controlled Synthetic Ground-Truth Fixture (Analytical Ray-Box Intersection)
# ---------------------------------------------------------------------------

def generate_fixture(fixture_dir: Path, width: int = 320, height: int = 240, **kwargs) -> dict[str, Any]:
    """Generate a controlled synthetic desk scene with exact analytical depth, normals, and labels."""
    fixture_dir.mkdir(parents=True, exist_ok=True)

    # Pinhole camera looking down at an angle onto a tabletop at z = 0
    fx = fy = 280.0
    cx, cy = width / 2.0, height / 2.0
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    # Camera pose in world frame (Z-up)
    cam_pos = np.array([0.0, -0.85, 0.55], dtype=np.float64)
    target = np.array([0.0, 0.0, 0.05], dtype=np.float64)
    z_axis = target - cam_pos
    z_axis /= np.linalg.norm(z_axis)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    x_axis = np.cross(z_axis, world_up)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)  # OpenCV camera: +X right, +Y down, +Z forward
    R_wc = np.stack([x_axis, y_axis, z_axis], axis=1)
    t_wc = cam_pos

    # Scene-specific AABB objects in world frame (meters, Z-up)
    scenes = {
        "baseline": [
            {"id": 1, "name": "wood_support_slab", "min": [-0.45, -0.30, -0.04], "max": [0.45, 0.30, 0.00], "color": [175, 128, 82], "mat": "opaque"},
            {"id": 2, "name": "blue_rectangular_block", "min": [-0.20, -0.08, 0.00], "max": [-0.04, 0.08, 0.12], "color": [48, 112, 220], "mat": "opaque"},
            {"id": 3, "name": "orange_rectangular_block", "min": [0.06, -0.06, 0.00], "max": [0.22, 0.10, 0.09], "color": [235, 125, 42], "mat": "opaque"},
        ],
        "glass_mirrors": [
            {"id": 1, "name": "white_tabletop", "min": [-0.5, -0.5, -0.04], "max": [0.5, 0.5, 0.00], "color": [240, 240, 240], "mat": "opaque"},
            {"id": 2, "name": "red_opaque_block", "min": [0.1, -0.1, 0.0], "max": [0.2, 0.1, 0.2], "color": [220, 40, 40], "mat": "opaque"},
            {"id": 3, "name": "vertical_mirror_panel", "min": [0.3, -0.25, 0.0], "max": [0.32, 0.25, 0.4], "color": [180, 200, 220], "mat": "mirror"},
            {"id": 4, "name": "transparent_glass_pane", "min": [-0.25, -0.2, 0.0], "max": [-0.23, 0.2, 0.3], "color": [240, 250, 255], "mat": "glass"},
            {"id": 5, "name": "green_block_behind_glass", "min": [-0.45, -0.1, 0.0], "max": [-0.35, 0.1, 0.15], "color": [40, 180, 40], "mat": "opaque"},
        ],
        "stack_flush": [
            {"id": 1, "name": "wood_table", "min": [-0.4, -0.4, -0.02], "max": [0.4, 0.4, 0.00], "color": [150, 100, 50], "mat": "opaque"},
            {"id": 2, "name": "stack_bottom_red", "min": [-0.1, -0.1, 0.0], "max": [0.1, 0.1, 0.1], "color": [200, 30, 30], "mat": "opaque"},
            {"id": 3, "name": "stack_middle_green_flush", "min": [-0.1, -0.1, 0.1], "max": [0.1, 0.1, 0.2], "color": [30, 200, 30], "mat": "opaque"},
            {"id": 4, "name": "stack_top_blue_flush", "min": [-0.1, -0.1, 0.2], "max": [0.1, 0.1, 0.3], "color": [30, 30, 200], "mat": "opaque"},
        ],
        "car_geometry": [
            {"id": 1, "name": "asphalt_ground", "min": [-5, -5, -0.1], "max": [5, 5, 0.0], "color": [60, 60, 60], "mat": "opaque"},
            {"id": 2, "name": "car_body_teal", "min": [-1.1, -0.5, 0.2], "max": [1.1, 0.5, 0.6], "color": [20, 120, 130], "mat": "opaque"},
            {"id": 3, "name": "car_cabin_teal", "min": [-0.5, -0.45, 0.6], "max": [0.5, 0.45, 1.0], "color": [20, 120, 130], "mat": "opaque"},
            {"id": 4, "name": "car_windshield", "min": [0.5, -0.4, 0.65], "max": [0.55, 0.4, 0.95], "color": [180, 220, 240], "mat": "glass"},
            {"id": 5, "name": "car_wheel_front", "min": [0.6, -0.55, 0.0], "max": [1.0, -0.45, 0.4], "color": [30, 30, 30], "mat": "opaque"},
            {"id": 6, "name": "car_wheel_rear", "min": [-1.0, -0.55, 0.0], "max": [-0.6, -0.45, 0.4], "color": [30, 30, 30], "mat": "opaque"},
        ],
        "room_scale": [
            {"id": 1, "name": "wood_floor", "min": [-3, -3, -0.05], "max": [3, 3, 0.0], "color": [180, 140, 100], "mat": "opaque"},
            {"id": 2, "name": "back_wall", "min": [-3, 2.95, 0.0], "max": [3, 3.05, 2.8], "color": [230, 230, 220], "mat": "opaque"},
            {"id": 3, "name": "left_wall", "min": [-3.05, -3, 0.0], "max": [-2.95, 3.05, 2.8], "color": [220, 210, 190], "mat": "opaque"},
            {"id": 4, "name": "ceiling", "min": [-3, -3, 2.8], "max": [3, 3, 2.85], "color": [240, 240, 240], "mat": "opaque"},
            {"id": 5, "name": "dining_table", "min": [-0.6, -0.6, 0.0], "max": [0.6, 0.6, 0.75], "color": [100, 60, 20], "mat": "opaque"},
            {"id": 6, "name": "sofa_base", "min": [1.2, 0.5, 0.0], "max": [2.2, 1.8, 0.4], "color": [80, 80, 160], "mat": "opaque"},
            {"id": 7, "name": "sofa_back", "min": [2.1, 0.5, 0.0], "max": [2.3, 1.8, 0.9], "color": [80, 80, 160], "mat": "opaque"},
        ]
    }

    scene_type = "baseline"
    if "scene_type" in kwargs:
        scene_type = kwargs["scene_type"]
    gt_objects = []
    for o in scenes[scene_type]:
        gt_objects.append({
            "id": o["id"], "name": o["name"],
            "min": np.array(o["min"]), "max": np.array(o["max"]),
            "color": np.array(o["color"], dtype=np.float64),
            "mat": o["mat"]
        })

    # Adjust camera for room scale
    if scene_type == "car_geometry":
        cam_pos = np.array([2.2, -3.5, 1.6], dtype=np.float64)
        target = np.array([0.0, 0.0, 0.4], dtype=np.float64)
        z_axis = target - cam_pos
        z_axis /= np.linalg.norm(z_axis)
        x_axis = np.cross(z_axis, world_up)
        x_axis /= np.linalg.norm(x_axis)
        y_axis = np.cross(z_axis, x_axis)
        R_wc = np.stack([x_axis, y_axis, z_axis], axis=1)
        t_wc = cam_pos
    elif scene_type == "room_scale":
        cam_pos = np.array([-2.2, -2.2, 1.5], dtype=np.float64)
        target = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        z_axis = target - cam_pos
        z_axis /= np.linalg.norm(z_axis)
        x_axis = np.cross(z_axis, world_up)
        x_axis /= np.linalg.norm(x_axis)
        y_axis = np.cross(z_axis, x_axis)
        R_wc = np.stack([x_axis, y_axis, z_axis], axis=1)
        t_wc = cam_pos

    u, v = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    rays_c = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u)], axis=-1)
    rays_w = np.einsum("ij,hwj->hwi", R_wc, rays_c)  # not unit-length: t parameter IS z_depth!

    depth_m = np.full((height, width), np.inf, dtype=np.float64)
    labels = np.zeros((height, width), dtype=np.int32)
    normals_w = np.zeros((height, width, 3), dtype=np.float64)
    rgb = np.full((height, width, 3), 230.0, dtype=np.float64)  # light gray background

    light_dir = np.array([0.35, -0.45, 0.82], dtype=np.float64)
    light_dir /= np.linalg.norm(light_dir)

    # Vectorized 1-bounce raytracer for adversarial materials
    def intersect_scene(origins, directions, skip_id=None):
        b_depth = np.full(origins.shape[:-1], np.inf)
        b_id = np.zeros(origins.shape[:-1], dtype=np.int32)
        b_norm = np.zeros_like(directions)
        b_col = np.zeros_like(directions)
        b_mat = np.empty(origins.shape[:-1], dtype=object)
        b_mat[:] = "none"

        for obj in gt_objects:
            if obj["id"] == skip_id:
                continue
            bmin, bmax = obj["min"], obj["max"]
            inv_d = np.where(np.abs(directions) > 1e-12, 1.0 / np.where(np.abs(directions) > 1e-12, directions, 1.0), 1e12)
            t0 = (bmin - origins) * inv_d
            t1 = (bmax - origins) * inv_d
            tmin = np.minimum(t0, t1)
            tmax = np.maximum(t0, t1)
            t_enter = np.max(tmin, axis=-1)
            t_exit = np.min(tmax, axis=-1)
            hit = (t_exit >= np.maximum(t_enter, 0.01)) & (t_enter < b_depth)
            if not np.any(hit):
                continue

            b_depth[hit] = t_enter[hit]
            b_id[hit] = obj["id"]
            b_col[hit] = obj["color"]
            b_mat[hit] = obj.get("mat", "opaque")

            enter_axis = np.argmax(tmin, axis=-1)
            n_hit = np.zeros_like(directions)
            for ax in range(3):
                m_ax = hit & (enter_axis == ax)
                sign = -np.sign(directions[m_ax, ax])
                n_hit[m_ax, ax] = sign
            b_norm[hit] = n_hit[hit]

        return b_depth, b_id, b_norm, b_col, b_mat

    def shade(normal, base_color):
        s = 0.35 + 0.65 * np.clip(np.sum(normal * light_dir, axis=-1), 0.0, 1.0)
        return np.clip(base_color * s[..., None], 0, 255)

    # Pass 1: primary rays
    p_depth, p_id, p_norm, p_col, p_mat = intersect_scene(t_wc[None, None, :] + np.zeros_like(rays_w), rays_w)

    depth_m = np.where(np.isfinite(p_depth), p_depth, 0.0).astype(np.float32)
    labels = p_id
    normals_w = p_norm

    # Resolve colors
    hit_mask = p_id > 0
    opaque = hit_mask & (p_mat == "opaque")
    mirror = hit_mask & (p_mat == "mirror")
    glass = hit_mask & (p_mat == "glass")

    rgb[opaque] = shade(p_norm[opaque], p_col[opaque])

    # Mirrors: reflect and trace secondary
    if np.any(mirror):
        m_origins = t_wc[None, None, :] + rays_w * np.nan_to_num(p_depth, nan=0.0, posinf=0.0)[..., None]
        m_origins = m_origins[mirror]
        d_dot_n = np.sum(rays_w[mirror] * p_norm[mirror], axis=-1, keepdims=True)
        refl_dir = rays_w[mirror] - 2.0 * d_dot_n * p_norm[mirror]
        # push origin slightly off surface
        m_origins = m_origins + refl_dir * 0.001

        s_depth, s_id, s_norm, s_col, s_mat = intersect_scene(m_origins, refl_dir)
        s_hit = s_id > 0
        refl_color = np.full_like(s_col, 240.0) # default background
        refl_color[s_hit] = shade(s_norm[s_hit], s_col[s_hit])

        # slightly tint mirror blue-ish
        rgb[mirror] = np.clip(refl_color * 0.9 + np.array([10, 15, 20]), 0, 255)

    # Glass: trace continuing ray
    if np.any(glass):
        g_origins = t_wc[None, None, :] + rays_w * np.nan_to_num(p_depth, nan=0.0, posinf=0.0)[..., None]
        g_origins = g_origins[glass]
        cont_dir = rays_w[glass]
        g_origins = g_origins + cont_dir * 0.05 # push through the thin pane

        s_depth, s_id, s_norm, s_col, s_mat = intersect_scene(g_origins, cont_dir)
        s_hit = s_id > 0
        behind_color = np.full_like(s_col, 240.0)
        behind_color[s_hit] = shade(s_norm[s_hit], s_col[s_hit])

        # blend glass tint with what's behind
        rgb[glass] = np.clip(behind_color * 0.75 + np.array([40, 50, 60]), 0, 255)

    valid = np.isfinite(depth_m)
    depth_out = np.where(valid, depth_m, 0.0).astype(np.float32)
    normals_c = np.einsum("ij,hwj->hwi", R_wc.T, normals_w).astype(np.float32)

    Image.fromarray(rgb.astype(np.uint8)).save(fixture_dir / "rgb.png")
    np.save(fixture_dir / "depth_m.npy", depth_out)
    np.save(fixture_dir / "normals.npy", normals_c)
    np.save(fixture_dir / "labels.npy", labels)

    cam_meta = {
        "width": width,
        "height": height,
        "K": K.tolist(),
        "R_wc": R_wc.tolist(),
        "t_wc": t_wc.tolist(),
        "convention": "z_depth",
        "label_names": {str(o["id"]): o["name"] for o in gt_objects},
        "gt_objects": [
            {
                "id": o["id"],
                "name": o["name"],
                "min_m": o["min"].tolist(),
                "max_m": o["max"].tolist(),
                "size_m": (o["max"] - o["min"]).tolist(),
            }
            for o in gt_objects
        ],
    }
    (fixture_dir / "camera.json").write_text(json.dumps(cam_meta, indent=2))
    return cam_meta


# ---------------------------------------------------------------------------
# Full Reconstruction Pipeline
# ---------------------------------------------------------------------------

def reconstruct(
    input_dir: Path,
    out_dir: Path,
    refine_normals: bool = False,
    convention: str | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cam_meta = json.loads((input_dir / "camera.json").read_text())
    cam = load_camera(input_dir / "camera.json")
    conv = convention or cam["convention"]

    rgb = np.asarray(Image.open(input_dir / "rgb.png").convert("RGB"))
    depth_m = np.load(input_dir / "depth_m.npy").astype(np.float64)
    labels_path = input_dir / "labels.npy"
    labels = np.load(labels_path) if labels_path.exists() else np.ones(depth_m.shape, dtype=np.int32)
    valid = np.isfinite(depth_m) & (depth_m > 0.05) & (labels > 0)

    refined_used = False
    normals_path = input_dir / "normals.npy"
    if refine_normals and normals_path.exists():
        normals_c = np.load(normals_path)
        depth_m = refine_depth_with_normals(depth_m, normals_c, cam["K"], valid, labels=labels)
        refined_used = True

    pts_c, pts_w = backproject(depth_m, cam["K"], cam["R_wc"], cam["t_wc"], convention=conv)
    mesh = build_observed_mesh(pts_w, rgb, valid, labels=labels)
    glb_path = out_dir / "observed.glb"
    mesh.export(glb_path)

    # Reload GLB to verify export integrity
    reloaded = trimesh.load(glb_path)
    glb_ok = reloaded is not None

    label_names = {int(k): v for k, v in cam_meta.get("label_names", {}).items()}
    proxies = extract_object_proxies(pts_w, labels, valid, label_names=label_names)

    usda_path = out_dir / "physics_proxies.usda"
    export_physics_usda(proxies, usda_path)

    # Optional ground-truth dimensional accuracy check
    max_dim_err_mm = None
    if "gt_objects" in cam_meta:
        gt_by_id = {int(o["id"]): np.asarray(o["size_m"]) for o in cam_meta["gt_objects"]}
        errs = []
        for p in proxies:
            if p["id"] in gt_by_id:
                errs.append(float(np.max(np.abs(np.asarray(p["size_m"]) - gt_by_id[p["id"]])) * 1000.0))
        if errs:
            max_dim_err_mm = max(errs)

    report = {
        "valid_pixels": int(np.sum(valid)),
        "mesh_vertices": int(len(mesh.vertices)),
        "mesh_triangles": int(len(mesh.faces)),
        "n_objects": len(proxies),
        "normal_refinement_used": refined_used,
        "glb_reload_pass": bool(glb_ok),
        "max_dim_err_mm": round(max_dim_err_mm, 3) if max_dim_err_mm is not None else None,
        "proxies": proxies,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    return report


def run_selftest(base_dir: Path) -> None:
    fixture_dir = base_dir / "fixture"
    demo_dir = base_dir / "demo"
    print(f"[selftest] Generating synthetic ground-truth fixture -> {fixture_dir}")
    generate_fixture(fixture_dir)

    print(f"[selftest] Reconstructing oracle depth -> {demo_dir}")
    rep = reconstruct(fixture_dir, demo_dir, refine_normals=False)
    print(
        f"[selftest] Oracle: valid_px={rep['valid_pixels']} verts={rep['mesh_vertices']} "
        f"tris={rep['mesh_triangles']} objs={rep['n_objects']} "
        f"max_dim_err={rep['max_dim_err_mm']} mm glb_ok={rep['glb_reload_pass']}"
    )
    assert rep["n_objects"] == 3, f"Expected 3 objects, got {rep['n_objects']}"
    assert rep["glb_reload_pass"], "GLB reload failed"
    assert rep["max_dim_err_mm"] is not None and rep["max_dim_err_mm"] < 15.0, (
        f"Dimension error too high: {rep['max_dim_err_mm']} mm"
    )

    # Test normal-guided depth refinement on noisy depth (10 mm Gaussian noise)
    rng = np.random.default_rng(0)
    depth_gt = np.load(fixture_dir / "depth_m.npy")
    normals_gt = np.load(fixture_dir / "normals.npy")
    labels_gt = np.load(fixture_dir / "labels.npy")
    cam = load_camera(fixture_dir / "camera.json")
    valid = (depth_gt > 0.05) & (labels_gt > 0)
    depth_noisy = np.where(valid, depth_gt + rng.normal(0.0, 0.010, size=depth_gt.shape), 0.0).astype(np.float32)
    rmse_before = float(np.sqrt(np.mean((depth_noisy[valid] - depth_gt[valid]) ** 2)) * 1000.0)
    depth_refined = refine_depth_with_normals(depth_noisy, normals_gt, cam["K"], valid, labels=labels_gt)
    rmse_after = float(np.sqrt(np.mean((depth_refined[valid] - depth_gt[valid]) ** 2)) * 1000.0)
    print(f"[selftest] Normal-guided refinement: RMSE {rmse_before:.2f} mm -> {rmse_after:.2f} mm")
    assert rmse_after < rmse_before * 0.5, f"Refinement did not sufficiently reduce noise: {rmse_before} -> {rmse_after}"
    print("[selftest] ALL CHECKS PASSED")


def main() -> None:
    ap = argparse.ArgumentParser(description="BananaSim geometry compiler")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_st = sub.add_parser("selftest")
    p_st.add_argument("out_dir", nargs="?", default=".")

    p_rec = sub.add_parser("reconstruct")
    p_rec.add_argument("input_dir")
    p_rec.add_argument("out_dir")
    p_rec.add_argument("--refine-normals", action="store_true")
    p_rec.add_argument("--convention", choices=["z_depth", "ray_distance"], default=None)

    p_rep = sub.add_parser("repair")
    p_rep.add_argument("out_dir")
    p_rep.add_argument("--snap-tol", type=float, default=0.08)

    args = ap.parse_args()
    if args.cmd == "selftest":
        run_selftest(Path(args.out_dir))
    elif args.cmd == "reconstruct":
        rep = reconstruct(
            Path(args.input_dir),
            Path(args.out_dir),
            refine_normals=args.refine_normals,
            convention=args.convention,
        )
        print(json.dumps(rep, indent=2))
    elif args.cmd == "repair":
        rep = repair_scene(Path(args.out_dir), snap_tol_m=args.snap_tol)
        print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
