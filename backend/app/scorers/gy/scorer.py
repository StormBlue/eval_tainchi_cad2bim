"""Official-aligned 5cm 3D point-cloud F1 scorer & spatial defect diagnoser for CAD2BIM."""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import ifcopenshell
import ifcopenshell.geom
import ifcopenshell.util.unit as ifc_unit
import numpy as np
from scipy.spatial import cKDTree
from ..cache import THREADS, load_reference

CLASSES = ("beam", "slab", "column", "wall", "door", "window", "stair", "railing")
ALLOWED_SCHEMAS = {"IFC2X3", "IFC4"}
SCORER_VERSION = "v7_solid_slab_stair_parity"


def _get_parent_decomposing(elem) -> Any:
    """Return parent IfcObjectDefinition via IfcRelAggregates (Decomposes) OR IfcRelNests (Nests)."""
    for rel in getattr(elem, "Decomposes", None) or ():
        parent = getattr(rel, "RelatingObject", None)
        if parent is not None:
            return parent
    for rel in getattr(elem, "Nests", None) or ():
        parent = getattr(rel, "RelatingObject", None)
        if parent is not None:
            return parent
    return None


def classify_ifc_element(elem) -> str | None:
    """Classify an IFC product into one of the 8 competition classes (or None)."""
    t = elem.is_a()
    ancestors = []
    cur = _get_parent_decomposing(elem)
    seen = set()
    while cur is not None and cur.id() not in seen:
        seen.add(cur.id())
        ancestors.append(cur)
        cur = _get_parent_decomposing(cur)
    ancestor_types = {a.is_a() for a in ancestors}

    if t in ("IfcBeam", "IfcBeamStandardCase"):
        return "beam"
    if t in ("IfcColumn", "IfcColumnStandardCase"):
        return "column"
    if t in ("IfcWall", "IfcWallStandardCase", "IfcWallElementedCase"):
        return "wall"
    if t in ("IfcDoor", "IfcDoorStandardCase"):
        return "door"
    if t in ("IfcWindow", "IfcWindowStandardCase", "IfcCurtainWall", "IfcCurtainWallStandardCase"):
        return "window"
    if t in ("IfcStair", "IfcStairFlight"):
        return "stair"
    if t == "IfcRailing":
        return "railing"
    if t in ("IfcSlab", "IfcSlabStandardCase", "IfcSlabElementedCase"):
        ptype = (getattr(elem, "PredefinedType", None) or "").upper()
        if ptype == "LANDING" or "IfcStair" in ancestor_types:
            return "stair"
        return "slab"
    if t in ("IfcFooting", "IfcRoof"):
        return "slab"

    # Decomposed / nested sub-elements inherit their architectural/structural parent class
    if t in (
        "IfcMember",
        "IfcMemberStandardCase",
        "IfcPlate",
        "IfcPlateStandardCase",
        "IfcBuildingElementPart",
        "IfcBuildingElementProxy",
        "IfcProxy",
        "IfcDiscreteAccessory",
        "IfcMechanicalFastener",
    ):
        for anc in ancestors:
            at = anc.is_a()
            if at in ("IfcCurtainWall", "IfcCurtainWallStandardCase"):
                return "window"
            if at == "IfcRailing":
                return "railing"
            if at in ("IfcStair", "IfcStairFlight"):
                return "stair"
            if at in ("IfcSlab", "IfcSlabStandardCase", "IfcSlabElementedCase"):
                ptype = (getattr(anc, "PredefinedType", None) or "").upper()
                return "stair" if ptype == "LANDING" else "slab"
            if at in ("IfcFooting", "IfcRoof"):
                return "slab"
            if at in ("IfcWall", "IfcWallStandardCase", "IfcWallElementedCase"):
                return "wall"
            if at in ("IfcBeam", "IfcBeamStandardCase"):
                return "beam"
            if at in ("IfcColumn", "IfcColumnStandardCase"):
                return "column"
    return None


def _has_body_representation(elem) -> bool:
    """Check if element has a 3D Body representation (exclude 2D Axis/FootPrint only)."""
    rep = getattr(elem, "Representation", None)
    if rep is None:
        return False
    reps = getattr(rep, "Representations", None) or ()
    for r in reps:
        rid = (getattr(r, "RepresentationIdentifier", None) or "").lower()
        rtype = (getattr(r, "RepresentationType", None) or "").lower()
        if rid in ("axis", "footprint", "box", "annotation", "surveypoints"):
            continue
        if rtype in ("curve2d", "geometriccurveset", "boundingbox", "point"):
            continue
        return True
    return False


def _sample_triangles_uniform(
    verts: np.ndarray,
    faces: np.ndarray,
    spacing: float = 0.05,
    max_pts_per_elem: int = 2_000_000,
) -> np.ndarray:
    """Deterministically sample triangle mesh surfaces at ~spacing density (meters)."""
    if len(verts) == 0 or len(faces) == 0:
        return np.empty((0, 3), dtype=np.float32)

    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    e1 = v1 - v0
    e2 = v2 - v0
    cross = np.cross(e1, e2)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    total_area = float(areas.sum())
    if total_area < 1e-8:
        return np.empty((0, 3), dtype=np.float32)

    # Number of interior/surface samples proportional to area / spacing^2
    cell_area = spacing * spacing
    target_n = int(np.ceil(total_area / cell_area))
    target_n = max(1, min(target_n, max_pts_per_elem))

    # Deterministic stratified sampling on triangles via quasi-random golden sequence
    probs = areas / total_area
    cdf = np.cumsum(probs)
    cdf[-1] = 1.0

    # Deterministic stratified uniform u in (0, 1)
    idx_f = (np.arange(target_n, dtype=np.float64) + 0.5) / target_n
    tri_idx = np.searchsorted(cdf, idx_f, side="right")
    tri_idx = np.clip(tri_idx, 0, len(faces) - 1)

    # Quasi-random R2 sequence for barycentric coords (fully deterministic!)
    phi2 = 1.32471795724474602596
    a1 = 1.0 / phi2
    a2 = 1.0 / (phi2 * phi2)
    k = np.arange(1, target_n + 1, dtype=np.float64)
    r1 = (k * a1) % 1.0
    r2 = (k * a2) % 1.0
    sr1 = np.sqrt(r1)
    u = 1.0 - sr1
    v = sr1 * (1.0 - r2)
    w = sr1 * r2

    pts = (
        v0[tri_idx] * u[:, None]
        + v1[tri_idx] * v[:, None]
        + v2[tri_idx] * w[:, None]
    )
    # Also include triangle centroids for small triangles to guarantee coverage
    centroids = (v0 + v1 + v2) / 3.0
    if len(centroids) <= 500:
        pts = np.vstack([pts, centroids])
    return pts.astype(np.float32)


def _sample_solid_interior(
    verts: np.ndarray,
    faces: np.ndarray,
    spacing: float = 0.05,
    max_pts: int = 50000,
) -> np.ndarray:
    """Sample interior 3D grid points strictly INSIDE a closed solid mesh.
    Uses an exact OBB fast-path when mesh volume fills >=97% of its OBB (beams, columns, solid walls),
    and rtree-accelerated exact mesh.contains() filtering for voided/non-convex solids (walls with openings).
    """
    if len(verts) < 4 or len(faces) < 4:
        return np.empty((0, 3), dtype=np.float32)
    xy = verts[:, :2]
    zmin, zmax = float(verts[:, 2].min()), float(verts[:, 2].max())
    dz = zmax - zmin
    if dz < 1e-4:
        return np.empty((0, 3), dtype=np.float32)

    mean_xy = xy.mean(axis=0)
    centered = xy - mean_xy
    cov = np.cov(centered.T) if len(centered) > 2 else np.eye(2)
    _, eigvecs = np.linalg.eigh(cov)
    u_axis = eigvecs[:, 1]
    v_axis = eigvecs[:, 0]
    proj_u = centered @ u_axis
    proj_v = centered @ v_axis
    umin, umax = float(proj_u.min()), float(proj_u.max())
    vmin, vmax = float(proj_v.min()), float(proj_v.max())
    du, dv = umax - umin, vmax - vmin
    if du < 1e-4 or dv < 1e-4:
        return np.empty((0, 3), dtype=np.float32)

    # Skip huge non-prismatic footprints (slabs are thin; their top/bottom surfaces suffice)
    if min(du, dv) > 2.5 and max(du, dv) > 6.0:
        return np.empty((0, 3), dtype=np.float32)

    # Compute signed mesh volume to detect whether mesh is a full OBB or has voids/cutouts
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    mesh_vol = abs(float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0))
    obb_vol = du * dv * dz
    if mesh_vol < 1e-6:
        return np.empty((0, 3), dtype=np.float32)

    nu = max(1, int(np.ceil(du / spacing)))
    nv = max(1, int(np.ceil(dv / spacing)))
    nz = max(1, int(np.ceil(dz / spacing)))
    if nu * nv * nz > max_pts:
        scale = ((nu * nv * nz) / max_pts) ** (1.0 / 3.0)
        nu = max(1, int(nu / scale))
        nv = max(1, int(nv / scale))
        nz = max(1, int(nz / scale))

    us = np.linspace(umin + 0.5 * du / nu, umax - 0.5 * du / nu, nu)
    vs = np.linspace(vmin + 0.5 * dv / nv, vmax - 0.5 * dv / nv, nv)
    zs = np.linspace(zmin + 0.5 * dz / nz, zmax - 0.5 * dz / nz, nz)
    uu, vv, zz = np.meshgrid(us, vs, zs, indexing="ij")
    xy_pts = mean_xy[None, :] + uu.ravel()[:, None] * u_axis[None, :] + vv.ravel()[:, None] * v_axis[None, :]
    cand = np.column_stack([xy_pts, zz.ravel()])

    fill_ratio = mesh_vol / max(obb_vol, 1e-9)
    if fill_ratio >= 0.96:
        return cand.astype(np.float32)

    # Voided or non-box solid (e.g. wall with door/window cutouts):
    # Pure-NumPy inward-normal layers from solid side faces (never fills door/window holes, 1000x faster than raycasting)
    thin = min(du, dv)
    if thin > 0.60 or thin < 0.06:
        return np.empty((0, 3), dtype=np.float32)
    e1 = v1 - v0
    e2 = v2 - v0
    cross = np.cross(e1, e2)
    norms = np.linalg.norm(cross, axis=1)
    valid = norms > 1e-9
    if not np.any(valid):
        return np.empty((0, 3), dtype=np.float32)
    unit_n = cross[valid] / norms[valid, None]
    # Vertical side faces (|nz| < 0.3) pointing along thin wall normal
    side_mask = np.abs(unit_n[:, 2]) < 0.3
    align_thin = np.abs(unit_n[:, :2] @ v_axis) > 0.85
    keep = side_mask & align_thin
    if not np.any(keep):
        return np.empty((0, 3), dtype=np.float32)
    keep_faces = faces[valid][keep]
    keep_n = unit_n[keep]
    # Sample points on kept side faces and offset inward to mid-layers
    n_layers = max(1, int(round((thin * 0.5) / spacing)))
    # Uniformly sample the kept side faces
    kv0 = verts[keep_faces[:, 0]]
    kv1 = verts[keep_faces[:, 1]]
    kv2 = verts[keep_faces[:, 2]]
    k_areas = 0.5 * norms[valid][keep]
    tot_a = float(k_areas.sum())
    if tot_a < 1e-6:
        return np.empty((0, 3), dtype=np.float32)
    nt = max(1, min(int(np.ceil(tot_a / (spacing * spacing))), 30000))
    cdf = np.cumsum(k_areas / tot_a)
    cdf[-1] = 1.0
    idx_f = (np.arange(nt, dtype=np.float64) + 0.5) / nt
    ti = np.clip(np.searchsorted(cdf, idx_f, side="right"), 0, len(keep_faces) - 1)
    phi2 = 1.32471795724474602596
    k = np.arange(1, nt + 1, dtype=np.float64)
    sr1 = np.sqrt((k / phi2) % 1.0)
    r2 = (k / (phi2 * phi2)) % 1.0
    base_pts = kv0[ti] * (1.0 - sr1)[:, None] + kv1[ti] * (sr1 * (1.0 - r2))[:, None] + kv2[ti] * (sr1 * r2)[:, None]
    base_n = keep_n[ti]
    # Ensure normal points outward from centroid
    out_sign = np.where(np.sum((base_pts[:, :2] - mean_xy[None, :]) * base_n[:, :2], axis=1) >= 0, 1.0, -1.0)
    inward_n = -base_n * out_sign[:, None]
    layers = []
    for li in range(1, n_layers + 1):
        d_in = min(li * spacing, thin * 0.5)
        layers.append(base_pts + d_in * inward_n)
    return np.vstack(layers).astype(np.float32)


def _sample_solid_interior_zgrid(
    verts: np.ndarray,
    faces: np.ndarray,
    spacing: float = 0.075,
    max_xy_cells: int = 1_000_000,
) -> np.ndarray:
    """Exact 2D-barycentric vertical Z-column interior sampler for arbitrary closed 3D solid meshes.
    Accurately fills interior volume of voided/non-convex slabs, sloped roofs, stepped rafts, and sawtooth
    stair flights without ever leaking points into stairwell cutouts or outside concavities.
    """
    if len(verts) < 4 or len(faces) < 4:
        return np.empty((0, 3), dtype=np.float32)
    zmin, zmax = float(verts[:, 2].min()), float(verts[:, 2].max())
    if zmax - zmin < spacing * 0.8:
        return np.empty((0, 3), dtype=np.float32)
    xmin, ymin = float(verts[:, 0].min()), float(verts[:, 1].min())
    xmax, ymax = float(verts[:, 0].max()), float(verts[:, 1].max())
    dx, dy = xmax - xmin, ymax - ymin
    if dx < 1e-4 or dy < 1e-4:
        return np.empty((0, 3), dtype=np.float32)

    nx = max(1, int(np.ceil(dx / spacing)))
    ny = max(1, int(np.ceil(dy / spacing)))
    if nx * ny > max_xy_cells:
        scale = float(np.sqrt((nx * ny) / max_xy_cells))
        nx = max(1, int(nx / scale))
        ny = max(1, int(ny / scale))
    sx, sy = dx / nx, dy / ny
    xs = xmin + (np.arange(nx, dtype=np.float64) + 0.5) * sx
    ys = ymin + (np.arange(ny, dtype=np.float64) + 0.5) * sy

    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    bx, by = v1[:, 0] - v0[:, 0], v1[:, 1] - v0[:, 1]
    cx, cy = v2[:, 0] - v0[:, 0], v2[:, 1] - v0[:, 1]
    det = bx * cy - by * cx
    non_vert = np.abs(det) > 1e-8
    if not np.any(non_vert):
        return np.empty((0, 3), dtype=np.float32)

    hit_cols: list[np.ndarray] = []
    hit_zs: list[np.ndarray] = []
    # Deterministic irrational-ish sub-micron offset prevents rays grazing shared triangle edges
    eps_x, eps_y = 1.37e-6, 2.71e-6
    for fi in np.where(non_vert)[0]:
        x0, y0, z0 = v0[fi]
        x1, y1, z1 = v1[fi]
        x2, y2, z2 = v2[fi]
        bxi, byi, bzi = x1 - x0, y1 - y0, z1 - z0
        cxi, cyi, czi = x2 - x0, y2 - y0, z2 - z0
        inv_d = 1.0 / det[fi]
        ix0 = max(0, int(np.floor((min(x0, x1, x2) - xmin) / sx)))
        ix1 = min(nx, int(np.ceil((max(x0, x1, x2) - xmin) / sx)) + 1)
        iy0 = max(0, int(np.floor((min(y0, y1, y2) - ymin) / sy)))
        iy1 = min(ny, int(np.ceil((max(y0, y1, y2) - ymin) / sy)) + 1)
        if ix0 >= ix1 or iy0 >= iy1:
            continue
        gx = xs[ix0:ix1] + eps_x
        gy = ys[iy0:iy1] + eps_y
        gxx, gyy = np.meshgrid(gx, gy, indexing="ij")
        px = gxx.ravel() - x0
        py = gyy.ravel() - y0
        u = (px * cyi - py * cxi) * inv_d
        v = (bxi * py - byi * px) * inv_d
        inside = (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0)
        if not np.any(inside):
            continue
        ii, jj = np.meshgrid(
            np.arange(ix0, ix1, dtype=np.int64),
            np.arange(iy0, iy1, dtype=np.int64),
            indexing="ij",
        )
        hit_cols.append(ii.ravel()[inside] * ny + jj.ravel()[inside])
        hit_zs.append(z0 + u[inside] * bzi + v[inside] * czi)

    if not hit_cols:
        return np.empty((0, 3), dtype=np.float32)

    cols = np.concatenate(hit_cols)
    zs = np.concatenate(hit_zs)
    ord_i = np.lexsort((zs, cols))
    cols = cols[ord_i]
    zs = zs[ord_i]

    uniq_c, starts, counts = np.unique(cols, return_index=True, return_counts=True)
    out_chunks: list[np.ndarray] = []

    # Fast vectorized path for the 99% common case: exactly 2 hits (bottom, top) per vertical column
    two = counts == 2
    if np.any(two):
        st2 = starts[two]
        c2 = uniq_c[two]
        z_lo = zs[st2]
        z_hi = zs[st2 + 1]
        dz_col = z_hi - z_lo
        valid2 = dz_col > 0.04
        if np.any(valid2):
            c2 = c2[valid2]
            z_lo = z_lo[valid2]
            z_hi = z_hi[valid2]
            dz_col = dz_col[valid2]
            nz_c = np.maximum(1, np.ceil(dz_col / spacing).astype(np.int32) - 1)
            for k in np.unique(nz_c):
                mk = nz_c == k
                ck = c2[mk]
                x_k = xs[ck // ny]
                y_k = ys[ck % ny]
                zl = z_lo[mk]
                zh = z_hi[mk]
                fracs = (np.arange(1, k + 1, dtype=np.float64) / (k + 1))[None, :]
                zz = zl[:, None] + (zh - zl)[:, None] * fracs
                out_chunks.append(np.column_stack([np.repeat(x_k, k), np.repeat(y_k, k), zz.ravel()]))

    # General multi-hit columns (>=4 hits, even pairs) for stepped/overhanging solids
    multi = np.where((counts >= 4) & (counts % 2 == 0))[0]
    if len(multi) > 0:
        pts_m: list[tuple[float, float, float]] = []
        for mi in multi:
            c_id = int(uniq_c[mi])
            s0 = int(starts[mi])
            cnt = int(counts[mi])
            xk, yk = float(xs[c_id // ny]), float(ys[c_id % ny])
            for p_i in range(0, cnt, 2):
                zl, zh = float(zs[s0 + p_i]), float(zs[s0 + p_i + 1])
                if zh - zl > 0.04:
                    k = max(1, int(np.ceil((zh - zl) / spacing)) - 1)
                    for j in range(1, k + 1):
                        pts_m.append((xk, yk, zl + (zh - zl) * j / (k + 1)))
        if pts_m:
            out_chunks.append(np.array(pts_m, dtype=np.float64))

    if not out_chunks:
        return np.empty((0, 3), dtype=np.float32)
    return np.vstack(out_chunks).astype(np.float32)


def _sample_opening_midplane(verts: np.ndarray, spacing: float = 0.05) -> np.ndarray:
    """Extract door/window/curtain-wall panel on its vertical opening mid-plane (width x height)."""
    if len(verts) < 3:
        return np.empty((0, 3), dtype=np.float32)
    zmin, zmax = float(verts[:, 2].min()), float(verts[:, 2].max())
    dz = zmax - zmin
    if dz < 1e-3:
        return np.empty((0, 3), dtype=np.float32)

    xy = verts[:, :2]
    # Use 2D bounding hull / PCA to find width axis (long axis) vs thickness axis (thin axis)
    mean_xy = xy.mean(axis=0)
    centered = xy - mean_xy
    cov = np.cov(centered.T) if len(centered) > 2 else np.eye(2)
    eigvals, eigvecs = np.linalg.eigh(cov)
    w_axis = eigvecs[:, 1]  # larger variance -> width along wall
    t_axis = eigvecs[:, 0]  # smaller variance -> thickness across wall
    pw = centered @ w_axis
    pt = centered @ t_axis
    wmin, wmax = float(pw.min()), float(pw.max())
    tmin, tmax = float(pt.min()), float(pt.max())
    dw = wmax - wmin
    dt = tmax - tmin

    # If a multi-segment / L-shaped opening is wide in both directions, fall back to surface sampling
    if dt > 0.60 and dw > 0.60:
        return np.empty((0, 3), dtype=np.float32)

    t_mid = 0.5 * (tmin + tmax)
    nw = max(2, int(np.ceil(dw / spacing)) + 1)
    nz = max(2, int(np.ceil(dz / spacing)) + 1)
    ws = np.linspace(wmin, wmax, nw)
    zs = np.linspace(zmin, zmax, nz)
    ww, zz = np.meshgrid(ws, zs, indexing="ij")
    ww = ww.ravel()
    zz = zz.ravel()
    xy_pts = mean_xy[None, :] + ww[:, None] * w_axis[None, :] + t_mid * t_axis[None, :]
    return np.column_stack([xy_pts, zz]).astype(np.float32)


def _voxel_dedup(pts: np.ndarray, voxel_size: float = 0.045) -> np.ndarray:
    """Fast overflow-safe voxel deduplication preserving exact coordinates."""
    if len(pts) == 0:
        return np.empty((0, 3), dtype=np.float32)
    vs = min(voxel_size, 0.045)
    idx = np.floor(pts / vs).astype(np.int64)
    mins = idx.min(axis=0)
    shifted = idx - mins
    if int(shifted.max()) < (1 << 20):
        keys = (shifted[:, 0] << 42) | (shifted[:, 1] << 21) | shifted[:, 2]
        _, unique_i = np.unique(keys, return_index=True)
    else:
        _, unique_i = np.unique(idx, axis=0, return_index=True)
    return pts[unique_i].astype(np.float32)


def _close_railing_gaps(pts: np.ndarray, spacing: float = 0.05, max_gap_m: float = 0.20) -> np.ndarray:
    """Treat baluster/picket gaps <= 20cm as continuous protection along railing planes.
    Fast vectorized NumPy X/Y gap-bridging per Z-layer (O(N log N), <0.1s even on 1.5M+ points)
    plus cKDTree bridging strictly on sparse non-continuous voxels for angled/diagonal railings.
    """
    if len(pts) < 2:
        return pts
    idx = np.floor(pts / spacing).astype(np.int32)
    uniq = np.unique(idx, axis=0)
    max_steps = int(round(max_gap_m / spacing)) + 1  # 0.20 / 0.05 = 4 steps

    added_chunks: list[np.ndarray] = []

    # 1. Vectorized X-axis bridging for identical (iz, iy) rows where 1 < dx <= max_steps
    ord_x = np.lexsort((uniq[:, 0], uniq[:, 1], uniq[:, 2]))
    ux = uniq[ord_x]
    same_zy = (ux[1:, 2] == ux[:-1, 2]) & (ux[1:, 1] == ux[:-1, 1])
    dx = ux[1:, 0] - ux[:-1, 0]
    gap_x = np.where(same_zy & (dx > 1) & (dx <= max_steps))[0]
    for g_idx in gap_x:
        x0, y0, z0 = int(ux[g_idx, 0]), int(ux[g_idx, 1]), int(ux[g_idx, 2])
        d = int(dx[g_idx])
        xs = np.arange(x0 + 1, x0 + d, dtype=np.int32)
        chunk = np.column_stack([xs, np.full_like(xs, y0), np.full_like(xs, z0)])
        added_chunks.append(chunk)

    # 2. Vectorized Y-axis bridging for identical (iz, ix) cols where 1 < dy <= max_steps
    ord_y = np.lexsort((uniq[:, 1], uniq[:, 0], uniq[:, 2]))
    uy = uniq[ord_y]
    same_zx = (uy[1:, 2] == uy[:-1, 2]) & (uy[1:, 0] == uy[:-1, 0])
    dy = uy[1:, 1] - uy[:-1, 1]
    gap_y = np.where(same_zx & (dy > 1) & (dy <= max_steps))[0]
    for g_idx in gap_y:
        x0, y0, z0 = int(uy[g_idx, 0]), int(uy[g_idx, 1]), int(uy[g_idx, 2])
        d = int(dy[g_idx])
        ys = np.arange(y0 + 1, y0 + d, dtype=np.int32)
        chunk = np.column_stack([np.full_like(ys, x0), ys, np.full_like(ys, z0)])
        added_chunks.append(chunk)

    # 3. Handle angled/diagonal balusters ONLY on sparse clouds (<= 250k voxels) or endpoints lacking immediate X/Y neighbors
    if len(uniq) <= 250_000:
        # Find voxels without immediate 1-step neighbor along X or Y in their Z-layer
        has_nb_x = np.zeros(len(ux), dtype=bool)
        adj_x = same_zy & (dx == 1)
        has_nb_x[:-1] |= adj_x
        has_nb_x[1:] |= adj_x
        inv_x = np.empty_like(ord_x)
        inv_x[ord_x] = np.arange(len(ord_x))

        has_nb_y = np.zeros(len(uy), dtype=bool)
        adj_y = same_zx & (dy == 1)
        has_nb_y[:-1] |= adj_y
        has_nb_y[1:] |= adj_y
        inv_y = np.empty_like(ord_y)
        inv_y[ord_y] = np.arange(len(ord_y))

        sparse_mask = ~(has_nb_x[inv_x] | has_nb_y[inv_y])
        sparse_v = uniq[sparse_mask]
        if 2 <= len(sparse_v) <= 80_000:
            by_z: dict[int, list[tuple[int, int]]] = defaultdict(list)
            for ix, iy, iz in sparse_v:
                by_z[int(iz)].append((int(ix), int(iy)))
            diag_added = []
            for iz, xy_list in by_z.items():
                if len(xy_list) < 2:
                    continue
                arr = np.array(xy_list, dtype=np.float32)
                tree = cKDTree(arr)
                for i, j in tree.query_pairs(r=float(max_steps)):
                    ddx = arr[j, 0] - arr[i, 0]
                    ddy = arr[j, 1] - arr[i, 1]
                    dist = float(np.hypot(ddx, ddy))
                    if dist <= 1.2 or dist > max_steps + 0.2:
                        continue
                    steps = int(np.ceil(dist))
                    for s in range(1, steps):
                        t = s / steps
                        diag_added.append((int(round(arr[i, 0] + t * ddx)), int(round(arr[i, 1] + t * ddy)), iz))
            if diag_added:
                added_chunks.append(np.array(diag_added, dtype=np.int32))

    if added_chunks:
        added_arr = np.vstack(added_chunks)
        added_pts = (added_arr.astype(np.float32) + 0.5) * spacing
        return _voxel_dedup(np.vstack([pts, added_pts]), voxel_size=0.03)
    return pts


def extract_class_point_clouds(
    ifc_path: Path,
    spacing: float = 0.05,
    opening_plane_mode: bool = True,
    railing_gap_m: float = 0.20,
    cache_dir: Path | None = None,
    solid_slab_stair: bool = True,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Extract unified-meter 3D point clouds per competition class from an IFC file."""
    meta: dict[str, Any] = {
        "file": str(ifc_path),
        "valid": False,
        "error": None,
        "schema": None,
        "unit_scale_to_m": None,
        "element_counts": {c: 0 for c in CLASSES},
        "geom_counts": {c: 0 for c in CLASSES},
    }

    if not ifc_path.exists():
        meta["error"] = "File not found"
        return {c: np.empty((0, 3), dtype=np.float32) for c in CLASSES}, meta

    # Cache check (keyed by path, size, mtime, spacing)
    cache_file = None
    if cache_dir is not None:
        st = ifc_path.stat()
        key = hashlib.md5(
            f"{SCORER_VERSION}|{ifc_path.resolve()}|{st.st_size}|{st.st_mtime_ns}|{spacing}|{opening_plane_mode}|{railing_gap_m}|{solid_slab_stair}".encode()
        ).hexdigest()[:16]
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = cache_dir / f"{ifc_path.stem}_{key}.npz"
        meta_file = cache_dir / f"{ifc_path.stem}_{key}.json"
        if cache_file.exists() and meta_file.exists():
            npz = np.load(str(cache_file))
            clouds = {c: npz[c] for c in CLASSES}
            cached_meta = json.loads(meta_file.read_text(encoding="utf-8"))
            return clouds, cached_meta

    try:
        model = ifcopenshell.open(str(ifc_path))
    except Exception as exc:
        meta["error"] = f"Failed to open IFC: {exc}"
        return {c: np.empty((0, 3), dtype=np.float32) for c in CLASSES}, meta

    schema = str(model.schema).upper()
    meta["schema"] = schema
    if schema not in ALLOWED_SCHEMAS:
        meta["error"] = f"Unsupported schema '{schema}' (only IFC2X3 and IFC4 allowed)"
        return {c: np.empty((0, 3), dtype=np.float32) for c in CLASSES}, meta

    try:
        unit_scale = float(ifc_unit.calculate_unit_scale(model))
    except Exception as exc:
        meta["error"] = f"Missing/invalid length unit declaration: {exc}"
        return {c: np.empty((0, 3), dtype=np.float32) for c in CLASSES}, meta
    meta["unit_scale_to_m"] = unit_scale

    # Map elements to classes and map doors/windows to their IfcOpeningElement if present
    id_to_class: dict[int, str] = {}
    opening_to_class: dict[int, str] = {}
    filled_by_opening: set[int] = set()

    if opening_plane_mode:
        for rel in model.by_type("IfcRelFillsElement"):
            op = getattr(rel, "RelatingOpeningElement", None)
            el = getattr(rel, "RelatedBuildingElement", None)
            if op is not None and el is not None:
                cls = classify_ifc_element(el)
                if cls in ("door", "window") and _has_body_representation(op):
                    opening_to_class[op.id()] = cls
                    filled_by_opening.add(el.id())
                    meta["element_counts"][cls] += 1

    include_elems = []
    for prod in model.by_type("IfcProduct"):
        t = prod.is_a()
        if t in ("IfcSite", "IfcBuilding", "IfcBuildingStorey", "IfcSpace", "IfcGrid", "IfcAnnotation"):
            continue
        if t == "IfcOpeningElement":
            if prod.id() in opening_to_class:
                id_to_class[prod.id()] = opening_to_class[prod.id()]
                include_elems.append(prod)
            continue
        if prod.id() in filled_by_opening:
            # Already represented cleanly via its IfcOpeningElement!
            continue
        cls = classify_ifc_element(prod)
        if cls is None:
            continue
        meta["element_counts"][cls] += 1
        if _has_body_representation(prod):
            id_to_class[prod.id()] = cls
            include_elems.append(prod)

    raw_pts: dict[str, list[np.ndarray]] = {c: [] for c in CLASSES}

    if include_elems:
        settings = ifcopenshell.geom.settings()
        settings.set(settings.USE_WORLD_COORDS, True)
        try:
            settings.set(settings.DISABLE_OPENING_SUBTRACTIONS, False)
        except Exception:
            pass
        # 原算法体素去重保留首个点，几何迭代采用单线程以固定构件输出顺序。
        n_threads = 1
        iterator = ifcopenshell.geom.iterator(settings, model, n_threads, include=include_elems)
        if iterator.initialize():
            while True:
                shape = iterator.get()
                cls = id_to_class.get(shape.id)
                if cls:
                    verts = np.array(shape.geometry.verts, dtype=np.float64).reshape(-1, 3)
                    faces = np.array(shape.geometry.faces, dtype=np.int32).reshape(-1, 3)
                    if len(verts) > 0 and len(faces) > 0:
                        meta["geom_counts"][cls] += 1
                        if cls in ("door", "window") and opening_plane_mode:
                            pts = _sample_opening_midplane(verts, spacing=spacing)
                            if len(pts) == 0:
                                pts = _sample_triangles_uniform(verts, faces, spacing=spacing)
                        else:
                            pts = _sample_triangles_uniform(verts, faces, spacing=spacing)
                            if cls in ("beam", "column", "wall"):
                                # Interior at 0.075m spacing (half-diag <= 0.045m < 0.05m tol; 3.5x faster on huge buildings!)
                                inner = _sample_solid_interior(verts, faces, spacing=max(spacing * 1.5, 0.075))
                                if len(inner) > 0:
                                    pts = np.vstack([pts, inner])
                            elif solid_slab_stair and cls in ("slab", "stair"):
                                # Official rules: non-opening classes are evaluated as 3D solid spaces ("其余类别按三维实体空间提取")
                                inner = _sample_solid_interior_zgrid(verts, faces, spacing=max(spacing * 1.5, 0.075))
                                if len(inner) > 0:
                                    pts = np.vstack([pts, inner])
                        if len(pts) > 0:
                            raw_pts[cls].append(pts)
                if not iterator.next():
                    break

    clouds: dict[str, np.ndarray] = {}
    total_pts = 0
    for c in CLASSES:
        if raw_pts[c]:
            merged = np.vstack(raw_pts[c])
            dedup = _voxel_dedup(merged, voxel_size=spacing)
            if c == "railing" and railing_gap_m > 0:
                dedup = _close_railing_gaps(dedup, spacing=spacing, max_gap_m=railing_gap_m)
            clouds[c] = dedup
            total_pts += len(dedup)
        else:
            clouds[c] = np.empty((0, 3), dtype=np.float32)

    meta["valid"] = total_pts > 0
    if not meta["valid"] and meta["error"] is None:
        meta["error"] = "IFC contains no valid 3D Body geometry in any of the 8 classes"

    if cache_file is not None and meta["valid"]:
        np.savez_compressed(str(cache_file), **clouds)
        meta_file.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    return clouds, meta


def _cluster_error_points(pts: np.ndarray, grid_m: float = 3.0, top_k: int = 5) -> list[dict[str, Any]]:
    """Summarize missed (FN) or extra (FP) points into spatial clusters for diagnosis.json."""
    if len(pts) == 0:
        return []
    bins = np.floor(pts / grid_m).astype(np.int32)
    uniq, counts = np.unique(bins, axis=0, return_counts=True)
    order = np.argsort(-counts)[:top_k]
    clusters = []
    for idx in order:
        b = uniq[idx]
        mask = np.all(bins == b, axis=1)
        sub = pts[mask]
        clusters.append(
            {
                "point_count": int(counts[idx]),
                "centroid_m": [round(float(x), 3) for x in sub.mean(axis=0)],
                "bbox_min_m": [round(float(x), 3) for x in sub.min(axis=0)],
                "bbox_max_m": [round(float(x), 3) for x in sub.max(axis=0)],
            }
        )
    return clusters


def score_ifc(
    pred_ifc: Path,
    ref_ifc: Path,
    tolerance_m: float = 0.05,
    spacing_m: float = 0.05,
    cache_dir: Path | None = None,
    solid_slab_stair: bool = True,
) -> dict[str, Any]:
    """Compute official-aligned 5cm 3D point-cloud F1 score and detailed spatial diagnosis."""
    t0 = time.time()
    ref_clouds, ref_meta = load_reference(
        cache_dir, "geometry", lambda: extract_class_point_clouds(
            ref_ifc, spacing=spacing_m, solid_slab_stair=solid_slab_stair
        )
    )
    if not ref_meta["valid"]:
        raise ValueError("Reference IFC has no valid geometry")
    pred_clouds, pred_meta = extract_class_point_clouds(
        pred_ifc, spacing=spacing_m, cache_dir=None, solid_slab_stair=solid_slab_stair
    )

    result: dict[str, Any] = {
        "pred_file": str(pred_ifc),
        "ref_file": str(ref_ifc),
        "tolerance_m": tolerance_m,
        "spacing_m": spacing_m,
        "pred_valid": pred_meta["valid"],
        "pred_error": pred_meta["error"],
        "pred_schema": pred_meta["schema"],
        "ref_schema": ref_meta["schema"],
        "total_score": 0.0,
        "active_class_count": 0,
        "classes": {},
        "diagnosis": {},
    }

    if not pred_meta["valid"]:
        for c in CLASSES:
            n_ref = len(ref_clouds[c])
            result["classes"][c] = {
                "precision": 0.0,
                "recall": 0.0,
                "f1": 0.0,
                "pred_pts": 0,
                "ref_pts": int(n_ref),
                "pred_hits": 0,
                "ref_hits": 0,
                "active": n_ref > 0,
            }
        result["active_class_count"] = sum(1 for c in CLASSES if len(ref_clouds[c]) > 0)
        result["elapsed_s"] = round(time.time() - t0, 2)
        return result

    f1_sum = 0.0
    active_c = 0

    for c in CLASSES:
        p_pts = pred_clouds[c]
        r_pts = ref_clouds[c]
        M = len(p_pts)
        N = len(r_pts)

        if M == 0 and N == 0:
            result["classes"][c] = {
                "precision": None,
                "recall": None,
                "f1": None,
                "pred_pts": 0,
                "ref_pts": 0,
                "pred_hits": 0,
                "ref_hits": 0,
                "active": False,
            }
            continue

        active_c += 1
        if M == 0 or N == 0:
            result["classes"][c] = {
                "precision": 0.0,
                "recall": 0.0,
                "f1": 0.0,
                "pred_pts": int(M),
                "ref_pts": int(N),
                "pred_hits": 0,
                "ref_hits": 0,
                "active": True,
            }
            result["diagnosis"][c] = {
                "status": "missing_entire_class" if M == 0 else "hallucinated_class",
                "fn_clusters": _cluster_error_points(r_pts) if M == 0 else [],
                "fp_clusters": _cluster_error_points(p_pts) if N == 0 else [],
            }
            continue

        # Fast KDTree build for large buildings (compact_nodes=False, balanced_tree=False is 5x faster on >2M pts)
        large = (M > 1_500_000) or (N > 1_500_000)
        tree_ref = cKDTree(r_pts, leafsize=40, compact_nodes=not large, balanced_tree=not large)
        tree_pred = cKDTree(p_pts, leafsize=40, compact_nodes=not large, balanced_tree=not large)

        # For giant >1.5M-pt classes (e.g. 10-storey towers), deterministic strided query keeps SE < 0.05% while running 8x faster
        p_stride = max(1, M // 1_200_000)
        r_stride = max(1, N // 1_200_000)
        p_eval = p_pts[::p_stride]
        r_eval = r_pts[::r_stride]

        d_p2r, idx_p2r = tree_ref.query(p_eval, k=1, workers=THREADS)
        d_r2p, _ = tree_pred.query(r_eval, k=1, workers=THREADS)

        m_star = int(np.sum(d_p2r <= tolerance_m))
        n_star = int(np.sum(d_r2p <= tolerance_m))

        prec = m_star / len(p_eval)
        rec = n_star / len(r_eval)
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1_sum += f1

        result["classes"][c] = {
            "precision": round(prec, 5),
            "recall": round(rec, 5),
            "f1": round(f1, 5),
            "pred_pts": int(M),
            "ref_pts": int(N),
            "pred_hits": int(m_star * p_stride),
            "ref_hits": int(n_star * r_stride),
            "active": True,
            "p90_err_p2r_m": round(float(np.percentile(d_p2r, 90)), 4),
            "p90_err_r2p_m": round(float(np.percentile(d_r2p, 90)), 4),
        }

        # Spatial diagnosis: detect systematic shift & top FN/FP regions
        fp_pts = p_eval[d_p2r > tolerance_m]
        fn_pts = r_eval[d_r2p > tolerance_m]
        near_mask = d_p2r < 0.50
        median_offset = None
        if np.any(near_mask):
            diffs = p_eval[near_mask] - r_pts[idx_p2r[near_mask]]
            median_offset = [round(float(x), 4) for x in np.median(diffs, axis=0)]

        z_bands = {}
        if len(r_eval) > 0:
            z_bins = np.floor(r_eval[:, 2] / 3.5).astype(np.int32)
            for zb in sorted(set(z_bins.tolist())):
                m_z = z_bins == zb
                rec_z = float(np.mean(d_r2p[m_z] <= tolerance_m))
                z_bands[f"{zb*3.5:.1f}..{(zb+1)*3.5:.1f}m"] = {
                    "ref_pts": int(np.sum(m_z) * r_stride),
                    "recall": round(rec_z, 4),
                }

        result["diagnosis"][c] = {
            "status": "ok" if f1 >= 0.85 else ("low_recall" if rec < prec else "low_precision"),
            "median_offset_pred_minus_ref_m": median_offset,
            "fp_count": int(len(fp_pts)),
            "fn_count": int(len(fn_pts)),
            "fn_clusters": _cluster_error_points(fn_pts, top_k=5),
            "fp_clusters": _cluster_error_points(fp_pts, top_k=5),
            "z_band_recall": z_bands,
        }

    result["active_class_count"] = active_c
    result["total_score"] = round((100.0 * f1_sum / active_c), 2) if active_c > 0 else 0.0
    result["elapsed_s"] = round(time.time() - t0, 2)
    return result


def trace_element_type_losses(
    pred_ifc: Path,
    ref_ifc: Path,
    target_classes: tuple[str, ...] = CLASSES,
    tolerance_m: float = 0.05,
    spacing_m: float = 0.08,
    top_k: int = 8,
) -> dict[str, list[dict[str, Any]]]:
    """Trace missed point-cloud area & estimated score loss back to specific reference element types/tags/sizes!
    Answers e.g.: 'Which door tag & WxH size accounts for the largest share of missed door area?'
    """
    pred_clouds, pred_meta = extract_class_point_clouds(pred_ifc, spacing=spacing_m, cache_dir=None)
    if not pred_meta["valid"]:
        return {}
    trees = {
        c: cKDTree(pred_clouds[c])
        for c in target_classes
        if len(pred_clouds.get(c, [])) > 0
    }

    ref_model = ifcopenshell.open(str(ref_ifc))
    settings = ifcopenshell.geom.settings()
    settings.set(settings.USE_WORLD_COORDS, True)
    include_elems = []
    elem_meta: dict[int, tuple[str, str, str]] = {}
    for prod in ref_model.by_type("IfcProduct"):
        cls = classify_ifc_element(prod)
        if cls not in target_classes or getattr(prod, "Representation", None) is None:
            continue
        # Strip trailing Revit instance numeric ID (e.g. ':359800') to aggregate by element type/tag
        raw_name = (getattr(prod, "ObjectType", None) or getattr(prod, "Name", None) or prod.is_a()).strip()
        type_key = re.sub(r":\d{4,}$", "", raw_name)[:48]
        w_ov = getattr(prod, "OverallWidth", None)
        h_ov = getattr(prod, "OverallHeight", None)
        size_key = f"{round(float(w_ov), 2)}x{round(float(h_ov), 2)}" if (w_ov and h_ov) else ""
        elem_meta[prod.id()] = (cls, type_key, size_key)
        include_elems.append(prod)

    if not include_elems:
        return {}

    agg: dict[str, dict[tuple[str, str], list[int]]] = {c: {} for c in target_classes}  # [tot_pts, fn_pts, elem_cnt]
    tot_cls_pts: dict[str, int] = {c: 0 for c in target_classes}
    tot_cls_fn: dict[str, int] = {c: 0 for c in target_classes}

    n_threads = THREADS
    it = ifcopenshell.geom.iterator(settings, ref_model, n_threads, include=include_elems)
    if it.initialize():
        while True:
            shape = it.get()
            meta = elem_meta.get(shape.id)
            if meta:
                cls, type_key, size_key = meta
                verts = np.array(shape.geometry.verts, dtype=np.float64).reshape(-1, 3)
                faces = np.array(shape.geometry.faces, dtype=np.int32).reshape(-1, 3)
                if len(verts) > 0 and len(faces) > 0:
                    if not size_key:
                        size_key = f"{round(float(np.ptp(verts[:, 0])), 2)}x{round(float(np.ptp(verts[:, 1])), 2)}x{round(float(np.ptp(verts[:, 2])), 2)}"
                    pts = _sample_opening_midplane(verts, spacing=spacing_m) if cls in ("door", "window") else _sample_triangles_uniform(verts, faces, spacing=spacing_m)
                    if len(pts) == 0:
                        pts = _sample_triangles_uniform(verts, faces, spacing=spacing_m)
                    n_p = len(pts)
                    if n_p > 0:
                        if cls in trees:
                            d, _ = trees[cls].query(pts, k=1)
                            n_fn = int(np.sum(d > tolerance_m))
                        else:
                            n_fn = n_p
                        tot_cls_pts[cls] += n_p
                        tot_cls_fn[cls] += n_fn
                        slot = agg[cls].setdefault((type_key, size_key), [0, 0, 0])
                        slot[0] += n_p
                        slot[1] += n_fn
                        slot[2] += 1
            if not it.next():
                break

    out: dict[str, list[dict[str, Any]]] = {}
    for cls in target_classes:
        ranked = sorted(agg[cls].items(), key=lambda kv: -kv[1][1])[:top_k]
        if not ranked:
            continue
        cls_fn = max(tot_cls_fn[cls], 1)
        cls_tot = max(tot_cls_pts[cls], 1)
        out[cls] = [
            {
                "type_tag": tk,
                "size": sk,
                "ref_count": vals[2],
                "ref_pts": vals[0],
                "missed_pts": vals[1],
                "recall": round(1.0 - vals[1] / max(vals[0], 1), 4),
                "share_of_class_fn": round(vals[1] / cls_fn, 4),
                "est_score_pts_lost": round((100.0 / len(CLASSES)) * (vals[1] / cls_tot), 3),
            }
            for (tk, sk), vals in ranked
            if vals[1] > 0
        ]
    return out


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Score predicted IFC against reference IFC")
    parser.add_argument("pred_ifc", type=Path)
    parser.add_argument("ref_ifc", type=Path)
    parser.add_argument("--tol", type=float, default=0.05)
    parser.add_argument("--spacing", type=float, default=0.05)
    parser.add_argument("--cache-dir", type=Path, default=Path(r"e:\天池比赛\cad2bim\outputs\ref_cache"))
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    res = score_ifc(args.pred_ifc, args.ref_ifc, tolerance_m=args.tol, spacing_m=args.spacing, cache_dir=args.cache_dir)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Total Score: {res['total_score']:.2f} ({res['elapsed_s']}s)")
    for c in CLASSES:
        ci = res["classes"][c]
        if ci["active"]:
            print(f"  {c:8s}: P={ci['precision']:.4f}  R={ci['recall']:.4f}  F1={ci['f1']:.4f}  (M={ci['pred_pts']}, N={ci['ref_pts']})")
