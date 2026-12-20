"""Independent 8-category 3D spatial point-set evaluator matching Tianchi 532538 rules.

STRICT SEPARATION: This module is evaluation-only. reference.ifc MUST NEVER be read
by any recognition, parsing, or modeling module.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import ifcopenshell
import ifcopenshell.geom
import ifcopenshell.util.unit
import numpy as np
from scipy.spatial import cKDTree
from ..cache import THREADS, load_reference
from shapely.geometry import MultiPoint

CATEGORIES: Tuple[str, ...] = (
    "beam",
    "slab",
    "column",
    "wall",
    "door",
    "window",
    "stair",
    "railing",
)

SOLID_CATEGORIES = {"beam", "slab", "column", "wall", "stair", "railing"}
OPENING_CATEGORIES = {"door", "window"}

PRIMARY_CLASSES = {
    "IfcBeam": "beam",
    "IfcFooting": "slab",
    "IfcRoof": "slab",
    "IfcColumn": "column",
    "IfcWall": "wall",
    "IfcWallStandardCase": "wall",
    "IfcDoor": "door",
    "IfcWindow": "window",
    "IfcCurtainWall": "window",
    "IfcStair": "stair",
    "IfcStairFlight": "stair",
    "IfcRailing": "railing",
}

CHILD_GEOM_CLASSES = {
    "IfcMember",
    "IfcPlate",
    "IfcBuildingElementPart",
    "IfcDiscreteAccessory",
}


def validate_ifc_header(model: ifcopenshell.file) -> Tuple[bool, List[str]]:
    """Verify official IFC version, project, and explicit SI length unit."""
    issues: List[str] = []
    if model.schema_identifier not in ("IFC2X3", "IFC4"):
        issues.append(f"Unsupported IFC schema: {model.schema_identifier}")
    if len(model.by_type("IfcProject")) != 1:
        issues.append(f"Expected 1 IfcProject, got {len(model.by_type('IfcProject'))}")
    length_unit = ifcopenshell.util.unit.get_project_unit(model, "LENGTHUNIT")
    if (
        not length_unit
        or length_unit.is_a() != "IfcSIUnit"
        or length_unit.Name != "METRE"
        or length_unit.Prefix not in ("MILLI", None)
    ):
        issues.append(f"Missing/invalid SI length unit (m or mm): {length_unit}")
    return len(issues) == 0, issues


def _has_body_representation(elem) -> bool:
    rep = getattr(elem, "Representation", None)
    if not rep or not getattr(rep, "Representations", None):
        return False
    for r in rep.Representations:
        ident = (getattr(r, "RepresentationIdentifier", None) or "").strip().lower()
        if ident == "body":
            return True
    return False


def _build_parent_map(model: ifcopenshell.file) -> Dict[int, object]:
    parents: Dict[int, object] = {}
    for rel_type in ("IfcRelAggregates", "IfcRelNests"):
        try:
            rels = model.by_type(rel_type)
        except RuntimeError:
            rels = []
        for rel in rels:
            parent = getattr(rel, "RelatingObject", None)
            if parent is None:
                continue
            for child in getattr(rel, "RelatedObjects", ()) or ():
                parents[child.id()] = parent
    return parents


def _classify_element(elem, parents: Dict[int, object]) -> Optional[str]:
    """Classify an IFC element into one of the 8 competition categories using IFC inheritance.

    Handles both base classes (e.g. IfcBeam, IfcWall, IfcSlab, IfcDoor, IfcWindow) and
    StandardCase/ElementedCase subclasses. Stair landings (IfcSlab[LANDING] or aggregated
    under IfcStair) take priority over general slabs.
    """
    if elem.is_a("IfcSlab"):
        if (getattr(elem, "PredefinedType", None) or "").upper() == "LANDING":
            return "stair"
        cur = parents.get(elem.id())
        while cur is not None:
            if cur.is_a("IfcStair"):
                return "stair"
            cur = parents.get(cur.id())
        return "slab"
    if elem.is_a("IfcBeam"):
        return "beam"
    if elem.is_a("IfcFooting") or elem.is_a("IfcRoof"):
        return "slab"
    if elem.is_a("IfcColumn"):
        return "column"
    if elem.is_a("IfcWall"):
        return "wall"
    if elem.is_a("IfcDoor"):
        return "door"
    if elem.is_a("IfcWindow") or elem.is_a("IfcCurtainWall"):
        return "window"
    if elem.is_a("IfcStair") or elem.is_a("IfcStairFlight"):
        return "stair"
    if elem.is_a("IfcRailing"):
        return "railing"
    if any(elem.is_a(c) for c in CHILD_GEOM_CLASSES):
        cur = parents.get(elem.id())
        while cur is not None:
            cat = _classify_element(cur, parents)
            if cat is not None:
                return cat
            cur = parents.get(cur.id())
    return None


def _sample_triangles_surface(verts: np.ndarray, faces: np.ndarray, spacing: float) -> np.ndarray:
    """Fast vectorized area-aware deterministic sampling across triangle surfaces + edges."""
    if len(faces) == 0 or len(verts) == 0:
        return np.empty((0, 3), dtype=np.float32)
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    e1 = v1 - v0
    e2 = v2 - v0
    e3 = v2 - v1
    l1 = np.linalg.norm(e1, axis=1)
    l2 = np.linalg.norm(e2, axis=1)
    l3 = np.linalg.norm(e3, axis=1)
    max_edge = np.maximum(l1, np.maximum(l2, l3))
    areas = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
    # Area-aware subdivision avoids 10,000+ wasted points on long skinny sliver triangles!
    n_edge = np.ceil(max_edge / spacing)
    n_area = np.ceil(np.sqrt(2.0 * np.maximum(areas, 1e-12)) / spacing) + 2.0
    ns = np.maximum(1, np.minimum(n_edge, n_area).astype(np.int32))

    out: List[np.ndarray] = [verts.astype(np.float32)]
    v0_f = v0.astype(np.float32)
    e1_f = e1.astype(np.float32)
    e2_f = e2.astype(np.float32)
    for n in np.unique(ns):
        if n <= 1:
            continue
        n_eff = int(min(n, 80))
        idx = np.nonzero(ns == n)[0]
        iu_all = np.repeat(np.arange(n_eff + 1, dtype=np.float32), np.arange(n_eff + 1, 0, -1))
        iv_all = np.concatenate([np.arange(n_eff + 1 - k, dtype=np.float32) for k in range(n_eff + 1)])
        inv_n = np.float32(1.0 / n_eff)
        u_arr = (iu_all * inv_n)[None, :, None]
        v_arr = (iv_all * inv_n)[None, :, None]
        chunk = max(1, 150000 // max(1, len(iu_all)))
        for start in range(0, len(idx), chunk):
            sl = idx[start : start + chunk]
            pts = v0_f[sl, None, :] + u_arr * e1_f[sl, None, :] + v_arr * e2_f[sl, None, :]
            out.append(pts.reshape(-1, 3))
    # Also ensure long skinny triangle edges are sampled at spacing along the 3 edges
    long_mask = n_edge > np.maximum(ns, 1)
    if np.any(long_mask):
        lidx = np.nonzero(long_mask)[0]
        for va, vb, ll in [(v0_f, v1.astype(np.float32), l1), (v0_f, v2.astype(np.float32), l2), (v1.astype(np.float32), v2.astype(np.float32), l3)]:
            sub_idx = lidx[ll[lidx] > spacing * 1.5]
            if len(sub_idx) == 0:
                continue
            ne = np.minimum(120, np.ceil(ll[sub_idx] / spacing).astype(np.int32))
            for k in np.unique(ne):
                s2 = sub_idx[ne == k]
                ts = np.linspace(0.0, 1.0, int(k) + 1, dtype=np.float32)[None, :, None]
                pts = va[s2, None, :] + ts * (vb[s2, None, :] - va[s2, None, :])
                out.append(pts.reshape(-1, 3))
    return np.vstack(out)


def _try_fast_vertical_prism(verts: np.ndarray, faces: np.ndarray, spacing: float) -> Optional[np.ndarray]:
    """Fast vectorized voxelization for ANY vertical extrusion (2 distinct Z levels: z_bot, z_top).

    Handles axis-aligned boxes, rotated walls/beams, L/T columns, and multi-hole floor slabs 20x faster!
    """
    z_min = float(verts[:, 2].min())
    z_max = float(verts[:, 2].max())
    if z_max - z_min < 1e-4:
        return None
    on_bot = np.abs(verts[:, 2] - z_min) < 1e-3
    on_top = np.abs(verts[:, 2] - z_max) < 1e-3
    if not np.all(on_bot | on_top):
        return None

    # Find top-face triangles (all 3 vertices at z_max)
    f_top_mask = on_top[faces[:, 0]] & on_top[faces[:, 1]] & on_top[faces[:, 2]]
    top_faces = faces[f_top_mask]
    if len(top_faces) == 0:
        return None

    lo_xy = verts[:, :2].min(axis=0)
    hi_xy = verts[:, :2].max(axis=0)
    ix0 = int(math.ceil((lo_xy[0] - 1e-5) / spacing))
    ix1 = int(math.floor((hi_xy[0] + 1e-5) / spacing))
    iy0 = int(math.ceil((lo_xy[1] - 1e-5) / spacing))
    iy1 = int(math.floor((hi_xy[1] + 1e-5) / spacing))
    iz0 = int(math.ceil((z_min - 1e-5) / spacing))
    iz1 = int(math.floor((z_max + 1e-5) / spacing))
    if ix1 < ix0 or iy1 < iy0 or iz1 < iz0:
        return np.empty((0, 3), dtype=np.float32)

    nx, ny, nz = ix1 - ix0 + 1, iy1 - iy0 + 1, iz1 - iz0 + 1
    eff_spacing = spacing
    while nx * ny > 2500000 or nx * ny * nz > 12000000:
        eff_spacing *= 1.5
        ix0 = int(math.ceil((lo_xy[0] - 1e-5) / eff_spacing))
        ix1 = int(math.floor((hi_xy[0] + 1e-5) / eff_spacing))
        iy0 = int(math.ceil((lo_xy[1] - 1e-5) / eff_spacing))
        iy1 = int(math.floor((hi_xy[1] + 1e-5) / eff_spacing))
        iz0 = int(math.ceil((z_min - 1e-5) / eff_spacing))
        iz1 = int(math.floor((z_max + 1e-5) / eff_spacing))
        nx, ny, nz = max(0, ix1 - ix0 + 1), max(0, iy1 - iy0 + 1), max(0, iz1 - iz0 + 1)
    if nx <= 0 or ny <= 0 or nz <= 0:
        return np.empty((0, 3), dtype=np.float32)

    xs = np.arange(ix0, ix1 + 1, dtype=np.float64) * eff_spacing
    ys = np.arange(iy0, iy1 + 1, dtype=np.float64) * eff_spacing
    mask_2d = np.zeros((nx, ny), dtype=bool)

    v0 = verts[top_faces[:, 0]]
    v1 = verts[top_faces[:, 1]]
    v2 = verts[top_faces[:, 2]]
    x0, y0 = v0[:, 0], v0[:, 1]
    x1, y1 = v1[:, 0], v1[:, 1]
    x2, y2 = v2[:, 0], v2[:, 1]
    det = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)

    for k in np.nonzero(np.abs(det) > 1e-10)[0]:
        tx0, ty0 = x0[k], y0[k]
        tx1, ty1 = x1[k], y1[k]
        tx2, ty2 = x2[k], y2[k]
        d = det[k]
        j0 = int(np.searchsorted(xs, min(tx0, tx1, tx2) - 1e-6, side="left"))
        j1 = int(np.searchsorted(xs, max(tx0, tx1, tx2) + 1e-6, side="right"))
        m0 = int(np.searchsorted(ys, min(ty0, ty1, ty2) - 1e-6, side="left"))
        m1 = int(np.searchsorted(ys, max(ty0, ty1, ty2) + 1e-6, side="right"))
        if j0 >= j1 or m0 >= m1:
            continue
        gx = xs[j0:j1][:, None]
        gy = ys[m0:m1][None, :]
        u = ((gx - tx0) * (ty2 - ty0) - (tx2 - tx0) * (gy - ty0)) / d
        v = ((tx1 - tx0) * (gy - ty0) - (gx - tx0) * (ty1 - ty0)) / d
        mask_2d[j0:j1, m0:m1] |= (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1.0 + 1e-6)

    ii, jj = np.nonzero(mask_2d)
    if len(ii) == 0:
        return np.empty((0, 3), dtype=np.float32)
    zs = np.arange(iz0, iz1 + 1, dtype=np.float32) * np.float32(eff_spacing)
    if len(ii) * len(zs) > 12000000:
        stride = int(math.ceil((len(ii) * len(zs)) / 12000000))
        ii = ii[::stride]
        jj = jj[::stride]
    x_hit = xs[ii].astype(np.float32)
    y_hit = ys[jj].astype(np.float32)
    pts = np.empty((len(ii) * len(zs), 3), dtype=np.float32)
    pts[:, 0] = np.repeat(x_hit, len(zs))
    pts[:, 1] = np.repeat(y_hit, len(zs))
    pts[:, 2] = np.tile(zs, len(ii))
    return pts


def _voxelize_closed_mesh(verts: np.ndarray, faces: np.ndarray, spacing: float) -> np.ndarray:
    """Fill interior 3D lattice points inside a closed mesh via fast vertical prism or XY-ray Z-parity."""
    if len(faces) == 0 or len(verts) == 0:
        return np.empty((0, 3), dtype=np.float32)
    fast = _try_fast_vertical_prism(verts, faces, spacing)
    if fast is not None:
        return fast

    lo = verts.min(axis=0)
    hi = verts.max(axis=0)
    span = hi - lo
    if np.any(span < 1e-5) or np.any(span > 400.0):
        return np.empty((0, 3), dtype=np.float32)
    ix0 = int(math.floor(lo[0] / spacing))
    ix1 = int(math.ceil(hi[0] / spacing))
    iy0 = int(math.floor(lo[1] / spacing))
    iy1 = int(math.ceil(hi[1] / spacing))
    iz0 = int(math.floor(lo[2] / spacing))
    iz1 = int(math.ceil(hi[2] / spacing))
    nx = ix1 - ix0 + 1
    ny = iy1 - iy0 + 1
    eff_spacing = spacing
    while nx * ny > 600000:
        eff_spacing *= 1.5
        ix0 = int(math.floor(lo[0] / eff_spacing))
        ix1 = int(math.ceil(hi[0] / eff_spacing))
        iy0 = int(math.floor(lo[1] / eff_spacing))
        iy1 = int(math.ceil(hi[1] / eff_spacing))
        iz0 = int(math.floor(lo[2] / eff_spacing))
        iz1 = int(math.ceil(hi[2] / eff_spacing))
        nx, ny = ix1 - ix0 + 1, iy1 - iy0 + 1
    if nx <= 0 or ny <= 0:
        return np.empty((0, 3), dtype=np.float32)

    eps_x = eff_spacing * 0.137
    eps_y = eff_spacing * 0.271
    xs = np.arange(ix0, ix1 + 1, dtype=np.float64) * eff_spacing + eps_x
    ys = np.arange(iy0, iy1 + 1, dtype=np.float64) * eff_spacing + eps_y

    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    x0, y0, z0 = v0[:, 0], v0[:, 1], v0[:, 2]
    x1, y1, z1 = v1[:, 0], v1[:, 1], v1[:, 2]
    x2, y2, z2 = v2[:, 0], v2[:, 1], v2[:, 2]
    det = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
    valid = np.abs(det) > 1e-10
    if not np.any(valid):
        return np.empty((0, 3), dtype=np.float32)

    hits: Dict[Tuple[int, int], List[float]] = defaultdict(list)
    for k in np.nonzero(valid)[0]:
        tx0, ty0, tz0 = x0[k], y0[k], z0[k]
        tx1, ty1, tz1 = x1[k], y1[k], z1[k]
        tx2, ty2, tz2 = x2[k], y2[k], z2[k]
        d = det[k]
        j0 = int(np.searchsorted(xs, min(tx0, tx1, tx2), side="left"))
        j1 = int(np.searchsorted(xs, max(tx0, tx1, tx2), side="right"))
        m0 = int(np.searchsorted(ys, min(ty0, ty1, ty2), side="left"))
        m1 = int(np.searchsorted(ys, max(ty0, ty1, ty2), side="right"))
        if j0 >= j1 or m0 >= m1:
            continue
        gx = xs[j0:j1][:, None]
        gy = ys[m0:m1][None, :]
        u = ((gx - tx0) * (ty2 - ty0) - (tx2 - tx0) * (gy - ty0)) / d
        v = ((tx1 - tx0) * (gy - ty0) - (gx - tx0) * (ty1 - ty0)) / d
        inside = (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0)
        if not np.any(inside):
            continue
        ii, jj = np.nonzero(inside)
        zs = tz0 + u[ii, jj] * (tz1 - tz0) + v[ii, jj] * (tz2 - tz0)
        for a, b, zv in zip(ii.tolist(), jj.tolist(), zs.tolist()):
            hits[(j0 + a, m0 + b)].append(zv)

    if not hits:
        return np.empty((0, 3), dtype=np.float32)
    z_grid = np.arange(iz0, iz1 + 1, dtype=np.float32) * np.float32(eff_spacing)
    pts_list: List[np.ndarray] = []
    for (ix, iy), zlist in hits.items():
        if len(zlist) < 2:
            continue
        zlist.sort()
        xv = np.float32((ix0 + ix) * eff_spacing)
        yv = np.float32((iy0 + iy) * eff_spacing)
        for p in range(0, len(zlist) - 1, 2):
            za, zb = zlist[p], zlist[p + 1]
            if zb - za < 1e-4:
                continue
            k0 = int(np.searchsorted(z_grid, za, side="left"))
            k1 = int(np.searchsorted(z_grid, zb, side="right"))
            if k1 > k0:
                zz = z_grid[k0:k1]
                arr = np.empty((len(zz), 3), dtype=np.float32)
                arr[:, 0] = xv
                arr[:, 1] = yv
                arr[:, 2] = zz
                pts_list.append(arr)
    if not pts_list:
        return np.empty((0, 3), dtype=np.float32)
    return np.vstack(pts_list)


def _extract_oriented_strip_2d(verts: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray, float, float, float]]:
    """Extract (p0_xy, p1_xy, thickness, z_min, z_max) of a thin wall or opening prism."""
    if len(verts) < 3:
        return None
    z_min = float(verts[:, 2].min())
    z_max = float(verts[:, 2].max())
    if z_max - z_min < 0.02:
        return None
    xy = np.unique(np.round(verts[:, :2], 5), axis=0)
    if len(xy) < 2:
        return None
    if len(xy) == 2:
        return xy[0].astype(np.float64), xy[1].astype(np.float64), 0.0, z_min, z_max
    rect = MultiPoint(xy).minimum_rotated_rectangle
    if rect.geom_type == "Polygon":
        coords = np.asarray(rect.exterior.coords[:4], dtype=np.float64)
        e0 = coords[1] - coords[0]
        e1 = coords[2] - coords[1]
        l0 = float(np.linalg.norm(e0))
        l1 = float(np.linalg.norm(e1))
        if l0 >= l1:
            p0 = 0.5 * (coords[0] + coords[3])
            p1 = 0.5 * (coords[1] + coords[2])
            thick = l1
        else:
            p0 = 0.5 * (coords[0] + coords[1])
            p1 = 0.5 * (coords[3] + coords[2])
            thick = l0
        return p0, p1, thick, z_min, z_max
    b = rect.bounds
    return np.array([b[0], b[1]], dtype=np.float64), np.array([b[2], b[3]], dtype=np.float64), 0.0, z_min, z_max


def _sample_opening_face(
    verts: np.ndarray,
    spacing: float,
    host_walls: Optional[List[Tuple[np.ndarray, np.ndarray, float, float, float]]] = None,
    has_fills_voids: bool = True,
) -> Tuple[np.ndarray, bool]:
    """Sample a door/window/curtain-wall opening on its wall-center mid-thickness face plane.

    When has_fills_voids is False (standalone door/window without IfcRelFillsElement), attempts
    to project the opening onto its adjacent co-linear host wall mid-plane if geometric evidence
    unambiguously places the opening inside/flush with that wall. Returns (points, projected_to_wall).
    """
    strip = _extract_oriented_strip_2d(verts)
    if strip is None:
        return np.empty((0, 3), dtype=np.float32), False
    p0, p1, op_thick, z_min, z_max = strip
    width = float(np.linalg.norm(p1 - p0))
    height = z_max - z_min
    projected = False

    if (not has_fills_voids) and host_walls and width >= 0.15:
        odir = (p1 - p0) / width
        onorm = np.array([-odir[1], odir[0]], dtype=np.float64)
        omid = 0.5 * (p0 + p1)
        best_shift: Optional[np.ndarray] = None
        best_abs_d = 1e9
        for wp0, wp1, w_thick, wz0, wz1 in host_walls:
            if w_thick < 0.06 or w_thick > 0.80:
                continue
            z_ov = min(z_max, wz1) - max(z_min, wz0)
            if z_ov < 0.45 * height:
                continue
            wlen = float(np.linalg.norm(wp1 - wp0))
            if wlen < 0.10:
                continue
            wdir = (wp1 - wp0) / wlen
            if abs(float(np.dot(odir, wdir))) < 0.985:  # within ~10 deg parallel
                continue
            # Check longitudinal proximity (either inside wall span or spanning a wall cutout gap <= 0.30 m from wall end)
            t0 = float(np.dot(p0 - wp0, wdir))
            t1 = float(np.dot(p1 - wp0, wdir))
            tmin, tmax = min(t0, t1), max(t0, t1)
            if tmax < -0.35 or tmin > wlen + 0.35:
                continue
            wnorm = np.array([-wdir[1], wdir[0]], dtype=np.float64)
            signed_d = float(np.dot(omid - wp0, wnorm))
            # Opening must physically lie inside or flush with host wall thickness
            max_offset = 0.5 * w_thick + 0.02
            if abs(signed_d) <= max_offset and abs(signed_d) < best_abs_d:
                best_abs_d = abs(signed_d)
                best_shift = -signed_d * wnorm
        if best_shift is not None:
            p0 = p0 + best_shift
            p1 = p1 + best_shift
            projected = True

    nu = max(2, int(math.ceil(width / spacing)) + 1)
    nv = max(2, int(math.ceil(height / spacing)) + 1)
    ts = np.linspace(0.0, 1.0, nu, dtype=np.float32)
    zs = np.linspace(z_min, z_max, nv, dtype=np.float32)
    p0f = p0.astype(np.float32)
    dpf = (p1 - p0).astype(np.float32)
    line_xy = p0f[None, :] + ts[:, None] * dpf[None, :]
    pts = np.empty((nu * nv, 3), dtype=np.float32)
    pts[:, 0] = np.repeat(line_xy[:, 0], nv)
    pts[:, 1] = np.repeat(line_xy[:, 1], nv)
    pts[:, 2] = np.tile(zs, nu)
    return pts, projected


def _bridge_railing_gaps(pts: np.ndarray, spacing: float, max_gap: float = 0.20) -> np.ndarray:
    """Bridge railing picket edge-to-edge clear gaps <= max_gap (default 0.20 m) along local directions.

    Uses exact unquantized 2D Euclidean distance per horizontal elevation slice with a Gabriel-graph
    emptiness check so:
      - Clear gaps <= max_gap (e.g. 0.199 m, 0.200 m) are bridged along the true local direction
        (including diagonal runs at any angle).
      - Clear gaps > max_gap (e.g. 0.201 m, 0.275 m) are NEVER bridged.
      - Corners do not get falsely shortcut across empty space when a corner picket lies between arms.
    """
    if len(pts) < 2:
        return pts.astype(np.float32)
    pts_f = np.asarray(pts, dtype=np.float64)
    z_bins = np.round(pts_f[:, 2] / spacing).astype(np.int64)
    extra: List[np.ndarray] = [pts_f.astype(np.float32)]
    min_bridge = spacing * 1.05
    max_bridge = float(max_gap) + 1e-6

    for zb in np.unique(z_bins):
        idx = np.nonzero(z_bins == zb)[0]
        if len(idx) < 2:
            continue
        sub = pts_f[idx]
        xy = sub[:, :2]
        # Deterministic ordering before pair lookup
        ord_sub = np.lexsort((xy[:, 1], xy[:, 0]))
        sub = sub[ord_sub]
        xy = xy[ord_sub]
        tree = cKDTree(xy)
        pairs_set = tree.query_pairs(r=max_bridge)
        if not pairs_set:
            continue
        pairs_arr = np.asarray(sorted(pairs_set), dtype=np.int32)
        ii = pairs_arr[:, 0]
        jj = pairs_arr[:, 1]
        dx = xy[jj, 0] - xy[ii, 0]
        dy = xy[jj, 1] - xy[ii, 1]
        dist = np.hypot(dx, dy)
        cand = (dist > min_bridge) & (dist <= max_bridge)
        if not np.any(cand):
            continue
        ii = ii[cand]
        jj = jj[cand]
        dx = dx[cand]
        dy = dy[cand]
        dist = dist[cand]
        # Vectorized closed-Gabriel-graph emptiness test:
        # Endpoints ii and jj are the 2 closest points to mid (at exact radius 0.5*dist).
        # Using k=3 rejects any chord that has a 3rd point inside OR on the boundary of the
        # diameter disk (blocking diagonal shortcuts across <= 90-degree corners!).
        mids = 0.5 * (xy[ii] + xy[jj])
        if len(xy) >= 3:
            d3 = tree.query(mids, k=3)[0][:, 2]
            gabriel = d3 > (0.5 * dist + 1e-3)
        else:
            gabriel = np.ones(len(ii), dtype=bool)
        if not np.any(gabriel):
            continue
        ii = ii[gabriel]
        jj = jj[gabriel]
        dx = dx[gabriel]
        dy = dy[gabriel]
        dist = dist[gabriel]
        z_slice = sub[:, 2]
        for a, b, ddx, ddy, d_val in zip(ii.tolist(), jj.tolist(), dx.tolist(), dy.tolist(), dist.tolist()):
            n_seg = max(2, int(math.ceil(d_val / spacing)))
            ts = np.linspace(0.0, 1.0, n_seg + 1, dtype=np.float64)[1:-1]
            if len(ts) == 0:
                continue
            arr = np.empty((len(ts), 3), dtype=np.float32)
            arr[:, 0] = (xy[a, 0] + ts * ddx).astype(np.float32)
            arr[:, 1] = (xy[a, 1] + ts * ddy).astype(np.float32)
            arr[:, 2] = (z_slice[a] + ts * (z_slice[b] - z_slice[a])).astype(np.float32)
            extra.append(arr)

    if len(extra) == 1:
        return pts_f.astype(np.float32)
    merged = np.vstack(extra)
    dedup_cell = min(spacing * 0.85, 0.045)
    return _dedup_keep_exact(merged, dedup_cell)


def _dedup_keep_exact(pts: np.ndarray, cell_size: float) -> np.ndarray:
    """Deduplicate points deterministically by spatial hash cell while preserving exact coordinates."""
    if len(pts) == 0:
        return np.empty((0, 3), dtype=np.float32)
    pts_f = np.asarray(pts, dtype=np.float32)
    keys = np.round(pts_f / np.float32(cell_size)).astype(np.int64)
    shifted = keys - keys.min(axis=0)
    span_y = int(shifted[:, 1].max()) + 1
    span_z = int(shifted[:, 2].max()) + 1
    h = (shifted[:, 0] * span_y + shifted[:, 1]) * span_z + shifted[:, 2]
    _, idx = np.unique(h, return_index=True)
    idx.sort()
    return pts_f[idx]


def extract_category_points(
    ifc_path: str | Path,
    spacing: float = 0.055,
    cache_dir: Optional[str | Path] = None,
    n_threads: Optional[int] = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, object]]:
    """Extract deterministic SI-meter 3D point sets for all 8 competition categories.

    Default spacing=0.055 m guarantees 3D cubic lattice covering radius
    0.055 * sqrt(3)/2 = 0.0476 m < 0.05 m tolerance, preserving exact split/merge invariance.
    """
    path = Path(ifc_path)
    meta: Dict[str, object] = {"file": str(path), "spacing": spacing, "evaluator_version": "v7"}

    cache_file: Optional[Path] = None
    if cache_dir is not None:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        cdir = Path(cache_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        cache_file = cdir / f"pts_v7_{path.stem}_{digest}_s{int(round(spacing*1000))}.npz"
        meta_file = cache_file.with_suffix(".json")
        if cache_file.exists() and meta_file.exists():
            data = np.load(cache_file)
            pts_out = {c: data[c] for c in CATEGORIES}
            return pts_out, json.loads(meta_file.read_text(encoding="utf-8"))

    model = ifcopenshell.open(str(path))
    ok, header_issues = validate_ifc_header(model)
    meta["schema"] = model.schema_identifier
    meta["valid_header"] = ok
    meta["header_issues"] = header_issues
    if not ok:
        return {c: np.empty((0, 3), dtype=np.float32) for c in CATEGORIES}, meta

    parents = _build_parent_map(model)
    id_to_cat: Dict[int, str] = {}
    id_has_fills: Dict[int, bool] = {}
    include_elems = []
    seen_logical = set()

    # Query base IFC classes (IfcOpenShell by_type automatically includes *StandardCase subclasses!)
    all_target_classes = [
        "IfcBeam",
        "IfcSlab",
        "IfcFooting",
        "IfcRoof",
        "IfcColumn",
        "IfcWall",
        "IfcDoor",
        "IfcWindow",
        "IfcCurtainWall",
        "IfcStair",
        "IfcStairFlight",
        "IfcRailing",
    ] + list(CHILD_GEOM_CLASSES)

    for cls in all_target_classes:
        try:
            elems = model.by_type(cls)
        except RuntimeError:
            continue
        for elem in elems:
            eid = elem.id()
            if eid in seen_logical:
                continue
            seen_logical.add(eid)
            cat = _classify_element(elem, parents)
            if cat is None or not _has_body_representation(elem):
                continue

            # For IfcDoor / IfcWindow filling a wall IfcOpeningElement, extract the wall opening
            # (matches competition rule: thickness & offset within wall thickness are simplified!)
            geom_elem = elem
            has_fills = True
            if cat in OPENING_CATEGORIES and (elem.is_a("IfcDoor") or elem.is_a("IfcWindow")):
                fills = getattr(elem, "FillsVoids", ()) or ()
                has_fills = False
                if fills:
                    op_el = getattr(fills[0], "RelatingOpeningElement", None)
                    if op_el is not None and _has_body_representation(op_el):
                        geom_elem = op_el
                        has_fills = True

            gid = geom_elem.id()
            if gid not in id_to_cat:
                id_to_cat[gid] = cat
                id_has_fills[gid] = has_fills
                include_elems.append(geom_elem)

    # Sort deterministically by IFC entity ID so thread scheduling never affects ordering
    include_elems.sort(key=lambda e: e.id())

    cat_chunks_by_id: Dict[str, List[Tuple[int, np.ndarray]]] = {c: [] for c in CATEGORIES}
    pending_openings: List[Tuple[int, str, np.ndarray, bool]] = []
    wall_strips: List[Tuple[np.ndarray, np.ndarray, float, float, float]] = []
    counts: Dict[str, int] = {c: 0 for c in CATEGORIES}
    geom_errors: List[str] = []

    surf_spacing = min(spacing, 0.055)
    dedup_cell = min(surf_spacing * 0.85, 0.045)
    if include_elems:
        cfg = ifcopenshell.geom.settings()
        cfg.set("use-world-coords", True)
        workers = int(n_threads) if n_threads is not None else THREADS
        it = ifcopenshell.geom.iterator(cfg, model, workers, include=include_elems)
        if it.initialize():
            while True:
                shape = it.get()
                sid = int(shape.id)
                cat = id_to_cat.get(sid)
                if cat is not None:
                    try:
                        verts = np.asarray(shape.geometry.verts, dtype=np.float64).reshape(-1, 3)
                        faces = np.asarray(shape.geometry.faces, dtype=np.int32).reshape(-1, 3)
                        if len(verts) >= 4 and len(faces) >= 4 and np.isfinite(verts).all():
                            counts[cat] += 1
                            if cat in OPENING_CATEGORIES:
                                pending_openings.append((sid, cat, verts, id_has_fills.get(sid, True)))
                            else:
                                if cat == "wall":
                                    ws = _extract_oriented_strip_2d(verts)
                                    if ws is not None:
                                        wall_strips.append(ws)
                                surf = _sample_triangles_surface(verts, faces, surf_spacing)
                                vol = _voxelize_closed_mesh(verts, faces, spacing)
                                comb = np.vstack([surf, vol]) if (len(surf) and len(vol)) else (surf if len(surf) else vol)
                                if len(comb):
                                    cat_chunks_by_id[cat].append((sid, _dedup_keep_exact(comb, dedup_cell)))
                    except Exception as exc:
                        geom_errors.append(f"#{sid}: {exc}")
                if not it.next():
                    break

    # Deterministic post-pass for openings so standalone doors/windows without FillsVoids can recover host wall mid-plane
    pending_openings.sort(key=lambda r: r[0])
    wall_strips.sort(key=lambda w: (round(float(w[0][0]), 4), round(float(w[0][1]), 4), round(w[3], 4)))
    standalone_projected = 0
    standalone_unhosted = 0
    for sid, cat, verts, has_fills in pending_openings:
        pts, projected = _sample_opening_face(verts, surf_spacing, host_walls=wall_strips, has_fills_voids=has_fills)
        if not has_fills:
            if projected:
                standalone_projected += 1
            else:
                standalone_unhosted += 1
        if len(pts):
            cat_chunks_by_id[cat].append((sid, _dedup_keep_exact(pts, dedup_cell)))

    pts_out: Dict[str, np.ndarray] = {}
    for c in CATEGORIES:
        chunks = cat_chunks_by_id[c]
        if chunks:
            chunks.sort(key=lambda pair: pair[0])
            merged = _dedup_keep_exact(np.vstack([arr for _, arr in chunks]), dedup_cell)
            if c == "railing":
                merged = _bridge_railing_gaps(merged, surf_spacing, max_gap=0.20)
            pts_out[c] = merged
        else:
            pts_out[c] = np.empty((0, 3), dtype=np.float32)

    meta["element_counts"] = counts
    meta["point_counts"] = {c: int(len(pts_out[c])) for c in CATEGORIES}
    meta["geom_error_count"] = len(geom_errors)
    meta["geom_errors_sample"] = geom_errors[:5]
    meta["total_body_elements"] = int(sum(counts.values()))
    meta["standalone_openings_projected_to_wall"] = standalone_projected
    meta["standalone_openings_without_host_wall"] = standalone_unhosted

    if cache_file is not None:
        np.savez_compressed(cache_file, **pts_out)
        cache_file.with_suffix(".json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    return pts_out, meta


def evaluate_ifc(
    pred_ifc: str | Path,
    ref_ifc: str | Path,
    tolerance: float = 0.05,
    spacing: float = 0.055,
    ref_cache_dir: Optional[str | Path] = None,
) -> Dict[str, object]:
    """Compute Tianchi 532538 8-category bidirectional 3D point-set F1 score (0..100)."""
    ref_pts, ref_meta = load_reference(Path(ref_cache_dir) if ref_cache_dir else None, "geometry", lambda: extract_category_points(ref_ifc, spacing=spacing))
    if not ref_meta.get("valid_header") or not any(len(points) for points in ref_pts.values()):
        raise ValueError("Reference IFC has no valid geometry")
    pred_pts, pred_meta = extract_category_points(pred_ifc, spacing=spacing, cache_dir=None)

    if not pred_meta.get("valid_header", False) or pred_meta.get("total_body_elements", 0) == 0:
        return {
            "score": 0.0,
            "involved_categories": 0,
            "tolerance_m": tolerance,
            "valid": False,
            "pred_meta": pred_meta,
            "ref_meta": ref_meta,
            "categories": {},
        }

    cat_scores: Dict[str, Dict[str, object]] = {}
    f1_sum = 0.0
    involved = 0

    for c in CATEGORIES:
        rp = ref_pts[c]
        pp = pred_pts[c]
        has_r = len(rp) > 0
        has_p = len(pp) > 0
        if not has_r and not has_p:
            cat_scores[c] = {
                "status": "excluded",
                "precision": None,
                "recall": None,
                "f1": None,
                "n_pred": 0,
                "n_ref": 0,
            }
            continue
        involved += 1
        if not has_r or not has_p:
            cat_scores[c] = {
                "status": "missing" if has_r else "fabricated",
                "precision": 0.0,
                "recall": 0.0,
                "f1": 0.0,
                "n_pred": int(len(pp)),
                "n_ref": int(len(rp)),
            }
            continue
        ub = float(tolerance) + 1e-4
        dt_p = cKDTree(rp).query(pp, distance_upper_bound=ub, workers=THREADS)[0]
        dt_r = cKDTree(pp).query(rp, distance_upper_bound=ub, workers=THREADS)[0]
        precision = float(np.mean(dt_p <= tolerance))
        recall = float(np.mean(dt_r <= tolerance))
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        f1_sum += f1
        cat_scores[c] = {
            "status": "scored",
            "precision": round(precision, 5),
            "recall": round(recall, 5),
            "f1": round(f1, 5),
            "n_pred": int(len(pp)),
            "n_ref": int(len(rp)),
        }

    score = (100.0 / involved) * f1_sum if involved > 0 else 0.0
    return {
        "score": round(score, 4),
        "involved_categories": involved,
        "tolerance_m": tolerance,
        "valid": True,
        "pred_meta": pred_meta,
        "ref_meta": ref_meta,
        "categories": cat_scores,
    }


def benchmark_dir(
    pred_map: Dict[str, Path],
    sample_root: Path,
    cache_dir: Path,
    spacing: float = 0.055,
) -> Dict[str, object]:
    """Evaluate a dictionary of {case_id: pred_ifc_path} against sample_root/*/reference.ifc."""
    per_case = {}
    scores = []
    for cid, pred_path in sorted(pred_map.items()):
        ref_path = sample_root / cid / "reference.ifc"
        res = evaluate_ifc(pred_path, ref_path, spacing=spacing, ref_cache_dir=cache_dir)
        per_case[cid] = res
        scores.append(res["score"])
        cats_short = " ".join(
            f"{c[:3]}={res['categories'][c]['f1']:.3f}"
            for c in CATEGORIES
            if c in res["categories"] and res["categories"][c]["f1"] is not None
        )
        print(f"Case {cid}: score={res['score']:6.2f} | {cats_short}", flush=True)
    avg = round(sum(scores) / len(scores), 4) if scores else 0.0
    print(f"Average score across {len(scores)} cases: {avg:.2f} / 100", flush=True)
    return {"average": avg, "cases": per_case}


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Evaluate IFC against reference.ifc (8-category 3D F1)")
    ap.add_argument("pred", type=Path)
    ap.add_argument("ref", type=Path)
    ap.add_argument("--tol", type=float, default=0.05)
    ap.add_argument("--spacing", type=float, default=0.055)
    ap.add_argument("--cache", type=Path, default=None)
    args = ap.parse_args()
    res = evaluate_ifc(args.pred, args.ref, tolerance=args.tol, spacing=args.spacing, ref_cache_dir=args.cache)
    print(json.dumps(res, indent=2, ensure_ascii=False))
