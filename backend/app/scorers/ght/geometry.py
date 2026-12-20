"""3D Body geometry extraction, closed-solid validation, surface sampling, and opening extraction."""

from __future__ import annotations

import math
import os
import zlib
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

import ifcopenshell
import ifcopenshell.geom
import ifcopenshell.util.placement
import numpy as np
from shapely.geometry import MultiPoint

from .classifier import ClassifiedElement, classify_element
from .metrics import ExposureFn
from .solids import SolidSet
from .types import (
    ALL_CATEGORIES,
    OPENING_CATEGORIES,
    SURFACE_MODE_PER_ELEMENT,
    Category,
    EvaluatorConfig,
)
from .validator import (
    has_only_non_body_representation,
    has_valid_body_representation,
)


def _empty_pts() -> np.ndarray:
    return np.empty((0, 3), dtype=np.float64)


@dataclass(slots=True)
class ExtractedCategoryGeometry:
    """Extracted point cloud, continuous surface triangles, and metadata for one category.

    ``points`` holds every sampled surface point (the per-element surface). ``exposed`` marks the
    points that lie on the outer surface of the union of same-category solids; it is all True for
    door/window opening rectangles and for categories without touching or overlapping solids.
    """

    points: np.ndarray = field(default_factory=_empty_pts)
    normals: np.ndarray = field(default_factory=_empty_pts)
    exposed: np.ndarray = field(default_factory=lambda: np.empty((0,), dtype=bool))
    tri_v0: np.ndarray = field(default_factory=_empty_pts)
    tri_v1: np.ndarray = field(default_factory=_empty_pts)
    tri_v2: np.ndarray = field(default_factory=_empty_pts)
    tri_normal: np.ndarray = field(default_factory=_empty_pts)
    tri_owner: np.ndarray = field(default_factory=lambda: np.empty((0,), dtype=np.int64))
    solids: SolidSet | None = None
    merge_epsilon_m: float = 0.002
    element_count: int = 0
    total_surface_area_m2: float = 0.0

    @property
    def triangles(self) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        if self.tri_v0.shape[0] == 0:
            return None
        return (self.tri_v0, self.tri_v1, self.tri_v2)

    @property
    def hidden_surface_ratio(self) -> float:
        """Share of sampled surface covered by another same-category solid."""
        if self.exposed.size == 0:
            return 0.0
        return float(1.0 - np.count_nonzero(self.exposed) / self.exposed.size)

    @property
    def has_hidden_surface(self) -> bool:
        return self.solids is not None and self.exposed.size > 0 and not bool(np.all(self.exposed))

    @property
    def exposed_points(self) -> np.ndarray:
        if not self.has_hidden_surface:
            return self.points
        return self.points[self.exposed]

    @property
    def exposed_normals(self) -> np.ndarray:
        if not self.has_hidden_surface:
            return self.normals
        return self.normals[self.exposed]

    def exposure_fn(self) -> ExposureFn | None:
        """Return a predicate telling whether surface points on given triangles are exposed.

        None means every surface point counts (no same-category solid covers any sampled point).
        """
        if not self.has_hidden_surface:
            return None
        solids = self.solids
        tri_owner = self.tri_owner
        tri_normal = self.tri_normal
        eps = self.merge_epsilon_m

        def _is_exposed(surface_pts: np.ndarray, tri_idx: np.ndarray) -> np.ndarray:
            probes = surface_pts + tri_normal[tri_idx] * eps
            return ~solids.covered_by_other(probes, tri_owner[tri_idx])

        return _is_exposed

    def shifted(self, offset: np.ndarray | tuple[float, float, float]) -> ExtractedCategoryGeometry:
        """Return a rigidly translated copy (used for what-if and sensitivity evaluation)."""
        off = np.asarray(offset, dtype=np.float64)
        return ExtractedCategoryGeometry(
            points=self.points + off,
            normals=self.normals,
            exposed=self.exposed,
            tri_v0=self.tri_v0 + off,
            tri_v1=self.tri_v1 + off,
            tri_v2=self.tri_v2 + off,
            tri_normal=self.tri_normal,
            tri_owner=self.tri_owner,
            solids=self.solids.shifted(off) if self.solids is not None else None,
            merge_epsilon_m=self.merge_epsilon_m,
            element_count=self.element_count,
            total_surface_area_m2=self.total_surface_area_m2,
        )


@dataclass(slots=True)
class ModelGeometryExtraction:
    """Full geometry extraction output for one IFC file."""

    categories: dict[Category, ExtractedCategoryGeometry]
    valid_element_count: int
    rejected_non_body_count: int
    rejected_open_mesh_count: int
    warnings: list[str] = field(default_factory=list)


def check_mesh_solidity(
    verts: np.ndarray,
    faces: np.ndarray,
    *,
    strict_closed: bool,
    max_open_edge_ratio: float,
) -> tuple[bool, str | None]:
    """Validate that a triangulated mesh represents a genuine closed 3D solid (not a 2D sheet/open shell).

    Uses spatial vertex welding at 1e-4 m so tessellated solids with split vertices across
    adjacent BRep/boolean faces (common in Revit IFC exports) are accurately evaluated.
    """
    if verts.shape[0] < 4 or faces.shape[0] < 4:
        return False, "fewer than 4 vertices or faces"

    if not np.all(np.isfinite(verts)):
        return False, "non-finite vertex coordinates"

    # Reject flat 2D sheets using 3x3 covariance eigen-decomposition of centered vertices
    centered = verts - verts.mean(axis=0, keepdims=True)
    cov = centered.T @ centered
    eigvals, eigvecs = np.linalg.eigh(cov)
    if eigvals.shape[0] < 3:
        return False, "degenerate 2D point set"
    # Smallest principal axis is eigvecs[:, 0]
    minor_proj = centered @ eigvecs[:, 0]
    minor_extent = float(minor_proj.max() - minor_proj.min())
    if minor_extent < 1e-4:
        return False, f"flat 2D geometry (minor thickness={minor_extent:.6f} m)"

    # Surface area and enclosed volume
    tris = verts[faces]
    v0 = tris[:, 0]
    v1 = tris[:, 1]
    v2 = tris[:, 2]
    cross = np.cross(v1 - v0, v2 - v0)
    total_area = 0.5 * float(np.sum(np.linalg.norm(cross, axis=1)))
    if total_area < 1e-6:
        return False, "zero surface area"

    # Weld vertices spatially (0.1 mm tolerance) and inspect undirected edge degrees
    _, inv = np.unique(np.round(verts, 4), axis=0, return_inverse=True)
    wfaces = inv[faces]
    non_degen = (wfaces[:, 0] != wfaces[:, 1]) & (wfaces[:, 1] != wfaces[:, 2]) & (wfaces[:, 2] != wfaces[:, 0])
    wfaces = wfaces[non_degen]
    if wfaces.shape[0] < 4:
        return False, "degenerate welded mesh"

    edges = np.vstack(
        [
            np.sort(wfaces[:, [0, 1]], axis=1),
            np.sort(wfaces[:, [1, 2]], axis=1),
            np.sort(wfaces[:, [2, 0]], axis=1),
        ]
    )
    _, counts = np.unique(edges, axis=0, return_counts=True)
    open_edges = int(np.count_nonzero(counts == 1))
    open_ratio = open_edges / max(len(counts), 1)

    if strict_closed:
        if open_ratio > max_open_edge_ratio:
            return False, f"non-closed mesh (open_edges={open_edges}/{len(counts)}, ratio={open_ratio:.3f})"
        # Check non-zero enclosed volume (note: shift to origin for numerical precision)
        ctris = centered[faces]
        vol = abs(float(np.sum(np.einsum("ij,ij->i", ctris[:, 0], np.cross(ctris[:, 1], ctris[:, 2])))) / 6.0)
        if vol < 1e-9:
            return False, "zero enclosed volume"
    else:
        # For openings (doors/windows/curtain walls): allow minor decorative surface sub-meshes
        # (e.g., Revit door handles exported as IfcFaceBasedSurfaceModel) while rejecting open shells.
        allowed = max(0.25, max_open_edge_ratio)
        if open_ratio > allowed:
            return False, f"open surface mesh (open_edges={open_edges}/{len(counts)}, ratio={open_ratio:.3f})"

    return True, None


def sample_triangles_area_uniform(
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    *,
    density_per_m2: float,
    min_points: int,
    max_points: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Sample points area-uniformly over a whole triangle soup.

    The number of points is ``total_area * density`` clipped to ``[min_points, max_points]`` and
    is distributed by systematic sampling along the cumulative triangle area, so every triangle
    (and therefore every element) receives points in proportion to its area even when the
    category budget caps the density.

    Returns (points, triangle index per point, total area).
    """
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    total_area = float(np.sum(areas))
    if total_area <= 0.0:
        return _empty_pts(), np.empty((0,), dtype=np.int64), 0.0

    n_samples = int(np.clip(round(total_area * density_per_m2), min_points, max_points))
    cdf = np.cumsum(areas)
    targets = (np.arange(n_samples, dtype=np.float64) + rng.random()) * (total_area / n_samples)
    tri_idx = np.searchsorted(cdf, targets, side="right")
    tri_idx = np.minimum(tri_idx, len(areas) - 1)

    r1 = np.sqrt(rng.random(n_samples))[:, None]
    r2 = rng.random(n_samples)[:, None]
    pts = (1.0 - r1) * v0[tri_idx] + (r1 * (1.0 - r2)) * v1[tri_idx] + (r1 * r2) * v2[tri_idx]
    return pts, tri_idx, total_area


def _outward_triangle_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Unit triangle normals oriented outward using the sign of the enclosed volume."""
    centered = verts - verts.mean(axis=0, keepdims=True)
    tris = centered[faces]
    cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    signed_volume = float(np.sum(np.einsum("ij,ij->i", tris[:, 0], cross))) / 6.0
    norm = np.linalg.norm(cross, axis=1, keepdims=True)
    normals = cross / np.where(norm > 1e-18, norm, 1.0)
    if signed_volume < 0.0:
        normals = -normals
    return normals


def _build_solid_category(
    elements: list[tuple[tuple[float, ...], np.ndarray, np.ndarray]],
    *,
    category: Category,
    config: EvaluatorConfig,
    logical_count: int,
) -> ExtractedCategoryGeometry:
    """Sample one solid category area-uniformly and mark points on the merged outer surface."""
    if not elements:
        return ExtractedCategoryGeometry(element_count=logical_count, merge_epsilon_m=config.merge_epsilon_m)

    # Deterministic element order regardless of the triangulation thread schedule
    elements = sorted(elements, key=lambda item: (item[0], item[1].shape[0], item[2].shape[0]))

    v0_parts: list[np.ndarray] = []
    v1_parts: list[np.ndarray] = []
    v2_parts: list[np.ndarray] = []
    normal_parts: list[np.ndarray] = []
    owner_parts: list[np.ndarray] = []
    for idx, (_key, verts, faces) in enumerate(elements):
        v0_parts.append(verts[faces[:, 0]])
        v1_parts.append(verts[faces[:, 1]])
        v2_parts.append(verts[faces[:, 2]])
        normal_parts.append(_outward_triangle_normals(verts, faces))
        owner_parts.append(np.full(faces.shape[0], idx, dtype=np.int64))

    tri_v0 = np.vstack(v0_parts)
    tri_v1 = np.vstack(v1_parts)
    tri_v2 = np.vstack(v2_parts)
    tri_normal = np.vstack(normal_parts)
    tri_owner = np.concatenate(owner_parts)

    seed = zlib.crc32(f"{config.random_seed}:{category.value}".encode()) & 0xFFFFFFFF
    rng = np.random.default_rng(seed)
    pts, tri_idx, total_area = sample_triangles_area_uniform(
        tri_v0,
        tri_v1,
        tri_v2,
        density_per_m2=config.surface_sample_density,
        min_points=config.min_points_per_category,
        max_points=config.max_points_per_category,
        rng=rng,
    )
    normals = tri_normal[tri_idx] if pts.shape[0] else _empty_pts()

    solids: SolidSet | None = None
    exposed = np.ones(pts.shape[0], dtype=bool)
    if config.surface_mode != SURFACE_MODE_PER_ELEMENT and len(elements) > 1 and pts.shape[0] > 0:
        solids = SolidSet(tri_v0, tri_v1, tri_v2, tri_owner)
        probes = pts + normals * config.merge_epsilon_m
        exposed = ~solids.covered_by_other(probes, tri_owner[tri_idx])

    return ExtractedCategoryGeometry(
        points=pts,
        normals=normals,
        exposed=exposed,
        tri_v0=tri_v0,
        tri_v1=tri_v1,
        tri_v2=tri_v2,
        tri_normal=tri_normal,
        tri_owner=tri_owner,
        solids=solids,
        merge_epsilon_m=config.merge_epsilon_m,
        element_count=logical_count,
        total_surface_area_m2=round(total_area, 3),
    )


def _compute_xy_obb(verts: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, np.ndarray, float]:
    """Compute minimum-area 2D oriented bounding box of XY projection.

    Returns:
        center_xy: (2,) center in XY
        u_dir: (2,) unit vector along longer horizontal edge
        u_len: length along u_dir (width)
        n_dir: (2,) unit vector along shorter horizontal edge
        n_len: length along n_dir (thickness)
    """
    xy = verts[:, :2]
    # Subsample if huge to keep convex hull fast
    if xy.shape[0] > 4096:
        step = max(1, xy.shape[0] // 4096)
        xy_hull = xy[::step]
    else:
        xy_hull = xy

    rect = MultiPoint(xy_hull).minimum_rotated_rectangle
    if rect.geom_type == "Polygon":
        coords = np.asarray(rect.exterior.coords[:4], dtype=np.float64)
        e1 = coords[1] - coords[0]
        e2 = coords[2] - coords[1]
        l1 = float(np.linalg.norm(e1))
        l2 = float(np.linalg.norm(e2))
        if l1 >= l2:
            u_dir = e1 / max(l1, 1e-12)
            n_dir = e2 / max(l2, 1e-12)
        else:
            u_dir = e2 / max(l2, 1e-12)
            n_dir = e1 / max(l1, 1e-12)
    else:
        # Fallback to axis-aligned
        u_dir = np.array([1.0, 0.0], dtype=np.float64)
        n_dir = np.array([0.0, 1.0], dtype=np.float64)

    # Canonicalize direction sign for determinism
    if abs(u_dir[0]) > 1e-6:
        if u_dir[0] < 0:
            u_dir = -u_dir
    elif u_dir[1] < 0:
        u_dir = -u_dir
    n_dir = np.array([-u_dir[1], u_dir[0]], dtype=np.float64)

    # Project all vertices onto exact u_dir and n_dir for tight bounds
    pu = xy @ u_dir
    pn = xy @ n_dir
    u_min, u_max = float(pu.min()), float(pu.max())
    n_min, n_max = float(pn.min()), float(pn.max())

    u_len = u_max - u_min
    n_len = n_max - n_min
    center_xy = 0.5 * (u_min + u_max) * u_dir + 0.5 * (n_min + n_max) * n_dir
    return center_xy, u_dir, u_len, n_dir, n_len


def _get_element_local_x_xy(element: Any) -> np.ndarray | None:
    """Return unit XY vector of an element's ObjectPlacement local X axis if well-defined."""
    placement = getattr(element, "ObjectPlacement", None)
    if placement is None:
        return None
    try:
        mat = ifcopenshell.util.placement.get_local_placement(placement)
        x_xy = np.asarray(mat[:2, 0], dtype=np.float64)
        norm = float(np.linalg.norm(x_xy))
        if norm > 1e-6:
            return x_xy / norm
    except Exception:
        return None
    return None


def _sample_wall_plane_rectangle(
    center_xy: np.ndarray,
    u_dir: np.ndarray,
    width: float,
    z_min: float,
    height: float,
    spacing_m: float,
) -> np.ndarray:
    """Generate a uniform 2D grid of 3D points on a vertical wall-plane opening rectangle."""
    if width <= 1e-6 or height <= 1e-6:
        return np.empty((0, 3), dtype=np.float64)

    nu = max(2, int(math.ceil(width / spacing_m)) + 1)
    nz = max(2, int(math.ceil(height / spacing_m)) + 1)
    # Cap per-opening grid to avoid runaway memory on gigantic walls
    nu = min(nu, 500)
    nz = min(nz, 300)

    us = np.linspace(-0.5 * width, 0.5 * width, nu, dtype=np.float64)
    zs = np.linspace(z_min, z_min + height, nz, dtype=np.float64)
    uu, zz = np.meshgrid(us, zs, indexing="xy")

    uu_flat = uu.ravel()
    zz_flat = zz.ravel()
    xy = center_xy[None, :] + uu_flat[:, None] * u_dir[None, :]
    pts = np.column_stack([xy, zz_flat])
    return pts


def _opening_rectangle_triangles(
    center_xy: np.ndarray,
    u_dir: np.ndarray,
    width: float,
    z_min: float,
    height: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the 2 triangles representing a vertical wall-plane opening rectangle."""
    if width <= 1e-6 or height <= 1e-6:
        empty = np.empty((0, 3), dtype=np.float64)
        return empty, empty, empty
    p_lo = center_xy - 0.5 * width * u_dir
    p_hi = center_xy + 0.5 * width * u_dir
    c00 = np.array([p_lo[0], p_lo[1], z_min], dtype=np.float64)
    c10 = np.array([p_hi[0], p_hi[1], z_min], dtype=np.float64)
    c11 = np.array([p_hi[0], p_hi[1], z_min + height], dtype=np.float64)
    c01 = np.array([p_lo[0], p_lo[1], z_min + height], dtype=np.float64)
    return (
        np.vstack([c00, c00]),
        np.vstack([c10, c11]),
        np.vstack([c11, c01]),
    )


def extract_opening_rectangle_points(
    verts: np.ndarray,
    *,
    element: Any | None,
    unit_scale: float,
    spacing_m: float,
    is_door: bool = False,
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray], float]:
    """Extract wall-plane position + opening W x H points & triangles for a door/window/curtain wall."""
    center_xy, u_dir, geom_w, _n_dir, geom_t = _compute_xy_obb(verts)

    # If plan aspect ratio is nearly square (narrow opening in thick wall), disambiguate with ObjectPlacement
    if element is not None and geom_t > 1e-6 and (geom_w / geom_t) < 1.3:
        local_x = _get_element_local_x_xy(element)
        if local_x is not None:
            u_dir = local_x
            n_dir = np.array([-u_dir[1], u_dir[0]], dtype=np.float64)
            xy = verts[:, :2]
            pu = xy @ u_dir
            pn = xy @ n_dir
            geom_w = float(pu.max() - pu.min())
            center_xy = 0.5 * (float(pu.min() + pu.max())) * u_dir + 0.5 * (float(pn.min() + pn.max())) * n_dir

    z_min = float(verts[:, 2].min())
    z_max = float(verts[:, 2].max())
    geom_h = z_max - z_min

    width = geom_w
    height = geom_h
    z_bottom = z_min

    # If OverallWidth / OverallHeight are explicitly set on IfcDoor/IfcWindow and close to
    # geometry extent (e.g. Revit door/window families with decorative casing trim), use opening W/H.
    if element is not None and (element.is_a("IfcDoor") or element.is_a("IfcWindow")):
        ow = getattr(element, "OverallWidth", None)
        oh = getattr(element, "OverallHeight", None)
        if ow is not None:
            ow_m = float(ow) * unit_scale
            if 0.05 < ow_m <= geom_w + 0.05 and abs(geom_w - ow_m) <= 0.35:
                width = ow_m
        if oh is not None:
            oh_m = float(oh) * unit_scale
            if 0.05 < oh_m <= geom_h + 0.05 and abs(geom_h - oh_m) <= 0.35:
                height = oh_m
                if not is_door:
                    # Windows trim symmetrically around vertical center; doors anchor to sill/floor
                    z_bottom = 0.5 * (z_min + z_max) - 0.5 * height

    pts = _sample_wall_plane_rectangle(center_xy, u_dir, width, z_bottom, height, spacing_m)
    tris = _opening_rectangle_triangles(center_xy, u_dir, width, z_bottom, height)
    area = max(0.0, width * height)
    return pts, tris, area


def _downsample_if_needed(
    pts: np.ndarray,
    max_points: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if pts.shape[0] <= max_points:
        return pts
    idx = rng.choice(pts.shape[0], size=max_points, replace=False)
    return pts[idx]


def extract_model_geometry(
    ifc_file: ifcopenshell.file,
    *,
    unit_scale: float,
    config: EvaluatorConfig,
) -> ModelGeometryExtraction:
    """Classify elements, validate Body 3D solids, and extract per-category point clouds in meters."""
    classified_by_id: dict[int, ClassifiedElement] = {}
    body_elements: list[Any] = []
    rejected_non_body = 0
    rejected_open_mesh = 0
    warnings: list[str] = []

    for prod in ifc_file.by_type("IfcProduct"):
        cls = classify_element(prod)
        if cls is None:
            continue
        if has_valid_body_representation(prod):
            classified_by_id[prod.id()] = cls
            body_elements.append(prod)
        elif has_only_non_body_representation(prod):
            rejected_non_body += 1
        # Else: pure container (e.g., IfcStair / IfcCurtainWall / IFC4 decomposed IfcSlab) -> children carry geometry

    category_point_chunks: dict[Category, list[tuple[tuple[float, ...], np.ndarray]]] = {c: [] for c in ALL_CATEGORIES}
    # Solid categories keep whole element meshes; sampling happens per category after iteration
    category_solid_elements: dict[Category, list[tuple[tuple[float, ...], np.ndarray, np.ndarray]]] = {
        c: [] for c in ALL_CATEGORIES
    }
    category_tri_v0: dict[Category, list[np.ndarray]] = {c: [] for c in ALL_CATEGORIES}
    category_tri_v1: dict[Category, list[np.ndarray]] = {c: [] for c in ALL_CATEGORIES}
    category_tri_v2: dict[Category, list[np.ndarray]] = {c: [] for c in ALL_CATEGORIES}
    category_areas: dict[Category, float] = {c: 0.0 for c in ALL_CATEGORIES}
    category_logical_ids: dict[Category, set[int]] = {c: set() for c in ALL_CATEGORIES}

    # Accumulate curtain wall child meshes grouped by parent IfcCurtainWall ID
    curtain_wall_verts: dict[int, list[np.ndarray]] = defaultdict(list)
    curtain_wall_meshes: dict[int, list[tuple[np.ndarray, np.ndarray]]] = defaultdict(list)

    valid_elements = 0

    if body_elements:
        settings = ifcopenshell.geom.settings()
        settings.set("use-world-coords", True)

        num_threads = config.num_threads or max(1, min(os.cpu_count() or 4, 16))
        iterator = ifcopenshell.geom.iterator(settings, ifc_file, num_threads, include=body_elements)

        # Deterministic per-element RNG seeded from config.random_seed + geometry coordinates
        if iterator.initialize():
            while True:
                shape = iterator.get()
                cls = classified_by_id.get(shape.id)
                if cls is not None:
                    verts = np.asarray(shape.geometry.verts, dtype=np.float64).reshape(-1, 3)
                    faces = np.asarray(shape.geometry.faces, dtype=np.int64).reshape(-1, 3)
                    cat = cls.category
                    is_opening = cat in OPENING_CATEGORIES

                    ok, _reason = check_mesh_solidity(
                        verts,
                        faces,
                        strict_closed=(config.require_closed_solid and not is_opening),
                        max_open_edge_ratio=config.max_open_edge_ratio,
                    )
                    if not ok:
                        rejected_open_mesh += 1
                    else:
                        valid_elements += 1
                        bmin = np.round(verts.min(axis=0), 3)
                        bmax = np.round(verts.max(axis=0), 3)
                        sort_key = (float(bmin[0]), float(bmin[1]), float(bmin[2]), float(bmax[0]), float(bmax[1]), float(bmax[2]))

                        if cls.curtain_wall_id is not None:
                            curtain_wall_verts[cls.curtain_wall_id].append(verts)
                            curtain_wall_meshes[cls.curtain_wall_id].append((verts, faces))
                            category_logical_ids[Category.WINDOW].add(cls.curtain_wall_id)
                        elif is_opening:
                            pts, (tv0, tv1, tv2), area = extract_opening_rectangle_points(
                                verts,
                                element=cls.element,
                                unit_scale=unit_scale,
                                spacing_m=config.opening_sample_spacing_m,
                                is_door=(cat == Category.DOOR),
                            )
                            if pts.shape[0] > 0:
                                category_point_chunks[cat].append((sort_key, pts))
                                category_tri_v0[cat].append(tv0)
                                category_tri_v1[cat].append(tv1)
                                category_tri_v2[cat].append(tv2)
                                category_areas[cat] += area
                                category_logical_ids[cat].add(cls.logical_parent_id or shape.id)
                        else:
                            category_solid_elements[cat].append((sort_key, verts, faces))
                            category_logical_ids[cat].add(cls.logical_parent_id or shape.id)

                if not iterator.next():
                    break

    # Process grouped CurtainWalls -> wall-plane rectangles (or per-part fallback if non-planar)
    for cw_id in sorted(curtain_wall_verts.keys()):
        v_list = curtain_wall_verts[cw_id]
        all_v = np.vstack(v_list)
        bmin = np.round(all_v.min(axis=0), 3)
        bmax = np.round(all_v.max(axis=0), 3)
        sort_key = (float(bmin[0]), float(bmin[1]), float(bmin[2]), float(bmax[0]), float(bmax[1]), float(bmax[2]))
        _cxy, _u, _w, _n, thickness = _compute_xy_obb(all_v)
        if thickness <= 0.50:
            pts, (tv0, tv1, tv2), area = extract_opening_rectangle_points(
                all_v,
                element=None,
                unit_scale=unit_scale,
                spacing_m=config.opening_sample_spacing_m,
                is_door=False,
            )
            if pts.shape[0] > 0:
                category_point_chunks[Category.WINDOW].append((sort_key, pts))
                category_tri_v0[Category.WINDOW].append(tv0)
                category_tri_v1[Category.WINDOW].append(tv1)
                category_tri_v2[Category.WINDOW].append(tv2)
                category_areas[Category.WINDOW] += area
        else:
            # Non-planar/curved curtain wall fallback: extract per sub-component
            for sub_v, _sub_f in curtain_wall_meshes[cw_id]:
                pts, (tv0, tv1, tv2), area = extract_opening_rectangle_points(
                    sub_v,
                    element=None,
                    unit_scale=unit_scale,
                    spacing_m=config.opening_sample_spacing_m,
                    is_door=False,
                )
                if pts.shape[0] > 0:
                    category_point_chunks[Category.WINDOW].append((sort_key, pts))
                    category_tri_v0[Category.WINDOW].append(tv0)
                    category_tri_v1[Category.WINDOW].append(tv1)
                    category_tri_v2[Category.WINDOW].append(tv2)
                    category_areas[Category.WINDOW] += area

    # Assemble per-category point clouds (sorted deterministically by geometry bbox before capping)
    cat_rng = np.random.default_rng(config.random_seed)
    categories_out: dict[Category, ExtractedCategoryGeometry] = {}
    empty_pts = np.empty((0, 3), dtype=np.float64)
    for cat in ALL_CATEGORIES:
        if cat not in OPENING_CATEGORIES:
            categories_out[cat] = _build_solid_category(
                category_solid_elements[cat],
                category=cat,
                config=config,
                logical_count=len(category_logical_ids[cat]),
            )
            continue

        chunks = category_point_chunks[cat]
        if chunks:
            chunks.sort(key=lambda item: item[0])
            pts = np.vstack([c[1] for c in chunks])
            pts = _downsample_if_needed(pts, config.max_points_per_category, cat_rng)
            tv0 = np.vstack(category_tri_v0[cat]) if category_tri_v0[cat] else empty_pts
            tv1 = np.vstack(category_tri_v1[cat]) if category_tri_v1[cat] else empty_pts
            tv2 = np.vstack(category_tri_v2[cat]) if category_tri_v2[cat] else empty_pts
        else:
            pts = empty_pts
            tv0 = tv1 = tv2 = empty_pts
        categories_out[cat] = ExtractedCategoryGeometry(
            points=pts,
            normals=np.zeros_like(pts),
            exposed=np.ones(pts.shape[0], dtype=bool),
            tri_v0=tv0,
            tri_v1=tv1,
            tri_v2=tv2,
            merge_epsilon_m=config.merge_epsilon_m,
            element_count=len(category_logical_ids[cat]),
            total_surface_area_m2=round(category_areas[cat], 3),
        )

    return ModelGeometryExtraction(
        categories=categories_out,
        valid_element_count=valid_elements,
        rejected_non_body_count=rejected_non_body,
        rejected_open_mesh_count=rejected_open_mesh,
        warnings=warnings,
    )
