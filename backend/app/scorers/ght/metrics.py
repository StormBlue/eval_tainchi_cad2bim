"""Point-set KDTree precision/recall/F1 with exact surface refinement and case score computation."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.spatial import cKDTree
from ..cache import THREADS

from .types import (
    ALL_CATEGORIES,
    OPENING_CATEGORIES,
    Category,
    CategoryDiagnostics,
    CategoryResult,
    DistanceStats,
)

# (surface points, source triangle index of each point) -> True where the point is exposed
ExposureFn = Callable[[np.ndarray, np.ndarray], np.ndarray]


def _distance_limit_m(tolerance_m: float) -> float:
    # 米制坐标相减可能使恰在边界的距离略大于容差（1.05 - 1.0 > 0.05）。
    # 仅吸收 1 皮米的浮点舍入，点、三角面和隐藏面检查共用同一闭区间。
    return tolerance_m + 1e-12 if tolerance_m > 0 else tolerance_m


def _compute_distance_stats(dists: np.ndarray) -> DistanceStats:
    if dists.size == 0:
        return DistanceStats()
    return DistanceStats(
        mean_m=round(float(np.mean(dists)), 5),
        median_m=round(float(np.median(dists)), 5),
        p90_m=round(float(np.percentile(dists, 90)), 5),
        p95_m=round(float(np.percentile(dists, 95)), 5),
        max_m=round(float(np.max(dists)), 5),
    )


def _bbox_and_centroid(pts: np.ndarray) -> tuple[list[float] | None, list[float] | None, np.ndarray | None]:
    if pts.size == 0:
        return None, None, None
    bmin = np.round(pts.min(axis=0), 4).tolist()
    bmax = np.round(pts.max(axis=0), 4).tolist()
    centroid = np.mean(pts, axis=0)
    return bmin, bmax, centroid


def point_to_triangle_distances(
    p: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    *,
    return_closest: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Vectorized exact Euclidean distance from points p[i] to triangles (a[i], b[i], c[i]).

    Implements Ericson's Real-Time Collision Detection Section 5.1.5 (closest point on triangle).
    With ``return_closest`` the closest surface points are returned as well.
    """
    ab = b - a
    ac = c - a
    ap = p - a

    d1 = np.einsum("ij,ij->i", ab, ap)
    d2 = np.einsum("ij,ij->i", ac, ap)

    bp = p - b
    d3 = np.einsum("ij,ij->i", ab, bp)
    d4 = np.einsum("ij,ij->i", ac, bp)

    cp = p - c
    d5 = np.einsum("ij,ij->i", ab, cp)
    d6 = np.einsum("ij,ij->i", ac, cp)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    # Default to interior barycentric projection (region 7)
    denom = va + vb + vc
    safe_denom = np.where(np.abs(denom) > 1e-18, denom, 1.0)
    v_int = vb / safe_denom
    w_int = vc / safe_denom
    closest = a + ab * v_int[:, None] + ac * w_int[:, None]

    # Region 6: edge BC
    mask_bc = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    if np.any(mask_bc):
        d_bc = (d4[mask_bc] - d3[mask_bc]) + (d5[mask_bc] - d6[mask_bc])
        w_bc = np.where(np.abs(d_bc) > 1e-18, (d4[mask_bc] - d3[mask_bc]) / np.where(np.abs(d_bc) > 1e-18, d_bc, 1.0), 0.0)
        closest[mask_bc] = b[mask_bc] + (c[mask_bc] - b[mask_bc]) * w_bc[:, None]

    # Region 5: edge AC
    mask_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    if np.any(mask_ac):
        d_ac = d2[mask_ac] - d6[mask_ac]
        w_ac = np.where(np.abs(d_ac) > 1e-18, d2[mask_ac] / np.where(np.abs(d_ac) > 1e-18, d_ac, 1.0), 0.0)
        closest[mask_ac] = a[mask_ac] + ac[mask_ac] * w_ac[:, None]

    # Region 4: edge AB
    mask_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    if np.any(mask_ab):
        d_ab = d1[mask_ab] - d3[mask_ab]
        v_ab = np.where(np.abs(d_ab) > 1e-18, d1[mask_ab] / np.where(np.abs(d_ab) > 1e-18, d_ab, 1.0), 0.0)
        closest[mask_ab] = a[mask_ab] + ab[mask_ab] * v_ab[:, None]

    # Region 3: vertex C
    mask_c = (d6 >= 0.0) & (d5 <= d6)
    if np.any(mask_c):
        closest[mask_c] = c[mask_c]

    # Region 2: vertex B
    mask_b = (d3 >= 0.0) & (d4 <= d3)
    if np.any(mask_b):
        closest[mask_b] = b[mask_b]

    # Region 1: vertex A
    mask_a = (d1 <= 0.0) & (d2 <= 0.0)
    if np.any(mask_a):
        closest[mask_a] = a[mask_a]

    dists = np.linalg.norm(p - closest, axis=1)
    if return_closest:
        return dists, closest
    return dists


def _subdivide_large_triangles(
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    max_edge_m: float = 2.0,
    max_passes: int = 5,
    source_idx: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bisect triangles whose longest edge exceeds max_edge_m for tight spatial ball queries.

    Returns the subdivided triangles and, for each of them, the index of the source triangle.
    """
    idx = np.arange(v0.shape[0], dtype=np.int64) if source_idx is None else np.asarray(source_idx, dtype=np.int64)
    for _ in range(max_passes):
        if v0.shape[0] == 0:
            break
        e01 = np.sum((v1 - v0) ** 2, axis=1)
        e12 = np.sum((v2 - v1) ** 2, axis=1)
        e20 = np.sum((v0 - v2) ** 2, axis=1)
        max_e2 = np.maximum(e01, np.maximum(e12, e20))
        big = max_e2 > (max_edge_m * max_edge_m)
        if not np.any(big):
            break

        small = ~big
        v0_s, v1_s, v2_s = v0[small], v1[small], v2[small]
        a, b, c = v0[big], v1[big], v2[big]
        idx_s, idx_b = idx[small], idx[big]
        b01, b12, b20 = e01[big], e12[big], e20[big]

        # Split along longest edge of each big triangle
        m01 = (b01 >= b12) & (b01 >= b20)
        m12 = (~m01) & (b12 >= b20)
        m20 = (~m01) & (~m12)

        parts_0, parts_1, parts_2, parts_i = [v0_s], [v1_s], [v2_s], [idx_s]
        if np.any(m01):
            mid = 0.5 * (a[m01] + b[m01])
            parts_0.extend([a[m01], mid])
            parts_1.extend([mid, b[m01]])
            parts_2.extend([c[m01], c[m01]])
            parts_i.extend([idx_b[m01], idx_b[m01]])
        if np.any(m12):
            mid = 0.5 * (b[m12] + c[m12])
            parts_0.extend([a[m12], a[m12]])
            parts_1.extend([b[m12], mid])
            parts_2.extend([mid, c[m12]])
            parts_i.extend([idx_b[m12], idx_b[m12]])
        if np.any(m20):
            mid = 0.5 * (c[m20] + a[m20])
            parts_0.extend([a[m20], mid])
            parts_1.extend([b[m20], b[m20]])
            parts_2.extend([mid, c[m20]])
            parts_i.extend([idx_b[m20], idx_b[m20]])

        v0 = np.vstack(parts_0)
        v1 = np.vstack(parts_1)
        v2 = np.vstack(parts_2)
        idx = np.concatenate(parts_i)

    return v0, v1, v2, idx


def _refine_distances_to_triangles(
    query_pts: np.ndarray,
    init_dists: np.ndarray,
    tri_v0: np.ndarray,
    tri_v1: np.ndarray,
    tri_v2: np.ndarray,
    tolerance_m: float,
    exposure: ExposureFn | None = None,
) -> np.ndarray:
    """Refine unresolved point distances (> tolerance_m) against the exact target triangle surface.

    Eliminates sampling-gap false negatives on large walls/slabs/beams while keeping exact
    Euclidean tolerance decisions at tolerance_m.

    With ``exposure`` (merged surface mode) a triangle only resolves a point when the closest
    surface point on it is exposed, i.e. not covered by another same-category solid; hidden seams
    and stacked-layer interfaces therefore cannot produce a match.
    """
    unresolved_idx = np.flatnonzero(init_dists > tolerance_m)
    if unresolved_idx.size == 0 or tri_v0.shape[0] == 0:
        return init_dists

    q_sub = query_pts[unresolved_idx]
    q_min = q_sub.min(axis=0) - tolerance_m - 1e-4
    q_max = q_sub.max(axis=0) + tolerance_m + 1e-4

    # Pre-filter triangles overlapping unresolved query AABB
    t_min = np.minimum(tri_v0, np.minimum(tri_v1, tri_v2))
    t_max = np.maximum(tri_v0, np.maximum(tri_v1, tri_v2))
    overlap = np.all((t_max >= q_min) & (t_min <= q_max), axis=1)
    if not np.any(overlap):
        return init_dists

    v0, v1, v2, src_idx = _subdivide_large_triangles(
        tri_v0[overlap],
        tri_v1[overlap],
        tri_v2[overlap],
        max_edge_m=2.0,
        max_passes=5,
        source_idx=np.flatnonzero(overlap),
    )

    # Bounding sphere of each triangle
    centers = (v0 + v1 + v2) / 3.0
    r0 = np.linalg.norm(v0 - centers, axis=1)
    r1 = np.linalg.norm(v1 - centers, axis=1)
    r2 = np.linalg.norm(v2 - centers, axis=1)
    radii = np.maximum(r0, np.maximum(r1, r2)) + tolerance_m + 1e-5

    q_tree = cKDTree(q_sub)
    neighbors_list = q_tree.query_ball_point(centers, r=radii, workers=THREADS)

    dists_out = init_dists.copy()
    sub_best = dists_out[unresolved_idx]

    # Process candidate (point, triangle) pairs in bounded chunks to cap peak memory
    chunk_p: list[np.ndarray] = []
    chunk_t: list[np.ndarray] = []
    pair_count = 0
    batch_limit = 1_000_000

    # Candidate matches (distance <= tolerance) awaiting the exposure check in merged mode
    near_p: list[np.ndarray] = []
    near_t: list[np.ndarray] = []
    near_d: list[np.ndarray] = []
    near_c: list[np.ndarray] = []

    def _flush() -> None:
        nonlocal pair_count
        if pair_count == 0:
            return
        p_ids = np.concatenate(chunk_p)
        t_ids = np.concatenate(chunk_t)
        if exposure is None:
            d = point_to_triangle_distances(q_sub[p_ids], v0[t_ids], v1[t_ids], v2[t_ids])
            np.minimum.at(sub_best, p_ids, d)
        else:
            d, closest = point_to_triangle_distances(
                q_sub[p_ids], v0[t_ids], v1[t_ids], v2[t_ids], return_closest=True
            )
            near = d <= tolerance_m
            far = ~near
            # Distances beyond tolerance never decide a match; keep them for distance statistics
            np.minimum.at(sub_best, p_ids[far], d[far])
            if np.any(near):
                near_p.append(p_ids[near])
                near_t.append(src_idx[t_ids[near]])
                near_d.append(d[near])
                near_c.append(closest[near])
        chunk_p.clear()
        chunk_t.clear()
        pair_count = 0

    for t_idx, p_list in enumerate(neighbors_list):
        if not p_list:
            continue
        p_arr = np.asarray(p_list, dtype=np.int64)
        # Filter quickly by triangle AABB + tolerance before exact distance
        p_coords = q_sub[p_arr]
        tv0, tv1, tv2 = v0[t_idx], v1[t_idx], v2[t_idx]
        lo = np.minimum(tv0, np.minimum(tv1, tv2)) - tolerance_m - 1e-5
        hi = np.maximum(tv0, np.maximum(tv1, tv2)) + tolerance_m + 1e-5
        in_box = np.all((p_coords >= lo) & (p_coords <= hi), axis=1)
        if not np.any(in_box):
            continue
        p_arr = p_arr[in_box]
        chunk_p.append(p_arr)
        chunk_t.append(np.full(p_arr.shape[0], t_idx, dtype=np.int64))
        pair_count += p_arr.shape[0]
        if pair_count >= batch_limit:
            _flush()

    _flush()

    if exposure is not None and near_p:
        p_all = np.concatenate(near_p)
        t_all = np.concatenate(near_t)
        d_all = np.concatenate(near_d)
        c_all = np.vstack(near_c)
        is_exposed = exposure(c_all, t_all)
        if np.any(is_exposed):
            np.minimum.at(sub_best, p_all[is_exposed], d_all[is_exposed])

    dists_out[unresolved_idx] = sub_best
    return dists_out


def evaluate_category_points(
    category: Category,
    pred_points: np.ndarray,
    ref_points: np.ndarray,
    *,
    pred_elements: int,
    ref_elements: int,
    tolerance_m: float = 0.05,
    pred_triangles: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    ref_triangles: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    pred_exposure: ExposureFn | None = None,
    ref_exposure: ExposureFn | None = None,
) -> CategoryResult:
    """Evaluate one category from predicted and reference 3D point clouds (in meters).

    When target triangles are provided, distances exceeding tolerance_m from the point-to-point
    KDTree pass are refined against the exact continuous triangle surface via KDTree ball query.
    ``pred_exposure`` / ``ref_exposure`` restrict that refinement to exposed surface points of the
    respective model (merged surface mode); the point clouds passed in must then already be
    limited to exposed points.
    """
    comparison_mode = "opening_plane" if category in OPENING_CATEGORIES else "solid_surface"

    pred_pts = np.asarray(pred_points, dtype=np.float64).reshape(-1, 3)
    ref_pts = np.asarray(ref_points, dtype=np.float64).reshape(-1, 3)

    m_c = int(pred_pts.shape[0])
    n_c = int(ref_pts.shape[0])

    pred_bmin, pred_bmax, pred_centroid = _bbox_and_centroid(pred_pts)
    ref_bmin, ref_bmax, ref_centroid = _bbox_and_centroid(ref_pts)

    diag = CategoryDiagnostics(
        pred_bbox_min_m=pred_bmin,
        pred_bbox_max_m=pred_bmax,
        ref_bbox_min_m=ref_bmin,
        ref_bbox_max_m=ref_bmax,
    )

    if n_c == 0 and m_c == 0:
        diag.notes.append("参考模型与提交模型均不含该类有效几何，不计入有效类别数 C。")
        return CategoryResult(
            category=category.value,
            zh_name=category.zh_name,
            status="not_applicable",
            comparison_mode=comparison_mode,
            ref_elements=ref_elements,
            pred_elements=pred_elements,
            ref_points=0,
            pred_points=0,
            precision=0.0,
            recall=0.0,
            f1=0.0,
            diagnostics=diag,
        )

    if n_c > 0 and m_c == 0:
        diag.notes.append("漏建：参考模型包含该类构件，但提交模型无有效几何，该类 F1 计 0。")
        return CategoryResult(
            category=category.value,
            zh_name=category.zh_name,
            status="missing",
            comparison_mode=comparison_mode,
            ref_elements=ref_elements,
            pred_elements=pred_elements,
            ref_points=n_c,
            pred_points=0,
            precision=0.0,
            recall=0.0,
            f1=0.0,
            diagnostics=diag,
        )

    if n_c == 0 and m_c > 0:
        diag.notes.append("误建/幻觉：参考模型不含该类构件，但提交模型生成了几何，该类 F1 计 0。")
        return CategoryResult(
            category=category.value,
            zh_name=category.zh_name,
            status="hallucinated",
            comparison_mode=comparison_mode,
            ref_elements=ref_elements,
            pred_elements=pred_elements,
            ref_points=0,
            pred_points=m_c,
            precision=0.0,
            recall=0.0,
            f1=0.0,
            diagnostics=diag,
        )

    tolerance_m = _distance_limit_m(tolerance_m)
    # Pass 1: Fast point-to-point cKDTree
    ref_tree = cKDTree(ref_pts)
    pred_to_ref_dists, _ = ref_tree.query(pred_pts, workers=THREADS)

    pred_tree = cKDTree(pred_pts)
    ref_to_pred_dists, _ = pred_tree.query(ref_pts, workers=THREADS)

    # Pass 2: Exact surface refinement for points outside tolerance_m in Pass 1
    if ref_triangles is not None:
        pred_to_ref_dists = _refine_distances_to_triangles(
            pred_pts, pred_to_ref_dists, *ref_triangles, tolerance_m, exposure=ref_exposure
        )
    if pred_triangles is not None:
        ref_to_pred_dists = _refine_distances_to_triangles(
            ref_pts, ref_to_pred_dists, *pred_triangles, tolerance_m, exposure=pred_exposure
        )

    m_star = int(np.count_nonzero(pred_to_ref_dists <= tolerance_m))
    n_star = int(np.count_nonzero(ref_to_pred_dists <= tolerance_m))

    precision = m_star / m_c if m_c > 0 else 0.0
    recall = n_star / n_c if n_c > 0 else 0.0
    denom = precision + recall
    f1 = (2.0 * precision * recall / denom) if denom > 0.0 else 0.0

    diag.pred_to_ref_dist = _compute_distance_stats(pred_to_ref_dists)
    diag.ref_to_pred_dist = _compute_distance_stats(ref_to_pred_dists)

    if pred_centroid is not None and ref_centroid is not None:
        shift = pred_centroid - ref_centroid
        diag.centroid_shift_m = [round(float(v), 4) for v in shift]
        if float(np.linalg.norm(shift)) > tolerance_m:
            diag.notes.append(
                f"质心偏移 Δ=({shift[0]:+.3f}, {shift[1]:+.3f}, {shift[2]:+.3f}) m，可能存在整体定位/标高偏差或局部漏/多建。"
            )

    if precision < 0.90 and recall >= 0.95:
        diag.notes.append("召回高但精确率偏低：存在多余构件、截面偏大或局部错位。")
    elif recall < 0.90 and precision >= 0.95:
        diag.notes.append("精确率高但召回偏低：存在部分构件漏建或范围不足。")

    return CategoryResult(
        category=category.value,
        zh_name=category.zh_name,
        status="evaluated",
        comparison_mode=comparison_mode,
        ref_elements=ref_elements,
        pred_elements=pred_elements,
        ref_points=n_c,
        pred_points=m_c,
        ref_matched_points=n_star,
        pred_matched_points=m_star,
        precision=precision,
        recall=recall,
        f1=f1,
        diagnostics=diag,
    )


def _match_ratios(
    pred_pts: np.ndarray,
    ref_pts: np.ndarray,
    pred_triangles: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    ref_triangles: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    tolerance_m: float,
    pred_exposure: ExposureFn | None = None,
    ref_exposure: ExposureFn | None = None,
) -> tuple[float, float, float]:
    """Precision / recall / F1 of two non-empty point sets against each other's surface."""
    if pred_pts.shape[0] == 0 or ref_pts.shape[0] == 0:
        return 0.0, 0.0, 0.0
    tolerance_m = _distance_limit_m(tolerance_m)
    pred_to_ref, _ = cKDTree(ref_pts).query(pred_pts, workers=THREADS)
    ref_to_pred, _ = cKDTree(pred_pts).query(ref_pts, workers=THREADS)
    if ref_triangles is not None:
        pred_to_ref = _refine_distances_to_triangles(
            pred_pts, pred_to_ref, *ref_triangles, tolerance_m, exposure=ref_exposure
        )
    if pred_triangles is not None:
        ref_to_pred = _refine_distances_to_triangles(
            ref_pts, ref_to_pred, *pred_triangles, tolerance_m, exposure=pred_exposure
        )
    precision = float(np.count_nonzero(pred_to_ref <= tolerance_m)) / pred_pts.shape[0]
    recall = float(np.count_nonzero(ref_to_pred <= tolerance_m)) / ref_pts.shape[0]
    denom = precision + recall
    return precision, recall, (2.0 * precision * recall / denom) if denom > 0.0 else 0.0


def _project_triangles_to_plan(
    triangles: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Flatten triangles onto z = 0.

    Vertical faces project to a segment. They are replaced by a 0.1 mm wide sliver along their
    longest edge so that the closest-point routine never sees a degenerate triangle.
    """
    if triangles is None:
        return None
    v0, v1, v2 = (np.array(t, dtype=np.float64, copy=True) for t in triangles)
    for arr in (v0, v1, v2):
        arr[:, 2] = 0.0
    cross_z = (v1[:, 0] - v0[:, 0]) * (v2[:, 1] - v0[:, 1]) - (v1[:, 1] - v0[:, 1]) * (v2[:, 0] - v0[:, 0])
    degenerate = np.abs(cross_z) < 1e-8
    if np.any(degenerate):
        a, b, c = v0[degenerate], v1[degenerate], v2[degenerate]
        e_ab = np.sum((b - a) ** 2, axis=1)
        e_bc = np.sum((c - b) ** 2, axis=1)
        e_ca = np.sum((a - c) ** 2, axis=1)
        use_bc = (e_bc >= e_ab) & (e_bc >= e_ca)
        use_ca = (~use_bc) & (e_ca >= e_ab)
        start = np.where(use_bc[:, None], b, np.where(use_ca[:, None], c, a))
        end = np.where(use_bc[:, None], c, np.where(use_ca[:, None], a, b))
        along = end - start
        length = np.linalg.norm(along, axis=1, keepdims=True)
        unit = along / np.where(length > 1e-12, length, 1.0)
        perp = np.column_stack([-unit[:, 1], unit[:, 0], np.zeros(unit.shape[0])])
        # A zero-length edge (a fully collapsed triangle) still gets a tiny valid sliver
        perp[length[:, 0] <= 1e-12] = np.array([0.0, 1.0, 0.0])
        end = np.where(length > 1e-12, end, start + np.array([1e-4, 0.0, 0.0]))
        v0[degenerate] = start
        v1[degenerate] = end
        v2[degenerate] = end + perp * 1e-4
    return v0, v1, v2


def evaluate_plan_projection(
    pred_points: np.ndarray,
    ref_points: np.ndarray,
    *,
    pred_triangles: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    ref_triangles: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    tolerance_m: float = 0.05,
) -> tuple[float, float, float]:
    """Precision / recall / F1 after dropping the Z coordinate (plan agreement only).

    A category that agrees in plan but not in 3D is wrong in elevation or height; a category
    that already disagrees in plan is wrong in position, size or coverage.
    """
    pred_xy = np.asarray(pred_points, dtype=np.float64).reshape(-1, 3).copy()
    ref_xy = np.asarray(ref_points, dtype=np.float64).reshape(-1, 3).copy()
    pred_xy[:, 2] = 0.0
    ref_xy[:, 2] = 0.0
    return _match_ratios(
        pred_xy,
        ref_xy,
        _project_triangles_to_plan(pred_triangles),
        _project_triangles_to_plan(ref_triangles),
        tolerance_m,
    )


def estimate_vertical_offset(
    pred_points: np.ndarray,
    pred_normals: np.ndarray,
    ref_points: np.ndarray,
    ref_normals: np.ndarray,
    *,
    search_radius_m: float = 0.25,
    max_abs_offset_m: float = 1.0,
    bin_m: float = 0.005,
    min_points: int = 50,
) -> tuple[float | None, float | None]:
    """Estimate the dominant vertical offset ``z_ref - z_pred`` between horizontal faces.

    Up-facing faces are compared with up-facing faces and down-facing with down-facing at the
    same plan location, so a slab top is never paired with the slab bottom. Returns the modal
    offset (meters) and the share of compared points within 10 mm of it, or (None, None) when
    there are too few horizontal faces to compare.
    """
    offsets: list[np.ndarray] = []
    for sign in (1.0, -1.0):
        p_mask = pred_normals[:, 2] * sign > 0.9
        r_mask = ref_normals[:, 2] * sign > 0.9
        if np.count_nonzero(p_mask) < min_points or np.count_nonzero(r_mask) < min_points:
            continue
        p_sel = pred_points[p_mask]
        r_sel = ref_points[r_mask]
        k = min(16, r_sel.shape[0])
        dist, idx = cKDTree(r_sel[:, :2]).query(
            p_sel[:, :2], k=k, distance_upper_bound=search_radius_m, workers=THREADS
        )
        if k == 1:
            dist = dist[:, None]
            idx = idx[:, None]
        valid = np.isfinite(dist)
        dz = np.where(valid, r_sel[np.minimum(idx, r_sel.shape[0] - 1), 2] - p_sel[:, 2:3], np.inf)
        best = np.argmin(np.abs(dz), axis=1)
        best_dz = dz[np.arange(dz.shape[0]), best]
        offsets.append(best_dz[np.abs(best_dz) <= max_abs_offset_m])

    if not offsets:
        return None, None
    all_dz = np.concatenate(offsets)
    if all_dz.size < min_points:
        return None, None
    bins = np.round(all_dz / bin_m).astype(np.int64)
    values, counts = np.unique(bins, return_counts=True)
    mode = float(values[int(np.argmax(counts))]) * bin_m
    support = float(np.count_nonzero(np.abs(all_dz - mode) <= 0.010)) / all_dz.size
    return mode, support


def compute_case_score(category_results: dict[str, CategoryResult]) -> tuple[float, int]:
    """Compute single-case percentage score S_k and adaptive active category count C."""
    active_f1s: list[float] = []
    for cat in ALL_CATEGORIES:
        res = category_results.get(cat.value)
        if res is None or res.status == "not_applicable":
            continue
        active_f1s.append(res.f1)

    c_active = len(active_f1s)
    if c_active == 0:
        return 0.0, 0
    score = (100.0 / c_active) * sum(active_f1s)
    return float(score), c_active


def compute_batch_mean_score(case_scores: list[float], expected_count: int | None = None) -> float:
    """Compute multi-case mean score S; missing cases count as 0."""
    k = expected_count if expected_count is not None else len(case_scores)
    if k <= 0:
        return 0.0
    return float(sum(case_scores) / k)
