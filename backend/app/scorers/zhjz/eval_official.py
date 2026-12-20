"""Official-style CAD2BIM evaluator matching the Tianchi 532538 scoring specification:
- Uniform 3D spatial sampling of each element class
- Exact Euclidean distance tolerance matching via scipy.spatial.cKDTree (default tol = 0.05m)
- P_c = M*_c / M_c, R_c = N*_c / N_c, F1_c = 2*P_c*R_c / (P_c + R_c)
- S_k = (100 / C) * sum(F1_c) across active classes (C=8 when all present)
"""
import math
import os
import sys
import numpy as np
from collections import defaultdict
from scipy.spatial import cKDTree

from .ifc_lib import IFCModel
from ..cache import load_reference

CLASSES = ["BEAM", "SLAB", "COLUMN", "WALL", "DOOR", "WINDOW", "STAIR", "RAILING"]


def sample_boxes(bboxes, spacing: float = 0.25, max_pts_per_box: int = 50000) -> np.ndarray:
    """Uniformly sample 3D points inside each axis-aligned bounding box (meters)."""
    chunks = []
    for x0, y0, z0, x1, y1, z1 in bboxes:
        dx, dy, dz = max(x1 - x0, 0.0), max(y1 - y0, 0.0), max(z1 - z0, 0.0)
        nx = max(1, int(math.ceil(dx / spacing)) + 1)
        ny = max(1, int(math.ceil(dy / spacing)) + 1)
        nz = max(1, int(math.ceil(dz / spacing)) + 1)
        # Cap total points per element to keep runtime fast on huge slabs/walls
        tot = nx * ny * nz
        if tot > max_pts_per_box:
            scale = (tot / max_pts_per_box) ** (1.0 / 3.0)
            nx = max(2, int(nx / scale))
            ny = max(2, int(ny / scale))
            nz = max(2, int(nz / scale))
        xs = np.linspace(x0, x1, nx) if nx > 1 else np.array([(x0 + x1) / 2])
        ys = np.linspace(y0, y1, ny) if ny > 1 else np.array([(y0 + y1) / 2])
        zs = np.linspace(z0, z1, nz) if nz > 1 else np.array([(z0 + z1) / 2])
        gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
        pts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
        chunks.append(pts)
    if not chunks:
        return np.zeros((0, 3), dtype=np.float64)
    return np.vstack(chunks)


def eval_official(pred_path: str, ref_path: str, tol: float = 0.05, spacing: float = 0.20, verbose: bool = True, ref_cache_dir=None):
    """Evaluate pred_path vs ref_path under official tolerance-based 3D point-set F1."""
    ref_elems = load_reference(ref_cache_dir, "elements", lambda: IFCModel(ref_path).extract_elements())
    if not ref_elems:
        raise ValueError("Reference IFC has no recognized elements")
    pred_elems = IFCModel(pred_path).extract_elements()

    ref_by = defaultdict(list)
    pred_by = defaultdict(list)
    for e in ref_elems:
        ref_by[e["cls"]].append(e["bbox"])
    for e in pred_elems:
        pred_by[e["cls"]].append(e["bbox"])

    results = {}
    active_f1s = []
    if verbose:
        print(f"  [Official-style eval | tol={tol:.2f}m, spacing={spacing:.2f}m]")
    for cls in CLASSES:
        rb = ref_by[cls]
        pb = pred_by[cls]
        if not rb and not pb:
            continue
        if not rb or not pb:
            results[cls] = {"ref_cnt": len(rb), "pred_cnt": len(pb), "prec": 0.0, "rec": 0.0, "f1": 0.0}
            active_f1s.append(0.0)
            if verbose:
                print(f"  {cls:8s} | ref={len(rb):4d} pred={len(pb):4d} | P=0.000 R=0.000 F1=0.000")
            continue
        rpts = load_reference(ref_cache_dir, f"points-{cls}", lambda: sample_boxes(rb, spacing=spacing))
        ppts = sample_boxes(pb, spacing=spacing)
        # M*_c: predicted points within tol of nearest reference point
        rtree = cKDTree(rpts)
        d_p2r, _ = rtree.query(ppts, distance_upper_bound=tol + spacing * 0.5)
        m_hit = int(np.sum(np.isfinite(d_p2r)))
        prec = m_hit / len(ppts) if len(ppts) else 0.0
        # N*_c: reference points within tol of nearest predicted point
        ptree = cKDTree(ppts)
        d_r2p, _ = ptree.query(rpts, distance_upper_bound=tol + spacing * 0.5)
        n_hit = int(np.sum(np.isfinite(d_r2p)))
        rec = n_hit / len(rpts) if len(rpts) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        results[cls] = {"ref_cnt": len(rb), "pred_cnt": len(pb), "prec": prec, "rec": rec, "f1": f1}
        active_f1s.append(f1)
        if verbose:
            print(f"  {cls:8s} | ref={len(rb):4d} pred={len(pb):4d} | P={prec:.3f} R={rec:.3f} F1={f1:.3f}")

    C = len(active_f1s)
    score = (100.0 / C * sum(active_f1s)) if C > 0 else 0.0
    if verbose:
        print(f"  {'SCORE':8s} | C={C}                         | S_k = {score:.2f} / 100")
    return {"classes": results, "C": C, "score": score}


if __name__ == "__main__":
    if len(sys.argv) >= 3:
        tol = float(sys.argv[3]) if len(sys.argv) >= 4 else 0.05
        eval_official(sys.argv[1], sys.argv[2], tol=tol)
