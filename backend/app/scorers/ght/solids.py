"""Point-in-solid queries over a set of closed triangle meshes of one category.

Used to find the outer surface of the union of same-category solids: a surface point whose
outward probe (point + normal * epsilon) lies inside another solid of the same category is a
seam, a stacked-layer interface or an overlap, and is not part of the merged outer surface.
"""

from __future__ import annotations

import numpy as np

# A fixed generic ray direction. BIM faces are overwhelmingly axis-aligned or at 45 degrees, so a
# direction that is not parallel to any of those planes keeps the ray away from mesh edges.
_RAY_DIR = np.array([0.36604, 0.21133, 0.90629], dtype=np.float64)
_RAY_DIR /= np.linalg.norm(_RAY_DIR)

_MAX_RAY_PAIRS = 2_000_000


class SolidSet:
    """Closed triangle meshes of one category, grouped per element for inside tests."""

    __slots__ = ("bmax", "bmin", "element_count", "starts", "v0", "v1", "v2")

    def __init__(self, v0: np.ndarray, v1: np.ndarray, v2: np.ndarray, owner: np.ndarray) -> None:
        """Triangles must be ordered by ``owner`` (ascending, contiguous element indices)."""
        self.v0 = np.ascontiguousarray(v0, dtype=np.float64)
        self.v1 = np.ascontiguousarray(v1, dtype=np.float64)
        self.v2 = np.ascontiguousarray(v2, dtype=np.float64)
        owner = np.asarray(owner, dtype=np.int64)
        self.element_count = int(owner.max()) + 1 if owner.size else 0
        counts = np.bincount(owner, minlength=self.element_count)
        self.starts = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)

        self.bmin = np.full((self.element_count, 3), np.inf)
        self.bmax = np.full((self.element_count, 3), -np.inf)
        if owner.size:
            tri_min = np.minimum(self.v0, np.minimum(self.v1, self.v2))
            tri_max = np.maximum(self.v0, np.maximum(self.v1, self.v2))
            np.minimum.at(self.bmin, owner, tri_min)
            np.maximum.at(self.bmax, owner, tri_max)

    def shifted(self, offset: np.ndarray) -> SolidSet:
        """Return a translated copy (used by what-if offset evaluation)."""
        off = np.asarray(offset, dtype=np.float64)
        out = SolidSet.__new__(SolidSet)
        out.v0 = self.v0 + off
        out.v1 = self.v1 + off
        out.v2 = self.v2 + off
        out.element_count = self.element_count
        out.starts = self.starts
        out.bmin = self.bmin + off
        out.bmax = self.bmax + off
        return out

    def _inside_element(self, pts: np.ndarray, element: int) -> np.ndarray:
        """Ray-casting parity test of ``pts`` against one closed element mesh."""
        lo, hi = int(self.starts[element]), int(self.starts[element + 1])
        a = self.v0[lo:hi]
        e1 = self.v1[lo:hi] - a
        e2 = self.v2[lo:hi] - a
        pvec = np.cross(_RAY_DIR, e2)
        det = np.einsum("ij,ij->i", e1, pvec)
        valid = np.abs(det) > 1e-14
        inv_det = np.where(valid, 1.0 / np.where(valid, det, 1.0), 0.0)

        n_pts = pts.shape[0]
        n_tri = a.shape[0]
        out = np.zeros(n_pts, dtype=bool)
        if n_tri == 0:
            return out
        step = max(1, _MAX_RAY_PAIRS // n_tri)
        for start in range(0, n_pts, step):
            chunk = pts[start : start + step]
            tvec = chunk[:, None, :] - a[None, :, :]
            u = np.einsum("kti,ti->kt", tvec, pvec) * inv_det
            qvec = np.cross(tvec, e1[None, :, :])
            v = (qvec @ _RAY_DIR) * inv_det
            t = np.einsum("kti,ti->kt", qvec, e2) * inv_det
            hit = valid & (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0) & (t > 1e-9)
            out[start : start + step] = (np.count_nonzero(hit, axis=1) & 1).astype(bool)
        return out

    def covered_by_other(self, pts: np.ndarray, owners: np.ndarray) -> np.ndarray:
        """Return a mask of points lying inside a solid other than their own element."""
        pts = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
        owners = np.asarray(owners, dtype=np.int64)
        covered = np.zeros(pts.shape[0], dtype=bool)
        if pts.shape[0] == 0 or self.element_count < 2:
            return covered

        order = np.argsort(pts[:, 0], kind="stable")
        xs = pts[order, 0]
        for element in range(self.element_count):
            lo = int(np.searchsorted(xs, self.bmin[element, 0], side="left"))
            hi = int(np.searchsorted(xs, self.bmax[element, 0], side="right"))
            if hi <= lo:
                continue
            idx = order[lo:hi]
            cand = pts[idx]
            mask = (
                (cand[:, 1] >= self.bmin[element, 1])
                & (cand[:, 1] <= self.bmax[element, 1])
                & (cand[:, 2] >= self.bmin[element, 2])
                & (cand[:, 2] <= self.bmax[element, 2])
                & (owners[idx] != element)
                & (~covered[idx])
            )
            if not np.any(mask):
                continue
            idx = idx[mask]
            inside = self._inside_element(pts[idx], element)
            covered[idx[inside]] = True
        return covered
