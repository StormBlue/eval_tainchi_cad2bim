"""Data models and configuration types for the CAD2BIM offline evaluator."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any


class Category(StrEnum):
    """The 8 competition building element categories."""

    BEAM = "beam"
    SLAB = "slab"
    COLUMN = "column"
    WALL = "wall"
    DOOR = "door"
    WINDOW = "window"
    STAIR = "stair"
    RAILING = "railing"

    @property
    def zh_name(self) -> str:
        return _CATEGORY_ZH_NAMES[self]


_CATEGORY_ZH_NAMES: dict[Category, str] = {
    Category.BEAM: "梁",
    Category.SLAB: "板/基础/屋面",
    Category.COLUMN: "柱",
    Category.WALL: "墙",
    Category.DOOR: "门",
    Category.WINDOW: "窗/幕墙",
    Category.STAIR: "楼梯",
    Category.RAILING: "栏杆",
}

ALL_CATEGORIES: tuple[Category, ...] = tuple(Category)

OPENING_CATEGORIES: frozenset[Category] = frozenset({Category.DOOR, Category.WINDOW})
SOLID_CATEGORIES: frozenset[Category] = frozenset(
    {
        Category.BEAM,
        Category.SLAB,
        Category.COLUMN,
        Category.WALL,
        Category.STAIR,
        Category.RAILING,
    }
)


SURFACE_MODE_MERGED = "merged"
SURFACE_MODE_PER_ELEMENT = "per_element"
SURFACE_MODE_BOTH = "both"
SURFACE_MODES: tuple[str, ...] = (SURFACE_MODE_BOTH, SURFACE_MODE_MERGED, SURFACE_MODE_PER_ELEMENT)


@dataclass(slots=True)
class EvaluatorConfig:
    """Configurable parameters for geometric sampling and tolerance evaluation."""

    tolerance_m: float = 0.05
    # Surface point sampling density (points per square meter) for 6 solid categories.
    # Sampling is area-uniform over the whole category: when total_area * density exceeds
    # max_points_per_category the density is lowered for every element alike, so a large
    # slab is never under-weighted against a small one.
    surface_sample_density: float = 200.0
    # Grid spacing (meters) for door/window/curtainwall opening plane representation
    opening_sample_spacing_m: float = 0.025
    # Lower/upper bound of sampled points per category
    min_points_per_category: int = 256
    max_points_per_category: int = 150_000
    # Deterministic RNG seed for reproducible surface sampling
    random_seed: int = 42
    # How same-category solids are compared (the official wording is "compatible with reasonable
    # splitting, merging and joint handling of same-category walls/slabs/beams"):
    #   "merged"      -> outer surface of the union of same-category solids (seams, stacked layers
    #                    and overlaps between same-category elements are not sampled);
    #   "per_element" -> every element surface is sampled on its own (stricter, split-sensitive);
    #   "both"        -> compute both; the headline score is "merged", "per_element" is reported
    #                    next to it so that evaluator-convention sensitivity stays visible.
    surface_mode: str = SURFACE_MODE_BOTH
    # Probe distance (meters) used to decide whether a surface point is covered by another
    # same-category solid; gaps below this distance are treated as joined.
    merge_epsilon_m: float = 0.002
    # Extra diagnostics: plan-projection (XY only) F1 and vertical offset estimation / what-if
    plan_diagnostics: bool = True
    z_offset_diagnostics: bool = True
    # Whether to require meshes to be closed solids (watertight/manifold check)
    require_closed_solid: bool = True
    # Allowed ratio of boundary (open) edges before rejecting a mesh as non-closed
    # Some real-world BIM exports (e.g., Revit/Archicad booleans) have tiny numerical cracks;
    # keep 0.0 for strict watertightness or configurable tolerance if needed.
    max_open_edge_ratio: float = 0.0
    # Parallelism hint for ifcopenshell.geom iterator (None -> auto)
    num_threads: int | None = None


@dataclass(slots=True)
class ValidationResult:
    """Result of IFC validity and schema/geometry pre-checks."""

    is_valid: bool
    schema: str | None = None
    unit_scale_to_m: float | None = None
    valid_element_count: int = 0
    rejected_non_body_count: int = 0
    rejected_open_mesh_count: int = 0
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class DistanceStats:
    """Summary statistics of nearest-neighbor Euclidean distances (meters)."""

    mean_m: float | None = None
    median_m: float | None = None
    p90_m: float | None = None
    p95_m: float | None = None
    max_m: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class CategoryDiagnostics:
    """Detailed spatial diagnostics for one category to assist error debugging."""

    pred_to_ref_dist: DistanceStats = field(default_factory=DistanceStats)
    ref_to_pred_dist: DistanceStats = field(default_factory=DistanceStats)
    pred_bbox_min_m: list[float] | None = None
    pred_bbox_max_m: list[float] | None = None
    ref_bbox_min_m: list[float] | None = None
    ref_bbox_max_m: list[float] | None = None
    centroid_shift_m: list[float] | None = None
    # Share of sampled surface that is covered by another same-category solid (seams, stacked
    # layers, overlaps). A large value means the category is sensitive to the surface mode.
    pred_hidden_surface_ratio: float | None = None
    ref_hidden_surface_ratio: float | None = None
    # Plan-projection (XY only) agreement: high plan F1 with low 3D F1 points to an elevation
    # or height problem rather than a plan-position problem.
    plan_precision: float | None = None
    plan_recall: float | None = None
    plan_f1: float | None = None
    # Dominant vertical offset between horizontal faces: z_ref - z_pred (meters), the share of
    # compared points that agree with it, and the F1 that would result from applying it.
    z_offset_m: float | None = None
    z_offset_support: float | None = None
    f1_if_z_corrected: float | None = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        def _r(val: float | None, digits: int = 6) -> float | None:
            return None if val is None else round(val, digits)

        return {
            "pred_to_ref_dist": self.pred_to_ref_dist.to_dict(),
            "ref_to_pred_dist": self.ref_to_pred_dist.to_dict(),
            "pred_bbox_min_m": self.pred_bbox_min_m,
            "pred_bbox_max_m": self.pred_bbox_max_m,
            "ref_bbox_min_m": self.ref_bbox_min_m,
            "ref_bbox_max_m": self.ref_bbox_max_m,
            "centroid_shift_m": self.centroid_shift_m,
            "pred_hidden_surface_ratio": _r(self.pred_hidden_surface_ratio, 4),
            "ref_hidden_surface_ratio": _r(self.ref_hidden_surface_ratio, 4),
            "plan_precision": _r(self.plan_precision),
            "plan_recall": _r(self.plan_recall),
            "plan_f1": _r(self.plan_f1),
            "z_offset_m": _r(self.z_offset_m, 4),
            "z_offset_support": _r(self.z_offset_support, 4),
            "f1_if_z_corrected": _r(self.f1_if_z_corrected),
            "notes": list(self.notes),
        }


@dataclass(slots=True)
class CategoryResult:
    """Evaluation result for a single building element category."""

    category: str
    zh_name: str
    status: str  # "evaluated" | "missing" | "hallucinated" | "not_applicable"
    comparison_mode: str  # "opening_plane" | "solid_surface"
    ref_elements: int = 0
    pred_elements: int = 0
    ref_points: int = 0
    pred_points: int = 0
    ref_matched_points: int = 0
    pred_matched_points: int = 0
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0
    # Which surface mode produced precision/recall/f1 above ("merged" | "per_element")
    surface_mode: str = SURFACE_MODE_PER_ELEMENT
    # The same category scored with per-element surfaces (filled when surface_mode == "both")
    precision_per_element: float | None = None
    recall_per_element: float | None = None
    f1_per_element: float | None = None
    diagnostics: CategoryDiagnostics = field(default_factory=CategoryDiagnostics)

    def to_dict(self) -> dict[str, Any]:
        def _r(val: float | None) -> float | None:
            return None if val is None else round(val, 6)

        return {
            "category": self.category,
            "zh_name": self.zh_name,
            "status": self.status,
            "comparison_mode": self.comparison_mode,
            "surface_mode": self.surface_mode,
            "ref_elements": self.ref_elements,
            "pred_elements": self.pred_elements,
            "ref_points": self.ref_points,
            "pred_points": self.pred_points,
            "ref_matched_points": self.ref_matched_points,
            "pred_matched_points": self.pred_matched_points,
            "precision": round(self.precision, 6),
            "recall": round(self.recall, 6),
            "f1": round(self.f1, 6),
            "precision_per_element": _r(self.precision_per_element),
            "recall_per_element": _r(self.recall_per_element),
            "f1_per_element": _r(self.f1_per_element),
            "diagnostics": self.diagnostics.to_dict(),
        }


@dataclass(slots=True)
class CaseEvaluationResult:
    """Evaluation result for a single competition case (e.g., 001)."""

    case_id: str
    pred_path: str | None
    ref_path: str
    score: float
    active_categories: int
    tolerance_m: float
    pred_validation: ValidationResult
    ref_validation: ValidationResult | None = None
    categories: dict[str, CategoryResult] = field(default_factory=dict)
    elapsed_sec: float = 0.0
    # Surface mode of the headline score, and the per-element score when both were computed
    surface_mode: str = SURFACE_MODE_PER_ELEMENT
    score_per_element: float | None = None

    @property
    def score_conservative(self) -> float:
        """Lower of the merged and per-element scores (use this for acceptance gates)."""
        if self.score_per_element is None:
            return self.score
        return min(self.score, self.score_per_element)

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "pred_path": self.pred_path,
            "ref_path": self.ref_path,
            "score": round(self.score, 4),
            "score_display": round(self.score, 2),
            "surface_mode": self.surface_mode,
            "score_per_element": None if self.score_per_element is None else round(self.score_per_element, 4),
            "score_conservative": round(self.score_conservative, 4),
            "active_categories": self.active_categories,
            "tolerance_m": self.tolerance_m,
            "elapsed_sec": round(self.elapsed_sec, 3),
            "pred_validation": self.pred_validation.to_dict(),
            "ref_validation": self.ref_validation.to_dict() if self.ref_validation else None,
            "categories": {k: v.to_dict() for k, v in self.categories.items()},
        }


@dataclass(slots=True)
class ZipPackageCheck:
    """Validation result for a preliminary submission ZIP archive."""

    zip_path: str
    size_bytes: int
    max_size_bytes: int
    is_valid: bool
    found_cases: list[str] = field(default_factory=list)
    missing_cases: list[str] = field(default_factory=list)
    nested_ifc_entries: list[str] = field(default_factory=list)
    unexpected_entries: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def size_mb(self) -> float:
        return self.size_bytes / (1024 * 1024)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["size_mb"] = round(self.size_mb, 3)
        return d


@dataclass(slots=True)
class BatchEvaluationResult:
    """Aggregated evaluation result across multiple cases or a submission ZIP."""

    total_cases: int
    mean_score: float
    tolerance_m: float
    cases: list[CaseEvaluationResult] = field(default_factory=list)
    zip_check: ZipPackageCheck | None = None
    elapsed_sec: float = 0.0
    mean_score_per_element: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_cases": self.total_cases,
            "mean_score": round(self.mean_score, 4),
            "mean_score_display": round(self.mean_score, 2),
            "mean_score_per_element": (
                None if self.mean_score_per_element is None else round(self.mean_score_per_element, 4)
            ),
            "tolerance_m": self.tolerance_m,
            "elapsed_sec": round(self.elapsed_sec, 3),
            "zip_check": self.zip_check.to_dict() if self.zip_check else None,
            "cases": [c.to_dict() for c in self.cases],
        }
