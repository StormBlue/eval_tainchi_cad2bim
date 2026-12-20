"""Evaluation engine for single IFC, batch directory, and submission ZIP workflows."""

from __future__ import annotations

import tempfile
import time
import zipfile
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from ..cache import load_reference
from .geometry import (
    ExtractedCategoryGeometry,
    ModelGeometryExtraction,
    extract_model_geometry,
)
from .metrics import (
    _match_ratios,
    compute_batch_mean_score,
    compute_case_score,
    estimate_vertical_offset,
    evaluate_category_points,
    evaluate_plan_projection,
)
from .types import (
    ALL_CATEGORIES,
    OPENING_CATEGORIES,
    SURFACE_MODE_BOTH,
    SURFACE_MODE_MERGED,
    SURFACE_MODE_PER_ELEMENT,
    SURFACE_MODES,
    BatchEvaluationResult,
    CaseEvaluationResult,
    Category,
    CategoryResult,
    EvaluatorConfig,
    ValidationResult,
)
from .validator import (
    MAX_SUBMISSION_ZIP_BYTES,
    open_and_validate_ifc,
    validate_submission_zip,
)


def _extract_ifc_with_validation(
    ifc_path: Path,
    config: EvaluatorConfig,
) -> tuple[ValidationResult, ModelGeometryExtraction | None]:
    ifc_file, val = open_and_validate_ifc(ifc_path)
    if ifc_file is None or not val.is_valid:
        return val, None

    geom = extract_model_geometry(
        ifc_file,
        unit_scale=val.unit_scale_to_m or 1.0,
        config=config,
    )
    val.valid_element_count = geom.valid_element_count
    val.rejected_non_body_count = geom.rejected_non_body_count
    val.rejected_open_mesh_count = geom.rejected_open_mesh_count
    val.warnings.extend(geom.warnings)

    if geom.rejected_non_body_count > 0:
        val.warnings.append(
            f"Ignored {geom.rejected_non_body_count} element(s) with only Axis/FootPrint (no 3D Body)."
        )
    if geom.rejected_open_mesh_count > 0:
        val.warnings.append(
            f"Ignored {geom.rejected_open_mesh_count} element(s) with non-closed or degenerate 3D geometry."
        )
    if geom.valid_element_count == 0:
        val.is_valid = False
        val.errors.append(
            "No valid closed 3D Body geometry found in any of the 8 competition categories."
        )
        return val, None

    return val, geom


# Thresholds for turning diagnostics into notes
_Z_OFFSET_MIN_M = 0.02
_Z_OFFSET_MIN_SUPPORT = 0.30
_MODE_GAP_NOTE = 0.02
_PLAN_GAP_NOTE = 0.15
_PLAN_OK_F1 = 0.90


def _headline_surface_mode(cfg: EvaluatorConfig) -> str:
    return SURFACE_MODE_PER_ELEMENT if cfg.surface_mode == SURFACE_MODE_PER_ELEMENT else SURFACE_MODE_MERGED


def _add_diagnostics(
    category: Category,
    result: CategoryResult,
    p_cat: ExtractedCategoryGeometry,
    r_cat: ExtractedCategoryGeometry,
    cfg: EvaluatorConfig,
    *,
    merged: bool,
) -> None:
    """Attach plan-projection agreement and vertical offset findings to an evaluated category."""
    diag = result.diagnostics
    p_pts = p_cat.exposed_points if merged else p_cat.points
    r_pts = r_cat.exposed_points if merged else r_cat.points

    if cfg.plan_diagnostics:
        plan_p, plan_r, plan_f1 = evaluate_plan_projection(
            p_pts,
            r_pts,
            pred_triangles=p_cat.triangles,
            ref_triangles=r_cat.triangles,
            tolerance_m=cfg.tolerance_m,
        )
        diag.plan_precision, diag.plan_recall, diag.plan_f1 = plan_p, plan_r, plan_f1
        plan_gap = plan_f1 - result.f1
        if plan_f1 >= _PLAN_OK_F1 and plan_gap >= _PLAN_GAP_NOTE:
            diag.notes.append(
                f"平面投影 F1={plan_f1:.3f} 明显高于三维 F1={result.f1:.3f}：平面位置基本正确，"
                "失分主要来自标高、构件高度或竖向范围。"
            )
        elif plan_f1 < _PLAN_OK_F1 and result.f1 < _PLAN_OK_F1:
            note = f"平面投影 F1={plan_f1:.3f} 已偏低：平面位置、截面尺寸或漏建/多建是首要失分原因"
            if plan_gap >= _PLAN_GAP_NOTE:
                note += f"；三维 F1={result.f1:.3f} 更低，竖向范围另有损失，但应先修正平面"
            diag.notes.append(note + "。")

    if not cfg.z_offset_diagnostics or category in OPENING_CATEGORIES:
        return
    p_nrm = p_cat.exposed_normals if merged else p_cat.normals
    r_nrm = r_cat.exposed_normals if merged else r_cat.normals
    if p_nrm.shape[0] != p_pts.shape[0] or r_nrm.shape[0] != r_pts.shape[0]:
        return

    ref_density = r_pts.shape[0] / max(r_cat.total_surface_area_m2, 1e-9)
    radius = float(np.clip(2.0 / np.sqrt(max(ref_density, 1e-9)), 0.25, 1.5))
    dz, support = estimate_vertical_offset(p_pts, p_nrm, r_pts, r_nrm, search_radius_m=radius)
    if dz is None or support is None:
        return
    diag.z_offset_m, diag.z_offset_support = dz, support
    if abs(dz) < _Z_OFFSET_MIN_M or support < _Z_OFFSET_MIN_SUPPORT or result.f1 >= 0.98:
        return

    shifted = p_cat.shifted((0.0, 0.0, dz))
    _p, _r, f1_fixed = _match_ratios(
        shifted.exposed_points if merged else shifted.points,
        r_pts,
        shifted.triangles,
        r_cat.triangles,
        cfg.tolerance_m,
        pred_exposure=shifted.exposure_fn() if merged else None,
        ref_exposure=r_cat.exposure_fn() if merged else None,
    )
    diag.f1_if_z_corrected = f1_fixed
    diag.notes.append(
        f"水平面主导竖向偏差 Δz={dz:+.3f} m（参考 − 提交，{support * 100:.0f}% 的水平面采样点一致）；"
        f"整体按该值校正后 F1 预计 {result.f1:.3f} → {f1_fixed:.3f}，"
        "应核对建筑/结构标高基准或面层/板厚约定。"
    )


def evaluate_category_geometry(
    category: Category,
    p_cat: ExtractedCategoryGeometry,
    r_cat: ExtractedCategoryGeometry,
    cfg: EvaluatorConfig,
    *,
    diagnostics: bool = True,
) -> CategoryResult:
    """Score one category under the configured surface mode(s) and attach diagnostics."""
    if cfg.surface_mode not in SURFACE_MODES:
        raise ValueError(f"Unknown surface_mode '{cfg.surface_mode}', expected one of {SURFACE_MODES}.")

    headline_mode = _headline_surface_mode(cfg)
    is_solid = category not in OPENING_CATEGORIES
    any_hidden = is_solid and (p_cat.has_hidden_surface or r_cat.has_hidden_surface)
    use_merged = headline_mode == SURFACE_MODE_MERGED and any_hidden

    per_element: CategoryResult | None = None
    if not use_merged or cfg.surface_mode == SURFACE_MODE_BOTH:
        per_element = evaluate_category_points(
            category,
            p_cat.points,
            r_cat.points,
            pred_elements=p_cat.element_count,
            ref_elements=r_cat.element_count,
            tolerance_m=cfg.tolerance_m,
            pred_triangles=p_cat.triangles,
            ref_triangles=r_cat.triangles,
        )

    if use_merged:
        result = evaluate_category_points(
            category,
            p_cat.exposed_points,
            r_cat.exposed_points,
            pred_elements=p_cat.element_count,
            ref_elements=r_cat.element_count,
            tolerance_m=cfg.tolerance_m,
            pred_triangles=p_cat.triangles,
            ref_triangles=r_cat.triangles,
            pred_exposure=p_cat.exposure_fn(),
            ref_exposure=r_cat.exposure_fn(),
        )
    else:
        assert per_element is not None
        result = per_element
    result.surface_mode = headline_mode

    if cfg.surface_mode == SURFACE_MODE_BOTH and per_element is not None:
        result.precision_per_element = per_element.precision
        result.recall_per_element = per_element.recall
        result.f1_per_element = per_element.f1

    if result.status != "evaluated":
        return result

    diag = result.diagnostics
    if is_solid and cfg.surface_mode != SURFACE_MODE_PER_ELEMENT:
        diag.pred_hidden_surface_ratio = p_cat.hidden_surface_ratio
        diag.ref_hidden_surface_ratio = r_cat.hidden_surface_ratio
    if result.f1_per_element is not None and abs(result.f1 - result.f1_per_element) >= _MODE_GAP_NOTE:
        diag.notes.append(
            f"同类合并外表面口径 F1={result.f1:.3f}，逐构件表面口径 F1={result.f1_per_element:.3f}："
            "该类得分对同类构件的拆分/叠层/搭接方式敏感，线上口径未知，建议用探针提交确认后再定建模粒度。"
        )
    if diagnostics:
        _add_diagnostics(category, result, p_cat, r_cat, cfg, merged=use_merged)
    return result


def score_extractions(
    pred_geom: ModelGeometryExtraction,
    ref_geom: ModelGeometryExtraction,
    cfg: EvaluatorConfig,
    *,
    diagnostics: bool = True,
) -> tuple[dict[str, CategoryResult], float, int, float | None]:
    """Score two extracted models: (category results, score, active categories, per-element score)."""
    category_results: dict[str, CategoryResult] = {}
    for cat in ALL_CATEGORIES:
        category_results[cat.value] = evaluate_category_geometry(
            cat,
            pred_geom.categories[cat],
            ref_geom.categories[cat],
            cfg,
            diagnostics=diagnostics,
        )
    score, c_active = compute_case_score(category_results)

    score_per_element: float | None = None
    if cfg.surface_mode == SURFACE_MODE_BOTH and c_active > 0:
        f1s = [
            res.f1 if res.f1_per_element is None else res.f1_per_element
            for res in category_results.values()
            if res.status != "not_applicable"
        ]
        score_per_element = (100.0 / c_active) * sum(f1s)
    return category_results, score, c_active, score_per_element


def evaluate_single_case(
    pred_path: Path | None,
    ref_path: Path,
    *,
    case_id: str | None = None,
    config: EvaluatorConfig | None = None,
    ref_cache_dir: Path | None = None,
) -> CaseEvaluationResult:
    """Evaluate one predicted IFC model against a reference IFC model."""
    t0 = time.perf_counter()
    cfg = config or EvaluatorConfig()
    cid = case_id or (pred_path.stem if pred_path else ref_path.parent.name)
    headline_mode = _headline_surface_mode(cfg)

    ref_val, ref_geom = load_reference(ref_cache_dir, "geometry", lambda: _extract_ifc_with_validation(ref_path, cfg))
    if ref_geom is None or not ref_val.is_valid:
        raise ValueError(
            f"Reference IFC '{ref_path}' is invalid: {'; '.join(ref_val.errors)}"
        )

    if pred_path is None:
        pred_val = ValidationResult(is_valid=False, errors=["Submission IFC file is missing."])
        pred_geom = None
    else:
        pred_val, pred_geom = _extract_ifc_with_validation(pred_path, cfg)

    if pred_geom is None or not pred_val.is_valid:
        # Build zeroed category breakdown against reference so diagnostics remain visible
        cats: dict[str, CategoryResult] = {}
        empty_pts = ref_geom.categories[ALL_CATEGORIES[0]].points[:0]
        for cat in ALL_CATEGORIES:
            r_cat = ref_geom.categories[cat]
            cats[cat.value] = evaluate_category_points(
                cat,
                empty_pts,
                r_cat.points,
                pred_elements=0,
                ref_elements=r_cat.element_count,
                tolerance_m=cfg.tolerance_m,
            )
        _, c_active = compute_case_score(cats)
        return CaseEvaluationResult(
            case_id=cid,
            pred_path=str(pred_path) if pred_path else None,
            ref_path=str(ref_path),
            score=0.0,
            active_categories=c_active,
            tolerance_m=cfg.tolerance_m,
            pred_validation=pred_val,
            ref_validation=ref_val,
            categories=cats,
            elapsed_sec=time.perf_counter() - t0,
            surface_mode=headline_mode,
            score_per_element=0.0 if cfg.surface_mode == SURFACE_MODE_BOTH else None,
        )

    category_results, score, c_active, score_per_element = score_extractions(pred_geom, ref_geom, cfg)
    return CaseEvaluationResult(
        case_id=cid,
        pred_path=str(pred_path),
        ref_path=str(ref_path),
        score=score,
        active_categories=c_active,
        tolerance_m=cfg.tolerance_m,
        pred_validation=pred_val,
        ref_validation=ref_val,
        categories=category_results,
        elapsed_sec=time.perf_counter() - t0,
        surface_mode=headline_mode,
        score_per_element=score_per_element,
    )


def _mean_per_element(cases: Sequence[CaseEvaluationResult], expected_count: int) -> float | None:
    """Mean per-element score over a batch, or None when it was not computed."""
    values = [c.score_per_element for c in cases]
    if not values or any(v is None for v in values):
        return None
    return compute_batch_mean_score([float(v) for v in values if v is not None], expected_count=expected_count)


def discover_case_ids(ref_dir: Path, ref_pattern: str = "{id}/reference.ifc") -> list[str]:
    """Discover sorted case IDs under ref_dir matching ref_pattern."""
    case_ids: list[str] = []
    if not ref_dir.is_dir():
        return case_ids

    if "/" in ref_pattern.replace("\\", "/"):
        for child in sorted(ref_dir.iterdir()):
            if child.is_dir():
                candidate = ref_dir / ref_pattern.format(id=child.name)
                if candidate.is_file():
                    case_ids.append(child.name)
    else:
        for child in sorted(ref_dir.glob("*.ifc")):
            case_ids.append(child.stem)
    return case_ids


def evaluate_batch_directory(
    pred_dir: Path,
    ref_dir: Path,
    *,
    case_ids: Sequence[str] | None = None,
    pred_pattern: str = "{id}.ifc",
    ref_pattern: str = "{id}/reference.ifc",
    config: EvaluatorConfig | None = None,
    on_case_done: Callable[[int, int, CaseEvaluationResult], None] | None = None,
) -> BatchEvaluationResult:
    """Evaluate a directory of predicted IFC files against a directory of reference IFC files."""
    t0 = time.perf_counter()
    cfg = config or EvaluatorConfig()

    ids = list(case_ids) if case_ids is not None else discover_case_ids(ref_dir, ref_pattern)
    if not ids:
        raise ValueError(f"No reference cases found in '{ref_dir}' with pattern '{ref_pattern}'.")

    cases: list[CaseEvaluationResult] = []
    total = len(ids)
    for idx, cid in enumerate(ids, start=1):
        ref_file = ref_dir / ref_pattern.format(id=cid)
        pred_file = pred_dir / pred_pattern.format(id=cid)
        res = evaluate_single_case(
            pred_file if pred_file.exists() else None,
            ref_file,
            case_id=cid,
            config=cfg,
        )
        cases.append(res)
        if on_case_done is not None:
            on_case_done(idx, total, res)

    mean_score = compute_batch_mean_score([c.score for c in cases], expected_count=len(ids))
    return BatchEvaluationResult(
        total_cases=len(ids),
        mean_score=mean_score,
        tolerance_m=cfg.tolerance_m,
        cases=cases,
        elapsed_sec=time.perf_counter() - t0,
        mean_score_per_element=_mean_per_element(cases, len(ids)),
    )


def evaluate_submission_zip(
    zip_path: Path,
    ref_dir: Path | None = None,
    *,
    expected_case_ids: Sequence[str] | None = None,
    ref_pattern: str = "{id}/reference.ifc",
    max_size_bytes: int = MAX_SUBMISSION_ZIP_BYTES,
    config: EvaluatorConfig | None = None,
) -> BatchEvaluationResult:
    """Validate and optionally score a competition submission ZIP archive.

    When ref_dir is provided, scores every expected case against reference IFCs (missing or
    nested-only cases score 0). When ref_dir is None, validates ZIP compliance and runs full
    IFC schema/unit/Body-geometry pre-checks on every root <id>.ifc inside the archive.
    """
    t0 = time.perf_counter()
    cfg = config or EvaluatorConfig()

    if expected_case_ids is not None:
        ids = list(expected_case_ids)
    elif ref_dir is not None:
        ids = discover_case_ids(ref_dir, ref_pattern)
    else:
        ids = [f"{i:03d}" for i in range(1, 11)]

    zip_check = validate_submission_zip(zip_path, expected_case_ids=ids, max_size_bytes=max_size_bytes)
    cases: list[CaseEvaluationResult] = []

    if not zipfile.is_zipfile(zip_path):
        return BatchEvaluationResult(
            total_cases=len(ids),
            mean_score=0.0,
            tolerance_m=cfg.tolerance_m,
            cases=[],
            zip_check=zip_check,
            elapsed_sec=time.perf_counter() - t0,
        )

    with tempfile.TemporaryDirectory(prefix="cad2bim_zip_") as tmpdir:
        tmp_root = Path(tmpdir)
        extracted: dict[str, Path] = {}
        with zipfile.ZipFile(zip_path, "r") as zf:
            for info in zf.infolist():
                norm = info.filename.replace("\\", "/")
                if info.is_dir() or "/" in norm or not norm.lower().endswith(".ifc"):
                    continue
                cid = Path(norm).stem
                if cid in ids:
                    out_file = tmp_root / f"{cid}.ifc"
                    out_file.write_bytes(zf.read(info.filename))
                    extracted[cid] = out_file

        if ref_dir is not None:
            for cid in ids:
                ref_file = ref_dir / ref_pattern.format(id=cid)
                pred_file = extracted.get(cid)
                res = evaluate_single_case(pred_file, ref_file, case_id=cid, config=cfg)
                cases.append(res)
            mean_score = compute_batch_mean_score([c.score for c in cases], expected_count=len(ids))
        else:
            # Validation-only mode (useful for preliminary 001~010 ZIP pre-flight before upload)
            for cid in ids:
                pred_file = extracted.get(cid)
                if pred_file is None:
                    val = ValidationResult(is_valid=False, errors=[f"Missing root {cid}.ifc in ZIP."])
                else:
                    val, _ = _extract_ifc_with_validation(pred_file, cfg)
                cases.append(
                    CaseEvaluationResult(
                        case_id=cid,
                        pred_path=f"{zip_path.name}!/{cid}.ifc" if pred_file else None,
                        ref_path="<validation-only>",
                        score=0.0,
                        active_categories=0,
                        tolerance_m=cfg.tolerance_m,
                        pred_validation=val,
                    )
                )
            mean_score = 0.0

    return BatchEvaluationResult(
        total_cases=len(ids),
        mean_score=mean_score,
        tolerance_m=cfg.tolerance_m,
        cases=cases,
        zip_check=zip_check,
        elapsed_sec=time.perf_counter() - t0,
        mean_score_per_element=_mean_per_element(cases, len(ids)) if ref_dir is not None else None,
    )
