"""IFC validity checks, unit resolution, Body-representation filtering, and ZIP checks."""

from __future__ import annotations

import math
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import ifcopenshell
import ifcopenshell.util.unit

from .types import ValidationResult, ZipPackageCheck

ALLOWED_SCHEMAS: frozenset[str] = frozenset({"IFC2X3", "IFC4"})
MAX_SUBMISSION_ZIP_BYTES: int = 100 * 1024 * 1024  # 100 MB
NON_SOLID_REP_TYPES: frozenset[str] = frozenset(
    {
        "Curve2D",
        "Curve3D",
        "GeometricCurveSet",
        "Annotation2D",
        "BoundingBox",
        "Point",
        "PointCloud",
        "LightSource",
        "SectionedSpine",
    }
)


def open_and_validate_ifc(ifc_path: Path) -> tuple[ifcopenshell.file | None, ValidationResult]:
    """Open an IFC file and perform schema + unit pre-validation."""
    if not ifc_path.exists():
        return None, ValidationResult(
            is_valid=False,
            errors=[f"IFC file does not exist: {ifc_path}"],
        )
    if ifc_path.stat().st_size == 0:
        return None, ValidationResult(
            is_valid=False,
            errors=[f"IFC file is empty (0 bytes): {ifc_path}"],
        )

    try:
        ifc_file = ifcopenshell.open(str(ifc_path))
    except Exception as exc:
        return None, ValidationResult(
            is_valid=False,
            errors=[f"Failed to parse IFC file ({type(exc).__name__}): {exc}"],
        )

    schema = str(getattr(ifc_file, "schema", "") or "").upper()
    errors: list[str] = []
    warnings: list[str] = []

    if schema not in ALLOWED_SCHEMAS:
        errors.append(
            f"Unsupported IFC schema '{schema}': only IFC2X3 and IFC4 are supported (IFC4X3 is prohibited)."
        )

    has_length_unit = False
    for ua in ifc_file.by_type("IfcUnitAssignment"):
        for unit in getattr(ua, "Units", None) or []:
            if getattr(unit, "UnitType", None) == "LENGTHUNIT":
                has_length_unit = True
                break
        if has_length_unit:
            break

    try:
        unit_scale = float(ifcopenshell.util.unit.calculate_unit_scale(ifc_file))
    except Exception as exc:
        unit_scale = 0.0
        errors.append(f"Failed to determine length unit scale: {exc}")

    if not math.isfinite(unit_scale) or unit_scale <= 0.0:
        errors.append(f"Invalid length unit scale to meters: {unit_scale}")

    if not has_length_unit:
        warnings.append(
            "No explicit LENGTHUNIT found in IfcUnitAssignment; defaulting to meters (scale=1.0)."
        )

    if errors:
        return None, ValidationResult(
            is_valid=False,
            schema=schema or None,
            unit_scale_to_m=unit_scale if math.isfinite(unit_scale) and unit_scale > 0 else None,
            errors=errors,
            warnings=warnings,
        )

    return ifc_file, ValidationResult(
        is_valid=True,
        schema=schema,
        unit_scale_to_m=unit_scale,
        warnings=warnings,
    )


def get_body_representations(element: Any) -> list[Any]:
    """Return all valid 3D Body IfcShapeRepresentation instances on an element."""
    prod_rep = getattr(element, "Representation", None)
    if prod_rep is None:
        return []
    reps = getattr(prod_rep, "Representations", None) or []
    body_reps: list[Any] = []
    for rep in reps:
        rid = str(getattr(rep, "RepresentationIdentifier", "") or "").strip().lower()
        if rid != "body":
            continue
        rtype = str(getattr(rep, "RepresentationType", "") or "").strip()
        if rtype in NON_SOLID_REP_TYPES:
            continue
        items = getattr(rep, "Items", None) or []
        if not items:
            continue
        body_reps.append(rep)
    return body_reps


def has_valid_body_representation(element: Any) -> bool:
    """Check whether an IFC product declares a 3D Body representation (not Axis/FootPrint only)."""
    return len(get_body_representations(element)) > 0


def has_only_non_body_representation(element: Any) -> bool:
    """Return True if the element has shape representations, none of which is a 3D Body."""
    prod_rep = getattr(element, "Representation", None)
    if prod_rep is None:
        return False
    reps = getattr(prod_rep, "Representations", None) or []
    if not reps:
        return False
    return not has_valid_body_representation(element)


def validate_submission_zip(
    zip_path: Path,
    expected_case_ids: Sequence[str] | None = None,
    max_size_bytes: int = MAX_SUBMISSION_ZIP_BYTES,
) -> ZipPackageCheck:
    """Validate a competition submission ZIP against packaging and size rules."""
    expected = list(expected_case_ids) if expected_case_ids is not None else [f"{i:03d}" for i in range(1, 11)]
    expected_set = set(expected)

    if not zip_path.exists():
        return ZipPackageCheck(
            zip_path=str(zip_path),
            size_bytes=0,
            max_size_bytes=max_size_bytes,
            is_valid=False,
            missing_cases=expected,
            errors=[f"ZIP file does not exist: {zip_path}"],
        )

    size_bytes = zip_path.stat().st_size
    errors: list[str] = []
    warnings: list[str] = []

    if size_bytes > max_size_bytes:
        errors.append(
            f"ZIP size {size_bytes / (1024 * 1024):.2f} MB exceeds limit "
            f"{max_size_bytes / (1024 * 1024):.0f} MB."
        )

    if not zipfile.is_zipfile(zip_path):
        errors.append(f"File is not a valid ZIP archive: {zip_path}")
        return ZipPackageCheck(
            zip_path=str(zip_path),
            size_bytes=size_bytes,
            max_size_bytes=max_size_bytes,
            is_valid=False,
            missing_cases=expected,
            errors=errors,
        )

    found_cases: list[str] = []
    nested_ifc_entries: list[str] = []
    unexpected_entries: list[str] = []

    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            name = info.filename
            if info.is_dir() or name.endswith("/"):
                continue
            norm = name.replace("\\", "/")
            if "/" in norm:
                if norm.lower().endswith(".ifc"):
                    nested_ifc_entries.append(norm)
                else:
                    unexpected_entries.append(norm)
                continue

            if norm.lower().endswith(".ifc"):
                stem = Path(norm).stem
                if stem in expected_set:
                    found_cases.append(stem)
                else:
                    unexpected_entries.append(norm)
            else:
                unexpected_entries.append(norm)

    found_set = set(found_cases)
    missing_cases = [cid for cid in expected if cid not in found_set]

    if nested_ifc_entries:
        errors.append(
            f"Found {len(nested_ifc_entries)} nested IFC file(s) inside folders "
            "(all <id>.ifc files must be placed directly in ZIP root)."
        )
    if missing_cases:
        warnings.append(
            f"Missing {len(missing_cases)} expected root IFC file(s): {', '.join(missing_cases)} (missing cases score 0)."
        )
    if unexpected_entries:
        warnings.append(
            f"Found {len(unexpected_entries)} unexpected entry(ies) in ZIP archive."
        )

    return ZipPackageCheck(
        zip_path=str(zip_path),
        size_bytes=size_bytes,
        max_size_bytes=max_size_bytes,
        is_valid=len(errors) == 0,
        found_cases=sorted(found_set),
        missing_cases=missing_cases,
        nested_ifc_entries=sorted(nested_ifc_entries),
        unexpected_entries=sorted(unexpected_entries),
        errors=errors,
        warnings=warnings,
    )
