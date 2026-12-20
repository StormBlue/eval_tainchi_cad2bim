"""8-category IFC element classification with stair/curtainwall/railing hierarchy rules."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .types import Category

# Direct explicit primary IFC classes (checked before parent inheritance, except IfcSlab)
_EXPLICIT_PRIMARY_MAP: tuple[tuple[str, Category], ...] = (
    ("IfcBeam", Category.BEAM),
    ("IfcColumn", Category.COLUMN),
    ("IfcWall", Category.WALL),  # includes IfcWallStandardCase, IfcWallElementedCase
    ("IfcDoor", Category.DOOR),  # includes IfcDoorStandardCase, curtain-wall doors
    ("IfcWindow", Category.WINDOW),  # includes IfcWindowStandardCase
    ("IfcCurtainWall", Category.WINDOW),
    ("IfcStairFlight", Category.STAIR),
    ("IfcStair", Category.STAIR),
    ("IfcRailing", Category.RAILING),  # includes railings decomposed under IfcStair
    ("IfcFooting", Category.SLAB),
    ("IfcRoof", Category.SLAB),
)

# Generic sub-element types that inherit category from their aggregate/nest parent
_INHERITABLE_SUBELEMENT_TYPES: tuple[str, ...] = (
    "IfcMember",
    "IfcPlate",
    "IfcBuildingElementPart",
    "IfcDiscreteAccessory",
    "IfcFastener",
    "IfcMechanicalFastener",
    "IfcBuildingElementProxy",
)

# Products outside the 8 competition modeling categories
_EXCLUDED_TYPES: tuple[str, ...] = (
    "IfcSpatialStructureElement",
    "IfcOpeningElement",
    "IfcFeatureElement",
    "IfcVirtualElement",
    "IfcGrid",
    "IfcAnnotation",
    "IfcSpace",
    "IfcRamp",
    "IfcRampFlight",
)


@dataclass(slots=True)
class ClassifiedElement:
    """An IFC element mapped to one of the 8 competition categories."""

    element: Any
    category: Category
    # Non-None when element is an IfcCurtainWall or a non-door sub-element of an IfcCurtainWall
    curtain_wall_id: int | None = None
    # Logical parent ID (for counting/diagnostics when sub-elements are aggregated)
    logical_parent_id: int | None = None


def get_decomposition_parents(element: Any) -> list[Any]:
    """Walk upward along IfcRelAggregates (Decomposes) and IfcRelNests (Nests)."""
    parents: list[Any] = []
    seen: set[int] = {element.id()}
    cur = element

    while cur is not None:
        parent = None
        for rel in getattr(cur, "Decomposes", None) or []:
            relating = getattr(rel, "RelatingObject", None)
            if relating is not None:
                parent = relating
                break
        if parent is None:
            for rel in getattr(cur, "Nests", None) or []:
                relating = getattr(rel, "RelatingObject", None)
                if relating is not None:
                    parent = relating
                    break
        if parent is None or parent.id() in seen:
            break
        if parent.is_a("IfcSpatialStructureElement") or parent.is_a("IfcProject"):
            break
        seen.add(parent.id())
        parents.append(parent)
        cur = parent

    return parents


def _classify_slab(element: Any, parents: list[Any]) -> Category:
    """Classify IfcSlab: LANDING or decomposed under IfcStair -> STAIR, else SLAB."""
    predefined = str(getattr(element, "PredefinedType", "") or "").upper()
    if predefined == "LANDING":
        return Category.STAIR
    for parent in parents:
        if parent.is_a("IfcStair"):
            return Category.STAIR
    return Category.SLAB


def _classify_direct(element: Any, parents: list[Any]) -> Category | None:
    """Classify an element by its own IFC class (excluding generic sub-element inheritance)."""
    for excluded in _EXCLUDED_TYPES:
        if element.is_a(excluded):
            return None

    if element.is_a("IfcSlab"):
        return _classify_slab(element, parents)

    for ifc_type, cat in _EXPLICIT_PRIMARY_MAP:
        if element.is_a(ifc_type):
            return cat

    return None


def classify_element(element: Any) -> ClassifiedElement | None:
    """Classify an IfcProduct into one of the 8 competition categories, or None if out of scope.

    Rules verified against competition specs and 001~005 reference.ifc:
    1. Explicit primary classes take precedence over parent containers:
       - IfcRailing under IfcStair -> RAILING (not STAIR)
       - IfcDoor under IfcCurtainWall -> DOOR (not WINDOW)
    2. IfcSlab -> STAIR when PredefinedType == LANDING or aggregated/nested under IfcStair;
       otherwise SLAB (FLOOR, BASESLAB, ROOF, etc.).
    3. Generic sub-elements (IfcMember, IfcPlate, IfcBuildingElementPart, etc.) inherit their
       category from the nearest classified aggregate/nest ancestor (e.g., IfcCurtainWall -> WINDOW,
       IfcRailing -> RAILING, IfcSlab -> SLAB/STAIR, IfcWall -> WALL).
    """
    for excluded in _EXCLUDED_TYPES:
        if element.is_a(excluded):
            return None

    parents = get_decomposition_parents(element)

    direct = _classify_direct(element, parents)
    if direct is not None:
        cw_id = element.id() if element.is_a("IfcCurtainWall") else None
        return ClassifiedElement(
            element=element,
            category=direct,
            curtain_wall_id=cw_id,
            logical_parent_id=element.id(),
        )

    # Generic sub-element: inherit from nearest classified ancestor
    if any(element.is_a(sub_t) for sub_t in _INHERITABLE_SUBELEMENT_TYPES):
        for idx, ancestor in enumerate(parents):
            ancestor_parents = parents[idx + 1 :]
            anc_cat = _classify_direct(ancestor, ancestor_parents)
            if anc_cat is not None:
                cw_id = ancestor.id() if ancestor.is_a("IfcCurtainWall") else None
                return ClassifiedElement(
                    element=element,
                    category=anc_cat,
                    curtain_wall_id=cw_id,
                    logical_parent_id=ancestor.id(),
                )

    return None
