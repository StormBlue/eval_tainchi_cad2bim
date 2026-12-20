"""四套原始评分器的独立调用和结果标准化。"""
import argparse
import hashlib
import importlib.metadata
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

from .scorers.cache import THREADS, digest

ALGORITHMS = ("GHT", "KY", "ZHJZ", "GY")
QUESTIONS = ("001", "002", "003", "004", "005")
CATEGORIES = ("beam", "slab", "column", "wall", "door", "window", "stair", "railing")
PARAMETERS = {
    "GHT": {"tolerance": 0.05, "surface_mode": "both"},
    "KY": {"tolerance": 0.05, "spacing": 0.055},
    "ZHJZ": {"tol": 0.05, "spacing": 0.25, "distance_upper_bound": 0.175},
    "GY": {"tolerance_m": 0.05, "spacing_m": 0.05},
}


def version(algorithm: str) -> str:
    source = Path(__file__).parent / "scorers" / algorithm.lower()
    md = hashlib.sha256()
    for file in sorted(source.glob("*.py")):
        md.update(file.read_bytes())
    for package in ("ifcopenshell", "numpy", "scipy", "shapely"):
        md.update(importlib.metadata.version(package).encode())
    return md.hexdigest()[:16]


def cache_path(root: Path | None, algorithm: str, ref: Path, mode: str, params: dict) -> Path | None:
    if root is None:
        return None
    key = hashlib.sha256(json.dumps([version(algorithm), digest(ref), mode, params, THREADS], sort_keys=True).encode()).hexdigest()
    return root / algorithm / key


def identify_invalid(path: Path) -> str | None:
    import ifcopenshell
    import ifcopenshell.geom
    try:
        model = ifcopenshell.open(str(path))
    except (ifcopenshell.Error, RuntimeError, OSError, ValueError) as exc:
        return f"IFC 无法解析（{type(exc).__name__}）"
    if model.schema.upper() not in ("IFC2X3", "IFC4"):
        return "IFC 版本无效"
    settings = ifcopenshell.geom.settings()
    # 仅检测至少一个实际可解析的三维构件，不以任何评分器的特有规则替代其他算法。
    for kind in ("IfcBeam", "IfcSlab", "IfcFooting", "IfcRoof", "IfcColumn", "IfcWall", "IfcDoor", "IfcWindow", "IfcCurtainWall", "IfcStair", "IfcStairFlight", "IfcRailing", "IfcMember", "IfcBuildingElementPart", "IfcPlate", "IfcDiscreteAccessory", "IfcFastener", "IfcMechanicalFastener", "IfcBuildingElementProxy"):
        for element in model.by_type(kind):
            if not getattr(element, "Representation", None):
                continue
            try:
                shape = ifcopenshell.geom.create_shape(settings, element)
                if len(shape.geometry.faces):
                    return None
            except (ifcopenshell.Error, RuntimeError, ValueError):
                continue
    return "未发现有效三维构件"


def normalize_categories(raw: dict) -> dict:
    lower = {k.lower(): v for k, v in raw.items()}
    result = {}
    for category in CATEGORIES:
        item = lower.get(category)
        if item is None:
            result[category] = {"status": "not_applicable", "precision": None, "recall": None, "f1": None}
            continue
        excluded = item.get("status") in ("excluded", "not_applicable") or item.get("active") is False
        pred_count = next((item[k] for k in ("pred_points", "n_pred", "pred_pts", "pred_cnt") if k in item), None)
        ref_count = next((item[k] for k in ("ref_points", "n_ref", "ref_pts", "ref_cnt") if k in item), None)
        status = item.get("status") or ("missing" if pred_count == 0 and ref_count else "fabricated" if ref_count == 0 and pred_count else "scored")
        if excluded:
            status = "not_applicable"
        result[category] = {**item, "status": status,
            "precision": None if excluded else item.get("precision", item.get("prec")),
            "recall": None if excluded else item.get("recall", item.get("rec")),
            "f1": None if excluded else item.get("f1")}
    return result


def zero_result(algorithm: str, reason: str) -> dict:
    names = {"GHT": ("合并", "逐构件", "保守"), "KY": ("默认",), "ZHJZ": ("默认",), "GY": ("Parity", "Legacy")}
    return {"algorithm": algorithm, "version": version(algorithm), "score": 0.0, "valid": False,
            "reason": reason, "modes": {name: {"score": 0.0, "categories": {}} for name in names[algorithm]},
            "parameters": PARAMETERS[algorithm], "raw": {}}


def valid_result(algorithm: str, pred: Path, ref: Path, cache: Path | None) -> dict:
    if not ref.is_file():
        raise FileNotFoundError("参考模型缺失")
    params = PARAMETERS[algorithm]
    common = {"algorithm": algorithm, "version": version(algorithm), "parameters": params}
    if algorithm == "GHT":
        from .scorers.ght.engine import evaluate_single_case
        from .scorers.ght.types import EvaluatorConfig
        cfg = EvaluatorConfig(surface_mode="both", num_threads=THREADS)
        report = evaluate_single_case(pred, ref, config=cfg, ref_cache_dir=cache_path(cache, algorithm, ref, "both", asdict(cfg)))
        raw = report.to_dict()
        categories = normalize_categories(raw["categories"])
        per = {k: {**v, **{metric: v.get(f"{metric}_per_element") if v.get(f"{metric}_per_element") is not None else v[metric] for metric in ("precision", "recall", "f1")}} for k, v in categories.items()}
        modes = {"合并": {"score": report.score, "categories": categories},
                 "逐构件": {"score": report.score_per_element or 0.0, "categories": per},
                 "保守": {"score": report.score_conservative, "categories": {}}}
        score, valid, reason = report.score_conservative, report.pred_validation.is_valid, "；".join(report.pred_validation.errors)
    elif algorithm == "KY":
        from .scorers.ky.evaluator import evaluate_ifc
        raw = evaluate_ifc(pred, ref, **params, ref_cache_dir=cache_path(cache, algorithm, ref, "default", params))
        score, valid = raw["score"], raw["valid"]
        reason = "模型未通过 KY 几何或文件检查" if not valid else None
        modes = {"默认": {"score": score, "categories": normalize_categories(raw["categories"]) if valid else {}}}
    elif algorithm == "ZHJZ":
        from .scorers.zhjz.eval_official import eval_official
        raw = eval_official(str(pred), str(ref), tol=0.05, spacing=0.25, verbose=False, ref_cache_dir=cache_path(cache, algorithm, ref, "default", params))
        score, valid, reason = raw["score"], True, None
        modes = {"默认": {"score": score, "categories": normalize_categories(raw["classes"])}}
    else:
        from .scorers.gy.scorer import score_ifc
        raw = {}
        modes = {}
        for name, solid in (("Parity", True), ("Legacy", False)):
            kwargs = {**params, "solid_slab_stair": solid}
            res = score_ifc(pred, ref, **kwargs, cache_dir=cache_path(cache, algorithm, ref, name, kwargs))
            raw[name] = res
            modes[name] = {"score": res["total_score"], "categories": normalize_categories(res["classes"]), "diagnosis": res["diagnosis"]}
        score, valid, reason = raw["Parity"]["total_score"], raw["Parity"]["pred_valid"], raw["Parity"]["pred_error"]
    if not math.isfinite(score) or not -1e-8 <= score <= 100.00000001:
        raise ValueError("评分器返回无效分数")
    return {**common, "score": score, "valid": valid, "reason": reason, "modes": modes, "raw": raw}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("algorithm", choices=(*ALGORITHMS, "validate"))
    parser.add_argument("pred", type=Path)
    parser.add_argument("ref", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    start = time.monotonic()
    if args.algorithm == "validate":
        result = {"reason": identify_invalid(args.pred)}
    else:
        result = valid_result(args.algorithm, args.pred, args.ref, args.cache)
        result["elapsed_seconds"] = round(time.monotonic() - start, 3)
    args.output.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
