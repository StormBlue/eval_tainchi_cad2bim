"""原始入口与独立评分器对照回归（需本地 eval_references）。"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
REFS = ROOT / "eval_references"
SAMPLES = REFS / "CAD2BIM_01_GHT/datasets/AI4E-2026-sample-cad2bim"
sys.path.insert(0, str(ROOT / "backend"))
from app.scoring import ALGORITHMS, QUESTIONS, valid_result

ORIGINALS = {
    "GHT": ("CAD2BIM_01_GHT/src", "from cad2bim.evaluator.engine import evaluate_single_case; from cad2bim.evaluator.types import EvaluatorConfig; r=evaluate_single_case(p,r,config=EvaluatorConfig(surface_mode='both',num_threads=2)); out={'score':r.score_conservative,'modes':[r.score,r.score_per_element],'categories':[r.to_dict()['categories']]}"),
    "KY": ("CAD2BIM-532538-main_KY/CAD2BIM_Start", "from cad2bim.evaluator import evaluate_ifc; x=evaluate_ifc(p,r); out={'score':x['score'],'categories':[x['categories']]}"),
    "ZHJZ": ("cad2bim_eval_pkg_ZHJZ", "from eval_official import eval_official; x=eval_official(str(p),str(r),tol=.05,spacing=.25,verbose=False); out={'score':x['score'],'categories':[x['classes']]}"),
    "GY": ("cad2bim_local_scorer_GY", "from tools.scorer import score_ifc; x=score_ifc(p,r,solid_slab_stair=True); y=score_ifc(p,r,solid_slab_stair=False); out={'score':x['total_score'],'modes':[x['total_score'],y['total_score']],'categories':[x['classes'],y['classes']]}"),
}


def original(name, pred, ref):
    path, code = ORIGINALS[name]
    script = f"import os,json,sys; from pathlib import Path; os.cpu_count=lambda:{1 if name == 'GY' else 2}; p,r=map(Path,sys.argv[1:]); " + code + "; print(json.dumps(out))"
    env = {**os.environ, "PYTHONPATH": str(REFS / path), "PYTHONDONTWRITEBYTECODE": "1"}
    return json.loads(subprocess.check_output([sys.executable, "-c", script, str(pred), str(ref)], env=env, text=True).splitlines()[-1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--altered-only", action="store_true")
    parser.add_argument("--algorithm", choices=ALGORITHMS)
    args = parser.parse_args()
    import ifcopenshell
    with tempfile.TemporaryDirectory() as tmp:
        cache = Path(tmp) / "cache"
        ref = SAMPLES / "001/reference.ifc"
        model = ifcopenshell.open(str(ref))
        for wall in model.by_type("IfcWall")[::2]:
            model.remove(wall)
        # 部分缺失与一块板的偏移，用于比较四套几何采样的真实分差。
        import ifcopenshell.util.unit
        scale = ifcopenshell.util.unit.calculate_unit_scale(model)
        for slab in model.by_type("IfcSlab"):
            placement = getattr(slab, "ObjectPlacement", None)
            relative = getattr(placement, "RelativePlacement", None)
            location = getattr(relative, "Location", None)
            if location and len(location.Coordinates) >= 2:
                coordinates = list(location.Coordinates)
                coordinates[0] += 0.10 / scale
                location.Coordinates = tuple(coordinates)
                break
        altered = Path(tmp) / "altered.ifc"
        model.write(str(altered))
        pairs = ([] if args.altered_only else [(q, SAMPLES / q / "reference.ifc") for q in (("001", "002") if args.quick else QUESTIONS)]) + [("001", altered)]
        for question, pred in pairs:
            ref = SAMPLES / question / "reference.ifc"
            for name in ((args.algorithm,) if args.algorithm else ALGORITHMS):
                start = time.monotonic()
                a = original(name, pred, ref)
                original_seconds = time.monotonic() - start
                start = time.monotonic()
                b = valid_result(name, pred, ref, cache)
                cold_seconds = time.monotonic() - start
                start = time.monotonic()
                hot = valid_result(name, pred, ref, cache)
                hot_seconds = time.monotonic() - start
                raw = b["raw"]
                categories = [raw["categories"]] if name in ("GHT", "KY") else [raw["classes"]] if name == "ZHJZ" else [raw["Parity"]["classes"], raw["Legacy"]["classes"]]
                warm = hot["raw"]
                warm_categories = [warm["categories"]] if name in ("GHT", "KY") else [warm["classes"]] if name == "ZHJZ" else [warm["Parity"]["classes"], warm["Legacy"]["classes"]]
                for expected, observed, repeated in zip(a.pop("categories"), categories, warm_categories, strict=True):
                    assert expected.keys() == observed.keys()
                    for category, metrics in expected.items():
                        for key in ("status", "precision", "recall", "f1", "prec", "rec", "precision_per_element", "recall_per_element", "f1_per_element", "active", "pred_points", "ref_points", "n_pred", "n_ref", "pred_cnt", "ref_cnt", "pred_pts", "ref_pts"):
                            if key in metrics:
                                assert metrics[key] == observed[category][key] == repeated[category][key], (name, question, category, key, metrics[key], observed[category][key], repeated[category][key])
                actual = [v["score"] for v in b["modes"].values()]
                if name == "ZHJZ" and pred == altered:
                    from app.scorers.zhjz.eval_official import eval_official
                    alternate = eval_official(str(pred), str(ref), spacing=.20, tol=.05, verbose=False)["score"]
                    assert abs(alternate - b["score"]) > 1e-6
                    print(f"ZHJZ spacing=0.20: {alternate:.8f}; spacing=0.25: {b['score']:.8f}", flush=True)
                print(json.dumps({"case": question, "altered": pred == altered, "algorithm": name, "original": a, "cold": b["score"], "hot": hot["score"], "modes": actual, "category_metrics_match": True, "seconds": [round(original_seconds, 2), round(cold_seconds, 2), round(hot_seconds, 2)]}, ensure_ascii=False), flush=True)
                assert abs(a["score"] - b["score"]) <= 0.0051, (a, b["score"])
                assert abs(hot["score"] - b["score"]) <= 0.0051
                if "modes" in a:
                    assert all(abs(x-y) <= 0.0051 for x,y in zip(a["modes"],actual))
if __name__ == "__main__":
    main()
