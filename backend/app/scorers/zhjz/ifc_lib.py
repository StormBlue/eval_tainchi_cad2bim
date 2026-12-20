"""Pure-Python IFC2X3/IFC4 reader for evaluation."""
import math
import re
import numpy as np
from collections import defaultdict
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Fast STEP / IFC parser for geometry extraction & evaluation
# ---------------------------------------------------------------------------
_LINE_RE = re.compile(r"^#(\d+)\s*=\s*([A-Z0-9_]+)\((.*)\);\s*$")


def _split_args(s: str) -> List[str]:
    """Split top-level comma-separated STEP arguments respecting strings and parens."""
    args = []
    buf = []
    depth = 0
    in_str = False
    i = 0
    n = len(s)
    while i < n:
        c = s[i]
        if in_str:
            buf.append(c)
            if c == "'":
                if i + 1 < n and s[i + 1] == "'":
                    buf.append("'")
                    i += 1
                else:
                    in_str = False
        else:
            if c == "'":
                in_str = True
                buf.append(c)
            elif c == "(":
                depth += 1
                buf.append(c)
            elif c == ")":
                depth -= 1
                buf.append(c)
            elif c == "," and depth == 0:
                args.append("".join(buf).strip())
                buf = []
            else:
                buf.append(c)
        i += 1
    if buf:
        args.append("".join(buf).strip())
    return args


def _parse_ref(tok: str) -> Optional[int]:
    if tok and tok.startswith("#"):
        try:
            return int(tok[1:])
        except ValueError:
            return None
    return None


def _parse_refs(tok: str) -> List[int]:
    if not tok or tok == "$":
        return []
    inner = tok.strip()
    if inner.startswith("(") and inner.endswith(")"):
        inner = inner[1:-1]
    return [int(m) for m in re.findall(r"#(\d+)", inner)]


def _parse_floats(tok: str) -> List[float]:
    if not tok or tok == "$":
        return []
    inner = tok.strip()
    if inner.startswith("(") and inner.endswith(")"):
        inner = inner[1:-1]
    out = []
    for x in inner.split(","):
        x = x.strip()
        if x:
            out.append(float(x))
    return out


def _decode_ifc_str(tok: str) -> str:
    if not tok or tok == "$":
        return ""
    s = tok.strip()
    if s.startswith("'") and s.endswith("'"):
        s = s[1:-1].replace("''", "'")
    # Decode \X2\...\X0\ UTF-16BE escapes
    def _dec(m):
        hx = m.group(1)
        try:
            return bytes.fromhex(hx).decode("utf-16-be")
        except Exception:
            return m.group(0)
    return re.sub(r"\\X2\\([0-9A-Fa-f]+)\\X0\\", _dec, s)


CLASS_MAP = {
    "IFCBEAM": "BEAM",
    "IFCBEAMSTANDARDCASE": "BEAM",
    "IFCSLAB": "SLAB",
    "IFCSLABSTANDARDCASE": "SLAB",
    "IFCSLABELEMENTEDCASE": "SLAB",
    "IFCROOF": "SLAB",
    "IFCFOOTING": "SLAB",
    "IFCCOLUMN": "COLUMN",
    "IFCCOLUMNSTANDARDCASE": "COLUMN",
    "IFCWALL": "WALL",
    "IFCWALLSTANDARDCASE": "WALL",
    "IFCWALLELEMENTEDCASE": "WALL",
    "IFCDOOR": "DOOR",
    "IFCDOORSTANDARDCASE": "DOOR",
    "IFCWINDOW": "WINDOW",
    "IFCWINDOWSTANDARDCASE": "WINDOW",
    "IFCCURTAINWALL": "WINDOW",
    "IFCSTAIR": "STAIR",
    "IFCSTAIRFLIGHT": "STAIR",
    "IFCRAILING": "RAILING",
}


class IFCModel:
    def __init__(self, path: str):
        self.path = path
        self.ents: Dict[int, Tuple[str, str]] = {}
        self.unit_scale = 1.0  # multiply IFC length by this to get meters
        self._load(path)
        self._detect_units()
        self._mat_cache: Dict[int, np.ndarray] = {}

    def _load(self, path: str):
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            buf = ""
            for line in f:
                s = line.strip()
                if not s:
                    continue
                if s.startswith("#"):
                    if buf:
                        m = _LINE_RE.match(buf)
                        if m:
                            self.ents[int(m.group(1))] = (m.group(2), m.group(3))
                    buf = s
                elif buf:
                    buf += " " + s
                if buf.endswith(";"):
                    m = _LINE_RE.match(buf)
                    if m:
                        self.ents[int(m.group(1))] = (m.group(2), m.group(3))
                    buf = ""

    def _detect_units(self):
        for eid, (etype, raw) in self.ents.items():
            if etype == "IFCSIUNIT":
                args = _split_args(raw)
                if len(args) >= 4 and "LENGTHUNIT" in args[1]:
                    prefix = args[2].strip(".").upper()
                    if prefix == "MILLI":
                        self.unit_scale = 0.001
                    elif prefix == "CENTI":
                        self.unit_scale = 0.01
                    elif prefix == "DECI":
                        self.unit_scale = 0.1
                    else:
                        self.unit_scale = 1.0
                    break

    def _pt(self, eid: Optional[int]) -> np.ndarray:
        if eid is None or eid not in self.ents:
            return np.zeros(3)
        etype, raw = self.ents[eid]
        if etype == "IFCCARTESIANPOINT":
            c = _parse_floats(raw)
            if len(c) == 2:
                return np.array([c[0], c[1], 0.0])
            return np.array(c[:3])
        return np.zeros(3)

    def _dir(self, eid: Optional[int], default=(0.0, 0.0, 1.0)) -> np.ndarray:
        if eid is None or eid not in self.ents:
            return np.array(default, dtype=float)
        etype, raw = self.ents[eid]
        if etype == "IFCDIRECTION":
            c = _parse_floats(raw)
            if len(c) == 2:
                v = np.array([c[0], c[1], 0.0], dtype=float)
            else:
                v = np.array(c[:3], dtype=float)
            n = np.linalg.norm(v)
            return v / n if n > 1e-12 else np.array(default, dtype=float)
        return np.array(default, dtype=float)

    def _axis2_mat(self, eid: Optional[int]) -> np.ndarray:
        M = np.eye(4)
        if eid is None or eid not in self.ents:
            return M
        etype, raw = self.ents[eid]
        args = _split_args(raw)
        loc = self._pt(_parse_ref(args[0])) if len(args) > 0 else np.zeros(3)
        if etype == "IFCAXIS2PLACEMENT3D":
            z = self._dir(_parse_ref(args[1]) if len(args) > 1 else None, (0, 0, 1))
            if len(args) > 2 and _parse_ref(args[2]) is not None:
                x_raw = self._dir(_parse_ref(args[2]), (1, 0, 0))
                x = x_raw - np.dot(x_raw, z) * z
                nx = np.linalg.norm(x)
                x = x / nx if nx > 1e-12 else np.array([1.0, 0.0, 0.0])
            else:
                # arbitrary orthogonal X
                if abs(z[2]) < 0.9:
                    x = np.cross([0, 0, 1], z)
                else:
                    x = np.cross([0, 1, 0], z)
                x = x / np.linalg.norm(x)
            y = np.cross(z, x)
            M[:3, 0] = x
            M[:3, 1] = y
            M[:3, 2] = z
            M[:3, 3] = loc
        elif etype == "IFCAXIS2PLACEMENT2D":
            x = self._dir(_parse_ref(args[1]) if len(args) > 1 else None, (1, 0, 0))
            y = np.array([-x[1], x[0], 0.0])
            M[:3, 0] = x
            M[:3, 1] = y
            M[:3, 2] = np.array([0.0, 0.0, 1.0])
            M[:3, 3] = loc
        return M

    def _placement_mat(self, eid: Optional[int]) -> np.ndarray:
        if eid is None or eid not in self.ents:
            return np.eye(4)
        if eid in self._mat_cache:
            return self._mat_cache[eid]
        etype, raw = self.ents[eid]
        if etype != "IFCLOCALPLACEMENT":
            return np.eye(4)
        args = _split_args(raw)
        parent_id = _parse_ref(args[0]) if len(args) > 0 else None
        rel_id = _parse_ref(args[1]) if len(args) > 1 else None
        P = self._placement_mat(parent_id) if parent_id is not None else np.eye(4)
        R = self._axis2_mat(rel_id)
        M = P @ R
        self._mat_cache[eid] = M
        return M

    def _xform_op_mat(self, eid: Optional[int]) -> np.ndarray:
        M = np.eye(4)
        if eid is None or eid not in self.ents:
            return M
        etype, raw = self.ents[eid]
        if etype.startswith("IFCCARTESIANTRANSFORMATIONOPERATOR3D"):
            args = _split_args(raw)
            a1 = self._dir(_parse_ref(args[0]) if len(args) > 0 else None, (1, 0, 0))
            a2 = self._dir(_parse_ref(args[1]) if len(args) > 1 else None, (0, 1, 0))
            origin = self._pt(_parse_ref(args[2]) if len(args) > 2 else None)
            scale = 1.0
            if len(args) > 3 and args[3] != "$":
                try:
                    scale = float(args[3])
                except ValueError:
                    pass
            a3 = self._dir(_parse_ref(args[4]) if len(args) > 4 else None, np.cross(a1, a2))
            M[:3, 0] = a1 * scale
            M[:3, 1] = a2 * scale
            M[:3, 2] = a3 * scale
            M[:3, 3] = origin
        return M

    def _profile_pts_2d(self, pid: Optional[int]) -> List[Tuple[float, float]]:
        if pid is None or pid not in self.ents:
            return []
        etype, raw = self.ents[pid]
        args = _split_args(raw)
        if etype == "IFCRECTANGLEPROFILEDEF":
            pos_id = _parse_ref(args[2]) if len(args) > 2 else None
            dx = float(args[3]) / 2.0
            dy = float(args[4]) / 2.0
            corners = np.array([[-dx, -dy, 0, 1], [dx, -dy, 0, 1], [dx, dy, 0, 1], [-dx, dy, 0, 1]]).T
            Pm = self._axis2_mat(pos_id)
            tc = (Pm @ corners).T
            return [(float(p[0]), float(p[1])) for p in tc]
        elif etype == "IFCCIRCLEPROFILEDEF":
            pos_id = _parse_ref(args[2]) if len(args) > 2 else None
            r = float(args[3])
            ang = np.linspace(0, 2 * math.pi, 12, endpoint=False)
            pts = np.stack([r * np.cos(ang), r * np.sin(ang), np.zeros(12), np.ones(12)])
            Pm = self._axis2_mat(pos_id)
            tc = (Pm @ pts).T
            return [(float(p[0]), float(p[1])) for p in tc]
        elif etype in ("IFCARBITRARYCLOSEDPROFILEDEF", "IFCARBITRARYPROFILEDEFWITHVOIDS"):
            cid = _parse_ref(args[2]) if len(args) > 2 else None
            return self._curve_pts_2d(cid)
        return []

    def _curve_pts_2d(self, cid: Optional[int]) -> List[Tuple[float, float]]:
        if cid is None or cid not in self.ents:
            return []
        etype, raw = self.ents[cid]
        args = _split_args(raw)
        if etype == "IFCPOLYLINE":
            pts = []
            for pid in _parse_refs(args[0]):
                p = self._pt(pid)
                pts.append((float(p[0]), float(p[1])))
            return pts
        elif etype == "IFCINDEXEDPOLYCURVE":
            plist_id = _parse_ref(args[0])
            if plist_id and plist_id in self.ents:
                _, praw = self.ents[plist_id]
                coords = re.findall(r"\(([^()]+)\)", praw)
                pts = []
                for c in coords:
                    nums = [float(x) for x in c.split(",") if x.strip()]
                    if len(nums) >= 2:
                        pts.append((nums[0], nums[1]))
                return pts
        elif etype == "IFCCOMPOSITECURVE":
            pts = []
            for sid in _parse_refs(args[0]):
                if sid in self.ents:
                    _, sraw = self.ents[sid]
                    sargs = _split_args(sraw)
                    if len(sargs) >= 3:
                        pts.extend(self._curve_pts_2d(_parse_ref(sargs[2])))
            return pts
        elif etype == "IFCTRIMMEDCURVE":
            return self._curve_pts_2d(_parse_ref(args[0]))
        return []

    def _item_points(self, iid: Optional[int], M: np.ndarray, depth: int = 0) -> List[np.ndarray]:
        if iid is None or iid not in self.ents or depth > 6:
            return []
        etype, raw = self.ents[iid]
        args = _split_args(raw)
        out = []
        if etype == "IFCEXTRUDEDAREASOLID":
            prof_id = _parse_ref(args[0])
            pos_id = _parse_ref(args[1])
            dir_id = _parse_ref(args[2])
            dist = float(args[3])
            p2 = self._profile_pts_2d(prof_id)
            if p2:
                d = self._dir(dir_id, (0, 0, 1)) * dist
                M2 = M @ self._axis2_mat(pos_id)
                arr = np.array([[x, y, 0.0, 1.0] for x, y in p2], dtype=float)
                arr2 = np.array([[x + d[0], y + d[1], d[2], 1.0] for x, y in p2], dtype=float)
                pts = np.vstack([arr, arr2]) @ M2.T
                out.append(pts[:, :3])
        elif etype == "IFCFACETEDBREP":
            shell_id = _parse_ref(args[0])
            if shell_id and shell_id in self.ents:
                _, sraw = self.ents[shell_id]
                face_ids = _parse_refs(sraw)
                pts_list = []
                for fid in face_ids:
                    if fid not in self.ents:
                        continue
                    _, fraw = self.ents[fid]
                    for bid in _parse_refs(fraw):
                        if bid not in self.ents:
                            continue
                        _, braw = self.ents[bid]
                        bargs = _split_args(braw)
                        lid = _parse_ref(bargs[0]) if bargs else None
                        if lid and lid in self.ents:
                            _, lraw = self.ents[lid]
                            for pid in _parse_refs(lraw):
                                pts_list.append(self._pt(pid))
                if pts_list:
                    arr = np.array(pts_list, dtype=float)
                    hom = np.hstack([arr, np.ones((len(arr), 1))])
                    out.append((hom @ M.T)[:, :3])
        elif etype in ("IFCBOOLEANCLIPPINGRESULT", "IFCBOOLEANRESULT"):
            op1 = _parse_ref(args[1]) if len(args) > 1 else None
            out.extend(self._item_points(op1, M, depth + 1))
        elif etype == "IFCMAPPEDITEM":
            src_id = _parse_ref(args[0])
            tgt_id = _parse_ref(args[1])
            if src_id and src_id in self.ents:
                _, sraw = self.ents[src_id]
                sargs = _split_args(sraw)
                orig_id = _parse_ref(sargs[0])
                rep_id = _parse_ref(sargs[1])
                M2 = M @ self._xform_op_mat(tgt_id) @ self._axis2_mat(orig_id)
                out.extend(self._rep_points(rep_id, M2, depth + 1))
        elif etype in ("IFCTRIANGULATEDFACESET", "IFCPOLYGONALFACESET"):
            cid = _parse_ref(args[0])
            if cid and cid in self.ents:
                _, craw = self.ents[cid]
                coords = re.findall(r"\(([^()]+)\)", craw)
                pts_list = []
                for c in coords:
                    nums = [float(x) for x in c.split(",") if x.strip()]
                    if len(nums) >= 3:
                        pts_list.append(nums[:3])
                if pts_list:
                    arr = np.array(pts_list, dtype=float)
                    hom = np.hstack([arr, np.ones((len(arr), 1))])
                    out.append((hom @ M.T)[:, :3])
        return out

    def _rep_points(self, rid: Optional[int], M: np.ndarray, depth: int = 0) -> List[np.ndarray]:
        if rid is None or rid not in self.ents or depth > 6:
            return []
        etype, raw = self.ents[rid]
        if etype != "IFCSHAPEREPRESENTATION":
            return []
        args = _split_args(raw)
        if len(args) < 4:
            return []
        rep_id_str = _decode_ifc_str(args[1])
        if rep_id_str and rep_id_str not in ("Body", "Facetation", "Brep", "MappedRepresentation", ""):
            return []
        out = []
        for iid in _parse_refs(args[3]):
            out.extend(self._item_points(iid, M, depth + 1))
        return out

    def extract_elements(self) -> List[dict]:
        """Return list of {cls, ifc_type, name, bbox (minx,miny,minz,maxx,maxy,maxz in meters)}."""
        # Build aggregation map: child_id -> parent_id (so IfcMember/IfcPlate under IfcCurtainWall map to WINDOW, etc.)
        parent_of = {}
        for eid, (etype, raw) in self.ents.items():
            if etype in ("IFCRELAGGREGATES", "IFCRELNESTS"):
                args = _split_args(raw)
                if len(args) >= 6:
                    pid = _parse_ref(args[4])
                    for cid in _parse_refs(args[5]):
                        if pid is not None:
                            parent_of[cid] = pid

        def effective_class(eid: int, etype: str) -> Optional[str]:
            if etype in CLASS_MAP:
                return CLASS_MAP[etype]
            # Walk up aggregation hierarchy for parts
            cur = eid
            for _ in range(4):
                p = parent_of.get(cur)
                if p is None or p not in self.ents:
                    break
                pt = self.ents[p][0]
                if pt in CLASS_MAP:
                    return CLASS_MAP[pt]
                cur = p
            return None

        elems = []
        for eid, (etype, raw) in self.ents.items():
            if etype not in CLASS_MAP and etype not in ("IFCMEMBER", "IFCPLATE", "IFCBUILDINGELEMENTPART"):
                continue
            cls = effective_class(eid, etype)
            if cls is None:
                continue
            args = _split_args(raw)
            if len(args) < 7:
                continue
            name = _decode_ifc_str(args[2])
            place_id = _parse_ref(args[5])
            prod_rep_id = _parse_ref(args[6])
            if prod_rep_id is None or prod_rep_id not in self.ents:
                continue
            _, pr_raw = self.ents[prod_rep_id]
            pr_args = _split_args(pr_raw)
            if len(pr_args) < 3:
                continue
            M = self._placement_mat(place_id)
            pts_chunks = []
            for rid in _parse_refs(pr_args[2]):
                pts_chunks.extend(self._rep_points(rid, M))
            if not pts_chunks:
                continue
            all_pts = np.vstack(pts_chunks) * self.unit_scale
            mn = all_pts.min(axis=0)
            mx = all_pts.max(axis=0)
            # Ignore degenerate giant or zero-sized items
            if np.any(mx - mn > 500.0):
                continue
            elems.append({
                "eid": eid,
                "ifc_type": etype,
                "cls": cls,
                "name": name,
                "bbox": (float(mn[0]), float(mn[1]), float(mn[2]), float(mx[0]), float(mx[1]), float(mx[2])),
            })
        return elems

    def get_storeys(self) -> List[Tuple[str, float]]:
        out = []
        for eid, (etype, raw) in self.ents.items():
            if etype == "IFCBUILDINGSTOREY":
                args = _split_args(raw)
                name = _decode_ifc_str(args[2]) if len(args) > 2 else ""
                elev = 0.0
                if len(args) > 9 and args[9] != "$":
                    try:
                        elev = float(args[9]) * self.unit_scale
                    except ValueError:
                        pass
                out.append((name, elev))
        out.sort(key=lambda x: x[1])
        return out
