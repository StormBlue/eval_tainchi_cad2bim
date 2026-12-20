"""访问真实服务完成登录、五题提交、进度查询、结果和原包校验。"""
import argparse
import hashlib
import os
from pathlib import Path
import tempfile
import time
import zipfile

import httpx

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REF = ROOT / "eval_references/CAD2BIM_01_GHT/datasets/AI4E-2026-sample-cad2bim"


def admin_username():
    value = os.environ.get("ADMIN_USERNAME")
    if value:
        return value
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
        if line.startswith("ADMIN_USERNAME="):
            return line.split("=", 1)[1].strip()
    raise RuntimeError("请设置私有管理员用户名")


def check(response, code=200):
    assert response.status_code == code, (response.status_code, response.text[:300])
    return response.json()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("url")
    parser.add_argument("--reference-dir", type=Path, default=DEFAULT_REF)
    parser.add_argument("--user", default="smoke-member")
    parser.add_argument("--resume", type=int)
    cases = parser.add_mutually_exclusive_group()
    cases.add_argument("--corrupt", metavar="QUESTION")
    cases.add_argument("--valid-only", metavar="QUESTION")
    args = parser.parse_args()
    with httpx.Client(base_url=args.url, timeout=120) as admin, httpx.Client(base_url=args.url, timeout=120) as member, tempfile.TemporaryDirectory() as folder:
        assert check(admin.get("/api/health"))["status"]=="ok"
        assert admin.get("/").status_code==200
        check(admin.post("/api/login",json={"username":admin_username()}))
        response=admin.post("/api/users",json={"username":args.user})
        assert response.status_code in (201,409)
        check(member.post("/api/login",json={"username":args.user}))
        assert member.get("/api/users").status_code==403
        archive=Path(folder)/"sample.zip"
        with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=3) as zipped:
            for index in range(1,6):
                q=f"{index:03d}"
                if args.corrupt==q or (args.valid_only and args.valid_only!=q):
                    zipped.writestr(q+".ifc","invalid IFC")
                else:
                    zipped.write(args.reference_dir/q/"reference.ifc",q+".ifc")
        expected=hashlib.sha256(archive.read_bytes()).hexdigest()
        if args.resume:
            ident=args.resume
        else:
            with archive.open("rb") as fp:
                ident=check(member.post("/api/submissions",files={"file":("sample.zip",fp,"application/zip")},data={"note":"部署全流程回归"}),201)["id"]
        print(f"提交编号 {ident}",flush=True)
        start=time.monotonic()
        prior=None
        while True:
            detail=check(member.get(f"/api/submissions/{ident}"))
            status=(detail["status"],detail["progress"],detail["current_question"],detail["current_algorithm"])
            if status!=prior:
                print(f"{time.monotonic()-start:.1f}s {status}",flush=True)
                prior=status
            if detail["status"]=="failed":
                raise RuntimeError(detail["error"])
            if detail["status"]=="completed":
                break
            time.sleep(2)
        assert detail["progress"]==20 and len(detail["results"])==20
        expected_score=20 if args.valid_only else 80 if args.corrupt else 100
        assert abs(detail["total"]-expected_score)<0.01,detail["total"]
        rank=check(admin.get("/api/leaderboard"))
        assert ident in [r["id"] for r in rank]
        response=admin.get(f"/api/submissions/{ident}/download")
        assert response.status_code==200 and hashlib.sha256(response.content).hexdigest()==(detail["archive_sha256"] if args.resume else expected)
        print(f"综合分 {detail['total']:.2f}，20/20，榜单、原包 SHA-256 验证通过。",flush=True)


if __name__=="__main__":
    main()
