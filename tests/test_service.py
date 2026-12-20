"""集中验证提交、会话、排名、清理、恢复等平台行为。"""
import hashlib
import io
import tempfile
import time
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from app import config, db, worker
from app.main import app, COOKIE
from app.scoring import ALGORITHMS, QUESTIONS, cache_path, identify_invalid
from app.submissions import archive_path, prune, summary


def package(overrides=None, extra=None):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        for q in QUESTIONS:
            name = f"{q}.ifc"
            content = (overrides or {}).get(name, b"invalid IFC")
            if content is not None:
                z.writestr(name, content)
        for name, content in (extra or {}).items():
            z.writestr(name, content)
    return buffer.getvalue()


class ServiceTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.patch = patch.multiple(config, DATA=root, UPLOADS=root/"uploads", WORK=root/"work", CACHE=root/"cache", DATABASE=root/"test.sqlite3", REFERENCES=root/"references", ADMIN="TestAdmin.")
        self.patch.start()
        self.client = TestClient(app)
        self.client.__enter__()
        self.client.post("/api/login", json={"username": "TestAdmin."})
        self.client.post("/api/users", json={"username": "Member"})
        self.client.post("/api/users", json={"username": "Other"})
        self.member = TestClient(app)
        self.member.post("/api/login", json={"username": "Member"})
        self.other = TestClient(app)
        self.other.post("/api/login", json={"username": "Other"})
        self.uid = self.member.get("/api/session").json()["id"]
        self.oid = self.other.get("/api/session").json()["id"]

    def tearDown(self):
        self.client.__exit__(None, None, None)
        self.member.close()
        self.other.close()
        self.patch.stop()
        self.temp.cleanup()

    def submit(self, payload=None, client=None):
        return (client or self.member).post("/api/submissions", files={"file": ("result.zip", payload or package(), "application/zip")}, data={"note": " <b>备注</b> "})

    def add_finished(self, user, total, timestamp, status="completed"):
        contents = f"{user}/{timestamp}/{total}".encode()
        with db.connection(True) as conn:
            ident = conn.execute("INSERT INTO submissions(user_id,filename,note,created_at,status,archive_sha256,archive_size,total) VALUES(?,?,?, ?,?,?,?,?)", (user, "same.zip", "", timestamp, status, hashlib.sha256(contents).hexdigest(), len(contents), total)).lastrowid
            archive_path(ident).write_bytes(contents)
        return ident

    def test_session(self):
        self.assertEqual(TestClient(app).get("/api/leaderboard").status_code, 401)
        self.assertEqual(self.member.get("/api/users").status_code, 403)
        self.assertEqual(self.client.post("/api/login", json={"username":"TestAdmin"}).status_code,401)
        self.assertEqual(self.client.post("/api/users",json={"username":" Member "}).status_code,409)
        old = self.member.cookies[COOKIE]
        new = TestClient(app)
        self.assertEqual(new.post("/api/login",json={"username":"Member"}).status_code,200)
        self.assertNotEqual(new.cookies[COOKIE],old)
        self.assertEqual(self.member.post("/api/session/refresh").status_code,401)
        with db.connection(True) as conn:
            conn.execute("UPDATE sessions SET expires_at=? WHERE user_id=?", (time.time()+100, self.uid))
        new.get("/api/leaderboard")
        with db.connection() as conn:
            expiry = conn.execute("SELECT expires_at FROM sessions WHERE user_id=?", (self.uid,)).fetchone()[0]
        self.assertLess(expiry-time.time(),101)
        self.assertEqual(new.post("/api/session/refresh").status_code,200)
        with db.connection(True) as conn:
            expiry = conn.execute("SELECT expires_at FROM sessions WHERE user_id=?", (self.uid,)).fetchone()[0]
            self.assertGreater(expiry-time.time(),86300)
            conn.execute("UPDATE sessions SET expires_at=? WHERE user_id=?", (time.time()-1,self.uid))
        self.assertEqual(new.post("/api/session/refresh").status_code,401)
        new.post("/api/login",json={"username":"Member"})
        self.assertEqual(self.client.patch(f"/api/users/{self.uid}",json={"enabled":False}).status_code,200)
        self.assertEqual(new.get("/api/session").status_code,401)
        self.assertEqual(new.post("/api/login",json={"username":"Member"}).status_code,401)
        self.assertEqual(self.client.get("/api/session").json()["username"],"管理员")

    def test_upload_errors_and_download(self):
        for payload in [package({"004.ifc":None}),package(extra={"folder/file.ifc":b"x"}),package(extra={"../bad":b"x"}),package({"002.ifc":b"FILE_SCHEMA(('IFC4X3'));"}),b"not a zip"]:
            self.assertEqual(self.submit(payload).status_code,400)
        with patch.object(config,"ZIP_LIMIT",800):
            data = package()
            self.assertGreater(len(data),0)
            with patch.object(config,"ZIP_LIMIT",len(data)):
                self.assertEqual(self.submit(data).status_code,201)
            with patch.object(config,"ZIP_LIMIT",len(data)-1):
                self.assertEqual(self.submit(data).status_code,413)
        data = package({"001.ifc":b"FILE_SCHEMA(('IFC2X3'));","002.ifc":b"FILE_SCHEMA(('IFC4'));"},{"__MACOSX/._001.ifc":b"x",".DS_Store":b"x"})
        result=self.submit(data)
        self.assertEqual(result.status_code,201,result.text)
        ident=result.json()["id"]
        self.assertEqual(self.member.get(f"/api/submissions/{ident}").json()["note"],"<b>备注</b>")
        self.assertEqual(self.member.get(f"/api/submissions/{ident}/download").content,data)
        self.assertEqual(self.other.get(f"/api/submissions/{ident}/download").status_code,404)
        self.assertEqual(self.client.get(f"/api/submissions/{ident}").status_code,404)
        self.assertEqual(len(self.member.get("/api/submissions").json()),2)

    def test_chunked_upload_limit(self):
        boundary = "cad2bim-test"
        def body():
            yield (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"sample.zip\"\r\nContent-Type: application/zip\r\n\r\n").encode()
            for _ in range(3):
                yield b"x" * 1024 * 1024
            yield (f"\r\n--{boundary}--\r\n").encode()
        with patch.object(config, "ZIP_LIMIT", 100):
            response = self.member.post("/api/submissions", content=body(), headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
        self.assertEqual(response.status_code, 413)
        self.assertEqual(self.member.get("/api/submissions").json(), [])

    def test_invalid_ifc(self):
        path = Path(self.temp.name) / "invalid.ifc"
        path.write_text("not a valid IFC")
        self.assertIn("无法解析", identify_invalid(path))

    def test_cache_identity_and_conservative_mode(self):
        from app.scorers.ght.types import CaseEvaluationResult, ValidationResult
        ref = Path(self.temp.name) / "reference.ifc"
        ref.write_bytes(b"first")
        path = cache_path(config.CACHE, "GY", ref, "Parity", {"spacing": .05})
        self.assertNotEqual(path, cache_path(config.CACHE, "GY", ref, "Legacy", {"spacing": .05}))
        self.assertNotEqual(path, cache_path(config.CACHE, "GY", ref, "Parity", {"spacing": .055}))
        self.assertNotEqual(path, cache_path(config.CACHE, "KY", ref, "Parity", {"spacing": .05}))
        ref.write_bytes(b"other")
        self.assertNotEqual(path, cache_path(config.CACHE, "GY", ref, "Parity", {"spacing": .05}))
        for merged, element in [(84, 80), (76, 80)]:
            report = CaseEvaluationResult("001", None, "ref", merged, 8, .05, ValidationResult(True), score_per_element=element)
            self.assertEqual(report.score_conservative, min(merged, element))

    def test_summary(self):
        rows=[{"question":q,"algorithm":a,"score": (v if q=="001" else 80)} for q in QUESTIONS for a,v in zip(ALGORITHMS,[80,82,88,86])]
        self.assertEqual(summary(rows)["total"],80.8)
        self.assertIsNone(summary(rows[:-1])["total"])
        for row in rows:
            row["score"] = 0 if row["question"]=="001" else 100
        self.assertEqual(summary(rows)["total"],80)

    def test_ranking_retention(self):
        first=self.add_finished(self.uid,99,1)
        for i in range(2,13): self.add_finished(self.uid,50+i,i)
        active=self.submit().json()["id"]
        prune()
        records=self.member.get("/api/submissions").json()
        self.assertEqual(len(records),12)
        self.assertTrue(next(r for r in records if r["id"]==first)["extra_retained"])
        self.assertEqual(self.other.get(f"/api/submissions/{first}/download").status_code,200)
        tied = [self.add_finished(self.oid,100,100) for _ in range(10)]
        prune()
        self.assertFalse(archive_path(first).exists())
        self.assertEqual(self.other.get(f"/api/submissions/{first}/download").status_code,404)
        records=self.member.get("/api/submissions").json()
        self.assertEqual(len(records),11)
        self.assertIn(active,[x["id"] for x in records])
        self.assertEqual([row["id"] for row in self.other.get("/api/leaderboard").json()],tied)
        prune()

    def test_worker_failure_retry_and_resume(self):
        ident=self.submit().json()["id"]
        for q in QUESTIONS:
            ref=config.REFERENCES/q/"reference.ifc"
            ref.parent.mkdir(parents=True)
            ref.write_bytes(b"test")
        calls=[]
        def fake_child(a,p,r,o):
            if a=="validate": return {"reason":None}
            calls.append(a)
            if len(calls)==8: raise RuntimeError("temporary failure")
            return {"algorithm":a,"score":80,"modes":{}}
        self.assertEqual(worker.claim(),ident)
        with patch.object(worker,"child",side_effect=fake_child):
            worker.process(ident)
        data=self.member.get(f"/api/submissions/{ident}").json()
        self.assertEqual(data["status"],"failed")
        self.assertEqual(data["progress"],7)
        self.assertIsNone(data["total"])
        self.assertEqual(self.member.get("/api/leaderboard").json(),[])
        self.assertEqual(self.member.post(f"/api/submissions/{ident}/retry").status_code,200)
        self.assertEqual(self.member.post(f"/api/submissions/{ident}/retry").status_code,200)
        self.assertEqual(worker.claim(),ident)
        with patch.object(worker,"child",side_effect=fake_child):
            worker.process(ident)
        data=self.member.get(f"/api/submissions/{ident}").json()
        self.assertEqual(data["status"],"completed")
        self.assertEqual(data["progress"],20)
        self.assertEqual(data["total"],80)
        self.assertEqual(len(self.member.get("/api/leaderboard").json()),1)


if __name__=="__main__":
    unittest.main()
