import hashlib
import secrets
import sqlite3
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from . import config
from .archive import ArchiveError, inspect_zip
from .db import RANK, connection, initialize
from .submissions import archive_path, serialize

COOKIE = "cad2bim_session"
SELECT = "SELECT s.*,CASE WHEN u.admin=1 THEN '管理员' ELSE u.username END AS username FROM submissions s JOIN users u ON u.id=s.user_id"


@asynccontextmanager
async def lifespan(app):
    initialize()
    yield


app = FastAPI(title="CAD2BIM 团队评分", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


class UploadBodyLimit:
    """在表单解析阶段限制实际读取量，覆盖未声明 Content-Length 的上传。"""
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST" or scope["path"] != "/api/submissions":
            await self.app(scope, receive, send)
            return
        received = 0

        async def limited_receive():
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > config.ZIP_LIMIT + 2_000_000:
                raise HTTPException(413, "ZIP 文件超过 100 MB")
            return message

        await self.app(scope, limited_receive, send)


app.add_middleware(UploadBodyLimit)


@app.middleware("http")
async def origin_and_limit(request, call_next):
    if request.method in ("POST", "PUT", "PATCH", "DELETE"):
        origin = request.headers.get("origin")
        if origin and urlsplit(origin).netloc != request.headers.get("host"):
            return JSONResponse({"detail": "请求来源无效"}, status_code=403)
    if request.url.path == "/api/submissions" and request.method == "POST":
        try:
            if int(request.headers.get("content-length", "0")) > config.ZIP_LIMIT + 2_000_000:
                return JSONResponse({"detail": "ZIP 文件超过 100 MB"}, status_code=413)
        except ValueError:
            return JSONResponse({"detail": "无效的请求大小"}, status_code=400)
    response = await call_next(request)
    if request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


def fail(code, message):
    raise HTTPException(code, message)


def token_hash(token):
    return hashlib.sha256(token.encode()).hexdigest()


def session_user(db, request, admin=False):
    token = request.cookies.get(COOKIE)
    row = None
    if token:
        row = db.execute("""
            SELECT u.* FROM sessions s JOIN users u ON u.id=s.user_id
            WHERE token_hash=? AND expires_at>? AND enabled=1
        """, (token_hash(token), time.time())).fetchone()
    if row is None:
        fail(401, "会话已失效，请重新登录")
    if admin and not row["admin"]:
        fail(403, "需要管理员权限")
    return row


def public_user(row):
    return {"id": row["id"], "username": "管理员" if row["admin"] else row["username"], "admin": bool(row["admin"]), "enabled": bool(row["enabled"])}


def cookie(response, token):
    response.set_cookie(COOKIE, token, max_age=config.SESSION_TTL, httponly=True, samesite="lax", path="/")


class Username(BaseModel):
    username: str


class Enabled(BaseModel):
    enabled: bool


@app.get("/api/health")
def health():
    with connection() as db:
        db.execute("SELECT 1")
    return {"status": "ok"}


@app.post("/api/login")
def login(body: Username, response: Response):
    with connection(True) as db:
        user = db.execute("SELECT * FROM users WHERE username=? AND enabled=1", (body.username.strip(),)).fetchone()
        if user is None:
            fail(401, "账号不存在或已停用")
        token = secrets.token_urlsafe(32)
        db.execute("INSERT INTO sessions VALUES(?,?,?) ON CONFLICT(user_id) DO UPDATE SET token_hash=excluded.token_hash,expires_at=excluded.expires_at", (user["id"], token_hash(token), time.time() + config.SESSION_TTL))
    cookie(response, token)
    return public_user(user)


@app.get("/api/session")
def session(request: Request):
    with connection() as db:
        return public_user(session_user(db, request))


@app.post("/api/session/refresh")
def refresh(request: Request, response: Response):
    with connection(True) as db:
        user = session_user(db, request)
        token = request.cookies[COOKIE]
        db.execute("UPDATE sessions SET expires_at=? WHERE user_id=? AND token_hash=?", (time.time() + config.SESSION_TTL, user["id"], token_hash(token)))
    cookie(response, token)
    return public_user(user)


@app.post("/api/logout")
def logout(request: Request, response: Response):
    with connection(True) as db:
        token = request.cookies.get(COOKIE)
        if token:
            db.execute("DELETE FROM sessions WHERE token_hash=?", (token_hash(token),))
    response.delete_cookie(COOKIE, path="/")
    return {"ok": True}


@app.get("/api/users")
def users(request: Request):
    with connection() as db:
        session_user(db, request, admin=True)
        return [public_user(r) for r in db.execute("SELECT * FROM users ORDER BY created_at,id")]


@app.post("/api/users", status_code=201)
def create_user(body: Username, request: Request):
    with connection(True) as db:
        session_user(db, request, admin=True)
        name = body.username.strip()
        if not name or len(name) > 80:
            fail(400, "用户名须为 1 至 80 个字符")
        try:
            ident = db.execute("INSERT INTO users(username,created_at) VALUES(?,?)", (name, time.time())).lastrowid
        except sqlite3.IntegrityError:
            fail(409, "用户名已存在")
        return public_user(db.execute("SELECT * FROM users WHERE id=?", (ident,)).fetchone())


@app.patch("/api/users/{ident}")
def change_user(ident: int, body: Enabled, request: Request):
    with connection(True) as db:
        session_user(db, request, admin=True)
        user = db.execute("SELECT * FROM users WHERE id=?", (ident,)).fetchone()
        if not user:
            fail(404, "用户不存在")
        if user["admin"]:
            fail(400, "管理员账号由部署配置管理")
        db.execute("UPDATE users SET enabled=? WHERE id=?", (body.enabled, ident))
        if not body.enabled:
            db.execute("DELETE FROM sessions WHERE user_id=?", (ident,))
        return public_user(db.execute("SELECT * FROM users WHERE id=?", (ident,)).fetchone())


@app.post("/api/submissions", status_code=201)
def submit(request: Request, file: UploadFile = File(...), note: str = Form("")):
    with connection() as db:
        session_user(db, request)
    filename = (file.filename or "submission.zip").replace("\\", "/").split("/")[-1]
    if not filename.lower().endswith(".zip"):
        fail(400, "请选择 ZIP 压缩包")
    filename = filename[:250]
    note = note.strip()
    if len(note) > 2000:
        fail(400, "备注不能超过 2000 个字符")
    temporary = None
    target = None
    committed = False
    try:
        with tempfile.NamedTemporaryFile(dir=config.UPLOADS, suffix=".part", delete=False) as stream:
            temporary = Path(stream.name)
            size = 0
            digest = hashlib.sha256()
            for block in iter(lambda: file.file.read(1024 * 1024), b""):
                size += len(block)
                if size > config.ZIP_LIMIT:
                    fail(413, "ZIP 文件超过 100 MB")
                stream.write(block)
                digest.update(block)
        try:
            inspect_zip(temporary)
        except ArchiveError as exc:
            fail(400, str(exc))
        with connection(True) as db:
            user = session_user(db, request)
            ident = db.execute("""
                INSERT INTO submissions(user_id,filename,note,created_at,status,archive_sha256,archive_size)
                VALUES(?,?,?,?,'queued',?,?)
            """, (user["id"], filename, note, time.time(), digest.hexdigest(), size)).lastrowid
            target = archive_path(ident)
            temporary.replace(target)
        committed = True
        return {"id": ident, "status": "queued"}
    finally:
        file.file.close()
        if temporary:
            temporary.unlink(missing_ok=True)
        if target and not committed:
            target.unlink(missing_ok=True)


def accessible(db, request, ident):
    user = session_user(db, request)
    row = db.execute(f"{SELECT} WHERE s.id=? AND (s.user_id=? OR s.id IN ({RANK}))", (ident, user["id"])).fetchone()
    if not row:
        fail(404, "提交不存在或没有访问权限")
    return user, row


@app.get("/api/leaderboard")
def leaderboard(request: Request):
    with connection() as db:
        session_user(db, request)
        rows = db.execute(f"{SELECT} WHERE s.id IN ({RANK}) ORDER BY s.total DESC,s.created_at,s.id").fetchall()
        return [serialize(db, row) for row in rows]


@app.get("/api/submissions")
def history(request: Request):
    with connection() as db:
        user = session_user(db, request)
        rows = db.execute(f"{SELECT} WHERE s.user_id=? ORDER BY s.created_at DESC,s.id DESC", (user["id"],)).fetchall()
        return [serialize(db, row) for row in rows]


@app.get("/api/submissions/{ident}")
def detail(ident: int, request: Request):
    with connection() as db:
        user, row = accessible(db, request, ident)
        data = serialize(db, row, True)
        data["can_retry"] = row["user_id"] == user["id"] and row["status"] == "failed"
        return data


@app.post("/api/submissions/{ident}/retry")
def retry(ident: int, request: Request):
    with connection(True) as db:
        user = session_user(db, request)
        row = db.execute("SELECT * FROM submissions WHERE id=? AND user_id=?", (ident, user["id"])).fetchone()
        if not row:
            fail(404, "提交不存在或没有访问权限")
        if row["status"] in ("queued", "running"):
            return {"id": ident, "status": row["status"]}
        if row["status"] != "failed":
            fail(409, "只有失败的提交可以重试")
        if not archive_path(ident).is_file():
            fail(409, "原压缩包已不可用")
        db.execute("UPDATE submissions SET status='queued',error=NULL,finished_at=NULL,current_question=NULL,current_algorithm=NULL WHERE id=?", (ident,))
        return {"id": ident, "status": "queued"}


@app.get("/api/submissions/{ident}/download")
def download(ident: int, request: Request):
    from urllib.parse import quote
    with connection(True) as db:
        _, row = accessible(db, request, ident)
        try:
            stream = archive_path(ident).open("rb")
        except FileNotFoundError:
            fail(404, "原压缩包已不可用")
    def chunks():
        with stream:
            yield from iter(lambda: stream.read(1024 * 1024), b"")
    return StreamingResponse(chunks(), media_type="application/zip", headers={
        "Content-Disposition": f"attachment; filename*=UTF-8''{quote(row['filename'], safe='')}",
        "Content-Length": str(row["archive_size"]),
        "Cache-Control": "no-store",
    })


static = config.ROOT / "frontend" / "dist"
if static.is_dir():
    app.mount("/", StaticFiles(directory=static, html=True), name="web")
