import sqlite3
import time
from contextlib import contextmanager
from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY,
    username TEXT UNIQUE NOT NULL,
    admin INTEGER NOT NULL DEFAULT 0,
    enabled INTEGER NOT NULL DEFAULT 1,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    user_id INTEGER PRIMARY KEY REFERENCES users(id),
    token_hash TEXT UNIQUE NOT NULL,
    expires_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS submissions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL REFERENCES users(id),
    filename TEXT NOT NULL,
    note TEXT NOT NULL,
    created_at REAL NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('queued','running','completed','failed')),
    archive_sha256 TEXT NOT NULL,
    archive_size INTEGER NOT NULL,
    current_question TEXT,
    current_algorithm TEXT,
    error TEXT,
    total REAL,
    finished_at REAL
);
CREATE INDEX IF NOT EXISTS submissions_rank ON submissions(status,total DESC,created_at,id);
CREATE INDEX IF NOT EXISTS submissions_user ON submissions(user_id,created_at DESC,id DESC);
CREATE TABLE IF NOT EXISTS results (
    submission_id INTEGER NOT NULL REFERENCES submissions(id) ON DELETE CASCADE,
    question TEXT NOT NULL,
    algorithm TEXT NOT NULL,
    score REAL NOT NULL,
    payload TEXT NOT NULL,
    PRIMARY KEY (submission_id,question,algorithm)
);
"""

RANK = "SELECT id FROM submissions WHERE status='completed' ORDER BY total DESC,created_at,id LIMIT 10"


@contextmanager
def connection(write=False):
    db = sqlite3.connect(config.DATABASE, timeout=30, isolation_level=None)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    db.execute("PRAGMA busy_timeout=30000")
    try:
        db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        yield db
        db.commit()
    except BaseException:
        db.rollback()
        raise
    finally:
        db.close()


def initialize():
    for path in (config.DATA, config.UPLOADS, config.WORK, config.CACHE):
        path.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(config.DATABASE, timeout=30)
    try:
        db.execute("PRAGMA journal_mode=WAL")
        db.executescript(SCHEMA)
        db.commit()
    finally:
        db.close()
    if not config.ADMIN:
        raise RuntimeError("请在私有环境中设置 ADMIN_USERNAME")
    with connection(True) as db:
        db.execute("INSERT OR IGNORE INTO users(username,admin,created_at) VALUES(?,1,?)", (config.ADMIN, time.time()))
        db.execute("UPDATE users SET admin=1,enabled=1 WHERE username=?", (config.ADMIN,))
