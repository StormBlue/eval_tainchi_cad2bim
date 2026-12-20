import json
import time
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from . import config
from .db import RANK, connection
from .scoring import ALGORITHMS, QUESTIONS


def archive_path(ident: int) -> Path:
    return config.UPLOADS / f"{ident}.zip"


def summary(results):
    scores = {(r["question"], r["algorithm"]): r["score"] for r in results}
    def average(keys):
        values = [scores.get(k) for k in keys]
        if any(v is None for v in values):
            return None
        return sum(Decimal(str(v)) for v in values) / len(values)
    total = average([(q, a) for q in QUESTIONS for a in ALGORITHMS])
    return {
        "questions": {q: float(value) if (value := average([(q, a) for a in ALGORITHMS])) is not None else None for q in QUESTIONS},
        "algorithms": {a: float(value) if (value := average([(q, a) for q in QUESTIONS])) is not None else None for a in ALGORITHMS},
        "total": float(total.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)) if total is not None else None,
    }


def serialize(db, row, details=False):
    data = dict(row)
    data.pop("user_id", None)
    results = db.execute("SELECT question,algorithm,score,payload FROM results WHERE submission_id=?", (row["id"],)).fetchall()
    data["progress"] = len(results)
    data["summary"] = summary(results)
    data["in_rank"] = db.execute(f"SELECT 1 FROM ({RANK}) WHERE id=?", (row["id"],)).fetchone() is not None
    data["extra_retained"] = data["in_rank"] and db.execute("""
        SELECT COUNT(*) FROM submissions WHERE user_id=? AND status IN ('completed','failed')
        AND (created_at>? OR (created_at=? AND id>?))
    """, (row["user_id"], row["created_at"], row["created_at"], row["id"])).fetchone()[0] >= 10
    if details:
        data["results"] = [{"question": r["question"], **json.loads(r["payload"])} for r in results]
    else:
        data.pop("archive_sha256", None)
    return data


def prune():
    # 排名和历史保护集合在同一写事务中确定，下载打开文件也使用同一锁。
    with connection(True) as db:
        rows = db.execute(f"""
            WITH recent AS (
                SELECT id, ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY created_at DESC,id DESC) AS rn
                FROM submissions WHERE status IN ('completed','failed')
            )
            SELECT id FROM recent WHERE rn>10 AND id NOT IN ({RANK})
        """).fetchall()
        for row in rows:
            db.execute("DELETE FROM submissions WHERE id=?", (row["id"],))
        # 先提交数据库删除，再清理孤立文件。中断时，下次可继续。
    with connection(True) as db:
        known = {r[0] for r in db.execute("SELECT id FROM submissions")}
        for file in config.UPLOADS.glob("*.zip"):
            if file.stem.isdigit() and int(file.stem) not in known:
                try:
                    file.unlink()
                except OSError:
                    pass  # Windows 正在下载的文件将在下一次清理。
        for file in config.UPLOADS.glob("*.part"):
            try:
                if time.time() - file.stat().st_mtime > 24 * 3600:
                    file.unlink()
            except OSError:
                pass
