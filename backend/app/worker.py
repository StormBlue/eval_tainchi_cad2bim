"""持久队列 Worker。每个评分单元单独子进程运行，结果原子写入。"""
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from . import config
from .archive import inspect_zip
from .db import connection, initialize
from .scoring import ALGORITHMS, QUESTIONS, zero_result
from .submissions import archive_path, prune, summary

LOG = logging.getLogger("worker")


@contextmanager
def exclusive_worker():
    with (config.DATA / "worker.lock").open("a+b") as handle:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            handle.write(b"1")
            handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def claim():
    with connection(True) as db:
        row = db.execute("SELECT id FROM submissions WHERE status='queued' ORDER BY created_at,id LIMIT 1").fetchone()
        if row:
            db.execute("UPDATE submissions SET status='running',error=NULL WHERE id=?", (row["id"],))
            return row["id"]
    return None


def child(algorithm, pred, ref, output):
    threads = os.getenv("SCORE_THREADS", "2")
    env = {**os.environ, "OPENBLAS_NUM_THREADS": threads, "OMP_NUM_THREADS": threads, "MKL_NUM_THREADS": threads, "VECLIB_MAXIMUM_THREADS": threads, "NUMEXPR_NUM_THREADS": threads}
    output.unlink(missing_ok=True)
    try:
        with output.with_suffix(".log").open("wb") as log:
            subprocess.run([sys.executable, "-m", "app.scoring", algorithm, str(pred), str(ref), str(output), "--cache", str(config.CACHE)], check=True, timeout=config.UNIT_TIMEOUT, env=env, stdout=log, stderr=log)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"{algorithm} 运行超时，可重试") from exc
    except subprocess.CalledProcessError as exc:
        LOG.error("评分子进程失败：%s，返回码 %s，%s", algorithm, exc.returncode, output.with_suffix(".log").read_text(errors="replace")[-1500:])
        raise RuntimeError(f"{algorithm} 评分进程异常退出，可重试") from exc
    return json.loads(output.read_text(encoding="utf-8"))


def process(ident):
    try:
        with tempfile.TemporaryDirectory(dir=config.WORK, prefix=f"{ident}-") as directory:
            root = Path(directory)
            inspect_zip(archive_path(ident), root)
            for question in QUESTIONS:
                pred = root / f"{question}.ifc"
                ref = config.REFERENCES / question / "reference.ifc"
                if not ref.is_file():
                    raise RuntimeError(f"参考模型 {question} 不可用")
                with connection() as db:
                    done = {r[0] for r in db.execute("SELECT algorithm FROM results WHERE submission_id=? AND question=?", (ident, question))}
                if len(done) == len(ALGORITHMS):
                    continue
                with connection(True) as db:
                    db.execute("UPDATE submissions SET current_question=?,current_algorithm=? WHERE id=?", (question, next(a for a in ALGORITHMS if a not in done), ident))
                # 参考文件无法解析属于服务故障；候选文件无法解析按题记零。
                ref_invalid = child("validate", ref, ref, root / "reference-validation.json")["reason"]
                if ref_invalid:
                    raise RuntimeError(f"参考模型 {question} 无效：{ref_invalid}")
                invalid = child("validate", pred, ref, root / "validation.json")["reason"]
                for algorithm in ALGORITHMS:
                    if algorithm in done:
                        continue
                    with connection(True) as db:
                        db.execute("UPDATE submissions SET current_question=?,current_algorithm=? WHERE id=?", (question, algorithm, ident))
                    result = zero_result(algorithm, invalid) if invalid else child(algorithm, pred, ref, root / "result.json")
                    with connection(True) as db:
                        db.execute("INSERT OR IGNORE INTO results VALUES(?,?,?,?,?)", (ident, question, algorithm, result["score"], json.dumps(result, ensure_ascii=False, allow_nan=False)))
            with connection(True) as db:
                rows = db.execute("SELECT question,algorithm,score FROM results WHERE submission_id=?", (ident,)).fetchall()
                total = summary(rows)["total"]
                if total is None:
                    raise RuntimeError("评分结果不完整")
                db.execute("UPDATE submissions SET status='completed',total=?,finished_at=?,current_question=NULL,current_algorithm=NULL WHERE id=?", (total, time.time(), ident))
    except Exception as exc:
        LOG.exception("提交 %s 评分失败", ident)
        with connection(True) as db:
            db.execute("UPDATE submissions SET status='failed',error=?,total=NULL,finished_at=? WHERE id=?", (str(exc)[:500], time.time(), ident))
    finally:
        prune()


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    initialize()
    with exclusive_worker():
        with connection(True) as db:
            db.execute("UPDATE submissions SET status='queued',current_question=NULL,current_algorithm=NULL WHERE status='running'")
        for directory in config.WORK.iterdir():
            if directory.is_dir():
                shutil.rmtree(directory, ignore_errors=True)
        prune()
        last_prune = time.monotonic()
        while True:
            ident = claim()
            if ident is None:
                if time.monotonic() - last_prune > 60:
                    prune()
                    last_prune = time.monotonic()
                time.sleep(1)
                continue
            LOG.info("开始评测提交 %s", ident)
            process(ident)
            LOG.info("结束评测提交 %s", ident)


if __name__ == "__main__":
    main()
