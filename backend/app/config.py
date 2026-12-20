import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# 本地开发配置与容器环境变量共用同一组名称。
private = ROOT / ".env"
if private.is_file():
    for line in private.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.lstrip().startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())

DATA = Path(os.getenv("DATA_DIR", ROOT / "data")).resolve()
REFERENCES = Path(os.getenv("REFERENCE_DIR", ROOT / "eval_references/CAD2BIM_01_GHT/datasets/AI4E-2026-sample-cad2bim")).resolve()
UPLOADS = DATA / "uploads"
WORK = DATA / "work"
CACHE = Path(os.getenv("CACHE_DIR", DATA / "cache")).resolve()
DATABASE = DATA / "service.sqlite3"
ADMIN = os.getenv("ADMIN_USERNAME", "").strip()
SESSION_TTL = 24 * 60 * 60
ZIP_LIMIT = 100_000_000
EXPANDED_LIMIT = 1_000_000_000
UNIT_TIMEOUT = int(os.getenv("SCORE_UNIT_TIMEOUT", "1800"))
