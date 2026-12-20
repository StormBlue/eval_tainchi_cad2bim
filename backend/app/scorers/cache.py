"""参考几何缓存，仅使用本服务私有目录内由评分进程生成的文件。"""
import hashlib
import os
import pickle
import tempfile
from pathlib import Path
from typing import Callable, TypeVar

T = TypeVar("T")
THREADS = max(1, int(os.getenv("SCORE_THREADS", "2")))


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_reference(cache_dir: Path | None, key: str, extract: Callable[[], T]) -> T:
    if cache_dir is None:
        return extract()
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{key}.pkl"
    if path.is_file():
        try:
            with path.open("rb") as stream:
                return pickle.load(stream)
        except (OSError, EOFError, pickle.UnpicklingError, AttributeError, ValueError):
            path.unlink(missing_ok=True)
    result = extract()
    with tempfile.NamedTemporaryFile(dir=cache_dir, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            pickle.dump(result, stream, protocol=pickle.HIGHEST_PROTOCOL)
            stream.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    return result
