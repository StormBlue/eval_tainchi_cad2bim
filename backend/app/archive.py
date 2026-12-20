"""上传包校验。仅在独立目录中写入五个明确允许的文件。"""
import re
import stat
import zipfile
import zlib
import lzma
from pathlib import Path, PurePosixPath
from . import config

EXPECTED = {f"{n:03d}.ifc" for n in range(1, 6)}
SCHEMA = re.compile(rb"FILE_SCHEMA\s*\(\s*\(([^)]*)\)", re.I)
SCHEMA_NAME = re.compile(rb"'([^']+)'")


class ArchiveError(ValueError):
    pass


def inspect_zip(path: Path, output: Path | None = None):
    if path.stat().st_size > config.ZIP_LIMIT:
        raise ArchiveError("ZIP 文件超过 100 MB")
    try:
        with zipfile.ZipFile(path) as archive:
            found = set()
            total = 0
            entries = archive.infolist()
            if len(entries) > 256:
                raise ArchiveError("ZIP 内文件数量过多")
            declared = sum(info.file_size for info in entries)
            if declared > config.EXPANDED_LIMIT:
                raise ArchiveError("ZIP 解压总大小超过 1 GB")
            seen = set()
            for info in entries:
                name = info.filename
                parts = PurePosixPath(name).parts
                if not parts or name.startswith("/") or "\\" in name or ":" in name or "\x00" in info.orig_filename or any(p in (".", "..") for p in name.split("/")):
                    raise ArchiveError(f"ZIP 包含危险路径：{name}")
                if name in seen:
                    raise ArchiveError(f"ZIP 包含重名项：{name}")
                seen.add(name)
                if stat.S_ISLNK(info.external_attr >> 16):
                    raise ArchiveError(f"ZIP 包含符号链接：{name}")
                if info.flag_bits & 1:
                    raise ArchiveError(f"ZIP 包含加密文件：{name}")
                metadata = parts[0] == "__MACOSX" or any(p == ".DS_Store" or p.startswith("._") for p in parts)
                if not metadata and (name not in EXPECTED or info.is_dir()):
                    raise ArchiveError(f"ZIP 包含额外文件或外层目录：{name}")
                if not metadata and name in found:
                    raise ArchiveError(f"ZIP 包含重名题目：{name}")
                if info.is_dir():
                    continue
                header = bytearray()
                destination = (output / name).open("wb") if output and not metadata else None
                try:
                    with archive.open(info) as source:
                        for block in iter(lambda: source.read(1024 * 1024), b""):
                            total += len(block)
                            if total > config.EXPANDED_LIMIT:
                                raise ArchiveError("ZIP 实际解压大小超过 1 GB")
                            if not metadata and len(header) < 1024 * 1024:
                                header.extend(block[:1024 * 1024 - len(header)])
                            if destination:
                                destination.write(block)
                finally:
                    if destination:
                        destination.close()
                if metadata:
                    continue
                match = SCHEMA.search(header)
                if match:
                    names = [x.upper() for x in SCHEMA_NAME.findall(match[1])]
                    if names and any(x not in (b"IFC2X3", b"IFC4") for x in names):
                        raise ArchiveError(f"{name} 声明了不支持的 IFC 版本（{', '.join(x.decode('ascii', 'replace') for x in names)}）")
                found.add(name)
            missing = sorted(EXPECTED - found)
            if missing:
                raise ArchiveError(f"ZIP 缺少题目：{', '.join(missing)}")
    except (zipfile.BadZipFile, RuntimeError, NotImplementedError, OSError, EOFError, zlib.error, lzma.LZMAError) as exc:
        raise ArchiveError("ZIP 文件损坏、无法解压或压缩格式不支持") from exc
