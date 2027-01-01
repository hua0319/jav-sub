"""Pure-stdlib release bundle constants, path validation, ZIP staging, and manifest verification.

Shared by `bootstrap.py` (compiled standalone into `jav-sub.exe`), `src/core/updater.py`,
and `packaging/` scripts. MUST remain strictly limited to the Python standard library.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit

GITHUB_LATEST_RELEASE_URL = "https://api.github.com/repos/jaykwok/jav-sub/releases/latest"
GITHUB_RELEASES_PAGE_URL = "https://github.com/jaykwok/jav-sub/releases"
GITHUB_RELEASES_LATEST_PAGE_URL = f"{GITHUB_RELEASES_PAGE_URL}/latest"

UPDATE_ARCHIVE_NAME = "jav-sub-windows-x64.zip"
UPDATE_SHA256_NAME = "jav-sub-windows-x64.zip.sha256"
UPDATE_LIGHT_ARCHIVE_NAME = "jav-sub-update.zip"
UPDATE_LIGHT_SHA256_NAME = "jav-sub-update.zip.sha256"
RELEASE_MANIFEST_NAME = "release-manifest.json"
RELEASE_MANIFEST_SCHEMA = "release_manifest_v2"
RELEASE_INDEX_NAME = "release-files.json"
RELEASE_INDEX_SCHEMA = "release_files_v1"
PENDING_UPDATE_NAME = "pending-update.json"

FORBIDDEN_UPDATE_ROOTS = frozenset(
    {".venv", ".python", "models", "config", "outputs", "cache", "logs", "tmp", ".git"}
)
WINDOWS_RESERVED_NAMES = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)
ALLOWED_RELEASE_HOSTS = (
    "github.com",
    "githubusercontent.com",
    "githubassets.com",
)

SEMVER_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)$")
SHA256_HEX_RE = re.compile(r"\b([a-fA-F0-9]{64})\b")


def parse_strict_semver(raw: str) -> tuple[int, int, int] | None:
    match = SEMVER_RE.match((raw or "").strip())
    if not match:
        return None
    return (int(match.group(1)), int(match.group(2)), int(match.group(3)))


def is_allowed_release_url(url: str) -> bool:
    parts = urlsplit((url or "").strip())
    host = (parts.hostname or "").lower()
    if parts.scheme == "http" and host in ("127.0.0.1", "localhost"):
        return True
    if parts.scheme != "https" or not host:
        return False
    return any(
        host == suffix or host.endswith(f".{suffix}")
        for suffix in ALLOWED_RELEASE_HOSTS
    )


def is_bin_relpath(rel_path: str) -> bool:
    return rel_path.lower().startswith("bin/")


def validate_safe_relpath(rel_path: str) -> str:
    norm = rel_path.replace("\\", "/").strip("/")
    if not norm:
        raise ValueError("压缩包包含空相对路径")
    parts = norm.split("/")
    for part in parts:
        if not part or part in (".", "..") or ":" in part:
            raise ValueError(f"压缩包包含非法路径段：{rel_path}")
        stem = part.split(".", 1)[0].upper()
        if stem in WINDOWS_RESERVED_NAMES:
            raise ValueError(f"压缩包包含 Windows 保留设备名：{rel_path}")
    if parts[0].lower() in FORBIDDEN_UPDATE_ROOTS:
        raise ValueError(f"升级清单不允许覆盖用户数据目录：{parts[0]}")
    return "/".join(parts)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(512 * 1024):
            h.update(chunk)
    return h.hexdigest()


def write_bytes_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_str = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp = Path(tmp_str)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        for attempt in range(8):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if attempt == 7:
                    raise
                time.sleep(0.03 * (attempt + 1))
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def write_json_atomic(path: Path, payload: Any) -> None:
    raw = (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    write_bytes_atomic(path, raw)


def validate_manifest_header(manifest: Any) -> list[dict[str, Any]]:
    if not isinstance(manifest, dict) or manifest.get("schema") != RELEASE_MANIFEST_SCHEMA:
        raise ValueError(
            f"更新清单 schema 不匹配：{manifest.get('schema') if isinstance(manifest, dict) else type(manifest).__name__!r}"
        )
    git_meta = manifest.get("git")
    if git_meta is not None:
        if not isinstance(git_meta, dict) or bool(git_meta.get("dirty")):
            raise ValueError("拒绝安装来自未提交脏工作区的发行包")
        if "commit" in git_meta and not str(git_meta.get("commit") or "").strip():
            raise ValueError("发行清单缺少有效的源码 commit 标识")

    dist_entries = [
        entry
        for entry in (manifest.get("files") or [])
        if isinstance(entry, dict) and entry.get("root") == "dist"
    ]
    if not dist_entries:
        raise ValueError("release-manifest.json 不包含任何 dist 载荷条目")
    return dist_entries


def local_bin_matches_manifest(
    install_root: Path,
    manifest: dict[str, Any],
    *,
    on_check_cancel: Callable[[], None] | None = None,
) -> list[tuple[str, str]] | None:
    """Return verified ``(rel_path, sha256)`` list for `bin/*` if all match locally."""
    dist_entries = validate_manifest_header(manifest)
    bin_entries: list[tuple[str, str]] = []
    root_resolved = install_root.resolve()

    for entry in dist_entries:
        rel = validate_safe_relpath(str(entry.get("path") or ""))
        if not is_bin_relpath(rel):
            continue
        sha = str(entry.get("sha256") or "").strip().lower()
        if len(sha) != 64 or not SHA256_HEX_RE.fullmatch(sha):
            return None
        bin_entries.append((rel, sha))

    if not bin_entries:
        return None

    for rel, expected_sha in bin_entries:
        if on_check_cancel is not None:
            on_check_cancel()
        candidate = install_root / Path(*rel.split("/"))
        try:
            if candidate.is_symlink() or not candidate.is_file():
                return None
            if not candidate.resolve().is_relative_to(root_resolved):
                return None
            if sha256_file(candidate) != expected_sha:
                return None
        except OSError:
            return None
    return bin_entries


def hydrate_staged_bin(
    install_root: Path,
    stage_dir: Path,
    bin_entries: list[tuple[str, str]],
) -> None:
    """Populate `stage_dir/bin/*` from verified local files (hardlink preferred)."""
    for rel, _sha in bin_entries:
        src = install_root / Path(*rel.split("/"))
        dest = stage_dir / Path(*rel.split("/"))
        if dest.exists() or dest.is_symlink():
            raise ValueError(f"轻量更新包意外包含 bin 文件：{rel}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(src, dest)
        except OSError:
            with src.open("rb") as fin, dest.open("wb") as fout:
                shutil.copyfileobj(fin, fout, length=1024 * 1024)
                fout.flush()
                os.fsync(fout.fileno())


def extract_update_zip_safely(zip_path: Path, stage_dir: Path) -> None:
    stage_dir.mkdir(parents=True, exist_ok=True)
    root_resolved = stage_dir.resolve()
    seen_casefold: set[str] = set()

    with zipfile.ZipFile(zip_path, "r") as zf:
        infos = [i for i in zf.infolist() if not i.is_dir()]
        if not infos:
            raise ValueError("更新压缩包为空")
        parts_all = [Path(i.filename.replace("\\", "/")).parts for i in infos]
        strip_outer = (
            all(len(p) > 1 for p in parts_all)
            and len({p[0].lower() for p in parts_all}) == 1
            and parts_all[0][0].lower() == "jav-sub"
        )
        for info in infos:
            mode = (info.external_attr >> 16) & 0o170000
            if mode == 0o120000:
                raise ValueError(f"更新压缩包不允许包含符号链接：{info.filename}")
            parts = Path(info.filename.replace("\\", "/")).parts
            if strip_outer:
                parts = parts[1:]
            rel = validate_safe_relpath("/".join(parts))
            key = rel.lower()
            if key in seen_casefold:
                raise ValueError(f"更新压缩包存在大小写冲突路径：{rel}")
            seen_casefold.add(key)

            dest = (root_resolved / Path(*rel.split("/"))).resolve()
            if not dest.is_relative_to(root_resolved):
                raise ValueError(f"更新压缩包路径越界：{info.filename}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, dest.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=512 * 1024)
                dst.flush()
                os.fsync(dst.fileno())


def _require_existing_dir(path: Path, missing_msg: str) -> None:
    """Confirm `path` is an existing directory without swallowing transient `PermissionError`."""
    try:
        st = path.stat()
    except (FileNotFoundError, NotADirectoryError) as exc:
        raise ValueError(missing_msg) from exc
    if not stat.S_ISDIR(st.st_mode):
        raise ValueError(missing_msg)


def _require_existing_file(path: Path, missing_msg: str) -> None:
    """Confirm `path` is an existing regular file without swallowing transient `PermissionError`."""
    try:
        st = path.stat()
    except (FileNotFoundError, NotADirectoryError) as exc:
        raise ValueError(missing_msg) from exc
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(missing_msg)


def _raise_walk_error(exc: OSError) -> None:
    raise exc


def verify_staged_manifest(staged_dir: Path, manifest: dict[str, Any]) -> list[str]:
    dist_entries = validate_manifest_header(manifest)
    staged_resolved = staged_dir.resolve()

    index_path = staged_dir / RELEASE_INDEX_NAME
    _require_existing_file(index_path, "更新包缺少 release-files.json 文件索引")
    index_data = json.loads(index_path.read_text(encoding="utf-8"))
    if not isinstance(index_data, dict) or index_data.get("schema") != RELEASE_INDEX_SCHEMA:
        raise ValueError("release-files.json schema 无效")
    raw_files = index_data.get("files")
    if not isinstance(raw_files, list) or not raw_files:
        raise ValueError("release-files.json 文件列表为空")
    indexed_files = [validate_safe_relpath(str(item)) for item in raw_files]

    expected_by_path: dict[str, str] = {}
    for entry in dist_entries:
        rel = validate_safe_relpath(str(entry.get("path") or ""))
        sha = str(entry.get("sha256") or "").strip().lower()
        if len(sha) != 64 or not SHA256_HEX_RE.fullmatch(sha):
            raise ValueError(f"清单条目缺少有效 SHA-256：{rel}")
        key = rel.lower()
        if key in expected_by_path:
            raise ValueError(f"release-manifest.json 包含重复条目：{rel}")
        expected_by_path[key] = sha
        fpath = (staged_resolved / Path(*rel.split("/"))).resolve()
        if not fpath.is_relative_to(staged_resolved):
            raise ValueError(f"更新包缺失清单声明的文件：{rel}")
        _require_existing_file(fpath, f"更新包缺失清单声明的文件：{rel}")
        if sha256_file(fpath) != sha:
            raise ValueError(f"文件 SHA-256 校验失败：{rel}")

    for dirpath, dirnames, filenames in os.walk(staged_resolved, onerror=_raise_walk_error):
        base_dir = Path(dirpath)
        for dname in dirnames:
            dpath = base_dir / dname
            if stat.S_ISLNK(dpath.lstat().st_mode):
                raise ValueError(
                    f"更新包不允许包含符号链接：{dpath.relative_to(staged_resolved).as_posix()}"
                )
        for fname in filenames:
            fpath = base_dir / fname
            st = fpath.lstat()
            if stat.S_ISLNK(st.st_mode):
                raise ValueError(
                    f"更新包不允许包含符号链接：{fpath.relative_to(staged_resolved).as_posix()}"
                )
            if not stat.S_ISREG(st.st_mode):
                continue
            rel = fpath.relative_to(staged_resolved).as_posix()
            if rel.lower() not in expected_by_path:
                raise ValueError(f"更新包包含未在清单登记的额外文件：{rel}")

    seen_indexed: set[str] = set()
    for rel in indexed_files:
        key = rel.lower()
        if key in seen_indexed:
            raise ValueError(f"release-files.json 包含重复条目：{rel}")
        seen_indexed.add(key)

    expected_set = set(expected_by_path.keys())
    extra_in_index = sorted(seen_indexed - expected_set)
    if extra_in_index:
        raise ValueError(f"release-files.json 包含未在清单登记的文件：{extra_in_index[0]}")
    missing_from_index = sorted(expected_set - seen_indexed)
    if missing_from_index:
        raise ValueError(f"release-files.json 遗漏清单声明的文件：{missing_from_index[0]}")

    return indexed_files


def verify_pending_update_meta(
    updates_dir: Path,
    meta: Any,
) -> tuple[Path, Path, dict[str, Any], list[str]]:
    """Validate `pending-update.json` containment, manifest hash, and staged payload."""
    if not isinstance(meta, dict):
        raise ValueError("pending-update.json 格式无效")
    updates_resolved = updates_dir.resolve()

    raw_staged = str(meta.get("staged_dir") or "staged").strip()
    raw_manifest = str(meta.get("manifest_file") or RELEASE_MANIFEST_NAME).strip()
    if not raw_staged or not raw_manifest:
        raise ValueError("pending-update.json 缺少暂存目录或清单路径")

    staged_dir = (updates_resolved / raw_staged).resolve()
    manifest_path = (updates_resolved / raw_manifest).resolve()
    if (
        staged_dir == updates_resolved
        or not staged_dir.is_relative_to(updates_resolved)
        or not manifest_path.is_relative_to(updates_resolved)
    ):
        raise ValueError("pending-update.json 包含越界路径")
    _require_existing_dir(staged_dir, "待应用的暂存更新目录或清单文件不存在")
    _require_existing_file(manifest_path, "待应用的暂存更新目录或清单文件不存在")

    expected_man_sha = str(meta.get("manifest_sha256") or "").strip().lower()
    if len(expected_man_sha) != 64 or not SHA256_HEX_RE.fullmatch(expected_man_sha):
        raise ValueError("pending-update.json 缺少有效的清单 SHA-256")
    if sha256_file(manifest_path).lower() != expected_man_sha:
        raise ValueError("pending-update.json 清单 SHA-256 校验失败")

    manifest_obj = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = verify_staged_manifest(staged_dir, manifest_obj)
    return (staged_dir, manifest_path, manifest_obj, files)
