"""Workspace path layout, atomic file persistence, and multi-window instance locks."""

from __future__ import annotations

import ctypes
import hashlib
import json
import logging
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psutil
from filelock import FileLock, Timeout

from core.errors import JobCancelledError

logger = logging.getLogger(__name__)

_VERSION_RE = re.compile(r'^\s*version\s*=\s*"([^"]+)"', re.M)
_ATOMIC_REPLACE_RETRIES = 8
_ATOMIC_REPLACE_BASE_SLEEP_S = 0.025


def is_reparse_point(path: Path) -> bool:
    """Return True for symlinks, Windows junctions, or any reparse point (fail-closed on OSError)."""
    try:
        if path.is_symlink():
            return True
        is_junction = getattr(os.path, "isjunction", None)
        if callable(is_junction) and is_junction(path):
            return True
        st = os.lstat(path)
        attrs = getattr(st, "st_file_attributes", 0)
        reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
        if reparse_flag and (attrs & reparse_flag):
            return True
    except OSError:
        return True
    return False


def _lexical_relative_parts(target: Path, root: Path) -> tuple[str, ...] | None:
    """Return path components of `target` below `root` without resolving symlinks/junctions."""
    t_abs = os.path.normpath(os.path.abspath(str(target)))
    r_abs = os.path.normpath(os.path.abspath(str(root)))
    t_cmp = os.path.normcase(t_abs)
    r_cmp = os.path.normcase(r_abs)
    if t_cmp == r_cmp:
        return ()
    prefix = r_cmp if r_cmp.endswith(os.sep) else r_cmp + os.sep
    if not t_cmp.startswith(prefix):
        return None
    rel = t_abs[len(prefix):]
    if not rel:
        return ()
    return Path(rel).parts


def has_reparse_point_between(target: Path, *, workspace_root: Path) -> bool:
    """Check every lexical component from `workspace_root` down to `target` BEFORE resolving."""
    ws_abs = Path(os.path.normpath(os.path.abspath(str(workspace_root))))
    parts = _lexical_relative_parts(target, ws_abs)
    if parts is None:
        return True
    cur = ws_abs
    for part in parts:
        cur = cur / part
        if is_reparse_point(cur):
            return True
    return False


def is_safe_workspace_path(
    target: Path,
    *,
    allowed_root: Path,
    workspace_root: Path,
) -> bool:
    """Verify `target` and all ancestors back to `workspace_root` contain no reparse points and stay within bounds."""
    ws_abs = Path(os.path.normpath(os.path.abspath(str(workspace_root))))
    allowed_abs = Path(os.path.normpath(os.path.abspath(str(allowed_root))))
    target_abs = Path(os.path.normpath(os.path.abspath(str(target))))

    if has_reparse_point_between(allowed_abs, workspace_root=ws_abs):
        return False
    if has_reparse_point_between(target_abs, workspace_root=ws_abs):
        return False
    if _lexical_relative_parts(target_abs, allowed_abs) is None:
        return False
    try:
        ws_res = ws_abs.resolve()
        allowed_res = allowed_abs.resolve()
        target_res = target_abs.resolve()
    except OSError:
        return False
    return target_res.is_relative_to(allowed_res) and target_res.is_relative_to(ws_res)


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def runtime_root() -> Path:
    env_root = os.getenv("JAV_SUB_ROOT", "").strip()
    if env_root:
        return Path(env_root).expanduser().resolve()
    if is_frozen():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[2]


def read_app_version(root: Path | None = None) -> str:
    base = (root or runtime_root()).resolve()
    pyproject = base / "pyproject.toml"
    try:
        text = pyproject.read_text(encoding="utf-8")
        match = _VERSION_RE.search(text)
        if match:
            return match.group(1).strip()
    except OSError:
        pass
    return "1.2.0"


def read_bundled_release_notes(root: Path | None = None) -> str:
    """Read the bundled single-source Markdown release notes shipped inside `src/web/static/`."""
    candidates: list[Path] = []
    if root is not None:
        candidates.append(Path(root).expanduser().resolve() / "src" / "web" / "static" / "release-notes.md")
    candidates.append(Path(__file__).resolve().parents[1] / "web" / "static" / "release-notes.md")
    seen: set[Path] = set()
    for path in candidates:
        if path in seen:
            continue
        seen.add(path)
        try:
            if path.is_file():
                return path.read_text(encoding="utf-8").strip()
        except (OSError, UnicodeError):
            return ""
    return ""


@dataclass(frozen=True)
class WorkspacePaths:
    root: Path

    def __post_init__(self) -> None:
        object.__setattr__(self, "root", Path(self.root).expanduser().resolve())

    @property
    def config_dir(self) -> Path:
        return self.root / "config"

    @property
    def config_file(self) -> Path:
        return self.config_dir / "config.json"

    @property
    def models_dir(self) -> Path:
        return self.root / "models"

    @property
    def runtime_llama_dir(self) -> Path:
        return self.models_dir / "runtime" / "llama-cpp"

    @property
    def outputs_dir(self) -> Path:
        return self.root / "outputs"

    @property
    def cache_dir(self) -> Path:
        return self.root / "cache"

    @property
    def asr_cache_dir(self) -> Path:
        return self.cache_dir / "asr"

    @property
    def llm_cache_dir(self) -> Path:
        return self.cache_dir / "llm"

    @property
    def web_cache_dir(self) -> Path:
        return self.cache_dir / "web"

    @property
    def uv_cache_dir(self) -> Path:
        return self.cache_dir / "uv"

    @property
    def web_db_path(self) -> Path:
        return self.web_cache_dir / "state.db"

    @property
    def version_state_path(self) -> Path:
        return self.web_cache_dir / "version-state.json"

    @property
    def logs_dir(self) -> Path:
        return self.root / "logs"

    @property
    def job_logs_dir(self) -> Path:
        return self.logs_dir / "jobs"

    @property
    def tmp_dir(self) -> Path:
        return self.root / "tmp"

    @property
    def jobs_tmp_dir(self) -> Path:
        return self.tmp_dir / "jobs"

    @property
    def chunks_tmp_dir(self) -> Path:
        return self.tmp_dir / "chunks"

    @property
    def updates_tmp_dir(self) -> Path:
        return self.tmp_dir / "updates"

    @property
    def upgrade_leftovers_dir(self) -> Path:
        return self.tmp_dir / "upgrade-leftovers"

    @property
    def launcher_tmp_dir(self) -> Path:
        return self.tmp_dir / "launcher"

    @property
    def mux_tmp_dir(self) -> Path:
        return self.tmp_dir / "mux"

    @property
    def mux_lock_path(self) -> Path:
        return self.web_cache_dir / "mux.lock"

    @property
    def prefetch_tmp_dir(self) -> Path:
        return self.tmp_dir / "prefetch"

    @property
    def prefetch_lock_path(self) -> Path:
        return self.web_cache_dir / "prefetch.lock"

    @property
    def bin_dir(self) -> Path:
        return self.root / "bin"

    def ensure_runtime_dirs(self) -> None:
        for directory in (
            self.config_dir,
            self.models_dir,
            self.outputs_dir,
            self.asr_cache_dir,
            self.llm_cache_dir,
            self.web_cache_dir,
            self.logs_dir,
            self.job_logs_dir,
            self.jobs_tmp_dir,
            self.launcher_tmp_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


def default_paths() -> WorkspacePaths:
    return WorkspacePaths(runtime_root())


def replace_atomically(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    last_err: OSError | None = None
    for attempt in range(_ATOMIC_REPLACE_RETRIES):
        try:
            os.replace(src, dst)
            return
        except PermissionError as exc:
            last_err = exc
            time.sleep(_ATOMIC_REPLACE_BASE_SLEEP_S * (attempt + 1))
    if last_err is not None:
        raise last_err


def write_bytes_atomic(path: Path, data: bytes) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    # Keep sibling temp name well below POSIX/SMB 255-byte NAME_MAX even for long multibyte titles.
    prefix = f"{target.name}."
    if len(prefix.encode("utf-8")) > 200:
        prefix = "javsub_tmp_"
    fd, tmp_name = tempfile.mkstemp(
        prefix=prefix,
        suffix=".tmp",
        dir=str(target.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        replace_atomically(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def write_text_atomic(path: Path, content: str, *, encoding: str = "utf-8") -> None:
    write_bytes_atomic(path, content.encode(encoding))


def move_exclusive_no_overwrite(src: Path, dst: Path) -> None:
    """Atomically move `src` to `dst` without overwriting; raises `FileExistsError` if `dst` exists."""
    if os.name == "nt":
        # Windows `MoveFileW` (`os.rename`) fails atomically with `FileExistsError` when `dst` exists
        # across NTFS, exFAT, FAT32, and SMB/NAS shares, without ever falling back to `os.replace()`.
        last_perm: PermissionError | None = None
        for attempt in range(4):
            try:
                os.rename(src, dst)
                return
            except FileExistsError:
                raise
            except PermissionError as exc:
                last_perm = exc
                time.sleep(0.05 * (attempt + 1))
        if last_perm is not None:
            raise last_perm
        return
    os.link(src, dst)
    src.unlink(missing_ok=True)


def normalize_path_set(paths_set: Any) -> set[str]:
    """Normalize a collection of `Path` objects into lowercase raw + resolved path strings."""
    out: set[str] = set()
    for p in paths_set:
        out.add(str(p).lower())
        try:
            out.add(str(p.resolve()).lower())
        except OSError:
            pass
    return out


def find_windows_system_exe(
    name: str,
    *,
    relative_subdirs: tuple[str, ...] = ("System32",),
    extra_candidates: tuple[Path, ...] = (),
) -> str | None:
    """Resolve a system executable via PATH first, then standard `%SystemRoot%` / extra locations on Windows."""
    found = shutil.which(name)
    if found:
        return found
    if os.name != "nt":
        return None
    sys_root = Path(os.environ.get("SystemRoot") or os.environ.get("WINDIR") or r"C:\Windows")
    exe_name = name if name.lower().endswith(".exe") else f"{name}.exe"
    for subdir in relative_subdirs:
        cand = sys_root / subdir / exe_name
        if cand.is_file():
            return str(cand)
    for cand in extra_candidates:
        if cand.is_file():
            return str(cand)
    return None


def no_window_kwargs() -> dict[str, Any]:
    """Return `CREATE_NO_WINDOW` subprocess kwargs on Windows to avoid console flashes."""
    if os.name == "nt":
        return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)}
    return {}


def clear_windows_hidden_attr(path: Path) -> None:
    """Clear Windows/SMB `FILE_ATTRIBUTE_HIDDEN` on exported user-facing files if set."""
    if os.name != "nt":
        return
    try:
        kernel32 = ctypes.windll.kernel32
        attrs = int(kernel32.GetFileAttributesW(str(path)))
        if attrs != 0xFFFFFFFF and (attrs & 0x2):
            kernel32.SetFileAttributesW(str(path), attrs & ~0x2)
    except Exception:
        pass


def format_byte_size(num_bytes: int, *, binary: bool = True, iec: bool = False) -> str:
    """Format byte sizes as decimal (`GB/MB/KB`), binary (`GB/MB/KB`), or IEC (`GiB/MiB/KiB`)."""
    size = max(0, int(num_bytes))
    if not binary:
        units = ((1_000_000_000, "GB", ".2f"), (1_000_000, "MB", ".1f"), (1_000, "KB", ".1f"))
    elif iec:
        units = ((1024**3, "GiB", ".2f"), (1024**2, "MiB", ".1f"), (1024, "KiB", ".1f"))
    else:
        units = ((1024**3, "GB", ".2f"), (1024**2, "MB", ".1f"), (1024, "KB", ".0f"))
    for threshold, suffix, fmt in units:
        if size >= threshold:
            return f"{size / threshold:{fmt}} {suffix}"
    return f"{size} B"


def sha256_file(
    path: Path,
    *,
    chunk_size: int = 1024 * 1024,
    cancel_event: threading.Event | None = None,
    cancel_message: str = "任务已取消",
) -> str:
    """Stream lowercase hexadecimal SHA-256 of `path`, optionally polling `cancel_event`."""
    hasher = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while chunk := fh.read(chunk_size):
            if cancel_event is not None and cancel_event.is_set():
                raise JobCancelledError(cancel_message)
            hasher.update(chunk)
    return hasher.hexdigest().lower()


def write_json_atomic(path: Path, payload: Any, *, indent: int = 2) -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=indent) + "\n"
    write_text_atomic(path, text, encoding="utf-8")


def _pid_matches_slot(pid: int, created_at: float | None) -> bool:
    if pid <= 0:
        return False
    if pid == os.getpid():
        return True
    try:
        proc = psutil.Process(pid)
        if not proc.is_running():
            return False
        if created_at is not None and abs(proc.create_time() - created_at) > 5.0:
            return False
        return True
    except psutil.AccessDenied:
        # Process exists but belongs to an elevated session; treat as alive so we never stomp on it.
        return True
    except (psutil.NoSuchProcess, OSError):
        return False


class WorkspaceInstanceLock:
    """Tracks active desktop/server windows sharing one workspace directory."""

    def __init__(self, paths: WorkspacePaths, *, gate_timeout_s: float = 20.0) -> None:
        self.paths = paths
        self.gate_timeout_s = max(1.0, float(gate_timeout_s))
        self.slots_dir = paths.launcher_tmp_dir / "slots"
        self.gate_path = paths.launcher_tmp_dir / "workspace.gate"
        self.slot_id = f"slot-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        self.slot_file = self.slots_dir / f"{self.slot_id}.json"
        self._acquired = False

    def acquire(self) -> None:
        self.slots_dir.mkdir(parents=True, exist_ok=True)
        lock = FileLock(str(self.gate_path), timeout=self.gate_timeout_s)
        try:
            with lock:
                self._prune_dead_slots()
                created_at: float | None = None
                try:
                    created_at = psutil.Process(os.getpid()).create_time()
                except OSError:
                    pass
                write_json_atomic(
                    self.slot_file,
                    {
                        "slot_id": self.slot_id,
                        "pid": os.getpid(),
                        "process_created_at": created_at,
                        "registered_at": time.time(),
                    },
                )
                self._acquired = True
        except Timeout as exc:
            raise RuntimeError(
                f"另一个 jav-sub 窗口正在清理临时目录，等待 {self.gate_timeout_s:.0f}s 超时，请稍后重试。"
            ) from exc

    def active_peer_count(self) -> int:
        if not self.slots_dir.is_dir():
            return 0
        peers = 0
        for entry in self.slots_dir.glob("slot-*.json"):
            if entry == self.slot_file:
                continue
            if self._slot_is_alive(entry):
                peers += 1
        return peers

    @contextmanager
    def gate_lock(self, *, timeout_s: float = 1.0) -> Iterator[None]:
        """Serialize brief workspace config writes against `exclusive_maintenance`."""
        self.slots_dir.mkdir(parents=True, exist_ok=True)
        lock = FileLock(str(self.gate_path), timeout=max(0.1, float(timeout_s)))
        try:
            lock.acquire()
        except Timeout as exc:
            raise RuntimeError("工作区正在执行维护清理，请稍后重试。") from exc
        try:
            yield
        finally:
            try:
                lock.release()
            except OSError:
                pass

    @contextmanager
    def exclusive_maintenance(self, *, timeout_s: float = 1.0) -> Iterator[None]:
        """Hold `workspace.gate` exclusively across a maintenance operation after checking no peer exists."""
        self.slots_dir.mkdir(parents=True, exist_ok=True)
        lock = FileLock(str(self.gate_path), timeout=max(0.1, float(timeout_s)))
        try:
            lock.acquire()
        except Timeout as exc:
            raise RuntimeError("另一个 jav-sub 窗口正在操作工作区，请先关闭后再试。") from exc
        try:
            self._prune_dead_slots()
            if self.active_peer_count() > 0:
                raise RuntimeError("检测到其他正在运行的 jav-sub 窗口，请先关闭后再执行存储清理。")
            yield
        finally:
            try:
                lock.release()
            except OSError:
                pass

    def release(self, *, preserve_job_ids: set[str] | None = None, sweep_tmp: bool = True) -> None:
        if not self._acquired:
            return
        self._acquired = False
        lock = FileLock(str(self.gate_path), timeout=3.0)
        try:
            with lock:
                self.slot_file.unlink(missing_ok=True)
                alive = self._prune_dead_slots()
                if alive == 0 and sweep_tmp:
                    self._sweep_disposable_tmp(preserve_job_ids=preserve_job_ids or set())
        except (Timeout, OSError):
            try:
                self.slot_file.unlink(missing_ok=True)
            except OSError:
                pass

    def _slot_is_alive(self, path: Path) -> bool:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        if not isinstance(data, dict):
            return False
        pid = int(data.get("pid") or 0)
        created_raw = data.get("process_created_at")
        created_at = float(created_raw) if isinstance(created_raw, (int, float)) else None
        return _pid_matches_slot(pid, created_at)

    def _prune_dead_slots(self) -> int:
        if not self.slots_dir.is_dir():
            return 0
        alive = 0
        for entry in list(self.slots_dir.glob("slot-*.json")):
            if self._slot_is_alive(entry):
                alive += 1
            else:
                entry.unlink(missing_ok=True)
        return alive

    def _sweep_disposable_tmp(self, *, preserve_job_ids: set[str]) -> None:
        if self.paths.chunks_tmp_dir.is_dir():
            shutil.rmtree(self.paths.chunks_tmp_dir, ignore_errors=True)
        if self.paths.mux_tmp_dir.is_dir():
            if self.paths.mux_lock_path.exists():
                mux_lock = FileLock(str(self.paths.mux_lock_path), timeout=0.0)
                try:
                    mux_lock.acquire()
                except Timeout:
                    mux_lock = None
                except OSError:
                    mux_lock = None
                if mux_lock is not None:
                    try:
                        shutil.rmtree(self.paths.mux_tmp_dir, ignore_errors=True)
                    finally:
                        try:
                            mux_lock.release()
                        except OSError:
                            pass
            else:
                shutil.rmtree(self.paths.mux_tmp_dir, ignore_errors=True)
        if self.paths.prefetch_tmp_dir.is_dir():
            if self.paths.prefetch_lock_path.exists():
                pf_lock = FileLock(str(self.paths.prefetch_lock_path), timeout=0.0)
                try:
                    pf_lock.acquire()
                except (Timeout, OSError):
                    pf_lock = None
                if pf_lock is not None:
                    try:
                        shutil.rmtree(self.paths.prefetch_tmp_dir, ignore_errors=True)
                    finally:
                        try:
                            pf_lock.release()
                        except OSError:
                            pass
            else:
                shutil.rmtree(self.paths.prefetch_tmp_dir, ignore_errors=True)
        if self.paths.jobs_tmp_dir.is_dir():
            for child in list(self.paths.jobs_tmp_dir.iterdir()):
                if child.name in preserve_job_ids:
                    continue
                if child.is_dir():
                    shutil.rmtree(child, ignore_errors=True)
                else:
                    child.unlink(missing_ok=True)
