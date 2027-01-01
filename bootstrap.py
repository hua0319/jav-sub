"""Pure-stdlib Windows release bootstrapper, environment installer, and self-updater.

Compiled into `jav-sub.exe` via `packaging/jav-sub-setup.spec`. Strictly limited
to the Python standard library so it runs before `.venv` exists.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import hashlib
import json
import os
import re
import shutil
import socket
import ssl
import stat
import subprocess
import sys
import tempfile
import time
import tomllib
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlsplit

FROZEN = bool(getattr(sys, "frozen", False))
ROOT = (
    Path(sys.executable).resolve().parent
    if FROZEN
    else Path(__file__).resolve().parent
)
if not FROZEN:
    _SRC_DIR = str(ROOT / "src")
    if _SRC_DIR not in sys.path:
        sys.path.insert(0, _SRC_DIR)

from core.release_bundle import (  # noqa: E402
    GITHUB_LATEST_RELEASE_URL,
    PENDING_UPDATE_NAME,
    RELEASE_INDEX_NAME,
    RELEASE_INDEX_SCHEMA,
    RELEASE_MANIFEST_NAME,
    SHA256_HEX_RE as _SHA256_HEX_RE,
    UPDATE_ARCHIVE_NAME,
    UPDATE_LIGHT_ARCHIVE_NAME,
    UPDATE_LIGHT_SHA256_NAME,
    UPDATE_SHA256_NAME,
    extract_update_zip_safely,
    hydrate_staged_bin,
    is_allowed_release_url,
    local_bin_matches_manifest,
    parse_strict_semver as parse_semver,
    sha256_bytes,
    sha256_file,
    validate_manifest_header,
    verify_pending_update_meta,
    verify_staged_manifest,
    write_bytes_atomic,
    write_json_atomic,
)

PYPI_UV_JSON_URL = "https://pypi.org/pypi/uv/json"
PYPI_PROBE_HOST_URL = "https://pypi.org/simple/"
CN_PYPI_SIMPLE_URL = "https://pypi.tuna.tsinghua.edu.cn/simple"
CN_PYPI_SIMPLE_MIRRORS = (
    CN_PYPI_SIMPLE_URL,
    "https://mirrors.cloud.tencent.com/pypi/simple",
)
CN_PYPI_UV_SIMPLE_URL = "https://pypi.tuna.tsinghua.edu.cn/simple/uv/"
CN_PYTHON_INSTALL_MIRRORS = (
    "https://mirror.nju.edu.cn/github-release/astral-sh/python-build-standalone/",
    "https://registry.npmmirror.com/-/binary/python-build-standalone/",
)
SLOW_PROBE_KBPS = 200.0

INSTALL_STAMP_FILE = ".jav-sub-env-stamp.json"
RESTART_FOR_UPDATE_EXIT_CODE = 42

REQUIRED_IMPORTS = (
    "fastapi",
    "filelock",
    "huggingface_hub",
    "httpx",
    "numpy",
    "opencc",
    "psutil",
    "uvicorn",
    "webview",
)
CLI_PASSTHROUGH_SUBCOMMANDS = frozenset({"run", "doctor", "config", "jobs", "models", "storage"})

_UV_STABLE_WIN_WHEEL_RE = re.compile(r"^uv-(\d+)\.(\d+)\.(\d+)-.*win_amd64\.whl$", re.IGNORECASE)
_VERSION_LINE_RE = re.compile(r'^\s*version\s*=\s*"([^"]+)"', re.M)
_ALLOCATED_CONSOLE = False
_DEVNULL_STREAM_IDS: set[int] = set()
_CON_STREAMS: list[Any] = []


def _no_window_kwargs() -> dict[str, Any]:
    if os.name == "nt":
        return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)}
    return {}


def _child_console_kwargs() -> dict[str, Any]:
    """Forward active console or redirected pipe handles to child CLI processes."""
    no_window = False
    if os.name == "nt":
        try:
            no_window = not ctypes.windll.kernel32.GetConsoleWindow()
        except Exception:
            no_window = False

    con_stream_ids = {id(s) for s in _CON_STREAMS}
    kw: dict[str, Any] = {}
    for name, stream in (("stdin", sys.stdin), ("stdout", sys.stdout), ("stderr", sys.stderr)):
        if stream is None:
            continue
        if no_window and (
            id(stream) in con_stream_ids
            or getattr(stream, "name", "") in ("CONIN$", "CONOUT$")
        ):
            kw[name] = subprocess.DEVNULL
            continue
        try:
            fd = stream.fileno()
        except Exception:
            continue
        if fd < 0:
            kw[name] = subprocess.DEVNULL
            continue
        try:
            os.fstat(fd)
        except OSError:
            kw[name] = subprocess.DEVNULL
            continue
        kw[name] = stream
    if no_window:
        kw.update(_no_window_kwargs())
    return kw


def _is_missing_stream(stream: Any) -> bool:
    return stream is None or id(stream) in _DEVNULL_STREAM_IDS


def _bind_devnull_if_missing() -> None:
    if sys.stdout is None:
        fh = open(os.devnull, "w", encoding="utf-8", errors="replace")
        _DEVNULL_STREAM_IDS.add(id(fh))
        sys.stdout = fh
    if sys.stderr is None:
        fh = open(os.devnull, "w", encoding="utf-8", errors="replace")
        _DEVNULL_STREAM_IDS.add(id(fh))
        sys.stderr = fh


def _bind_console_streams() -> None:
    global _CON_STREAMS
    try:
        ctypes.windll.kernel32.SetConsoleOutputCP(65001)
        ctypes.windll.kernel32.SetConsoleCP(65001)
    except Exception:
        pass
    if _is_missing_stream(sys.stdin):
        try:
            fh_in = open("CONIN$", "r", encoding="utf-8", errors="replace")
            _CON_STREAMS.append(fh_in)
            sys.stdin = fh_in
        except OSError:
            pass
    if _is_missing_stream(sys.stdout):
        try:
            fh_out = open("CONOUT$", "w", encoding="utf-8", errors="replace")
            _CON_STREAMS.append(fh_out)
            sys.stdout = fh_out
        except OSError:
            pass
    if _is_missing_stream(sys.stderr):
        try:
            fh_err = open("CONOUT$", "w", encoding="utf-8", errors="replace")
            _CON_STREAMS.append(fh_err)
            sys.stderr = fh_err
        except OSError:
            pass


class _PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [
        ("dwSize", ctypes.c_uint32),
        ("cntUsage", ctypes.c_uint32),
        ("th32ProcessID", ctypes.c_uint32),
        ("th32DefaultHeapID", ctypes.c_void_p),
        ("th32ModuleID", ctypes.c_uint32),
        ("cntThreads", ctypes.c_uint32),
        ("th32ParentProcessID", ctypes.c_uint32),
        ("pcPriClassBase", ctypes.c_int32),
        ("dwFlags", ctypes.c_uint32),
        ("szExeFile", ctypes.c_wchar * 260),
    ]


def _ancestor_pids(max_depth: int = 4) -> list[int]:
    """Walk parent PIDs so PyInstaller onefile child can attach to an ancestor CMD/PowerShell console."""
    if os.name != "nt":
        return []
    k32 = ctypes.windll.kernel32
    k32.CreateToolhelp32Snapshot.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
    k32.CreateToolhelp32Snapshot.restype = ctypes.c_void_p
    k32.CloseHandle.argtypes = [ctypes.c_void_p]
    k32.CloseHandle.restype = ctypes.c_int
    snap = k32.CreateToolhelp32Snapshot(0x00000002, 0)
    if not snap or snap == ctypes.c_void_p(-1).value:
        return []
    parent_map: dict[int, int] = {}
    try:
        entry = _PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(_PROCESSENTRY32W)
        if k32.Process32FirstW(snap, ctypes.byref(entry)):
            while True:
                parent_map[int(entry.th32ProcessID)] = int(entry.th32ParentProcessID)
                if not k32.Process32NextW(snap, ctypes.byref(entry)):
                    break
    finally:
        k32.CloseHandle(snap)
    ancestors: list[int] = []
    cur = os.getpid()
    seen: set[int] = {cur}
    for _ in range(max_depth):
        ppid = parent_map.get(cur, 0)
        if not ppid or ppid in seen:
            break
        ancestors.append(ppid)
        seen.add(ppid)
        cur = ppid
    return ancestors


def _attach_parent_console_if_needed() -> bool:
    if os.name != "nt":
        return True
    if not _is_missing_stream(sys.stdout) and not _is_missing_stream(sys.stderr):
        return True
    try:
        k32 = ctypes.windll.kernel32
        # Try direct parent first (-1), then ancestor PIDs (PyInstaller onefile spawns a console-less outer bootloader).
        for target_pid in (0xFFFFFFFF, *_ancestor_pids(4)):
            if k32.AttachConsole(ctypes.c_uint32(target_pid)):
                _bind_console_streams()
                return True
    except Exception:
        pass
    _bind_devnull_if_missing()
    return False


def _ensure_interactive_console() -> bool:
    global _ALLOCATED_CONSOLE
    if os.name != "nt":
        return True
    if not _is_missing_stream(sys.stdout) and not _is_missing_stream(sys.stderr):
        return True
    if _attach_parent_console_if_needed():
        return True
    try:
        if ctypes.windll.kernel32.AllocConsole():
            _ALLOCATED_CONSOLE = True
            _bind_console_streams()
            return True
    except Exception:
        pass
    _bind_devnull_if_missing()
    return False


def _release_allocated_console() -> None:
    global _ALLOCATED_CONSOLE, _CON_STREAMS
    if not _ALLOCATED_CONSOLE or os.name != "nt":
        return
    for stream in _CON_STREAMS:
        try:
            stream.flush()
        except Exception:
            pass
        try:
            stream.close()
        except Exception:
            pass
    _CON_STREAMS = []
    sys.stdin = None
    sys.stdout = None
    sys.stderr = None
    try:
        ctypes.windll.kernel32.FreeConsole()
    except Exception:
        pass
    _ALLOCATED_CONSOLE = False
    _bind_devnull_if_missing()


def read_local_version(base: Path = ROOT) -> str:
    try:
        txt = (base / "pyproject.toml").read_text(encoding="utf-8")
        m = _VERSION_LINE_RE.search(txt)
        if m:
            return m.group(1).strip()
    except OSError:
        pass
    return "1.2.0"


def _user_agent(base: Path = ROOT) -> str:
    return f"jav-sub/{read_local_version(base)}"


# --- Config & Proxy (stdlib) -------------------------------------------------


def read_saved_config(base: Path = ROOT) -> dict[str, str]:
    cfg = base / "config" / "config.json"
    if not cfg.is_file():
        return {}
    try:
        parsed = json.loads(cfg.read_text(encoding="utf-8"))
        if isinstance(parsed, dict):
            return {str(k): str(v) for k, v in parsed.items() if v is not None}
    except (OSError, ValueError):
        pass
    return {}


def save_proxy_to_config(proxy_url: str, base: Path = ROOT) -> None:
    parts = urlsplit(proxy_url if "://" in proxy_url else f"http://{proxy_url}")
    scheme = (parts.scheme or "http").lower()
    if scheme in ("socks5h", "socks"):
        scheme = "socks5"
    host = parts.hostname or ""
    port = str(parts.port or "")
    if not host or not port:
        return
    cfg_path = base / "config" / "config.json"
    existing: dict[str, Any] = {}
    if cfg_path.is_file():
        try:
            loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing = loaded
            else:
                return
        except (OSError, ValueError):
            # Never clobber a malformed config file.
            return
    existing["PROXY_PROTOCOL"] = scheme
    existing["PROXY_HOST"] = host
    existing["PROXY_PORT"] = port
    write_json_atomic(cfg_path, existing)


def save_cn_mirror_to_config(enabled: bool, base: Path = ROOT) -> None:
    cfg_path = base / "config" / "config.json"
    existing: dict[str, Any] = {}
    if cfg_path.is_file():
        try:
            loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing = loaded
            else:
                return
        except (OSError, ValueError):
            return
    existing["CN_MIRROR_ENABLED"] = "1" if enabled else "0"
    write_json_atomic(cfg_path, existing)


def resolve_cn_mirror_enabled(cli_flag: bool, cfg: dict[str, str]) -> bool:
    if cli_flag:
        return True
    raw = os.environ.get("CN_MIRROR_ENABLED", "").strip() or cfg.get("CN_MIRROR_ENABLED", "").strip()
    return raw.lower() in ("1", "true", "yes", "on")


def resolve_effective_proxy(cli_proxy: str, cfg: dict[str, str]) -> str:
    if cli_proxy.strip():
        raw = cli_proxy.strip()
        return raw if "://" in raw else f"http://{raw}"
    host = cfg.get("PROXY_HOST", "").strip()
    port = cfg.get("PROXY_PORT", "").strip()
    proto = cfg.get("PROXY_PROTOCOL", "http").strip().lower() or "http"
    if host and port:
        h = f"[{host}]" if ":" in host and not host.startswith("[") else host
        return f"{proto}://{h}:{port}"
    return ""


class _Socks5HTTPConnection:
    """Minimal stdlib SOCKS5 tunnel helper for `urllib` HTTPS/HTTP downloads."""

    @staticmethod
    def _recv_exact(sock: socket.socket, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = sock.recv(n - len(buf))
            if not chunk:
                raise OSError("SOCKS5 代理提前断开连接")
            buf.extend(chunk)
        return bytes(buf)

    @staticmethod
    def connect_socks5(proxy_host: str, proxy_port: int, dst_host: str, dst_port: int, timeout: float = 20.0) -> socket.socket:
        sock = socket.create_connection((proxy_host, proxy_port), timeout=timeout)
        try:
            sock.sendall(b"\x05\x01\x00")
            greeting = _Socks5HTTPConnection._recv_exact(sock, 2)
            if greeting[0] != 5 or greeting[1] != 0:
                raise OSError("SOCKS5 代理握手失败或需要鉴权")
            host_bytes = dst_host.encode("idna")
            req = b"\x05\x01\x00\x03" + bytes([len(host_bytes)]) + host_bytes + dst_port.to_bytes(2, "big")
            sock.sendall(req)
            resp = _Socks5HTTPConnection._recv_exact(sock, 4)
            if resp[1] != 0:
                raise OSError(f"SOCKS5 连接目标主机失败 (code={resp[1]})")
            atyp = resp[3]
            if atyp == 1:
                _Socks5HTTPConnection._recv_exact(sock, 4 + 2)
            elif atyp == 3:
                alen = _Socks5HTTPConnection._recv_exact(sock, 1)[0]
                _Socks5HTTPConnection._recv_exact(sock, alen + 2)
            elif atyp == 4:
                _Socks5HTTPConnection._recv_exact(sock, 16 + 2)
            else:
                raise OSError(f"SOCKS5 代理返回未知地址类型 (atyp={atyp})")
            return sock
        except BaseException:
            sock.close()
            raise


class _StrictReleaseRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        if not is_allowed_release_url(newurl):
            raise ValueError(f"拒绝重定向至非受信任更新地址：{newurl}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def http_get_bytes(
    url: str,
    *,
    proxy_url: str = "",
    timeout: float = 30.0,
    max_bytes: int = 0,
    require_allowed_release_host: bool = False,
    extra_headers: dict[str, str] | None = None,
) -> bytes:
    current_url = url
    req_headers = {"User-Agent": _user_agent()}
    if extra_headers:
        req_headers.update(extra_headers)
    for _redirect in range(6):
        if require_allowed_release_host and not is_allowed_release_url(current_url):
            raise ValueError(f"拒绝访问非受信任更新地址：{current_url}")
        parsed = urlsplit(current_url)
        if proxy_url and proxy_url.lower().startswith("socks5"):
            p = urlsplit(proxy_url)
            dst_port = parsed.port or (443 if parsed.scheme == "https" else 80)
            raw_sock = _Socks5HTTPConnection.connect_socks5(
                p.hostname or "127.0.0.1",
                int(p.port or 1080),
                parsed.hostname or "",
                dst_port,
                timeout=timeout,
            )
            if parsed.scheme == "https":
                ctx = ssl.create_default_context()
                conn_sock: socket.socket = ctx.wrap_socket(raw_sock, server_hostname=parsed.hostname)
            else:
                conn_sock = raw_sock
            try:
                path_q = (parsed.path or "/") + (f"?{parsed.query}" if parsed.query else "")
                header_lines = [
                    f"GET {path_q} HTTP/1.1",
                    f"Host: {parsed.netloc}",
                    *(f"{hk}: {hv}" for hk, hv in req_headers.items()),
                    "Connection: close",
                    "",
                    "",
                ]
                req_head = "\r\n".join(header_lines).encode("ascii")
                conn_sock.sendall(req_head)
                chunks: list[bytes] = []
                total_read = 0
                while True:
                    buf = conn_sock.recv(65536)
                    if not buf:
                        break
                    chunks.append(buf)
                    total_read += len(buf)
                    if max_bytes > 0 and total_read >= max_bytes + 16384:
                        break
                raw_resp = b"".join(chunks)
            finally:
                conn_sock.close()
            head_raw, _, body = raw_resp.partition(b"\r\n\r\n")
            headers_lines = head_raw.decode("iso-8859-1", errors="replace").splitlines()
            status_parts = headers_lines[0].split(" ", 2) if headers_lines else []
            code = int(status_parts[1]) if len(status_parts) >= 2 and status_parts[1].isdigit() else 0
            hdrs = {}
            for line in headers_lines[1:]:
                if ":" in line:
                    hk, hv = line.split(":", 1)
                    hdrs[hk.strip().lower()] = hv.strip()
            if code in (301, 302, 303, 307, 308) and "location" in hdrs:
                current_url = urljoin(current_url, hdrs["location"])
                continue
            if code != 200:
                raise urllib.error.HTTPError(current_url, code, f"HTTP {code}", None, None)  # type: ignore[arg-type]
            if hdrs.get("transfer-encoding", "").lower() == "chunked":
                decoded = bytearray()
                view = body
                while view:
                    rn = view.find(b"\r\n")
                    if rn < 0:
                        break
                    size_hex = view[:rn].split(b";", 1)[0].strip()
                    csize = int(size_hex, 16)
                    if csize == 0:
                        break
                    start = rn + 2
                    decoded.extend(view[start : start + csize])
                    view = view[start + csize + 2 :]
                body = bytes(decoded)
            return body[:max_bytes] if max_bytes > 0 else body

        handlers: list[Any] = []
        if require_allowed_release_host:
            handlers.append(_StrictReleaseRedirectHandler())
        if proxy_url:
            handlers.append(urllib.request.ProxyHandler({"http": proxy_url, "https": proxy_url}))
        else:
            handlers.append(urllib.request.ProxyHandler({}))
        opener = urllib.request.build_opener(*handlers)
        req = urllib.request.Request(current_url, headers=req_headers)
        with opener.open(req, timeout=timeout) as resp:
            return resp.read(max_bytes) if max_bytes > 0 else resp.read()
    raise OSError("HTTP 重定向次数过多")


# --- Dependency Fingerprint & Environment Management ------------------------


def compute_dependency_fingerprint(base: Path = ROOT) -> str:
    """Hash `pyproject.toml` + `uv.lock` while ignoring the project's own version bump."""
    pyproject_path = base / "pyproject.toml"
    lock_path = base / "uv.lock"
    try:
        py_data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
        lock_data = tomllib.loads(lock_path.read_text(encoding="utf-8"))
        pkgs = lock_data.get("package")
        if isinstance(pkgs, list):
            virtual_self = [
                p for p in pkgs
                if isinstance(p, dict)
                and p.get("name") == "jav-sub"
                and p.get("source") == {"virtual": "."}
            ]
            if len(virtual_self) == 1:
                if isinstance(py_data.get("project"), dict):
                    py_data["project"].pop("version", None)
                virtual_self[0].pop("version", None)
                blob = json.dumps([py_data, lock_data], sort_keys=True).encode("utf-8")
                return sha256_bytes(blob)
    except Exception:
        pass
    h = hashlib.sha256()
    for p in (pyproject_path, lock_path):
        if p.is_file():
            h.update(p.read_bytes())
    return h.hexdigest()


def venv_python_exe(base: Path = ROOT) -> Path:
    if os.name == "nt":
        return base / ".venv" / "Scripts" / "python.exe"
    return base / ".venv" / "bin" / "python"


def venv_pythonw_exe(base: Path = ROOT) -> Path:
    if os.name == "nt":
        pyw = base / ".venv" / "Scripts" / "pythonw.exe"
        if pyw.is_file():
            return pyw
    return venv_python_exe(base)


def verify_venv_imports(base: Path = ROOT) -> tuple[bool, str]:
    py = venv_python_exe(base)
    if not py.is_file():
        return (False, "缺少 .venv Python 环境")
    check_code = (
        "import importlib.util, sys; "
        f"mods = {REQUIRED_IMPORTS!r}; "
        "missing = [m for m in mods if importlib.util.find_spec(m) is None]; "
        "sys.exit(0 if not missing else (print(','.join(missing)) or 1))"
    )
    try:
        res = subprocess.run(
            [str(py), "-c", check_code],
            capture_output=True,
            text=True,
            timeout=25,
            **_no_window_kwargs(),
        )
        if res.returncode == 0:
            return (True, "")
        return (False, f"缺少依赖包: {res.stdout.strip() or res.stderr.strip()}")
    except (OSError, subprocess.SubprocessError) as exc:
        return (False, str(exc))


def environment_is_current(base: Path = ROOT) -> bool:
    stamp_path = base / ".venv" / INSTALL_STAMP_FILE
    if not stamp_path.is_file() or not venv_python_exe(base).is_file():
        return False
    try:
        stamp = json.loads(stamp_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if stamp.get("fingerprint") != compute_dependency_fingerprint(base):
        return False
    ok, _ = verify_venv_imports(base)
    return ok


def _resolve_uv_wheel_from_simple_mirror(proxy_url: str = "") -> tuple[str, str]:
    raw = http_get_bytes(
        CN_PYPI_UV_SIMPLE_URL,
        proxy_url=proxy_url,
        timeout=25,
        extra_headers={"Accept": "application/vnd.pypi.simple.v1+json"},
    )
    meta = json.loads(raw.decode("utf-8"))
    files = meta.get("files") if isinstance(meta, dict) else None
    if not isinstance(files, list):
        raise RuntimeError("国内 PyPI 镜像未返回有效的 uv 包索引")
    best_ver: tuple[int, int, int] = (-1, -1, -1)
    wheel_url = ""
    expected_sha = ""
    for item in files:
        if not isinstance(item, dict) or item.get("yanked"):
            continue
        fn = str(item.get("filename") or "")
        m = _UV_STABLE_WIN_WHEEL_RE.match(fn)
        if not m:
            continue
        ver = (int(m.group(1)), int(m.group(2)), int(m.group(3)))
        url = str(item.get("url") or "").strip()
        if url and ver > best_ver:
            best_ver = ver
            wheel_url = urljoin(CN_PYPI_UV_SIMPLE_URL, url)
            hashes = item.get("hashes")
            expected_sha = str(hashes.get("sha256") or "").strip().lower() if isinstance(hashes, dict) else ""
    if not wheel_url:
        raise RuntimeError("未能从国内镜像找到适用于 Windows x64 的 uv 安装包")
    return (wheel_url, expected_sha)


def _extract_uv_exe_from_wheel(wheel_bytes: bytes, exe_name: str) -> bytes:
    with tempfile.TemporaryDirectory() as tmp_d:
        whl = Path(tmp_d) / "uv.whl"
        whl.write_bytes(wheel_bytes)
        with zipfile.ZipFile(whl, "r") as zf:
            for info in zf.infolist():
                if info.filename.endswith(f"/{exe_name}") or info.filename == exe_name:
                    return zf.read(info)
    raise RuntimeError(f"下载的 uv wheel 中未包含 {exe_name}")


def find_or_bootstrap_uv(
    base: Path = ROOT,
    *,
    proxy_url: str = "",
    cn_mirror: bool = False,
) -> Path:
    exe_name = "uv.exe" if os.name == "nt" else "uv"
    for candidate in (base / exe_name, base / "bin" / exe_name):
        if candidate.is_file():
            return candidate
    found = shutil.which("uv")
    if found:
        return Path(found)

    print("正在准备 uv 包管理器...", flush=True)
    uv_exe_bytes: bytes | None = None
    if cn_mirror:
        try:
            ms_url, ms_sha = _resolve_uv_wheel_from_simple_mirror(proxy_url=proxy_url)
            if not _SHA256_HEX_RE.fullmatch(ms_sha):
                raise RuntimeError("国内镜像未返回合法的 uv wheel SHA-256 摘要")
            candidate = http_get_bytes(ms_url, proxy_url=proxy_url, timeout=90)
            if sha256_bytes(candidate).lower() != ms_sha:
                raise RuntimeError("国内镜像下载的 uv wheel SHA-256 校验不匹配")
            uv_exe_bytes = _extract_uv_exe_from_wheel(candidate, exe_name)
        except Exception as exc:
            print(f"国内镜像准备 uv 失败，回退官方 PyPI：{exc}", flush=True)
            uv_exe_bytes = None
    if uv_exe_bytes is None:
        meta = json.loads(http_get_bytes(PYPI_UV_JSON_URL, proxy_url=proxy_url, timeout=25).decode("utf-8"))
        wheel_url = ""
        expected_sha = ""
        for item in meta.get("urls") or []:
            fn = str(item.get("filename") or "")
            if fn.endswith("win_amd64.whl") or ("py3-none-win_amd64" in fn):
                wheel_url = str(item.get("url") or "")
                digests = item.get("digests")
                expected_sha = str(digests.get("sha256") or "").strip().lower() if isinstance(digests, dict) else ""
                break
        if not wheel_url:
            raise RuntimeError("未能从 PyPI 找到适用于 Windows x64 的 uv 安装包")
        candidate = http_get_bytes(wheel_url, proxy_url=proxy_url, timeout=90)
        if expected_sha and sha256_bytes(candidate).lower() != expected_sha:
            raise RuntimeError("下载的 uv wheel SHA-256 校验不匹配")
        uv_exe_bytes = _extract_uv_exe_from_wheel(candidate, exe_name)
    target_uv = base / "bin" / exe_name
    target_uv.parent.mkdir(parents=True, exist_ok=True)
    write_bytes_atomic(target_uv, uv_exe_bytes)
    return target_uv


def maybe_prompt_first_run_proxy(base: Path, *, yes: bool) -> tuple[str, bool]:
    if yes or not sys.stdin or not sys.stdin.isatty():
        return ("", False)
    print("正在测试依赖源连接速度...", flush=True)
    t0 = time.perf_counter()
    try:
        data = http_get_bytes(PYPI_PROBE_HOST_URL, timeout=8, max_bytes=256 * 1024)
        dt = max(0.05, time.perf_counter() - t0)
        kbps = (len(data) / 1024.0) / dt
        if kbps >= SLOW_PROBE_KBPS:
            print(
                f"当前直连响应正常 ({kbps:.0f} KB/s)。"
                "直接按回车继续，输入 m 启用国内镜像加速，输入 y 配置本地代理: ",
                end="",
                flush=True,
            )
        else:
            print(
                f"当前直连较慢 ({kbps:.0f} KB/s)。"
                "推荐输入 m 启用国内镜像加速，或输入 y 配置本地代理（直接回车继续直连）: ",
                end="",
                flush=True,
            )
    except Exception:
        print(
            "直连测试失败或超时。推荐输入 m 启用国内镜像加速，或输入 y 配置本地代理（直接回车继续直连）: ",
            end="",
            flush=True,
        )
    choice = sys.stdin.readline().strip().lower()
    if choice in ("m", "mirror"):
        save_cn_mirror_to_config(True, base)
        print(
            "已启用国内镜像加速。如需同时配置本地代理请输入地址（例如 http://127.0.0.1:7890，直接回车跳过）: ",
            end="",
            flush=True,
        )
        entered = sys.stdin.readline().strip()
        if entered:
            save_proxy_to_config(entered, base)
        return (entered, True)
    if choice != "y":
        return ("", False)
    print("请输入代理地址（例如 http://127.0.0.1:7890 或 socks5://127.0.0.1:1080）: ", end="", flush=True)
    entered = sys.stdin.readline().strip()
    if entered:
        save_proxy_to_config(entered, base)
    return (entered, False)


def _sync_environment_with_cn_mirror(
    base: Path,
    uv_exe: Path,
    env: dict[str, str],
    sync_kw: dict[str, Any],
) -> None:
    print("正在使用国内镜像同步 Python 运行环境（约 75 MB，已校验锁定哈希）...", flush=True)
    no_cache_args = ["--no-cache"] if not (base / ".git").exists() else []
    tmp_dir = base / "tmp" / "launcher"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    req_path = tmp_dir / f"locked-reqs-{os.getpid()}.txt"
    try:
        export_res = subprocess.run(
            [
                str(uv_exe),
                "export",
                "--frozen",
                "--no-dev",
                "--no-emit-project",
                "-o",
                str(req_path),
            ],
            cwd=str(base),
            env=env,
            **sync_kw,
        )
        if export_res.returncode != 0 or not req_path.is_file():
            raise RuntimeError(f"uv export 导出锁定依赖失败 (退出码 {export_res.returncode})")

        if not venv_python_exe(base).is_file():
            venv_ok = False
            mirror_candidates: tuple[str, ...] = (*CN_PYTHON_INSTALL_MIRRORS, "")
            for idx, py_mirror in enumerate(mirror_candidates):
                venv_env = dict(env)
                if py_mirror:
                    venv_env["UV_PYTHON_INSTALL_MIRROR"] = py_mirror
                else:
                    venv_env.pop("UV_PYTHON_INSTALL_MIRROR", None)
                venv_res = subprocess.run(
                    [str(uv_exe), "venv", str(base / ".venv")],
                    cwd=str(base),
                    env=venv_env,
                    **sync_kw,
                )
                if venv_res.returncode == 0 and venv_python_exe(base).is_file():
                    venv_ok = True
                    break
                if idx + 1 < len(mirror_candidates):
                    print("当前 Python 镜像不可用，自动尝试备用源...", flush=True)
            if not venv_ok:
                raise RuntimeError("通过国内镜像准备 Python 运行时失败")

        pypi_candidates: tuple[str, ...] = (*CN_PYPI_SIMPLE_MIRRORS, "")
        last_rc = 1
        for idx, index_url in enumerate(pypi_candidates):
            install_cmd = [
                str(uv_exe),
                "pip",
                "install",
                "--python",
                str(venv_python_exe(base)),
                "--require-hashes",
                *(("--default-index", index_url) if index_url else ()),
                *no_cache_args,
                "-r",
                str(req_path),
            ]
            inst_res = subprocess.run(install_cmd, cwd=str(base), env=env, **sync_kw)
            last_rc = int(inst_res.returncode)
            if last_rc == 0:
                break
            if idx + 1 < len(pypi_candidates):
                next_label = "备用国内 PyPI 镜像" if pypi_candidates[idx + 1] else "官方 PyPI"
                print(f"当前 PyPI 镜像安装依赖失败，自动回退至{next_label}...", flush=True)
        else:
            raise RuntimeError(f"国内镜像与官方源安装依赖均失败 (退出码 {last_rc})")
    finally:
        req_path.unlink(missing_ok=True)


def sync_environment(
    base: Path = ROOT,
    *,
    proxy_url: str = "",
    cn_mirror: bool = False,
    reinstall: bool = False,
    yes: bool = False,
    stdout_to_stderr: bool = False,
) -> None:
    if reinstall:
        shutil.rmtree(base / ".venv", ignore_errors=True)
    if not proxy_url and not cn_mirror and not (base / ".venv").exists():
        picked_proxy, picked_mirror = maybe_prompt_first_run_proxy(base, yes=yes)
        if picked_proxy:
            proxy_url = picked_proxy if "://" in picked_proxy else f"http://{picked_proxy}"
        if picked_mirror:
            cn_mirror = True

    uv_exe = find_or_bootstrap_uv(base, proxy_url=proxy_url, cn_mirror=cn_mirror)
    env = dict(os.environ)
    env["UV_PYTHON_INSTALL_DIR"] = str((base / ".python").resolve())
    env["UV_CACHE_DIR"] = str((base / "cache" / "uv").resolve())
    env["UV_LINK_MODE"] = "copy"
    if proxy_url:
        for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
            env[k] = proxy_url

    sync_kw = _child_console_kwargs()
    if stdout_to_stderr and "stderr" in sync_kw:
        sync_kw["stdout"] = sync_kw["stderr"]

    if cn_mirror:
        _sync_environment_with_cn_mirror(base, uv_exe, env, sync_kw)
    else:
        print("正在同步 Python 运行环境（约 75 MB，支持断点续传）...", flush=True)
        cmd = [str(uv_exe), "sync", "--frozen", "--no-dev"]
        if not (base / ".git").exists():
            cmd.append("--no-cache")
        res = subprocess.run(cmd, cwd=str(base), env=env, **sync_kw)
        if res.returncode != 0:
            raise RuntimeError(f"uv sync 执行失败 (退出码 {res.returncode})")

    ok, problem = verify_venv_imports(base)
    if not ok:
        raise RuntimeError(f"环境同步后依赖自检未通过：{problem}")

    write_json_atomic(
        base / ".venv" / INSTALL_STAMP_FILE,
        {
            "fingerprint": compute_dependency_fingerprint(base),
            "synced_at": int(time.time()),
        },
    )


# --- Release Index Sweep & Pending Update Overlay ----------------------------


class _FILETIME(ctypes.Structure):
    _fields_ = [("dwLowDateTime", ctypes.c_uint32), ("dwHighDateTime", ctypes.c_uint32)]


def _win_pid_matches_slot(pid: int, recorded_created_at: float) -> bool:
    """Return True if Windows process `pid` is still alive and matches `recorded_created_at`."""
    if os.name != "nt":
        return False
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    STILL_ACTIVE = 259
    ERROR_ACCESS_DENIED = 5
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
        k32.OpenProcess.restype = ctypes.c_void_p
        k32.CloseHandle.argtypes = [ctypes.c_void_p]
        k32.CloseHandle.restype = ctypes.c_int
        k32.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
        k32.GetExitCodeProcess.restype = ctypes.c_int
        k32.GetProcessTimes.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_FILETIME),
            ctypes.POINTER(_FILETIME),
            ctypes.POINTER(_FILETIME),
            ctypes.POINTER(_FILETIME),
        ]
        k32.GetProcessTimes.restype = ctypes.c_int
        handle = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, int(pid))
        if not handle:
            err = ctypes.get_last_error()
            return err == ERROR_ACCESS_DENIED
        try:
            exit_code = ctypes.c_uint32(0)
            if k32.GetExitCodeProcess(handle, ctypes.byref(exit_code)) and exit_code.value != STILL_ACTIVE:
                return False
            if recorded_created_at > 0:
                ct, et, kt, ut = _FILETIME(), _FILETIME(), _FILETIME(), _FILETIME()
                if k32.GetProcessTimes(handle, ctypes.byref(ct), ctypes.byref(et), ctypes.byref(kt), ctypes.byref(ut)):
                    ft_100ns = (int(ct.dwHighDateTime) << 32) | int(ct.dwLowDateTime)
                    actual_unix = (ft_100ns - 116444736000000000) / 10_000_000.0
                    if abs(actual_unix - float(recorded_created_at)) > 5.0:
                        return False
            return True
        finally:
            k32.CloseHandle(handle)
    except Exception:
        return True


def active_other_window_exists(base: Path = ROOT) -> bool:
    slots_dir = base / "tmp" / "launcher" / "slots"
    if not slots_dir.is_dir():
        return False
    my_pid = os.getpid()
    for slot_file in slots_dir.glob("slot-*.json"):
        try:
            data = json.loads(slot_file.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                continue
            pid = int(data.get("pid") or 0)
            created_at = float(data.get("process_created_at") or 0.0)
        except (OSError, ValueError, TypeError):
            continue
        if pid <= 0 or pid == my_pid:
            continue
        if os.name == "nt":
            if _win_pid_matches_slot(pid, created_at):
                return True
            try:
                slot_file.unlink(missing_ok=True)
            except OSError:
                pass
    return False


def cleanup_old_exe_backups(base: Path = ROOT) -> None:
    for old_file in base.glob("jav-sub.exe.old*"):
        try:
            old_file.unlink(missing_ok=True)
        except OSError:
            pass


def write_release_index(payload_root: Path) -> Path:
    root_resolved = Path(payload_root).resolve()
    files = sorted(
        p.relative_to(root_resolved).as_posix()
        for p in root_resolved.rglob("*")
        if p.is_file() and p.name != RELEASE_INDEX_NAME
    )
    files.append(RELEASE_INDEX_NAME)
    files.sort()
    index_path = root_resolved / RELEASE_INDEX_NAME
    write_json_atomic(index_path, {"schema": RELEASE_INDEX_SCHEMA, "files": files})
    return index_path


def read_release_index(payload_root: Path) -> list[str] | None:
    index_path = Path(payload_root).resolve() / RELEASE_INDEX_NAME
    if not index_path.is_file():
        return None
    try:
        data = json.loads(index_path.read_text(encoding="utf-8"))
        files = data.get("files")
        if data.get("schema") != RELEASE_INDEX_SCHEMA or not isinstance(files, list):
            return None
        normalized = [str(f).replace("\\", "/").strip("/") for f in files]
    except (OSError, ValueError):
        return None
    low = {f.lower() for f in normalized}
    if "launcher.py" not in low or not any(f.startswith("src/") for f in low):
        return None
    return normalized


def sweep_upgrade_leftovers(base: Path = ROOT) -> None:
    if (base / ".git").exists():
        return
    index_path = base / RELEASE_INDEX_NAME
    if not index_path.is_file():
        return
    try:
        data = json.loads(index_path.read_text(encoding="utf-8"))
        files = data.get("files")
        if data.get("schema") != RELEASE_INDEX_SCHEMA or not isinstance(files, list):
            return
        keep = {str(f).replace("\\", "/").strip("/").lower() for f in files}
    except (OSError, ValueError):
        return
    if "launcher.py" not in keep or not any(p.startswith("src/") for p in keep):
        return

    leftovers_root = base / "tmp" / "upgrade-leftovers" / time.strftime("%Y%m%d_%H%M%S")
    src_dir = base / "src"
    if src_dir.is_dir():
        for item in list(src_dir.rglob("*")):
            if not item.is_file() or "__pycache__" in item.parts or item.suffix in (".pyc", ".pyo"):
                continue
            rel = item.relative_to(base).as_posix().lower()
            if rel not in keep:
                dest = leftovers_root / item.relative_to(base)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(item), str(dest))


def apply_pending_update_if_present(base: Path = ROOT) -> str:
    """Return `'none'`, `'applied'`, or raise on transient lock/error."""
    updates_dir = base / "tmp" / "updates"
    pending_file = updates_dir / PENDING_UPDATE_NAME
    try:
        pending_st = pending_file.stat()
    except (FileNotFoundError, NotADirectoryError):
        return "none"
    except OSError as exc:
        raise RuntimeError(
            f"待应用的新版本文件暂时无法读取（可能被系统或安全软件占用），已保留更新包供下次启动重试：{exc}"
        ) from exc
    if not stat.S_ISREG(pending_st.st_mode):
        return "none"
    if (base / ".git").exists():
        shutil.rmtree(updates_dir, ignore_errors=True)
        return "none"
    if active_other_window_exists(base):
        raise RuntimeError("检测到同目录下仍有其他 jav-sub 窗口正在运行，请先关闭后再完成升级。")

    try:
        meta = json.loads(pending_file.read_text(encoding="utf-8"))
        staged_dir, _manifest_path, manifest_obj, files = verify_pending_update_meta(updates_dir, meta)
    except (ValueError, TypeError, FileNotFoundError, NotADirectoryError):
        shutil.rmtree(updates_dir, ignore_errors=True)
        return "none"
    except OSError as exc:
        raise RuntimeError(
            f"待应用的新版本文件暂时无法读取（可能被系统或安全软件占用），已保留更新包供下次启动重试：{exc}"
        ) from exc

    expected_by_rel = {
        str(e.get("path") or "").replace("\\", "/").strip("/").lower(): str(e.get("sha256") or "").lower()
        for e in (manifest_obj.get("files") or [])
        if isinstance(e, dict) and e.get("root") == "dist"
    }

    print(f"正在应用新版本 v{meta.get('version', '')} ...", flush=True)
    exe_rel = "jav-sub.exe"
    non_exe = [f for f in files if f.lower() != exe_rel]

    for rel in non_exe:
        src = staged_dir / Path(*rel.split("/"))
        dst = base / Path(*rel.split("/"))
        # Skip rewriting already-identical files (e.g. hardlinked/reused bin/* DLLs).
        if dst.is_file() and not dst.is_symlink():
            try:
                if os.path.samefile(src, dst):
                    continue
            except OSError:
                pass
            exp_sha = expected_by_rel.get(rel.lower(), "")
            if exp_sha and sha256_file(dst).lower() == exp_sha:
                continue
        write_bytes_atomic(dst, src.read_bytes())

    staged_exe = staged_dir / exe_rel
    if staged_exe.is_file():
        live_exe = base / exe_rel
        backup_exe = base / f"jav-sub.exe.old.{os.getpid()}"
        backup_exe.unlink(missing_ok=True)
        had_live = live_exe.is_file()
        if had_live:
            os.replace(live_exe, backup_exe)
        try:
            write_bytes_atomic(live_exe, staged_exe.read_bytes())
        except BaseException:
            if had_live and backup_exe.is_file() and not live_exe.exists():
                os.replace(backup_exe, live_exe)
            raise

    shutil.rmtree(updates_dir, ignore_errors=True)
    sweep_upgrade_leftovers(base)
    return "applied"


def _resolve_asset_sha_cli(
    sha_url: str,
    asset: dict[str, Any],
    *,
    proxy_url: str,
    label: str,
    ignore_404: bool = False,
) -> str:
    sidecar_sha = ""
    if sha_url:
        sha_txt: str | None = None
        try:
            sha_txt = http_get_bytes(
                sha_url,
                proxy_url=proxy_url,
                timeout=20,
                require_allowed_release_host=True,
            ).decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            if not (ignore_404 and exc.code == 404):
                raise
        if sha_txt is not None:
            m = _SHA256_HEX_RE.search(sha_txt)
            if not m:
                raise RuntimeError(f"{label} .sha256 校验文件格式无效")
            sidecar_sha = m.group(1).lower()
    digest = str(asset.get("digest") or "")
    digest_sha = digest.split("sha256:", 1)[1].strip().lower() if digest.startswith("sha256:") else ""
    if sidecar_sha and digest_sha and sidecar_sha != digest_sha:
        raise RuntimeError(f"{label} GitHub 资产摘要与 .sha256 文件不一致")
    return sidecar_sha or digest_sha


def _has_unfinished_jobs_in_db(base: Path) -> bool:
    import sqlite3

    db_path = base / "cache" / "web" / "state.db"
    if not db_path.is_file():
        return False
    conn = None
    try:
        conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True, timeout=5.0)
        row = conn.execute(
            "SELECT 1 FROM jobs WHERE status IN ('queued', 'running', 'cancelling') LIMIT 1"
        ).fetchone()
        return row is not None
    except sqlite3.OperationalError as exc:
        if "no such table" in str(exc).lower():
            return False
        return True
    except sqlite3.Error:
        return True
    finally:
        if conn is not None:
            conn.close()


def _safe_print_cli(text: str) -> None:
    try:
        print(text, flush=True)
    except UnicodeEncodeError:
        enc = getattr(sys.stdout, "encoding", None) or "utf-8"
        safe = text.encode(enc, errors="replace").decode(enc, errors="replace")
        print(safe, flush=True)


def _format_release_notes_for_cli(raw_notes: str) -> str:
    cleaned = str(raw_notes or "").replace("\r\n", "\n").strip()
    if not cleaned:
        return ""

    def _strip_inline(s: str) -> str:
        s = re.sub(r"`([^`\n]+)`", r"\1", s)
        s = re.sub(r"\*\*([^*\n]+)\*\*", r"\1", s)
        return s

    out: list[str] = []
    for raw_line in cleaned.split("\n"):
        line = raw_line.strip()
        if not line:
            if out and out[-1] != "":
                out.append("")
            continue
        if re.fullmatch(r"-{3,}", line):
            continue
        m_h3 = re.match(r"^###\s+(.+)$", line)
        if m_h3:
            if out and out[-1] != "":
                out.append("")
            out.append(f"[{_strip_inline(m_h3.group(1).strip())}]")
            continue
        m_h2 = re.match(r"^#{1,2}\s+(.+)$", line)
        if m_h2:
            heading = _strip_inline(m_h2.group(1).strip())
            if not out and heading == "本次更新":
                continue
            if out and out[-1] != "":
                out.append("")
            out.append(f"[{heading}]")
            continue
        m_bullet = re.match(r"^[-*·]\s+(.+)$", line)
        if m_bullet:
            out.append(f"  - {_strip_inline(m_bullet.group(1).strip())}")
            continue
        out.append(f"  {_strip_inline(line)}")
    while out and out[-1] == "":
        out.pop()
    return "\n".join(out)


def _print_cli_release_notes(version: str, raw_notes: str) -> bool:
    formatted = _format_release_notes_for_cli(raw_notes)
    if not formatted:
        return False
    _safe_print_cli(f"\n--- v{version} 更新内容 ---")
    _safe_print_cli(formatted)
    _safe_print_cli("------------------------\n")
    return True


def run_cli_online_update(
    base: Path = ROOT,
    *,
    proxy_url: str = "",
    yes: bool = False,
    out_applied: list[bool] | None = None,
) -> int:
    if (base / ".git").exists():
        print("当前为 Git 源码目录，请使用 git pull 更新。")
        return 1
    if active_other_window_exists(base):
        print("请先关闭正在运行的 jav-sub 窗口后再执行 --update。", file=sys.stderr)
        return 1
    if _has_unfinished_jobs_in_db(base):
        print("队列中仍有运行中或排队中的任务，请等待完成或先在界面点击「全部暂停」后再更新。", file=sys.stderr)
        return 1

    cur_ver = read_local_version(base)
    cur_sem = parse_semver(cur_ver) or (0, 0, 0)
    print(f"当前版本: v{cur_ver}，正在检查 GitHub 最新稳定版...", flush=True)

    raw_rel = http_get_bytes(
        GITHUB_LATEST_RELEASE_URL,
        proxy_url=proxy_url,
        timeout=25,
        require_allowed_release_host=True,
    )
    rel = json.loads(raw_rel.decode("utf-8"))
    if rel.get("draft") or rel.get("prerelease"):
        print("当前已是最新稳定版。")
        return 0
    remote_sem = parse_semver(str(rel.get("tag_name") or ""))
    if remote_sem is None or remote_sem <= cur_sem:
        print(f"当前已是最新版本 (v{cur_ver})。")
        return 0

    remote_ver = f"{remote_sem[0]}.{remote_sem[1]}.{remote_sem[2]}"
    print(f"发现新版本 v{remote_ver}（当前 v{cur_ver}）", flush=True)
    notes_printed = _print_cli_release_notes(remote_ver, str(rel.get("body") or ""))
    if not yes and sys.stdin and sys.stdin.isatty():
        print("是否立即下载并升级？[Y/n]: ", end="", flush=True)
        ans = sys.stdin.readline().strip().lower()
        if ans not in ("", "y", "yes"):
            print("已取消升级。")
            return 0

    assets = {str(a.get("name") or ""): a for a in (rel.get("assets") or []) if isinstance(a, dict)}
    zip_asset = assets.get(UPDATE_ARCHIVE_NAME) or {}
    zip_url = str(zip_asset.get("browser_download_url") or "")
    sha_url = str((assets.get(UPDATE_SHA256_NAME) or {}).get("browser_download_url") or "")
    light_asset = assets.get(UPDATE_LIGHT_ARCHIVE_NAME) or {}
    light_url = str(light_asset.get("browser_download_url") or "")
    light_sha_url = str((assets.get(UPDATE_LIGHT_SHA256_NAME) or {}).get("browser_download_url") or "")
    man_url = str((assets.get(RELEASE_MANIFEST_NAME) or {}).get("browser_download_url") or "")
    if not zip_url or not man_url:
        raise RuntimeError("新版本缺少升级压缩包或校验清单资产")

    updates_dir = base / "tmp" / "updates"
    shutil.rmtree(updates_dir, ignore_errors=True)
    updates_dir.mkdir(parents=True, exist_ok=True)
    man_path = updates_dir / RELEASE_MANIFEST_NAME
    active_stage_dir: Path | None = None

    try:
        man_bytes = http_get_bytes(
            man_url,
            proxy_url=proxy_url,
            timeout=30,
            require_allowed_release_host=True,
        )
        manifest = json.loads(man_bytes.decode("utf-8"))
        try:
            validate_manifest_header(manifest)
        except ValueError as exc:
            raise RuntimeError(str(exc)) from exc
        write_bytes_atomic(man_path, man_bytes)

        files: list[str] | None = None
        bin_entries: list[tuple[str, str]] | None = None
        if light_url:
            print("正在校验本地 FFmpeg 组件...", flush=True)
            bin_entries = local_bin_matches_manifest(base, manifest)

        if light_url and bin_entries:
            light_expected_sha = _resolve_asset_sha_cli(
                light_sha_url,
                light_asset,
                proxy_url=proxy_url,
                label="轻量更新包",
                ignore_404=True,
            )
            if light_expected_sha:
                print(f"正在下载 v{remote_ver} 轻量更新包...", flush=True)
                light_bytes: bytes | None = None
                try:
                    light_bytes = http_get_bytes(
                        light_url,
                        proxy_url=proxy_url,
                        timeout=180,
                        require_allowed_release_host=True,
                    )
                except urllib.error.HTTPError as exc:
                    if exc.code != 404:
                        raise
                    print("轻量更新包不可用 (404)，改用完整更新包...", flush=True)

                if light_bytes is not None:
                    if sha256_bytes(light_bytes).lower() != light_expected_sha:
                        raise RuntimeError("轻量更新包 SHA-256 校验不匹配")
                    light_zip_path = updates_dir / UPDATE_LIGHT_ARCHIVE_NAME
                    write_bytes_atomic(light_zip_path, light_bytes)
                    light_stage_dir = Path(
                        tempfile.mkdtemp(prefix="staged-light-", dir=str(updates_dir))
                    )
                    try:
                        extract_update_zip_safely(light_zip_path, light_stage_dir)
                        light_zip_path.unlink(missing_ok=True)
                        hydrate_staged_bin(base, light_stage_dir, bin_entries)
                        files = verify_staged_manifest(light_stage_dir, manifest)
                        active_stage_dir = light_stage_dir
                    except (ValueError, zipfile.BadZipFile) as exc:
                        light_zip_path.unlink(missing_ok=True)
                        shutil.rmtree(light_stage_dir, ignore_errors=True)
                        print(f"轻量更新包与清单不匹配 ({exc})，改用完整更新包...", flush=True)

        if files is None:
            expected_zip_sha = _resolve_asset_sha_cli(
                sha_url,
                zip_asset,
                proxy_url=proxy_url,
                label="完整更新包",
                ignore_404=False,
            )
            if not expected_zip_sha:
                raise RuntimeError("无法获取升级包 SHA-256 摘要")

            print(f"正在下载 v{remote_ver} 完整更新包...", flush=True)
            zip_bytes = http_get_bytes(
                zip_url,
                proxy_url=proxy_url,
                timeout=300,
                require_allowed_release_host=True,
            )
            if sha256_bytes(zip_bytes).lower() != expected_zip_sha:
                raise RuntimeError("完整更新包 SHA-256 校验不匹配")

            zip_path = updates_dir / UPDATE_ARCHIVE_NAME
            write_bytes_atomic(zip_path, zip_bytes)
            full_stage_dir = Path(
                tempfile.mkdtemp(prefix="staged-full-", dir=str(updates_dir))
            )
            extract_update_zip_safely(zip_path, full_stage_dir)
            zip_path.unlink(missing_ok=True)
            files = verify_staged_manifest(full_stage_dir, manifest)
            active_stage_dir = full_stage_dir

        write_json_atomic(
            updates_dir / PENDING_UPDATE_NAME,
            {
                "schema": "pending_update_v2",
                "version": remote_ver,
                "staged_dir": active_stage_dir.name if active_stage_dir is not None else "staged",
                "manifest_file": RELEASE_MANIFEST_NAME,
                "manifest_sha256": sha256_bytes(man_bytes),
                "files": files,
            },
        )
    except BaseException:
        shutil.rmtree(updates_dir, ignore_errors=True)
        raise

    # Keep verified pending update files if overlay fails midway (e.g. locked file)
    # so the next launch can resume and finish installing cleanly.
    outcome = apply_pending_update_if_present(base)
    if outcome != "applied":
        raise RuntimeError(f"未能应用已暂存的更新 v{remote_ver}（状态: {outcome}）")

    if out_applied is not None:
        out_applied.append(True)
    print(f"已成功升级至 v{remote_ver}。", flush=True)
    if not notes_printed:
        bundled_notes_path = base / "src" / "web" / "static" / "release-notes.md"
        try:
            if bundled_notes_path.is_file():
                _print_cli_release_notes(
                    remote_ver,
                    bundled_notes_path.read_text(encoding="utf-8"),
                )
        except (OSError, UnicodeError):
            pass
    return 0


def relaunch_clean_executable(base: Path, raw_args: list[str]) -> int:
    clean_env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("_MEI", "_PYI"))
    }
    target = [str(base / "jav-sub.exe"), *raw_args] if FROZEN else [sys.executable, str(base / "bootstrap.py"), *raw_args]
    if FROZEN and "--no-window" not in raw_args and "--keep-console" not in raw_args:
        subprocess.Popen(target, cwd=str(base), env=clean_env, close_fds=True, **_no_window_kwargs())
        return 0
    return subprocess.call(target, cwd=str(base), env=clean_env)


def run_doctor(base: Path, *, proxy_url: str, cn_mirror: bool = False, yes: bool) -> int:
    print(f"=== jav-sub v{read_local_version(base)} 启动器自检 ===", flush=True)
    for required in ("launcher.py", "pyproject.toml", "uv.lock", "src"):
        if not (base / required).exists():
            print(f"[ERROR] 程序文件不完整，缺少 {required}。请重新解压同版本发布包覆盖修复。", file=sys.stderr)
            return 1
    if not (base / ".git").exists() and not environment_is_current(base):
        print("检测到运行环境缺失或未同步，正在自动修复...", flush=True)
        sync_environment(base, proxy_url=proxy_url, cn_mirror=cn_mirror, yes=yes)
    py = venv_python_exe(base)
    if py.is_file():
        return subprocess.call(
            [str(py), str(base / "launcher.py"), "doctor"],
            cwd=str(base),
            **_child_console_kwargs(),
        )
    print("[ERROR] 缺少 .venv/Scripts/python.exe，请先在项目根目录运行 uv sync 初始化环境。", file=sys.stderr)
    return 1


def _configure_utf8_stdio() -> None:
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    os.environ.setdefault("PYTHONUTF8", "1")
    if FROZEN:
        _attach_parent_console_if_needed()
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except Exception:
                pass


def main(argv: list[str] | None = None) -> int:
    _configure_utf8_stdio()
    raw_args = list(sys.argv[1:] if argv is None else argv)

    cleanup_old_exe_backups(ROOT)

    # Pass headless CLI subcommands straight through once environment is ready.
    if raw_args and raw_args[0] in CLI_PASSTHROUGH_SUBCOMMANDS:
        cfg = read_saved_config(ROOT)
        proxy = resolve_effective_proxy("", cfg)
        cn_mirror = resolve_cn_mirror_enabled(False, cfg)
        if not environment_is_current(ROOT):
            _ensure_interactive_console()
            if "--json" in raw_args:
                with contextlib.redirect_stdout(sys.stderr):
                    sync_environment(ROOT, proxy_url=proxy, cn_mirror=cn_mirror, yes=True, stdout_to_stderr=True)
            else:
                sync_environment(ROOT, proxy_url=proxy, cn_mirror=cn_mirror, yes=True)
        return subprocess.call(
            [str(venv_python_exe(ROOT)), str(ROOT / "launcher.py"), *raw_args],
            cwd=str(ROOT),
            **_child_console_kwargs(),
        )

    parser = argparse.ArgumentParser(prog="jav-sub", description="jav-sub 启动与安装引导器")
    parser.add_argument("--update", action="store_true", help="检查并在线升级到最新稳定版")
    parser.add_argument("--doctor", action="store_true", help="自检并修复运行环境")
    parser.add_argument("--keep-console", action="store_true", help="窗口打开后保留命令行窗口")
    parser.add_argument("--no-window", action="store_true", help="仅启动本地 HTTP/SSE 服务，不打开桌面窗口")
    parser.add_argument("--proxy", default="", help="指定本次使用的 HTTP/HTTPS/SOCKS5 代理地址")
    parser.add_argument("--cn-mirror", action="store_true", help="启用国内镜像加速（依赖与模型下载）")
    parser.add_argument("--yes", action="store_true", help="自动确认提示，不等待交互输入")
    parser.add_argument("--reinstall", action="store_true", help="重新安装 .venv 运行环境")
    parser.add_argument("--install-only", action="store_true", help="仅完成安装/自检/更新后退出，不启动主窗口")
    args = parser.parse_args(raw_args)

    try:
        if (ROOT / "tmp" / "updates" / PENDING_UPDATE_NAME).is_file():
            _ensure_interactive_console()
        if apply_pending_update_if_present(ROOT) == "applied":
            if args.install_only:
                return 0
            _release_allocated_console()
            return relaunch_clean_executable(ROOT, raw_args)

        sweep_upgrade_leftovers(ROOT)

        cfg = read_saved_config(ROOT)
        proxy = resolve_effective_proxy(args.proxy, cfg)
        if args.proxy.strip():
            os.environ["JAV_SUB_CLI_PROXY"] = proxy
        cn_mirror = resolve_cn_mirror_enabled(args.cn_mirror, cfg)
        if args.cn_mirror:
            save_cn_mirror_to_config(True, ROOT)

        if args.update:
            _ensure_interactive_console()
            applied: list[bool] = []
            rc = run_cli_online_update(ROOT, proxy_url=proxy, yes=args.yes, out_applied=applied)
            if rc == 0 and applied and not args.install_only and FROZEN:
                _release_allocated_console()
                return relaunch_clean_executable(ROOT, [a for a in raw_args if a != "--update"])
            return rc

        if args.doctor:
            _ensure_interactive_console()
            rc = run_doctor(ROOT, proxy_url=proxy, cn_mirror=cn_mirror, yes=args.yes)
            if rc != 0 or args.install_only:
                return rc

        if args.reinstall or not environment_is_current(ROOT):
            _ensure_interactive_console()
            sync_environment(
                ROOT,
                proxy_url=proxy,
                cn_mirror=cn_mirror,
                reinstall=args.reinstall,
                yes=args.yes,
            )

        if args.install_only:
            return 0

        if args.no_window:
            rc = subprocess.call(
                [str(venv_python_exe(ROOT)), str(ROOT / "launcher.py"), "--no-window"],
                cwd=str(ROOT),
                **_child_console_kwargs(),
            )
        elif args.keep_console:
            _ensure_interactive_console()
            rc = subprocess.call(
                [str(venv_python_exe(ROOT)), str(ROOT / "launcher.py"), "--keep-console"],
                cwd=str(ROOT),
                **_child_console_kwargs(),
            )
        else:
            _release_allocated_console()
            rc = subprocess.call(
                [str(venv_pythonw_exe(ROOT)), str(ROOT / "launcher.py")],
                cwd=str(ROOT),
                **_no_window_kwargs(),
            )
        if rc == RESTART_FOR_UPDATE_EXIT_CODE:
            if not args.no_window:
                _ensure_interactive_console()
            if apply_pending_update_if_present(ROOT) == "applied":
                _release_allocated_console()
                return relaunch_clean_executable(ROOT, raw_args)
            return 0
        if rc != 0 and FROZEN:
            if not args.no_window:
                _ensure_interactive_console()
            try:
                print(
                    f"\n[jav-sub 启动失败] 主程序异常退出（退出码 {rc}）。"
                    "请查看 logs\\ 目录日志，或双击 jav-sub-cli.cmd 进行环境自检。",
                    file=sys.stderr,
                    flush=True,
                )
            except OSError:
                pass
            if (
                not args.no_window
                and not args.yes
                and (_ALLOCATED_CONSOLE or (sys.stdin and sys.stdin.isatty()))
            ):
                print("按回车键关闭窗口...", end="", flush=True)
                sys.stdin.readline()
        return rc
    except Exception as exc:
        if not args.no_window:
            _ensure_interactive_console()
        try:
            print(f"\n[jav-sub 启动错误] {exc}", file=sys.stderr, flush=True)
        except OSError:
            pass
        if (
            FROZEN
            and not args.no_window
            and not args.yes
            and (_ALLOCATED_CONSOLE or (sys.stdin and sys.stdin.isatty()))
        ):
            print("按回车键关闭窗口...", end="", flush=True)
            sys.stdin.readline()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
