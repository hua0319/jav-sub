"""Loopback DNS-rebinding/CSRF middleware, player launch commands, and native file dialogs."""

from __future__ import annotations

import json
import logging
import os
import subprocess
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from starlette.responses import JSONResponse

from core.media import AUDIO_EXTENSIONS, INPUT_EXTENSIONS, MEDIA_EXTENSIONS, VIDEO_EXTENSIONS
from core.paths import find_windows_system_exe

logger = logging.getLogger(__name__)
SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})


def extract_hostname(raw_host_or_url: str, *, is_url: bool = False) -> str | None:
    value = (raw_host_or_url or "").strip()
    if not value:
        return None
    if value.lower() == "null":
        return "null"
    if not is_url and any(ch in value for ch in ("@", "/", "?", "#", " ", "\t")):
        return None
    try:
        parsed = urlsplit(value if is_url else f"http://{value}")
    except ValueError:
        return None
    host = (parsed.hostname or "").strip().lower()
    return host or None


def validate_local_request(
    method: str,
    path: str,
    headers: list[tuple[bytes, bytes]],
) -> str | None:
    """Return error reason string if request fails loopback Host/Origin/Sec-Fetch-Site checks."""
    host_values = [v.decode("latin-1").strip() for k, v in headers if k.lower() == b"host"]
    if len(host_values) != 1:
        return "Invalid or duplicate Host header"
    req_host = extract_hostname(host_values[0], is_url=False)
    if req_host not in {"127.0.0.1", "localhost", "::1"}:
        return f"Rejected non-loopback Host header: {host_values[0]}"

    is_api_or_mutating = path.startswith("/api/") or method.upper() not in SAFE_METHODS
    if not is_api_or_mutating:
        return None

    origin_values = [v.decode("latin-1").strip() for k, v in headers if k.lower() == b"origin"]
    for origin in origin_values:
        origin_host = extract_hostname(origin, is_url=True)
        if origin_host not in {"127.0.0.1", "localhost", "::1"}:
            return f"Rejected cross-origin request: {origin}"

    sec_site_values = [
        v.decode("latin-1").strip().lower()
        for k, v in headers
        if k.lower() == b"sec-fetch-site"
    ]
    for site in sec_site_values:
        if site not in {"same-origin", "none"}:
            return f"Rejected Sec-Fetch-Site: {site}"

    return None


class LocalOriginSecurityMiddleware:
    """Pure ASGI middleware enforcing loopback Host/Origin/Sec-Fetch-Site without SSE buffering."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        problem = validate_local_request(
            str(scope.get("method") or "GET"),
            str(scope.get("path") or ""),
            list(scope.get("headers") or []),
        )
        if problem is not None:
            response = JSONResponse({"detail": problem}, status_code=403)
            await response(scope, receive, send)
            return
        await self.app(scope, receive, send)


def build_player_launch_command(
    player_exe: str | None,
    video_path: str,
    subtitle_path: str | None,
) -> list[str] | None:
    exe = (player_exe or "").strip()
    sub = (subtitle_path or "").strip()
    if not exe or not sub:
        return None
    name = Path(exe.replace("\\", "/")).name.lower()
    if name in {"potplayermini64.exe", "potplayermini.exe", "potplayer64.exe", "potplayer.exe"}:
        return [exe, video_path, f"/sub={sub}"]
    if name in {"mpv.exe", "mpv"}:
        return [exe, video_path, f"--sub-file={sub}"]
    if name in {"vlc.exe", "vlc"}:
        return [exe, video_path, f"--sub-file={sub}"]
    if name in {"mpc-hc64.exe", "mpc-hc.exe", "mpc-be64.exe", "mpc-be.exe"}:
        return [exe, video_path, "/sub", sub]
    if name in {"smplayer.exe", "smplayer"}:
        return [exe, video_path, "-sub", sub]
    return None


def _discover_windows_associated_player(ext: str) -> str | None:
    if os.name != "nt":
        return None
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CLASSES_ROOT, ext) as k:
            prog_id, _ = winreg.QueryValueEx(k, "")
        with winreg.OpenKey(winreg.HKEY_CLASSES_ROOT, rf"{prog_id}\shell\open\command") as k:
            cmd_str, _ = winreg.QueryValueEx(k, "")
        cleaned = str(cmd_str).strip()
        if cleaned.startswith('"'):
            end_q = cleaned.find('"', 1)
            if end_q > 1:
                candidate = cleaned[1:end_q]
                if Path(candidate).is_file():
                    return candidate
    except Exception:
        pass
    return None


def open_video_with_subtitle(video_path: Path, subtitle_path: Path | None) -> None:
    vpath = Path(video_path).resolve()
    if not vpath.is_file():
        raise FileNotFoundError(f"源文件不存在：{vpath}")
    spath = Path(subtitle_path).resolve() if subtitle_path and Path(subtitle_path).is_file() else None

    if os.name == "nt":
        player = _discover_windows_associated_player(vpath.suffix or ".mp4")
        cmd = build_player_launch_command(player, str(vpath), str(spath) if spath else None)
        if cmd is not None:
            subprocess.Popen(cmd, close_fds=True)
            return
        os.startfile(str(vpath))  # type: ignore[attr-defined]
        return
    subprocess.Popen(["xdg-open", str(vpath)], close_fds=True)


def _normalize_windows_shell_path(target_path: Path | str) -> str:
    """Normalize a Windows path for Shell APIs, stripping `\\\\?\\` / `\\\\?\\UNC\\` prefixes."""
    raw = str(target_path or "").strip().replace("/", "\\")
    if raw.upper().startswith("\\\\?\\UNC\\"):
        raw = "\\\\" + raw[8:]
    elif raw.startswith("\\\\?\\"):
        raw = raw[4:]
    if raw.startswith("\\\\"):
        return os.path.normpath(raw)
    return os.path.normpath(os.path.abspath(os.path.expanduser(raw)))


def _win_select_in_explorer(file_path: str) -> bool:
    """Highlight `file_path` in Explorer via Win32 `SHOpenFolderAndSelectItems`."""
    try:
        import ctypes

        ole32 = ctypes.windll.ole32
        shell32 = ctypes.windll.shell32
        ole32.CoInitializeEx.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        ole32.CoInitializeEx.restype = ctypes.c_long
        ole32.CoUninitialize.argtypes = []
        ole32.CoUninitialize.restype = None
        shell32.ILCreateFromPathW.argtypes = [ctypes.c_wchar_p]
        shell32.ILCreateFromPathW.restype = ctypes.c_void_p
        shell32.ILFree.argtypes = [ctypes.c_void_p]
        shell32.ILFree.restype = None
        shell32.SHOpenFolderAndSelectItems.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.c_void_p,
            ctypes.c_uint,
        ]
        shell32.SHOpenFolderAndSelectItems.restype = ctypes.c_long

        coinit_apartment = 0x2
        hr_init = int(ole32.CoInitializeEx(None, coinit_apartment))
        need_uninit = hr_init in (0, 1)  # S_OK / S_FALSE
        pidl = None
        try:
            pidl = shell32.ILCreateFromPathW(file_path)
            if not pidl:
                return False
            hr = int(shell32.SHOpenFolderAndSelectItems(pidl, 0, None, 0))
            return hr == 0
        finally:
            if pidl:
                shell32.ILFree(pidl)
            if need_uninit:
                ole32.CoUninitialize()
    except Exception:
        return False


def _open_windows_dir(dir_path: Path) -> None:
    if not dir_path.is_dir():
        raise FileNotFoundError(f"目录不存在或无法访问：{dir_path}")
    try:
        os.startfile(str(dir_path))  # type: ignore[attr-defined]
    except OSError as exc:
        raise OSError(f"无法打开目标目录，请检查网络共享或目录权限：{dir_path}") from exc


def reveal_in_folder(target_path: Path) -> None:
    if os.name == "nt":
        clean_str = _normalize_windows_shell_path(target_path)
        clean = Path(clean_str)
        if clean.is_file():
            if _win_select_in_explorer(clean_str):
                return
            _open_windows_dir(clean.parent)
            return
        if clean.is_dir():
            _open_windows_dir(clean)
            return
        _open_windows_dir(clean.parent)
        return
    resolved = Path(target_path).expanduser().resolve()
    folder = resolved if resolved.is_dir() else resolved.parent
    if not folder.is_dir():
        raise FileNotFoundError(f"目录不存在：{resolved}")
    subprocess.Popen(["xdg-open", str(folder)], close_fds=True)


MAX_BATCH_VIDEO_PATHS = 2000
MAX_FOLDER_SCAN_DEPTH = 8


def scan_video_folder_with_status(
    folder: Path,
    *,
    max_depth: int = MAX_FOLDER_SCAN_DEPTH,
    limit: int = MAX_BATCH_VIDEO_PATHS,
) -> tuple[list[str], bool]:
    root = Path(folder).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"文件夹不存在：{root}")
    eff_limit = max(1, int(limit))
    found: list[Path] = []
    truncated = False

    def _walk(curr: Path, depth: int) -> None:
        nonlocal truncated
        if depth > max_depth or truncated:
            return
        try:
            entries = sorted(curr.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            return
        video_stems = {
            e.stem.lower()
            for e in entries
            if not e.name.startswith(".") and e.is_file() and e.suffix.lower() in VIDEO_EXTENSIONS
        }
        for entry in entries:
            if truncated:
                return
            if entry.name.startswith("."):
                continue
            if entry.is_dir():
                if entry.name.upper() in {"BACKUP", "CLIPINF", "PLAYLIST", "META", "AUXDATA"}:
                    continue
                _walk(entry, depth + 1)
            elif entry.is_file() and entry.suffix.lower() in MEDIA_EXTENSIONS:
                if entry.suffix.lower() in AUDIO_EXTENSIONS and entry.stem.lower() in video_stems:
                    continue
                if len(found) >= eff_limit:
                    truncated = True
                    return
                found.append(entry.resolve())

    _walk(root, 0)
    return ([str(p) for p in found], truncated)


def _powershell_exe() -> str:
    return (
        find_windows_system_exe(
            "powershell",
            relative_subdirs=(r"System32\WindowsPowerShell\v1.0", "System32"),
        )
        or "powershell"
    )


def pick_native_videos() -> list[str]:
    if os.name != "nt":
        return []
    video_exts = ";".join(f"*{e}" for e in sorted(VIDEO_EXTENSIONS))
    audio_exts = ";".join(f"*{e}" for e in sorted(AUDIO_EXTENSIONS))
    all_exts = ";".join(f"*{e}" for e in sorted(INPUT_EXTENSIONS))
    script = (
        "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; "
        "Add-Type -AssemblyName System.Windows.Forms; "
        "$dlg = New-Object System.Windows.Forms.OpenFileDialog; "
        "$dlg.Multiselect = $true; "
        "$dlg.Title = '选择视频、音频或日文 SRT 文件'; "
        f"$dlg.Filter = '音视频与字幕 ({all_exts})|{all_exts}|视频文件 ({video_exts})|{video_exts}|音频文件 ({audio_exts})|{audio_exts}|日文字幕 (*.srt)|*.srt|所有文件 (*.*)|*.*'; "
        "if ($dlg.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) { "
        "  ConvertTo-Json -Compress @($dlg.FileNames) "
        "} else { '[]' }"
    )
    try:
        res = subprocess.run(
            [_powershell_exe(), "-NoProfile", "-STA", "-Command", script],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=300,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        logger.warning("Native file picker aborted: %s", exc)
        return []
    if res.returncode != 0:
        logger.warning("Native file picker exited with code %s", res.returncode)
        return []
    raw = res.stdout.strip()
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        logger.warning("Native file picker returned invalid JSON: %s", exc)
        return []
    if not isinstance(parsed, list):
        return []
    return [str(Path(p).resolve()) for p in parsed if isinstance(p, str) and p.strip()]


def pick_native_directory(title: str = "选择文件夹") -> str:
    if os.name != "nt":
        return ""
    safe_title = title.replace("'", "''")
    script = (
        "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; "
        "Add-Type -AssemblyName System.Windows.Forms; "
        "$dlg = New-Object System.Windows.Forms.FolderBrowserDialog; "
        f"$dlg.Description = '{safe_title}'; "
        "$dlg.UseDescriptionForTitle = $true; "
        "if ($dlg.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) { "
        "  $dlg.SelectedPath "
        "}"
    )
    try:
        res = subprocess.run(
            [_powershell_exe(), "-NoProfile", "-STA", "-Command", script],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=300,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        logger.warning("Native folder picker aborted: %s", exc)
        return ""
    if res.returncode != 0:
        logger.warning("Native folder picker exited with code %s", res.returncode)
        return ""
    selected = res.stdout.strip()
    return str(Path(selected).resolve()) if selected else ""


def pick_native_folder_with_status(
    *,
    max_depth: int = MAX_FOLDER_SCAN_DEPTH,
    limit: int = MAX_BATCH_VIDEO_PATHS,
) -> tuple[list[str], bool]:
    selected = pick_native_directory("选择包含视频或音频文件的文件夹")
    if not selected:
        return ([], False)
    return scan_video_folder_with_status(Path(selected), max_depth=max_depth, limit=limit)


def resolve_dropped_video_paths_with_status(
    raw_paths: list[str],
    *,
    max_depth: int = MAX_FOLDER_SCAN_DEPTH,
    limit: int = MAX_BATCH_VIDEO_PATHS,
) -> tuple[list[str], bool]:
    """Expand dropped files (video, audio, or `.srt`) and folders (video & audio) into resolved paths up to `limit`."""
    eff_limit = max(1, int(limit))
    found: list[str] = []
    seen: set[str] = set()
    truncated = False
    for raw in raw_paths:
        text = str(raw or "").strip()
        if not text:
            continue
        try:
            p = Path(text).expanduser().resolve()
        except OSError:
            continue
        if p.is_dir():
            candidates, folder_truncated = scan_video_folder_with_status(
                p,
                max_depth=max_depth,
                limit=eff_limit,
            )
            if folder_truncated:
                truncated = True
        elif p.is_file() and p.suffix.lower() in INPUT_EXTENSIONS:
            candidates = [str(p)]
        else:
            continue
        for item in candidates:
            key = item.lower()
            if key in seen:
                continue
            if len(found) >= eff_limit:
                truncated = True
                break
            seen.add(key)
            found.append(item)
        if truncated and len(found) >= eff_limit:
            break
    return (found, truncated)
