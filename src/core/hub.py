"""Proxy-aware HTTP clients, verified streaming downloads, and HuggingFace/ModelScope GGUF resolution."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote

import httpx

from core.errors import AppError, JobCancelledError, redact_sensitive_text
from core.paths import WorkspacePaths, read_app_version, replace_atomically, sha256_file
from core.settings import ConfigSnapshot

logger = logging.getLogger(__name__)

USER_AGENT = f"jav-sub/{read_app_version()}"
_CONTENT_RANGE_RE = re.compile(r"^bytes\s+(\d+)-(\d+)/(\d+|\*)$", re.IGNORECASE)
_HEX40_RE = re.compile(r"^[0-9a-f]{40}$", re.IGNORECASE)
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$", re.IGNORECASE)
MODELSCOPE_BASE_URL = "https://modelscope.cn"
_MODELSCOPE_MIRROR_REPOS: dict[str, str] = {
    "tencent/hy-mt3-7b-gguf": "Tencent-Hunyuan/Hy-MT3-7B-GGUF",
}

_GGUF_DOWNLOAD_LOCK = threading.Condition(threading.Lock())
_GGUF_DOWNLOADING: set[tuple[str, str]] = set()


def is_rate_limit_response(resp: httpx.Response) -> bool:
    """Return True when an HTTP response indicates explicit rate limiting (429 or rate-limited 403)."""
    if resp.status_code == 429:
        return True
    if resp.status_code != 403:
        return False
    if str(resp.headers.get("x-ratelimit-remaining") or "").strip() == "0":
        return True
    if str(resp.headers.get("retry-after") or "").strip():
        return True
    try:
        return "rate limit" in resp.text[:1024].lower()
    except Exception:
        return False


def format_network_error(exc: Exception, *, action: str) -> tuple[str, str]:
    """Map low-level httpx/update errors to `(friendly_message, redacted_detail)`."""
    raw = redact_sensitive_text(f"{type(exc).__name__}: {exc}".strip())
    if isinstance(exc, AppError):
        cause = exc.__cause__
        if isinstance(cause, httpx.HTTPError):
            return format_network_error(cause, action=action)
        return (f"{action}失败：{redact_sensitive_text(exc.user_message)}", raw)
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        if is_rate_limit_response(exc.response):
            return (f"{action}失败：请求过于频繁，请稍后重试或切换网络代理", raw)
        if code == 403:
            return (f"{action}失败：远端拒绝访问（HTTP 403），请检查网络或代理设置", raw)
        if code == 404:
            return (f"{action}失败：未找到远端发布信息（HTTP 404）", raw)
        if code >= 500:
            return (f"{action}失败：远端服务暂时不可用（HTTP {code}），请稍后重试", raw)
        return (f"{action}失败：远端返回异常状态（HTTP {code}），请稍后重试", raw)
    if isinstance(exc, httpx.ProxyError):
        return (f"{action}失败：无法连接代理服务器，请检查网络代理设置", raw)
    if isinstance(exc, httpx.TimeoutException):
        return (f"{action}失败：连接超时，请检查网络或代理设置后重试", raw)
    if isinstance(exc, (httpx.ConnectError, httpx.NetworkError)):
        return (f"{action}失败：网络连接失败，请检查网络或代理设置后重试", raw)
    if isinstance(exc, ValueError):
        return (f"{action}失败：{redact_sensitive_text(str(exc))}", raw)
    return (f"{action}失败：请稍后重试，可展开详细信息排查", raw)


def build_sync_http_client(
    snapshot: ConfigSnapshot,
    *,
    timeout_s: float = 60.0,
    follow_redirects: bool = True,
    proxy_override: str | None = None,
    extra_headers: dict[str, str] | None = None,
) -> httpx.Client:
    proxy = (proxy_override if proxy_override is not None else snapshot.proxy_url) or None
    headers = {"User-Agent": USER_AGENT}
    if extra_headers:
        headers.update(extra_headers)
    return httpx.Client(
        proxy=proxy,
        timeout=httpx.Timeout(timeout_s, connect=min(20.0, timeout_s)),
        follow_redirects=follow_redirects,
        headers=headers,
        trust_env=False,
    )


def build_async_http_client(
    snapshot: ConfigSnapshot,
    *,
    timeout_s: float = 180.0,
    extra_headers: dict[str, str] | None = None,
    use_proxy: bool = True,
) -> httpx.AsyncClient:
    proxy = (snapshot.proxy_url or None) if use_proxy else None
    headers = dict(extra_headers or {})
    return httpx.AsyncClient(
        proxy=proxy,
        timeout=httpx.Timeout(timeout_s, connect=min(30.0, timeout_s)),
        follow_redirects=True,
        headers=headers,
        trust_env=False,
    )


def repo_dir_slug(repo_id: str) -> str:
    return repo_id.strip().strip("/").replace("/", "-")


def _find_local_gguf(
    paths: WorkspacePaths,
    repo_id: str,
    filename: str,
    explicit_path: str = "",
) -> Path | None:
    if explicit_path.strip():
        candidate = Path(explicit_path.strip()).expanduser()
        if not candidate.is_absolute():
            candidate = (paths.root / candidate).resolve()
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate
        raise AppError("MODEL_FILE_MISSING", f"指定的本地模型文件不存在或为空：{candidate}")

    direct = paths.models_dir / repo_dir_slug(repo_id) / filename
    if direct.is_file() and direct.stat().st_size > 0:
        return direct.resolve()

    # Check HuggingFace Hub snapshot cache without triggering network calls.
    try:
        from huggingface_hub import try_to_load_from_cache

        cached = try_to_load_from_cache(
            repo_id=repo_id,
            filename=filename,
            cache_dir=str(paths.models_dir / "hub"),
        )
        if isinstance(cached, str):
            cpath = Path(cached)
            if cpath.is_file() and cpath.stat().st_size > 0:
                return cpath.resolve()
    except Exception:
        pass
    return None


def find_local_gguf_safe(
    paths: WorkspacePaths,
    repo_id: str,
    filename: str,
    explicit_path: str = "",
) -> tuple[Path | None, bool]:
    """Read-only lookup for a configured local GGUF; returns `(path, ok)` where `ok=False` on broken explicit path."""
    try:
        found = _find_local_gguf(paths, repo_id, filename, explicit_path)
        return (found, True)
    except AppError:
        return (None, False)
    except OSError:
        return (None, False)


def check_gguf_ready(
    paths: WorkspacePaths,
    repo_id: str,
    filenames: tuple[str, ...],
    explicit_paths: tuple[str, ...] = (),
) -> tuple[bool, list[Path]]:
    found: list[Path] = []
    for idx, fname in enumerate(filenames):
        exp = explicit_paths[idx] if idx < len(explicit_paths) else ""
        try:
            loc = _find_local_gguf(paths, repo_id, fname, exp)
        except AppError:
            return (False, [])
        if loc is None:
            return (False, [])
        found.append(loc)
    return (True, found)


def _format_bytes_iec(num_bytes: int) -> str:
    b = max(0, int(num_bytes))
    if b >= 1024**3:
        return f"{b / (1024**3):.2f} GiB"
    if b >= 1024**2:
        mib = b / (1024**2)
        return f"{mib:.0f} MiB" if mib >= 10.0 else f"{mib:.1f} MiB"
    return f"{max(1, b // 1024)} KiB" if b > 0 else "0 KiB"


def _format_rate_iec(bytes_per_sec: float) -> str:
    bps = max(0.0, float(bytes_per_sec))
    if bps >= 1024**3:
        return f"{bps / (1024**3):.2f} GiB/s"
    if bps >= 1024**2:
        return f"{bps / (1024**2):.1f} MiB/s"
    return f"{bps / 1024:.0f} KiB/s"


class DownloadProgressLogger:
    """Throttled progress logger supporting HTTP streams, Xet dual-progress, retries, and resume."""

    def __init__(
        self,
        label: str,
        on_status: Callable[[str], None] | None,
        *,
        total_bytes: int = 0,
        percent_step: float = 5.0,
        max_interval_s: float = 30.0,
        min_interval_s: float = 1.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.label = label
        self._on_status = on_status
        self.total_bytes = max(0, int(total_bytes or 0))
        self.percent_step = max(0.5, float(percent_step))
        self.max_interval_s = max(1.0, float(max_interval_s))
        self.min_interval_s = max(0.0, float(min_interval_s))
        self._clock = clock
        self._started = False
        self._initial_bytes = 0
        self._has_explicit_transfer = False
        self._start_t = 0.0
        self._last_emit_t = 0.0
        self._last_emitted_pct = 0.0
        self._last_emitted_done = 0
        self._last_emitted_transfer = 0
        self._high_done = 0
        self._high_transfer = 0
        self._last_speed_t = 0.0
        self._last_speed_transfer = 0
        self._verifying_emitted = False

    @property
    def started(self) -> bool:
        return self._started

    def _emit(self, msg: str) -> None:
        if self._on_status is not None and msg:
            self._on_status(msg)

    def emit_start(self, total_bytes: int | None = None, *, initial_bytes: int = 0) -> None:
        if total_bytes is not None and int(total_bytes) > 0:
            self.total_bytes = max(self.total_bytes, int(total_bytes))
        if self._started:
            return
        self._started = True
        now = self._clock()
        init = max(0, int(initial_bytes or 0))
        self._initial_bytes = init
        self._start_t = now
        self._last_emit_t = now
        self._last_speed_t = now
        self._high_done = init
        self._high_transfer = init
        self._last_emitted_done = init
        self._last_emitted_transfer = init
        self._last_speed_transfer = init
        if self.total_bytes > 0:
            self._last_emitted_pct = min(100.0, init * 100.0 / self.total_bytes)
            if init > 0:
                self._emit(
                    f"正在续传{self.label}（{_format_bytes_iec(init)} / {_format_bytes_iec(self.total_bytes)}）..."
                )
            else:
                self._emit(f"正在下载{self.label}（{_format_bytes_iec(self.total_bytes)}）...")
        elif init > 0:
            self._emit(f"正在续传{self.label}（已下载 {_format_bytes_iec(init)}）...")
        else:
            self._emit(f"正在下载{self.label}...")

    def on_attempt_start(self, total_bytes: int, initial_bytes: int = 0) -> None:
        if not self._started:
            self.emit_start(total_bytes, initial_bytes=initial_bytes)
            return
        if total_bytes > 0:
            self.total_bytes = max(self.total_bytes, int(total_bytes))
        init = max(0, int(initial_bytes or 0))
        now = self._clock()
        self._high_done = init
        self._high_transfer = init
        self._last_emitted_done = init
        self._last_emitted_transfer = init
        self._last_speed_transfer = init
        self._last_speed_t = now
        self._last_emit_t = now
        if self.total_bytes > 0:
            self._last_emitted_pct = min(100.0, init * 100.0 / self.total_bytes)

    def update(
        self,
        *,
        done_bytes: int,
        total_bytes: int | None = None,
        transfer_bytes: int | None = None,
    ) -> None:
        if self._on_status is None:
            return
        if total_bytes is not None and int(total_bytes) > 0:
            self.total_bytes = max(self.total_bytes, int(total_bytes))
        if not self._started:
            self.emit_start(self.total_bytes)

        now = self._clock()
        done = max(0, int(done_bytes))
        if transfer_bytes is not None:
            xfer = max(0, int(transfer_bytes))
            if not self._has_explicit_transfer:
                self._has_explicit_transfer = True
                self._high_transfer = max(self._initial_bytes, xfer)
                self._last_emitted_transfer = self._initial_bytes
                self._last_speed_transfer = self._initial_bytes
        else:
            xfer = self._high_transfer if self._has_explicit_transfer else done

        if done < self._high_done or xfer < self._high_transfer:
            self._high_done = done
            self._high_transfer = xfer
            self._last_speed_t = now
            self._last_speed_transfer = xfer
            return

        self._high_done = done
        self._high_transfer = xfer

        if done <= self._last_emitted_done and xfer <= self._last_emitted_transfer:
            return

        dt_emit = now - self._last_emit_t
        if dt_emit < self.min_interval_s:
            return

        if self.total_bytes > 0:
            pct = min(100.0, done * 100.0 / self.total_bytes)
            if pct >= 100.0:
                return
            should_emit = (pct - self._last_emitted_pct >= self.percent_step) or (
                dt_emit >= self.max_interval_s
            )
        else:
            pct = 0.0
            should_emit = (dt_emit >= self.max_interval_s) or (
                done - self._last_emitted_done >= 50 * 1024 * 1024
            )
        if not should_emit:
            return

        dt_speed = now - self._last_speed_t
        delta_xfer = max(0, xfer - self._last_speed_transfer)
        rate = (delta_xfer / dt_speed) if (dt_speed > 0.0 and delta_xfer > 0) else 0.0
        speed_suffix = f"  {_format_rate_iec(rate)}" if rate > 0.0 else ""

        if self.total_bytes > 0:
            display_pct = min(99, int(pct))
            if done == 0 and xfer > 0:
                msg = (
                    f"{self.label}  已接收 {_format_bytes_iec(xfer)} / "
                    f"{_format_bytes_iec(self.total_bytes)}{speed_suffix}"
                )
            else:
                msg = (
                    f"{self.label}  {display_pct}%  {_format_bytes_iec(done)} / "
                    f"{_format_bytes_iec(self.total_bytes)}{speed_suffix}"
                )
            self._last_emitted_pct = pct
        else:
            msg = f"{self.label}  已下载 {_format_bytes_iec(done)}{speed_suffix}"

        self._last_emit_t = now
        self._last_emitted_done = done
        self._last_emitted_transfer = xfer
        if xfer > self._last_speed_transfer:
            self._last_speed_t = now
            self._last_speed_transfer = xfer
        self._emit(msg)

    def emit_retry(self, attempt: int | None = None, total_attempts: int | None = None) -> None:
        now = self._clock()
        self._high_done = 0
        self._high_transfer = 0
        self._last_emitted_done = 0
        self._last_emitted_transfer = 0
        self._last_emitted_pct = 0.0
        self._last_speed_t = now
        self._last_speed_transfer = 0
        self._last_emit_t = now
        if attempt is not None and total_attempts is not None:
            self._emit(f"{self.label}下载中断，正在重试（第 {attempt}/{total_attempts} 次）...")
        else:
            self._emit(f"{self.label}下载中断，正在重试...")

    def emit_verifying(self) -> None:
        if self._verifying_emitted:
            return
        self._verifying_emitted = True
        self._emit(f"正在校验{self.label}...")

    def emit_done(self, *, verified: bool = False) -> None:
        if verified:
            self._emit(f"{self.label}下载完成，校验通过")
        else:
            self._emit(f"{self.label}下载完成")


def _make_hf_progress_tqdm_class(progress_logger: DownloadProgressLogger) -> type:
    """Build a lightweight HF Hub `tqdm_class` compatible with both HTTP and Xet dual-progress."""

    class _HfDownloadProgressBar:
        def __init__(
            self,
            *args: Any,
            total: int | None = None,
            initial: int = 0,
            **kwargs: Any,
        ) -> None:
            self.total = int(total or 0)
            self.n = max(0, int(initial or 0))
            self._transfer_n = self.n
            self._rewind_reported = False
            progress_logger.emit_start(self.total, initial_bytes=self.n)

        def update(self, n: int | float = 1) -> None:
            delta = int(n or 0)
            if delta < 0:
                self.n = max(0, self.n + delta)
                if not self._rewind_reported:
                    self._rewind_reported = True
                    progress_logger.emit_retry()
                return
            self._rewind_reported = False
            self.n += delta
            progress_logger.update(
                done_bytes=self.n,
                total_bytes=self.total,
                transfer_bytes=self._transfer_n,
            )

        def update_transfer(self, n: int | float = 1) -> None:
            delta = int(n or 0)
            if delta < 0:
                self._transfer_n = max(0, self._transfer_n + delta)
                if not self._rewind_reported:
                    self._rewind_reported = True
                    progress_logger.emit_retry()
                return
            self._rewind_reported = False
            self._transfer_n += delta
            progress_logger.update(
                done_bytes=self.n,
                total_bytes=self.total,
                transfer_bytes=self._transfer_n,
            )

        def set_postfix_str(self, s: str = "", refresh: bool = True) -> None:
            return None

        def set_transfer_postfix_str(self, s: str = "", refresh: bool = True) -> None:
            return None

        def set_description(self, desc: str | None = None, refresh: bool = True) -> None:
            return None

        def refresh(self) -> None:
            return None

        def close(self) -> None:
            return None

        def __enter__(self) -> "_HfDownloadProgressBar":
            return self

        def __exit__(self, *_args: Any) -> None:
            self.close()

    return _HfDownloadProgressBar


def _resolve_modelscope_file_meta(
    snapshot: ConfigSnapshot,
    ms_repo: str,
    filename: str,
) -> tuple[str, str, int]:
    """Fetch pinned revision, SHA-256, and byte size for one file from ModelScope public API."""
    api_url = f"{MODELSCOPE_BASE_URL}/api/v1/models/{ms_repo}/repo/files?Revision=master"
    with build_sync_http_client(snapshot, timeout_s=20.0) as client:
        resp = client.get(api_url)
        resp.raise_for_status()
        payload = resp.json()
    data = payload.get("Data") if isinstance(payload, dict) else None
    files = data.get("Files") if isinstance(data, dict) else None
    if not isinstance(files, list):
        raise ValueError("魔搭社区未返回有效文件列表")
    for entry in files:
        if not isinstance(entry, dict):
            continue
        if str(entry.get("Name") or "") == filename or str(entry.get("Path") or "") == filename:
            rev = str(entry.get("Revision") or "").strip()
            sha = str(entry.get("Sha256") or "").strip().lower()
            try:
                size = int(entry.get("Size") or 0)
            except (TypeError, ValueError):
                size = 0
            if not _HEX40_RE.fullmatch(rev) or not _HEX64_RE.fullmatch(sha) or size <= 0:
                raise ValueError(
                    f"魔搭文件 {filename} 元数据不完整（revision={rev!r}, size={size}, has_sha256={bool(sha)}）"
                )
            return (rev, sha, size)
    raise FileNotFoundError(f"魔搭仓库 {ms_repo} 未包含文件 {filename}")


def _download_gguf_from_modelscope(
    paths: WorkspacePaths,
    snapshot: ConfigSnapshot,
    repo_id: str,
    ms_repo: str,
    filename: str,
    *,
    label: str,
    cancel_event: threading.Event | None = None,
    on_status: Callable[[str], None] | None = None,
) -> Path:
    from filelock import FileLock, Timeout as FileLockTimeout

    dest = paths.models_dir / repo_dir_slug(repo_id) / filename
    dest.parent.mkdir(parents=True, exist_ok=True)
    lock_path = dest.parent / f".{filename}.download.lock"
    proc_lock = FileLock(str(lock_path))
    acquired = False
    waited = False
    try:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise JobCancelledError("模型下载已取消")
            try:
                proc_lock.acquire(timeout=0.25)
                acquired = True
                break
            except FileLockTimeout:
                if not waited and on_status is not None:
                    waited = True
                    on_status(f"另一进程正在下载{label}，等待完成...")

        # Re-check under the cross-process lock in case the peer finished downloading.
        existing = _find_local_gguf(paths, repo_id, filename)
        if existing is not None:
            return existing

        revision, expected_sha, expected_bytes = _resolve_modelscope_file_meta(snapshot, ms_repo, filename)
        url = (
            f"{MODELSCOPE_BASE_URL}/models/{ms_repo}/resolve/"
            f"{quote(revision, safe='')}/{quote(filename, safe='/')}"
        )
        ms_label = f"{label}（魔搭镜像）"
        prog = DownloadProgressLogger(ms_label, on_status)

        stream_download_verified(
            url,
            dest,
            client_factory=lambda: build_sync_http_client(snapshot, timeout_s=180.0, follow_redirects=True),
            expected_sha256=expected_sha,
            expected_bytes=expected_bytes,
            attempts=3,
            cancel_event=cancel_event,
            cancel_message="模型下载已取消",
            on_start=prog.on_attempt_start,
            on_progress=lambda done, total: prog.update(done_bytes=done, total_bytes=total),
            on_verifying=prog.emit_verifying,
            on_retry=prog.emit_retry,
            on_mismatch=lambda exp, act: AppError(
                "MODEL_HASH_MISMATCH",
                f"模型文件 {filename} SHA-256 校验失败（期望 {exp[:12]}，实际 {act[:12]}）。",
            ),
            on_incomplete=lambda got, exp: AppError(
                "MODEL_DOWNLOAD_INCOMPLETE",
                f"模型文件 {filename} 下载大小异常（{got} / {exp} 字节）。",
            ),
            retry_non_app_only=True,
        )
        prog.emit_done(verified=bool(expected_sha))
        return dest.resolve()
    finally:
        if acquired:
            try:
                proc_lock.release()
            except OSError:
                pass


def resolve_gguf_files(
    paths: WorkspacePaths,
    snapshot: ConfigSnapshot,
    repo_id: str,
    filenames: tuple[str, ...],
    explicit_paths: tuple[str, ...] = (),
    *,
    file_labels: tuple[str, ...] = (),
    cancel_event: threading.Event | None = None,
    on_status: Callable[[str], None] | None = None,
) -> list[Path]:
    ready, existing = check_gguf_ready(paths, repo_id, filenames, explicit_paths)
    if ready:
        return existing

    from huggingface_hub import hf_hub_download

    paths.models_dir.mkdir(parents=True, exist_ok=True)
    hub_cache = paths.models_dir / "hub"
    hub_cache.mkdir(parents=True, exist_ok=True)
    ms_repo = _MODELSCOPE_MIRROR_REPOS.get(repo_id.strip().lower(), "")

    resolved: list[Path] = []
    repo_key = repo_id.strip().lower()
    for idx, fname in enumerate(filenames):
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("任务已取消")
        exp = explicit_paths[idx] if idx < len(explicit_paths) else ""
        loc = _find_local_gguf(paths, repo_id, fname, exp)
        if loc is not None:
            resolved.append(loc)
            continue
        label = (
            file_labels[idx]
            if idx < len(file_labels) and file_labels[idx].strip()
            else f"模型文件 {fname}"
        )
        dl_key = (repo_key, fname.strip().lower())
        waited_peer = False
        with _GGUF_DOWNLOAD_LOCK:
            while dl_key in _GGUF_DOWNLOADING:
                if not waited_peer and on_status is not None:
                    waited_peer = True
                    on_status(f"{label}正在下载，等待准备完成...")
                if cancel_event is not None and cancel_event.is_set():
                    raise JobCancelledError("任务已取消")
                _GGUF_DOWNLOAD_LOCK.wait(timeout=0.25)
            loc = _find_local_gguf(paths, repo_id, fname, exp)
            if loc is not None:
                resolved.append(loc)
                continue
            _GGUF_DOWNLOADING.add(dl_key)
        try:
            if (
                snapshot.cn_mirror_enabled
                and ms_repo
                and not exp.strip()
                and not snapshot.raw("HF_ENDPOINT", "").strip()
            ):
                try:
                    ms_path = _download_gguf_from_modelscope(
                        paths,
                        snapshot,
                        repo_id,
                        ms_repo,
                        fname,
                        label=label,
                        cancel_event=cancel_event,
                        on_status=on_status,
                    )
                    resolved.append(ms_path)
                    continue
                except JobCancelledError:
                    raise
                except Exception as exc:
                    logger.warning("ModelScope download failed for %s/%s, falling back to HF: %s", ms_repo, fname, exc)
                    if on_status is not None:
                        on_status(f"{label}魔搭镜像下载失败，自动回退 Hugging Face...")
            prog = DownloadProgressLogger(label, on_status)
            tqdm_cls = _make_hf_progress_tqdm_class(prog) if on_status is not None else None
            dl_kwargs: dict[str, Any] = {
                "repo_id": repo_id,
                "filename": fname,
                "cache_dir": str(hub_cache),
                "endpoint": snapshot.hf_endpoint,
            }
            if snapshot.cn_mirror_enabled and not snapshot.raw("HF_ENDPOINT", "").strip():
                # Never forward user HF auth tokens to the built-in public third-party mirror.
                dl_kwargs["token"] = False
            if tqdm_cls is not None:
                dl_kwargs["tqdm_class"] = tqdm_cls
            downloaded = hf_hub_download(**dl_kwargs)
            if cancel_event is not None and cancel_event.is_set():
                raise JobCancelledError("任务已取消")
            dpath = Path(downloaded).resolve()
            if not dpath.is_file() or dpath.stat().st_size <= 0:
                raise AppError("MODEL_DOWNLOAD_INCOMPLETE", f"模型文件下载不完整：{fname}")
            if prog.started:
                prog.emit_done(verified=False)
            resolved.append(dpath)
        finally:
            with _GGUF_DOWNLOAD_LOCK:
                _GGUF_DOWNLOADING.discard(dl_key)
                _GGUF_DOWNLOAD_LOCK.notify_all()
    return resolved


def _parse_positive_int_header(raw_val: str | None) -> int:
    text = str(raw_val or "").strip()
    if not text or not text.isdigit():
        return 0
    return int(text)


def _parse_content_range_header(header_val: str) -> tuple[int, int, int] | None:
    m = _CONTENT_RANGE_RE.match((header_val or "").strip())
    if not m:
        return None
    start = int(m.group(1))
    end = int(m.group(2))
    total = int(m.group(3)) if m.group(3).isdigit() else 0
    return (start, end, total)


def stream_download_verified(
    url: str,
    dest_path: Path,
    *,
    client: httpx.Client | None = None,
    client_factory: Callable[[], httpx.Client] | None = None,
    expected_sha256: str = "",
    expected_bytes: int = 0,
    attempts: int = 1,
    cancel_event: threading.Event | None = None,
    cancel_message: str = "任务已取消",
    on_start: Callable[[int, int], None] | None = None,
    on_progress: Callable[[int, int], None] | None = None,
    on_verifying: Callable[[], None] | None = None,
    on_mismatch: Callable[[str, str], Exception] | None = None,
    on_incomplete: Callable[[int, int], Exception] | None = None,
    on_failed: Callable[[Exception], Exception] | None = None,
    on_retry: Callable[[int, int], None] | None = None,
    retry_non_app_only: bool = False,
) -> Path:
    """Download `url` atomically via a sibling `.part` file with HTTP Range resume and SHA-256 checks."""
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(f".{dest.name}.part")
    exp_sha = expected_sha256.strip().lower()
    last_err: Exception | None = None

    def _cleanup_empty_part() -> None:
        try:
            if part.is_file() and part.stat().st_size == 0:
                part.unlink(missing_ok=True)
        except OSError:
            pass

    max_attempts = max(1, attempts)
    attempt = 0
    retried_after_corrupt_resume = False

    while attempt < max_attempts:
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError(cancel_message)
        try:
            existing = int(part.stat().st_size) if part.is_file() else 0
        except OSError:
            existing = 0
        if expected_bytes > 0 and existing > expected_bytes:
            part.unlink(missing_ok=True)
            existing = 0

        # If a full-length `.part` already exists from an earlier interrupted verify/rename, validate directly.
        if expected_bytes > 0 and existing == expected_bytes:
            if not exp_sha:
                replace_atomically(part, dest)
                return dest
            if on_verifying is not None:
                on_verifying()
            if sha256_file(part, chunk_size=512 * 1024, cancel_event=cancel_event, cancel_message=cancel_message) == exp_sha:
                replace_atomically(part, dest)
                return dest
            part.unlink(missing_ok=True)
            existing = 0

        hasher = hashlib.sha256()
        downloaded = existing
        resumed = False
        try:
            owned = client is None
            if owned:
                assert client_factory is not None
                active_client = client_factory()
            else:
                active_client = client
            try:
                reset_416_used = False
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        raise JobCancelledError(cancel_message)
                    req_headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
                    with active_client.stream("GET", url, headers=req_headers) as resp:
                        if resp.status_code == 416 and existing > 0 and not reset_416_used:
                            reset_416_used = True
                            part.unlink(missing_ok=True)
                            existing = 0
                            downloaded = 0
                            resumed = False
                            hasher = hashlib.sha256()
                            continue
                        resp.raise_for_status()
                        if existing > 0 and resp.status_code == 206:
                            parsed_cr = _parse_content_range_header(resp.headers.get("Content-Range", ""))
                            if parsed_cr is None or parsed_cr[0] != existing:
                                part.unlink(missing_ok=True)
                                raise ValueError(
                                    f"服务端返回异常 Content-Range 响应头：{resp.headers.get('Content-Range', '')!r}"
                                )
                            cr_total = parsed_cr[2]
                            clen = _parse_positive_int_header(resp.headers.get("Content-Length"))
                            total = cr_total or ((existing + clen) if clen > 0 else expected_bytes)
                            file_mode = "ab"
                            downloaded = existing
                            resumed = True
                        else:
                            existing = 0
                            downloaded = 0
                            resumed = False
                            hasher = hashlib.sha256()
                            file_mode = "wb"
                            total = _parse_positive_int_header(resp.headers.get("Content-Length")) or expected_bytes

                        if on_start is not None:
                            on_start(total, existing)
                        before_downloaded = downloaded
                        with part.open(file_mode) as fh:
                            for chunk in resp.iter_bytes(chunk_size=64 * 1024):
                                if cancel_event is not None and cancel_event.is_set():
                                    raise JobCancelledError(cancel_message)
                                fh.write(chunk)
                                if not resumed:
                                    hasher.update(chunk)
                                downloaded += len(chunk)
                                if on_progress is not None:
                                    on_progress(downloaded, total)
                            fh.flush()
                            os.fsync(fh.fileno())
                        target_total = expected_bytes or total
                        if (
                            resp.status_code == 206
                            and target_total > 0
                            and downloaded < target_total
                            and downloaded > before_downloaded
                        ):
                            existing = downloaded
                            continue
                        break
            finally:
                if owned:
                    active_client.close()

            if expected_bytes > 0 and downloaded != expected_bytes:
                part.unlink(missing_ok=True)
                raise (
                    on_incomplete(downloaded, expected_bytes)
                    if on_incomplete is not None
                    else ValueError(f"下载大小异常（{downloaded} / {expected_bytes} 字节）")
                )
            if expected_bytes == 0 and on_incomplete is not None and downloaded <= 0:
                part.unlink(missing_ok=True)
                raise on_incomplete(downloaded, expected_bytes)

            if exp_sha:
                if resumed:
                    if on_verifying is not None:
                        on_verifying()
                    actual_sha = sha256_file(
                        part, chunk_size=512 * 1024, cancel_event=cancel_event, cancel_message=cancel_message
                    )
                else:
                    actual_sha = hasher.hexdigest().lower()
                if actual_sha != exp_sha:
                    part.unlink(missing_ok=True)
                    if resumed and not retried_after_corrupt_resume:
                        # A stale/corrupt `.part` prefix caused hash mismatch; perform one clean download from 0.
                        retried_after_corrupt_resume = True
                        if on_retry is not None:
                            on_retry(min(attempt + 2, max_attempts), max_attempts)
                        continue
                    raise (
                        on_mismatch(exp_sha, actual_sha)
                        if on_mismatch is not None
                        else ValueError(f"SHA-256 校验失败（期望 {exp_sha[:12]}，实际 {actual_sha[:12]}）")
                    )

            replace_atomically(part, dest)
            return dest
        except JobCancelledError:
            _cleanup_empty_part()
            raise
        except AppError as exc:
            _cleanup_empty_part()
            if retry_non_app_only:
                raise
            last_err = exc
        except Exception as exc:
            _cleanup_empty_part()
            if max_attempts <= 1 and on_failed is None:
                raise
            last_err = exc
        attempt += 1
        if attempt < max_attempts:
            if on_retry is not None:
                on_retry(attempt + 1, max_attempts)
            time.sleep(1.5 * attempt)

    assert last_err is not None
    if on_failed is not None:
        raise on_failed(last_err) from last_err
    raise last_err
