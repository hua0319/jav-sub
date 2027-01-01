"""Managed `llama.cpp` CUDA/Vulkan runtime discovery, download, self-check, and atomic installation."""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import httpx

from core.errors import AppError, FatalCudaError, JobCancelledError, format_exit_code, redact_sensitive_text
from core.events import AppEvent, EventBus
from core.gpu import (
    DEFAULT_MIN_PHYSICAL_VRAM_MB,
    GpuDeviceInfo,
    allow_all_vulkan_discrete_devices,
    build_gpu_inventory,
    probe_gpus,
    resolve_gpu_backend_preference,
    select_ggml_discrete_devices,
)
from core.hub import (
    DownloadProgressLogger,
    build_sync_http_client,
    format_network_error,
    stream_download_verified,
)
from core.paths import (
    WorkspacePaths,
    no_window_kwargs as _no_window_kwargs,
    replace_atomically,
    sha256_file,
    write_json_atomic,
)
from core.settings import ConfigSnapshot

logger = logging.getLogger(__name__)

PINNED_LLAMACPP_VERSION = "v1.1.1"
PINNED_LLAMACPP_ABI_TAG = "b12977"
REQUIRED_BASE_GGML_DLLS = ("ggml.dll", "ggml-base.dll", "llama.dll")
REQUIRED_CUDA_BACKEND_DLL = "ggml-cuda.dll"
REQUIRED_VULKAN_DLL = "ggml-vulkan.dll"
REQUIRED_CUDA_DLL = "cublas64_13.dll"
GGML_PROBE_JSON_PREFIX = "JAV_SUB_GGML_DEVICES_JSON:"


@dataclass(frozen=True)
class PinnedRuntimeSpec:
    version: str
    tag: str
    archive_name: str
    archive_url: str
    archive_sha256: str
    cudart_name: str
    cudart_url: str
    cudart_sha256: str
    backend: str = "cuda"
    display_name: str = "CUDA"
    size_hint: str = "~630 MB"
    server_args: tuple[str, ...] = ()


PINNED_CUDA13_RUNTIME = PinnedRuntimeSpec(
    version=PINNED_LLAMACPP_VERSION,
    tag=PINNED_LLAMACPP_ABI_TAG,
    archive_name="llama-b12977-bin-win-cuda-13.5-x64.zip",
    archive_url=(
        "https://github.com/ggml-org/llama.cpp/releases/download/b12977/"
        "llama-b12977-bin-win-cuda-13.5-x64.zip"
    ),
    archive_sha256="9498ee96fc0f1864422d0d9cc82edb0d5e604e3dc1b4dc80560d356a5d623a6e",
    cudart_name="cudart-llama-bin-win-cuda-13.5-x64.zip",
    cudart_url=(
        "https://github.com/ggml-org/llama.cpp/releases/download/b12977/"
        "cudart-llama-bin-win-cuda-13.5-x64.zip"
    ),
    cudart_sha256="c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba",
    backend="cuda",
    display_name="CUDA",
    size_hint="~630 MB",
    server_args=(),
)

PINNED_VULKAN_RUNTIME = PinnedRuntimeSpec(
    version=PINNED_LLAMACPP_VERSION,
    tag=PINNED_LLAMACPP_ABI_TAG,
    archive_name="llama-b12977-bin-win-vulkan-x64.zip",
    archive_url=(
        "https://github.com/ggml-org/llama.cpp/releases/download/b12977/"
        "llama-b12977-bin-win-vulkan-x64.zip"
    ),
    archive_sha256="7eb25d19b6279242eadcd6bca45a1ffb2660b7de7fe074014ae6e2dc739c511f",
    cudart_name="",
    cudart_url="",
    cudart_sha256="",
    backend="vulkan",
    display_name="Vulkan",
    size_hint="~37 MB",
    server_args=("-fa", "on", "-sm", "none"),
)


def runtime_spec_for_backend(backend: str) -> PinnedRuntimeSpec:
    return PINNED_VULKAN_RUNTIME if str(backend or "").strip().lower() == "vulkan" else PINNED_CUDA13_RUNTIME


_RUNTIME_LOCK = threading.Condition(threading.Lock())
_RUNTIME_INSTALLING = False
_PREFETCH_LOCK = threading.Lock()
_PREFETCH_THREAD: threading.Thread | None = None


def _server_exe_in_dir(directory: Path) -> Path | None:
    names = ("llama-server.exe", "llama-server") if os.name == "nt" else ("llama-server",)
    for name in names:
        candidate = directory / name
        if candidate.is_file():
            return candidate
    return None


def _resolve_explicit_server_path(paths: WorkspacePaths, raw_explicit: str) -> Path:
    exp_path = Path(raw_explicit).expanduser()
    if not exp_path.is_absolute():
        exp_path = paths.root / exp_path
    return exp_path


def select_runtime_spec(
    snapshot: ConfigSnapshot,
    paths: WorkspacePaths | None = None,
    *,
    probe_hardware: bool = True,
) -> tuple[PinnedRuntimeSpec, list[GpuDeviceInfo]]:
    """Select the pinned CUDA or Vulkan runtime spec based on preference and detected GPUs."""
    pref = resolve_gpu_backend_preference(snapshot)
    gpus = probe_gpus(snapshot) if probe_hardware else []
    if pref == "vulkan" or (gpus and gpus[0].backend == "vulkan"):
        return (PINNED_VULKAN_RUNTIME, gpus)
    if pref == "cuda" or (gpus and gpus[0].backend == "cuda"):
        return (PINNED_CUDA13_RUNTIME, gpus)
    if (
        paths is not None
        and (paths.runtime_llama_dir / REQUIRED_VULKAN_DLL).is_file()
        and not (paths.runtime_llama_dir / REQUIRED_CUDA_BACKEND_DLL).is_file()
    ):
        return (PINNED_VULKAN_RUNTIME, gpus)
    return (PINNED_CUDA13_RUNTIME, gpus)


def _read_install_meta(runtime_dir: Path) -> dict[str, Any] | None:
    meta_file = runtime_dir / "install-meta.json"
    if not meta_file.is_file():
        return None
    try:
        parsed = json.loads(meta_file.read_text(encoding="utf-8"))
        return parsed if isinstance(parsed, dict) else None
    except (OSError, ValueError):
        return None


def _runtime_missing_reason(
    runtime_dir: Path,
    *,
    backend: str = "cuda",
    require_ggml_dlls: bool = True,
) -> str | None:
    if not runtime_dir.is_dir():
        return "missing_dir"
    if _server_exe_in_dir(runtime_dir) is None:
        return "missing_server"
    meta_file = runtime_dir / "install-meta.json"
    if meta_file.is_file():
        meta = _read_install_meta(runtime_dir)
        if meta is None:
            return "corrupt_meta"
        if meta.get("tag") not in ("", PINNED_LLAMACPP_ABI_TAG):
            return "version_mismatch"
        meta_backend = str(meta.get("backend") or "").strip().lower()
        if meta_backend and meta_backend != backend:
            return "backend_mismatch"
    if os.name == "nt":
        wanted_backend_dll = REQUIRED_VULKAN_DLL if backend == "vulkan" else REQUIRED_CUDA_BACKEND_DLL
        other_backend_dll = REQUIRED_CUDA_BACKEND_DLL if backend == "vulkan" else REQUIRED_VULKAN_DLL
        if not (runtime_dir / wanted_backend_dll).is_file():
            if (runtime_dir / other_backend_dll).is_file():
                return "backend_mismatch"
            return "missing_ggml_dlls"
        if require_ggml_dlls and not all((runtime_dir / dll).is_file() for dll in REQUIRED_BASE_GGML_DLLS):
            return "missing_ggml_dlls"
        if backend == "cuda" and not (runtime_dir / REQUIRED_CUDA_DLL).is_file():
            return "missing_cudart"
    return None


_RUNTIME_MISSING_REASON_LABELS: dict[str, str] = {
    "missing_dir": "尚未下载",
    "missing_server": "缺少 llama-server 可执行文件",
    "corrupt_meta": "安装元数据损坏",
    "version_mismatch": "运行库版本不匹配",
    "backend_mismatch": "与当前 GPU 后端不匹配",
    "missing_ggml_dlls": "缺少 GGML 推理动态库",
    "missing_cudart": "缺少 CUDA 运行时组件 (cudart)",
    "missing_explicit_server": "指定的外部 llama-server 不存在",
}


def describe_runtime_missing_reason(reason: str | None) -> str:
    code = str(reason or "").strip()
    if not code:
        return "需下载"
    return _RUNTIME_MISSING_REASON_LABELS.get(code, code)


def check_llama_runtime_ready(
    paths: WorkspacePaths,
    snapshot: ConfigSnapshot,
    *,
    backend: str | None = None,
    require_ggml_dlls: bool = True,
) -> tuple[bool, str | None]:
    explicit = snapshot.raw("LLAMACPP_SERVER_PATH", "").strip()
    if explicit and not require_ggml_dlls:
        p = _resolve_explicit_server_path(paths, explicit)
        if p.is_dir():
            exe = _server_exe_in_dir(p)
            return (exe is not None, None if exe else "missing_explicit_server")
        return (p.is_file(), None if p.is_file() else "missing_explicit_server")
    eff_backend = backend
    if not eff_backend:
        spec, _ = select_runtime_spec(snapshot, paths)
        eff_backend = spec.backend
    reason = _runtime_missing_reason(
        paths.runtime_llama_dir,
        backend=eff_backend,
        require_ggml_dlls=require_ggml_dlls,
    )
    return (reason is None, reason)


def verify_llama_runtime_devices(
    runtime_dir: Path,
    snapshot: ConfigSnapshot,
    *,
    backend: str,
) -> list[dict[str, Any]]:
    """Run GGML discrete GPU self-check against `runtime_dir` and raise FatalCudaError if none found."""
    discrete_devs, _primary_dev = probe_ggml_discrete_gpus(
        runtime_dir,
        backend=backend,
        allow_non_amd_vulkan=allow_all_vulkan_discrete_devices(snapshot),
    )
    if not discrete_devs:
        if backend == "vulkan":
            raise FatalCudaError(
                "本地 Vulkan 推理运行库未能识别到可用的 Vulkan 独立显卡，请更新显卡驱动。"
            )
        raise FatalCudaError(
            "本地 CUDA 推理运行库未能识别到 NVIDIA GPU，请更新显卡驱动（需支持 CUDA 13）。"
        )
    return discrete_devs


def probe_ggml_discrete_gpus(
    runtime_dir: Path,
    *,
    backend: str = "cuda",
    allow_non_amd_vulkan: bool = False,
) -> tuple[list[dict[str, Any]], str]:
    """Enumerate discrete `ggml` GPU devices in a short-lived subprocess without locking parent DLLs."""
    backend_label = runtime_spec_for_backend(backend).display_name
    src_dir = str(Path(__file__).resolve().parents[1])
    env = dict(os.environ)
    env["PYTHONPATH"] = src_dir + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONIOENCODING"] = "utf-8"
    try:
        res = subprocess.run(
            [sys.executable, "-m", "asr.worker", "--probe-devices", str(Path(runtime_dir).resolve())],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=45,
            env=env,
            **_no_window_kwargs(),
        )
    except subprocess.TimeoutExpired as exc:
        raise FatalCudaError(
            f"本地 {backend_label} 推理运行库设备自检超时（>{45}s），可能受显卡驱动或安全软件扫描影响，请稍后重试或更新显卡驱动。"
        ) from exc
    except (OSError, subprocess.SubprocessError) as exc:
        raise FatalCudaError(f"无法启动本地 {backend_label} 推理运行库设备自检：{exc}") from exc

    payload: dict[str, Any] | None = None
    for line in res.stdout.splitlines():
        if line.startswith(GGML_PROBE_JSON_PREFIX):
            raw_json = line[len(GGML_PROBE_JSON_PREFIX) :].strip()
            try:
                parsed = json.loads(raw_json)
                if isinstance(parsed, dict):
                    payload = parsed
            except ValueError:
                payload = None

    if res.returncode != 0:
        err_detail = str(payload.get("error") or "").strip() if payload else ""
        if err_detail:
            raise FatalCudaError(f"本地 {backend_label} 推理运行库自检失败：{err_detail}")
        raise FatalCudaError(
            f"本地 {backend_label} 推理运行库自检异常退出（退出码 {format_exit_code(res.returncode)}）。"
        )
    if payload is None or payload.get("ok") is not True or not isinstance(payload.get("devices"), list):
        raise FatalCudaError(f"本地 {backend_label} 推理运行库自检返回格式异常。")

    return select_ggml_discrete_devices(
        payload["devices"],
        backend=backend,
        allow_non_amd_vulkan=allow_non_amd_vulkan,
    )


def _download_verified_zip(
    client: httpx.Client,
    url: str,
    dest_zip: Path,
    expected_sha256: str,
    *,
    label: str,
    offline_hint: str = "",
    cancel_event: threading.Event | None = None,
    on_status: Callable[[str], None] | None = None,
) -> None:
    prog = DownloadProgressLogger(label, on_status)

    def _progress(downloaded: int, total: int) -> None:
        prog.update(done_bytes=downloaded, total_bytes=total)

    hint_suffix = f"（{offline_hint}）" if offline_hint else ""
    stream_download_verified(
        url,
        dest_zip,
        client=client,
        expected_sha256=expected_sha256,
        attempts=3,
        cancel_event=cancel_event,
        on_start=prog.on_attempt_start,
        on_progress=_progress,
        on_verifying=prog.emit_verifying,
        on_retry=prog.emit_retry,
        on_mismatch=lambda exp, act: AppError(
            "RUNTIME_CHECKSUM_MISMATCH",
            f"{label} SHA-256 校验不匹配（期望 {exp[:12]}...，实际 {act[:12]}...）",
        ),
        on_failed=lambda exc: AppError(
            "RUNTIME_DOWNLOAD_FAILED",
            f"下载 {label} 失败：{exc}{hint_suffix}",
        ),
    )
    prog.emit_done(verified=True)


def _extract_zip_flat_or_safe(zip_path: Path, target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    root_resolved = target_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        infos = [i for i in zf.infolist() if not i.is_dir()]
        parts_list = [Path(i.filename).parts for i in infos]
        strip_first = (
            bool(parts_list)
            and all(len(p) > 1 for p in parts_list)
            and len({p[0] for p in parts_list}) == 1
        )
        for info in infos:
            rel_parts = Path(info.filename).parts
            if strip_first:
                rel_parts = rel_parts[1:]
            if not rel_parts or any(p in ("..", ".") or ":" in p for p in rel_parts):
                raise AppError("ARCHIVE_UNSAFE_PATH", f"压缩包包含不安全路径：{info.filename}")
            dest = (root_resolved / Path(*rel_parts)).resolve()
            if not dest.is_relative_to(root_resolved):
                raise AppError("ARCHIVE_UNSAFE_PATH", f"压缩包路径越界：{info.filename}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, dest.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=512 * 1024)


def _cleanup_stale_runtime_dirs(runtime_parent: Path, *, current_stage: Path) -> None:
    """Best-effort cleanup of orphaned `.stage-llama-*` and `.old-llama-cpp-*` folders under install lock."""
    if not runtime_parent.is_dir():
        return
    try:
        for entry in runtime_parent.iterdir():
            if not entry.is_dir() or entry == current_stage:
                continue
            if entry.name.startswith((".stage-llama-", ".old-llama-cpp-")):
                shutil.rmtree(entry, ignore_errors=True)
    except OSError:
        pass


def _can_reuse_existing_cudart(runtime_dir: Path, spec: PinnedRuntimeSpec) -> bool:
    if spec.backend != "cuda" or not runtime_dir.is_dir() or not (runtime_dir / REQUIRED_CUDA_DLL).is_file():
        return False
    existing_meta = _read_install_meta(runtime_dir)
    if existing_meta is None:
        return False
    recorded_sha = str(existing_meta.get("cudart_sha256") or "").strip().lower()
    if recorded_sha:
        return recorded_sha == spec.cudart_sha256.lower()
    # Backward compatibility for pre-existing b12977 installs that didn't record cudart_sha256 yet.
    return str(existing_meta.get("tag") or "") == spec.tag


def ensure_llama_runtime(
    paths: WorkspacePaths,
    snapshot: ConfigSnapshot,
    *,
    require_ggml_dlls: bool = True,
    cancel_event: threading.Event | None = None,
    on_status: Callable[[str], None] | None = None,
    probe_devices_out: list[dict[str, Any]] | None = None,
    selected_runtime: tuple[PinnedRuntimeSpec, list[GpuDeviceInfo]] | None = None,
) -> Path:
    """Return verified directory holding `llama-server` + `ggml*.dll` for active CUDA or Vulkan backend."""
    global _RUNTIME_INSTALLING

    explicit = snapshot.raw("LLAMACPP_SERVER_PATH", "").strip()
    if explicit and not require_ggml_dlls:
        exp_path = _resolve_explicit_server_path(paths, explicit)
        if exp_path.is_file():
            return exp_path.resolve().parent
        if exp_path.is_dir() and _server_exe_in_dir(exp_path) is not None:
            return exp_path.resolve()
        raise AppError("LLAMACPP_PATH_INVALID", f"指定的 LLAMACPP_SERVER_PATH 无效：{explicit}")

    runtime_dir = paths.runtime_llama_dir
    pref = resolve_gpu_backend_preference(snapshot)
    spec, detected_gpus = (
        selected_runtime if selected_runtime is not None else select_runtime_spec(snapshot, paths)
    )
    backend_label = spec.display_name

    waited_bg = False
    with _RUNTIME_LOCK:
        while _RUNTIME_INSTALLING:
            if not waited_bg and on_status is not None:
                waited_bg = True
                on_status(f"本地 {backend_label} 推理运行库正在后台下载，等待准备完成...")
            if cancel_event is not None and cancel_event.is_set():
                raise JobCancelledError("任务已取消")
            _RUNTIME_LOCK.wait(timeout=0.25)

        reason = _runtime_missing_reason(
            runtime_dir,
            backend=spec.backend,
            require_ggml_dlls=require_ggml_dlls,
        )
        if reason is None:
            return runtime_dir

        if not detected_gpus and pref == "auto":
            raise FatalCudaError(
                "未检测到可用的 NVIDIA (CUDA) 或 AMD / Intel (Vulkan) 独立显卡（已禁用 CPU 回退），请检查显卡与驱动。"
            )

        if not snapshot.get("LLAMACPP_AUTO_DOWNLOAD", True):
            raise AppError(
                "RUNTIME_MISSING",
                f"本地 {backend_label} 推理运行库尚未就绪（{describe_runtime_missing_reason(reason)}），且已禁用自动下载（LLAMACPP_AUTO_DOWNLOAD=0）。",
            )
        _RUNTIME_INSTALLING = True

    runtime_parent = paths.models_dir / "runtime"
    stage_root = runtime_parent / f".stage-llama-{os.getpid()}-{int(time.time())}"
    download_dir = runtime_parent / ".downloads"
    lock_path = runtime_parent / ".runtime-install.lock"
    backup_dir: Path | None = None
    offline_runtime_hint = (
        f"可手动下载 {spec.archive_name} 与 {spec.cudart_name} 解压至 models/runtime/llama-cpp/"
        if spec.cudart_name
        else f"可手动下载 {spec.archive_name} 解压至 models/runtime/llama-cpp/"
    )
    from filelock import FileLock, Timeout as FileLockTimeout

    proc_lock: FileLock | None = None
    proc_lock_acquired = False
    waited_proc_lock = False
    try:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        proc_lock = FileLock(str(lock_path))
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise JobCancelledError("任务已取消")
            try:
                proc_lock.acquire(timeout=0.25)
                proc_lock_acquired = True
                break
            except FileLockTimeout:
                if not waited_proc_lock and on_status is not None:
                    waited_proc_lock = True
                    on_status(f"另一进程正在准备本地 {backend_label} 推理运行库，等待完成...")

        # Re-check under the cross-process lock in case another process finished installing.
        reason = _runtime_missing_reason(
            runtime_dir,
            backend=spec.backend,
            require_ggml_dlls=require_ggml_dlls,
        )
        if reason is None:
            return runtime_dir

        _cleanup_stale_runtime_dirs(runtime_parent, current_stage=stage_root)

        stage_extract = stage_root / "extracted"
        stage_extract.mkdir(parents=True, exist_ok=True)
        download_dir.mkdir(parents=True, exist_ok=True)

        core_zip = download_dir / spec.archive_name
        cudart_zip = download_dir / spec.cudart_name if spec.cudart_name else None

        with build_sync_http_client(snapshot, timeout_s=120.0) as client:
            if spec.backend == "cuda" and reason == "missing_cudart" and runtime_dir.is_dir():
                for item in runtime_dir.iterdir():
                    if item.is_file():
                        shutil.copy2(item, stage_extract / item.name)
            else:
                core_cached = (
                    core_zip.is_file()
                    and sha256_file(core_zip, cancel_event=cancel_event, cancel_message="任务已取消")
                    == spec.archive_sha256.lower()
                )
                if not core_cached:
                    _download_verified_zip(
                        client,
                        spec.archive_url,
                        core_zip,
                        spec.archive_sha256,
                        label=f"{backend_label} 推理引擎",
                        offline_hint=offline_runtime_hint,
                        cancel_event=cancel_event,
                        on_status=on_status,
                    )
                _extract_zip_flat_or_safe(core_zip, stage_extract)

                if _can_reuse_existing_cudart(runtime_dir, spec):
                    for dll in runtime_dir.glob("cu*.dll"):
                        target_dll = stage_extract / dll.name
                        if not target_dll.exists():
                            shutil.copy2(dll, target_dll)

            if (
                spec.backend == "cuda"
                and os.name == "nt"
                and spec.cudart_url
                and cudart_zip is not None
                and not (stage_extract / REQUIRED_CUDA_DLL).is_file()
            ):
                cudart_cached = (
                    cudart_zip.is_file()
                    and sha256_file(cudart_zip, cancel_event=cancel_event, cancel_message="任务已取消")
                    == spec.cudart_sha256.lower()
                )
                if not cudart_cached:
                    _download_verified_zip(
                        client,
                        spec.cudart_url,
                        cudart_zip,
                        spec.cudart_sha256,
                        label="CUDA 运行库 (cudart)",
                        offline_hint=offline_runtime_hint,
                        cancel_event=cancel_event,
                        on_status=on_status,
                    )
                _extract_zip_flat_or_safe(cudart_zip, stage_extract)

        exe = _server_exe_in_dir(stage_extract)
        if exe is None:
            raise AppError("RUNTIME_INVALID", "解压后的运行库缺少 llama-server 可执行文件。")

        if on_status is not None:
            on_status(f"正在自检本地 {backend_label} 推理运行库...")
        discrete_devs = verify_llama_runtime_devices(
            stage_extract,
            snapshot,
            backend=spec.backend,
        )
        devices = [
            f"{d['name']}: {d['description']} ({d['total_mb']} MiB, {d['free_mb']} MiB free)"
            for d in discrete_devs
        ]

        write_json_atomic(
            stage_extract / "install-meta.json",
            {
                "version": spec.version,
                "tag": spec.tag,
                "backend": spec.backend,
                "cudart_installed": spec.backend == "cuda",
                "cudart_sha256": spec.cudart_sha256 if spec.backend == "cuda" else "",
                "installed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "devices": devices,
            },
        )

        runtime_dir.parent.mkdir(parents=True, exist_ok=True)
        if runtime_dir.exists():
            backup_dir = runtime_dir.parent / f".old-llama-cpp-{int(time.time() * 1000)}"
            replace_atomically(runtime_dir, backup_dir)
        try:
            replace_atomically(stage_extract, runtime_dir)
        except BaseException:
            if backup_dir is not None and backup_dir.exists() and not runtime_dir.exists():
                replace_atomically(backup_dir, runtime_dir)
            raise
        if backup_dir is not None and backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)
        try:
            core_zip.unlink(missing_ok=True)
            if cudart_zip is not None:
                cudart_zip.unlink(missing_ok=True)
            if download_dir.is_dir() and not any(download_dir.iterdir()):
                download_dir.rmdir()
        except OSError as exc:
            logger.debug("Post-install runtime archive cleanup skipped: %s", exc)
        if probe_devices_out is not None:
            probe_devices_out.extend(discrete_devs)
        return runtime_dir
    finally:
        if proc_lock_acquired and proc_lock is not None:
            try:
                proc_lock.release()
            except OSError:
                pass
        shutil.rmtree(stage_root, ignore_errors=True)
        with _RUNTIME_LOCK:
            _RUNTIME_INSTALLING = False
            _RUNTIME_LOCK.notify_all()


def start_llama_runtime_prefetch(
    paths: WorkspacePaths,
    snapshot: ConfigSnapshot,
    event_bus: EventBus | None = None,
) -> None:
    """Trigger non-blocking background download of the shared CUDA/Vulkan runtime if missing."""
    global _PREFETCH_THREAD
    if not snapshot.get("LLAMACPP_AUTO_DOWNLOAD", True):
        return
    fast_spec, _ = select_runtime_spec(snapshot, paths, probe_hardware=False)
    fast_ready, _ = check_llama_runtime_ready(paths, snapshot, backend=fast_spec.backend)
    if fast_ready:
        return

    with _PREFETCH_LOCK:
        if _PREFETCH_THREAD is not None and _PREFETCH_THREAD.is_alive():
            return

        def _worker() -> None:
            backend_label = fast_spec.display_name
            try:
                spec, detected_gpus = select_runtime_spec(snapshot, paths, probe_hardware=True)
                ready, _ = check_llama_runtime_ready(paths, snapshot, backend=spec.backend)
                if ready:
                    return
                min_vram = int(snapshot.get("GPU_MIN_PHYSICAL_VRAM_MB", DEFAULT_MIN_PHYSICAL_VRAM_MB))
                inv = build_gpu_inventory(snapshot, min_physical_vram_mb=min_vram, gpus=detected_gpus)
                if inv.primary is None:
                    logger.info("Background llama-cpp runtime prefetch skipped: no qualifying GPU detected")
                    return
                backend_label = spec.display_name

                def _report(msg: str) -> None:
                    if event_bus is not None:
                        event_bus.publish(AppEvent(kind="log", message=msg, level="info"))

                ensure_llama_runtime(paths, snapshot, on_status=_report)
                if event_bus is not None:
                    event_bus.publish(
                        AppEvent(
                            kind="log",
                            message=(
                                f"本地 {backend_label} 推理运行库已准备就绪，可添加任务"
                                "（语音识别与翻译模型将在首次使用时自动下载）。"
                            ),
                            level="info",
                        )
                    )
            except Exception as exc:
                logger.info("Background llama-cpp runtime prefetch deferred: %s", exc)
                if event_bus is not None:
                    if isinstance(exc, AppError):
                        detail = redact_sensitive_text(exc.user_message)
                        msg = f"后台准备本地 {backend_label} 推理运行库未完成：{detail}"
                    else:
                        msg, _ = format_network_error(exc, action=f"后台准备本地 {backend_label} 推理运行库")
                    event_bus.publish(AppEvent(kind="log", message=msg, level="warn"))

        _PREFETCH_THREAD = threading.Thread(
            target=_worker,
            name="llama-runtime-prefetch",
            daemon=True,
        )
        _PREFETCH_THREAD.start()
