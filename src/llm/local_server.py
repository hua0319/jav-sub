"""Managed local `llama-server` lifecycle coordinated with `GpuCoordinator`."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import httpx

from core.errors import AppError, FatalCudaError, JobCancelledError, format_exit_code
from core.gpu import (
    GpuCoordinator,
    GpuDeviceInfo,
    GpuTarget,
    allow_all_vulkan_discrete_devices,
    ggml_device_to_gpu_info,
    require_cuda_gpu,
    terminate_process_tree,
    validate_vulkan_device_identity,
)
from core.hub import resolve_gguf_files
from core.llama_runtime import (
    REQUIRED_BASE_GGML_DLLS,
    REQUIRED_CUDA_BACKEND_DLL,
    REQUIRED_VULKAN_DLL,
    ensure_llama_runtime,
    probe_ggml_discrete_gpus,
    runtime_spec_for_backend,
)
from core.paths import WorkspacePaths, no_window_kwargs as _no_window_kwargs
from core.settings import ConfigSnapshot
from llm.vram import LlamaVramPlan, plan_llama_vram

_MAX_SERVER_LOG_BYTES = 10 * 1024 * 1024


def _pick_ephemeral_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _is_vulkan_server(server_exe: Path) -> bool:
    """Return True if `server_exe` runs against the managed/local Vulkan backend."""
    rt_dir = server_exe.parent
    meta_file = rt_dir / "install-meta.json"
    if meta_file.is_file():
        try:
            loaded = json.loads(meta_file.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                meta_backend = str(loaded.get("backend") or "").strip().lower()
                if meta_backend == "vulkan":
                    return True
                if meta_backend == "cuda":
                    return False
        except (OSError, ValueError):
            pass
    return (rt_dir / REQUIRED_VULKAN_DLL).is_file() and not (
        rt_dir / REQUIRED_CUDA_BACKEND_DLL
    ).is_file()


def _has_ggml_shared_libs(runtime_dir: Path) -> bool:
    if os.name == "nt":
        return all((runtime_dir / dll).is_file() for dll in REQUIRED_BASE_GGML_DLLS)
    return any((runtime_dir / name).is_file() for name in ("libllama.so", "libllama.dylib"))


def _resolve_live_vulkan_gpu(
    server_exe: Path,
    snapshot: ConfigSnapshot,
    *,
    gpu_index: int = 0,
    gpu_target: GpuTarget | None = None,
) -> GpuDeviceInfo:
    """Resolve the active discrete Vulkan GPU via live ggml probe so server and VRAM planner share one device."""
    rt_dir = server_exe.parent
    if not _has_ggml_shared_libs(rt_dir):
        raise AppError(
            "LLAMACPP_MISSING",
            f"本地 Vulkan 推理运行库缺少必要的 ggml 共享库（{rt_dir}），无法完成独立显卡验证（已禁用 CPU 回退），请重新准备运行库。",
        )
    allow_non_amd = allow_all_vulkan_discrete_devices(snapshot)
    discrete_devs, _primary_dev = probe_ggml_discrete_gpus(
        rt_dir,
        backend="vulkan",
        allow_non_amd_vulkan=allow_non_amd,
    )
    if not discrete_devs:
        raise FatalCudaError(
            "未检测到可用的 Vulkan 独立显卡（已禁用核显与 CPU 回退），请检查显卡与驱动。"
        )
    req_name = str(gpu_target.runtime_name).strip() if gpu_target is not None else ""
    chosen: dict[str, Any] | None = None
    chosen_idx = 0
    if req_name:
        wanted = req_name.upper()
        for pos, cand in enumerate(discrete_devs):
            if str(cand.get("name") or "").upper() == wanted:
                chosen = cand
                chosen_idx = pos
                break
        if chosen is None:
            avail = ", ".join(str(c.get("name") or "") for c in discrete_devs)
            raise FatalCudaError(
                f"请求的 Vulkan 独立显卡 {req_name} 不可用（可用设备：{avail}，已禁用设备回退）。"
            )
    else:
        idx = int(gpu_target.device_index) if gpu_target is not None else int(gpu_index)
        if idx < 0 or idx >= len(discrete_devs):
            raise FatalCudaError(
                f"请求的 Vulkan 独立显卡编号 {idx} 超出可用数量（共 {len(discrete_devs)} 张）。"
            )
        chosen = discrete_devs[idx]
        chosen_idx = idx
    if gpu_target is not None and (gpu_target.name or gpu_target.total_mb > 0):
        validate_vulkan_device_identity(
            chosen,
            expected_name=gpu_target.name,
            expected_total_mb=gpu_target.total_mb,
        )
    return ggml_device_to_gpu_info(chosen, index=chosen_idx)


@dataclass(frozen=True)
class LocalServerEndpoint:
    base_url: str
    model_path: Path
    plan: LlamaVramPlan


class LlamaServerManager:
    """Starts, retires, and stops the managed local CUDA/Vulkan `llama-server` per translation job."""

    def __init__(
        self,
        paths: WorkspacePaths,
        gpu: GpuCoordinator,
        *,
        gpu_index: int = 0,
        gpu_target: GpuTarget | None = None,
    ) -> None:
        self.paths = paths
        self.gpu = gpu
        self.gpu_target = gpu_target
        self.gpu_index = (
            max(0, int(gpu_target.probe_index)) if gpu_target is not None else max(0, int(gpu_index))
        )
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self.gpu.register_evict_hook("llm", self.shutdown)

    def mark_retiring_after_cancel(self) -> None:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                self.gpu.set_llm_draining(True)

    def shutdown(self) -> bool:
        with self._lock:
            proc = self._proc
            self._proc = None
        if proc is None or proc.poll() is not None:
            self.gpu.set_llm_draining(False)
            return True

        stopped = terminate_process_tree(proc, timeout_s=6.0)
        if not stopped and proc.poll() is None:
            self.gpu.record_stuck_process("llm", proc)
            return False
        self.gpu.set_llm_draining(False)
        return True

    def ensure_running(
        self,
        snapshot: ConfigSnapshot,
        *,
        cancel_event: threading.Event | None = None,
        on_status: Callable[[str], None] | None = None,
    ) -> LocalServerEndpoint:
        """Resolve runtime & GGUF weights and start a healthy local `llama-server` endpoint."""
        explicit_srv = snapshot.raw("LLAMACPP_SERVER_PATH", "").strip()
        runtime_dir = ensure_llama_runtime(
            self.paths,
            snapshot,
            require_ggml_dlls=not bool(explicit_srv),
            cancel_event=cancel_event,
            on_status=on_status,
        )
        server_name = "llama-server.exe" if os.name == "nt" else "llama-server"
        if explicit_srv:
            cand = Path(explicit_srv).expanduser()
            if not cand.is_absolute():
                cand = self.paths.root / cand
            server_exe = (cand / server_name if cand.is_dir() else cand).resolve()
        else:
            server_exe = (runtime_dir / server_name).resolve()
        if not server_exe.is_file():
            raise AppError("LLAMACPP_MISSING", f"未找到 llama-server 可执行文件：{server_exe}")

        (model_path,) = resolve_gguf_files(
            self.paths,
            snapshot,
            str(snapshot.get("LOCAL_TRANSLATION_MODEL_REPO")),
            (str(snapshot.get("LOCAL_TRANSLATION_MODEL_FILE")),),
            (snapshot.raw("LOCAL_TRANSLATION_GGUF_PATH"),),
            file_labels=("本地翻译模型",),
            cancel_event=cancel_event,
            on_status=on_status,
        )

        is_vulkan = _is_vulkan_server(server_exe)

        if not self.shutdown():
            raise AppError(
                "GPU_CLEANUP_PENDING",
                "旧的本地翻译服务尚未退出，请点击顶部「重试清理」后再试。",
            )

        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("任务已取消")

        live_vk_gpu: GpuDeviceInfo | None = None
        if is_vulkan:
            eff_vk_target = self.gpu_target
            eff_vk_index = self.gpu_index
            if self.gpu_target is not None:
                live_sys_gpu = require_cuda_gpu(
                    gpu_index=self.gpu_index,
                    gpu_target=self.gpu_target,
                    min_physical_vram_mb=0,
                    snapshot=snapshot,
                )
                eff_vk_index = int(live_sys_gpu.index)
                shifted = eff_vk_index != int(self.gpu_target.device_index)
                eff_vk_target = GpuTarget(
                    backend=self.gpu_target.backend,
                    probe_index=self.gpu_target.probe_index,
                    device_index=eff_vk_index,
                    runtime_name=(
                        str(live_sys_gpu.runtime_name).strip()
                        or ("" if shifted else self.gpu_target.runtime_name)
                    ),
                    name=self.gpu_target.name or str(live_sys_gpu.name),
                    total_mb=self.gpu_target.total_mb or int(live_sys_gpu.total_mb),
                    vendor=self.gpu_target.vendor or str(live_sys_gpu.vendor),
                    device_id=self.gpu_target.device_id or str(live_sys_gpu.device_id),
                    lock_id=self.gpu_target.lock_id,
                )
            live_vk_gpu = _resolve_live_vulkan_gpu(
                server_exe,
                snapshot,
                gpu_index=eff_vk_index,
                gpu_target=eff_vk_target,
            )
        plan = plan_llama_vram(
            model_path,
            snapshot,
            device=live_vk_gpu if (live_vk_gpu is not None and live_vk_gpu.total_mb > 0) else None,
            gpu_index=self.gpu_index,
            gpu_target=self.gpu_target,
        )
        spec = runtime_spec_for_backend("vulkan" if is_vulkan else "cuda")
        port = _pick_ephemeral_port()
        ngl = int(snapshot.get("LOCAL_TRANSLATION_N_GPU_LAYERS", 999))

        cmd = [
            str(server_exe),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "-m",
            str(model_path),
            "-ngl",
            str(ngl),
            "-c",
            str(plan.total_ctx),
            "-np",
            str(plan.parallel),
            "-ctk",
            "q8_0",
            "-ctv",
            "q8_0",
            "--kv-unified",
            "--no-webui",
        ]
        if spec.server_args:
            cmd.extend(spec.server_args)
        if live_vk_gpu is not None and live_vk_gpu.runtime_name:
            cmd.extend(["-dev", live_vk_gpu.runtime_name])
        elif not is_vulkan:
            # Always bind the exact chosen CUDA GPU (even index 0) so multi-GPU hosts never layer-split onto another card.
            if "-sm" not in cmd:
                cmd.extend(["-sm", "none"])
            cuda_dev = (
                plan.runtime_name
                or (self.gpu_target.runtime_name if self.gpu_target is not None else "")
                or f"CUDA{plan.gpu_index}"
            )
            cmd.extend(["-dev", cuda_dev])

        env = dict(os.environ)
        env["LLAMA_ARG_FIT"] = "off"
        env["PATH"] = str(server_exe.parent) + os.pathsep + env.get("PATH", "")
        if not is_vulkan:
            env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

        if on_status is not None:
            on_status("正在加载本地翻译模型，请稍候...")

        self.paths.logs_dir.mkdir(parents=True, exist_ok=True)
        log_name = (
            f"llamacpp_server_gpu{self.gpu_index}.log"
            if self.gpu_index > 0
            else "llamacpp_server.log"
        )
        log_path = self.paths.logs_dir / log_name
        log_mode = "a"
        try:
            if log_path.is_file() and log_path.stat().st_size > _MAX_SERVER_LOG_BYTES:
                log_mode = "w"
        except OSError:
            pass
        log_fh = log_path.open(log_mode, encoding="utf-8")
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=log_fh,
                stderr=log_fh,
                text=True,
                encoding="utf-8",
                env=env,
                **_no_window_kwargs(),
            )
        finally:
            log_fh.close()

        with self._lock:
            self._proc = proc

        base_url = f"http://127.0.0.1:{port}"
        startup_timeout = float(snapshot.get("LOCAL_TRANSLATION_STARTUP_TIMEOUT_S", 300.0))
        deadline = time.monotonic() + startup_timeout

        try:
            with httpx.Client(timeout=2.0, trust_env=False) as client:
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        raise JobCancelledError("任务已取消")
                    rc = proc.poll()
                    if rc is not None:
                        if (rc & 0xFFFFFFFF) in (0xC0000135, 0xC000007B):
                            raise AppError(
                                "LLAMACPP_MISSING",
                                f"本地翻译引擎缺少运行库或 DLL 不兼容（退出码 {format_exit_code(rc)}），请检查运行库完整性、显卡驱动与 VC++ 运行库，详见 logs/{log_name}。",
                            )
                        raise FatalCudaError(
                            f"本地翻译引擎启动失败（退出码 {format_exit_code(rc)}），请检查显存占用与 logs/{log_name}。"
                        )
                    if time.monotonic() >= deadline:
                        raise AppError(
                            "LLAMACPP_STARTUP_TIMEOUT",
                            f"本地翻译引擎加载超时（>{startup_timeout:.0f}s）。",
                        )
                    try:
                        resp = client.get(f"{base_url}/health")
                        if resp.status_code == 200:
                            break
                    except httpx.HTTPError:
                        pass
                    time.sleep(0.25)
        except BaseException:
            self.shutdown()
            raise

        endpoint = LocalServerEndpoint(
            base_url=base_url,
            model_path=model_path,
            plan=plan,
        )
        with self._lock:
            if self._proc is None:
                self._proc = proc
            self.gpu.set_llm_draining(False)
        if on_status is not None:
            on_status(f"本地翻译服务已就绪（{plan.parallel} 并发槽位）")
        return endpoint
