"""Resident GPU (CUDA / Vulkan) MOSS ASR worker subprocess and parent IPC client."""

from __future__ import annotations

import contextlib
import io
import json
import logging
import os
import queue
import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

from asr.cache import AsrChunkCache, compute_asr_signature
from asr.chunking import AudioChunkSpec
from asr.moss_ggml_engine import (
    DEFAULT_ASR_MAX_MANUAL_PARALLEL,
    DEFAULT_BASE_N_CTX,
    AsrConcurrencyPlan,
    compute_moss_pool_ctx,
    estimate_moss_vram_mib,
    plan_asr_concurrency,
)
from asr.moss_spec import (
    DEFAULT_MOSS_DECODE_TOKENS_PER_SECOND,
    build_moss_prompt,
    compute_moss_max_new_tokens,
)
from asr.recovery import (
    ChunkResult,
    evaluate_decode,
    transcribe_audio_with_bisect,
)
from asr.service import (
    ChunkDegradedTracker,
    apply_seam_repairs,
    chunks_to_global_map,
    cleanup_seam_wavs,
    flatten_global_segments,
    hydrate_cached_chunks,
    prepare_suspect_seams,
    resolve_gpu_binding,
)
from core.errors import (
    AppError,
    FatalCudaError,
    JobCancelledError,
    format_exit_code,
    is_fatal_cuda_error,
    is_fatal_ntstatus_exit_code,
    is_oom_error_text,
)
from core.gpu import (
    DEFAULT_MIN_PHYSICAL_VRAM_MB,
    GpuCoordinator,
    GpuTarget,
    SlotFileLockGuard,
    allow_all_vulkan_discrete_devices,
    require_cuda_gpu,
    terminate_process_tree,
)
from core.llama_runtime import ensure_llama_runtime
from core.model_updater import ensure_asr_model_pair, inspect_local_asr_pair
from core.paths import WorkspacePaths, no_window_kwargs as _no_window_kwargs
from core.settings import ConfigSnapshot

logger = logging.getLogger(__name__)

_BATCH_EMPTY_RECHECK_MAX_CHUNKS = 6

__all__ = [
    "AsrWorkerManager",
    "run_device_probe_cli",
    "run_trial_load_cli",
    "run_worker_stdio_loop",
]


class AsrWorkerManager:
    """Manages a single warm `asr.worker` child process coordinated by `GpuCoordinator`."""

    def __init__(
        self,
        paths: WorkspacePaths,
        gpu: GpuCoordinator,
        *,
        gpu_index: int = 0,
        gpu_target: GpuTarget | None = None,
        slot_lock: SlotFileLockGuard | None = None,
        has_peers_fn: Callable[[], bool] | None = None,
        idle_poll_interval_s: float = 0.5,
    ) -> None:
        self.paths = paths
        self.gpu = gpu
        self.gpu_target = gpu_target
        self.gpu_index = (
            max(0, int(gpu_target.probe_index)) if gpu_target is not None else max(0, int(gpu_index))
        )
        self._slot_lock = slot_lock
        self._has_peers_fn = has_peers_fn
        self._idle_poll_interval_s = max(0.05, float(idle_poll_interval_s))
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._loaded_base_key: tuple[Any, ...] | None = None
        self._loaded_parallel: int = 1
        self._loaded_ctx: int = DEFAULT_BASE_N_CTX
        self._loaded_unified: bool = False
        self._loaded_auto: bool = False
        self._loaded_cold_single: bool = False
        self._worker_log_path: Path | None = None
        self._idle_timer: threading.Timer | None = None
        self._busy = False
        self.gpu.register_evict_hook("asr", self.shutdown)

    @contextlib.contextmanager
    def _busy_guard(self):
        with self._lock:
            self._busy = True
            self._cancel_idle_timer_unlocked()
        try:
            yield
        finally:
            with self._lock:
                self._busy = False

    def _detach_proc_unlocked(self) -> subprocess.Popen[str] | None:
        self._cancel_idle_timer_unlocked()
        proc = self._proc
        self._proc = None
        self._loaded_base_key = None
        self._loaded_parallel = 1
        self._loaded_ctx = DEFAULT_BASE_N_CTX
        self._loaded_unified = False
        self._loaded_auto = False
        self._loaded_cold_single = False
        return proc

    def _clear_slot_residency_if_empty(self) -> None:
        if self._slot_lock is None:
            return
        with self._lock:
            still_empty = self._proc is None
        if still_empty:
            self._slot_lock.mark_asr_resident(False)

    def _terminate_detached_proc(
        self,
        proc: subprocess.Popen[str] | None,
        *,
        force: bool = False,
    ) -> bool:
        if proc is None:
            self._clear_slot_residency_if_empty()
            return True

        def _close_pipes(*, close_stdout: bool = True) -> None:
            pipes = (getattr(proc, "stdin", None), getattr(proc, "stdout", None)) if close_stdout else (getattr(proc, "stdin", None),)
            for pipe in pipes:
                if pipe is not None and not getattr(pipe, "closed", False):
                    try:
                        pipe.close()
                    except Exception:
                        pass

        if proc.poll() is not None:
            _close_pipes()
            self._clear_slot_residency_if_empty()
            return True
        if not force:
            try:
                if proc.stdin and not proc.stdin.closed:
                    proc.stdin.write(json.dumps({"op": "shutdown"}) + "\n")
                    proc.stdin.flush()
                    proc.stdin.close()
                proc.wait(timeout=4.0)
                _close_pipes()
                self._clear_slot_residency_if_empty()
                return True
            except Exception:
                pass
        else:
            _close_pipes(close_stdout=False)
        stopped = terminate_process_tree(proc, timeout_s=5.0)
        if not stopped and proc.poll() is None:
            # Child is still alive and another thread may hold stdout's BufferedReader lock in readline();
            # skip closing stdout so cancellation/cleanup never deadlocks.
            _close_pipes(close_stdout=False)
            self.gpu.record_stuck_process("asr", proc)
            return False
        _close_pipes()
        self._clear_slot_residency_if_empty()
        return True

    def shutdown(self, *, force: bool = False) -> bool:
        with self._lock:
            proc = self._detach_proc_unlocked()
        return self._terminate_detached_proc(proc, force=force)

    def _ensure_worker_stopped(self, *, force: bool = False) -> None:
        if not self.shutdown(force=force) or self.gpu.status_snapshot().get("stuck"):
            raise AppError(
                "GPU_CLEANUP_PENDING",
                "旧的语音识别进程尚未退出，请点击顶部「重试清理」后再试。",
            )

    def _cancel_idle_timer_unlocked(self) -> None:
        if self._idle_timer is not None:
            self._idle_timer.cancel()
            self._idle_timer = None

    def _schedule_idle_tick_unlocked(self, deadline: float, *, force_poll: bool = False) -> None:
        if force_poll:
            delay = self._idle_poll_interval_s
        else:
            remaining = max(0.0, deadline - time.monotonic())
            delay = (
                min(self._idle_poll_interval_s, remaining)
                if self._has_peers_fn is not None
                else remaining
            )
            delay = max(0.01, delay)
        timer = threading.Timer(delay, self._on_idle_tick, args=(deadline,))
        timer.daemon = True
        timer.start()
        self._idle_timer = timer

    def _reap_dead_proc_or_schedule(
        self,
        deadline: float,
        *,
        clear_timer: bool = False,
        schedule: bool = False,
        force_poll: bool = False,
    ) -> bool:
        """Reap an exited idle child process (releasing its slot lock) or optionally schedule the next tick.

        Returns True iff a live child process remains attached.
        """
        dead_proc: subprocess.Popen[str] | None = None
        with self._lock:
            if clear_timer:
                self._idle_timer = None
            if self._proc is None:
                return False
            if self._proc.poll() is not None:
                dead_proc = self._proc
                self._proc = None
                self._loaded_base_key = None
                self._loaded_parallel = 1
                self._loaded_ctx = DEFAULT_BASE_N_CTX
                self._loaded_unified = False
                self._loaded_auto = False
                self._loaded_cold_single = False
            elif schedule and self._idle_timer is None:
                self._schedule_idle_tick_unlocked(deadline, force_poll=force_poll)
                return True
            else:
                return True
        for pipe in (getattr(dead_proc, "stdin", None), getattr(dead_proc, "stdout", None)):
            if pipe is not None and not getattr(pipe, "closed", False):
                try:
                    pipe.close()
                except Exception:
                    pass
        with self._lock:
            still_empty = self._proc is None
        if still_empty and self._slot_lock is not None:
            self._slot_lock.mark_asr_resident(False)
        return False

    def _on_idle_tick(self, deadline: float) -> None:
        if not self._reap_dead_proc_or_schedule(deadline, clear_timer=True, schedule=False):
            return
        with self._lock:
            is_busy = self._busy
        if is_busy or (self._slot_lock is not None and self._slot_lock.is_job_held()):
            # Job still holds GPU (e.g. active ASR or online API translation after ASR): preserve original deadline
            # and keep polling at normal interval so idle shutdown never gets dropped or races an active job.
            self._reap_dead_proc_or_schedule(deadline, schedule=True, force_poll=True)
            return
        peer_present = False
        if self._has_peers_fn is not None:
            try:
                peer_present = bool(self._has_peers_fn())
            except Exception:
                peer_present = False
        if peer_present or time.monotonic() >= deadline:
            with self._lock:
                if self._busy or (self._slot_lock is not None and self._slot_lock.is_job_held()):
                    if self._proc is not None and self._idle_timer is None:
                        self._schedule_idle_tick_unlocked(deadline, force_poll=True)
                    return
                proc = self._detach_proc_unlocked()
            if proc is None:
                return
            if peer_present:
                logger.info("Evicting idle ASR worker to yield GPU to another workspace instance.")
            self._terminate_detached_proc(proc, force=False)
            return
        self._reap_dead_proc_or_schedule(deadline, schedule=True, force_poll=False)

    def _schedule_idle_shutdown(self, max_idle_s: float) -> None:
        if max_idle_s <= 0:
            self.shutdown()
            return
        if self._has_peers_fn is not None:
            try:
                if self._has_peers_fn():
                    self.shutdown()
                    return
            except Exception:
                pass
        with self._lock:
            self._cancel_idle_timer_unlocked()
            if self._proc is None:
                return
            deadline = time.monotonic() + float(max_idle_s)
            self._schedule_idle_tick_unlocked(deadline)

    def _spawn_worker_command(self) -> list[str]:
        return [sys.executable, "-m", "asr.worker"]

    def _try_reuse_warm_worker(
        self,
        base_key: tuple[Any, ...],
        *,
        raw_parallel: Any,
        uncached_count: int,
    ) -> tuple[subprocess.Popen[str], AsrConcurrencyPlan] | None:
        with self._lock:
            if (
                self._proc is None
                or self._proc.poll() is not None
                or self._loaded_base_key != base_key
            ):
                return None

            is_manual = isinstance(raw_parallel, int) and not isinstance(raw_parallel, bool)
            if is_manual:
                req_k = max(1, min(DEFAULT_ASR_MAX_MANUAL_PARALLEL, int(raw_parallel)))
                req_ctx = compute_moss_pool_ctx(req_k)
                req_unified = req_k > 1
                if (
                    self._loaded_parallel != req_k
                    or self._loaded_ctx != req_ctx
                    or self._loaded_unified != req_unified
                ):
                    return None
            else:
                if uncached_count > 1 and (not self._loaded_auto or self._loaded_cold_single):
                    return None

            self._cancel_idle_timer_unlocked()
            plan = AsrConcurrencyPlan(
                parallel=self._loaded_parallel,
                n_ctx=self._loaded_ctx,
                kv_unified=self._loaded_unified,
                estimated_vram_mib=estimate_moss_vram_mib(self._loaded_parallel, self._loaded_ctx),
                auto=self._loaded_auto,
            )
            return (self._proc, plan)

    def _ensure_worker_loaded(
        self,
        runtime_dir: Path,
        model_path: Path,
        mmproj_path: Path,
        *,
        model_sha256: str = "",
        mmproj_sha256: str = "",
        gpu_index: int = 0,
        gpu_device_name: str = "",
        expected_gpu_name: str = "",
        expected_gpu_total_mb: int = 0,
        backend: str = "",
        allow_non_amd_vulkan: bool = False,
        n_seq_max: int = 1,
        n_ctx: int = DEFAULT_BASE_N_CTX,
        kv_unified: bool = False,
        auto_fallback_parallel: bool = False,
        cold_single: bool = False,
        cancel_event: threading.Event | None,
        on_status: Callable[[str], None] | None = None,
    ) -> subprocess.Popen[str]:
        req_seq_max = max(1, int(n_seq_max))
        req_ctx = int(n_ctx)
        req_unified = bool(kv_unified) if req_seq_max > 1 else False
        req_auto = bool(auto_fallback_parallel)
        eff_backend = str(backend or "").strip().lower()
        eff_dev_name = str(gpu_device_name or "").strip()
        eff_exp_name = str(expected_gpu_name or "").strip()
        eff_exp_vram = max(0, int(expected_gpu_total_mb or 0))
        base_key = (
            str(runtime_dir),
            str(model_path),
            str(mmproj_path),
            str(model_sha256 or "").lower(),
            str(mmproj_sha256 or "").lower(),
            int(gpu_index),
            eff_dev_name,
            eff_exp_name,
            eff_exp_vram,
            eff_backend,
            bool(allow_non_amd_vulkan),
        )
        with self._lock:
            self._cancel_idle_timer_unlocked()
            if (
                self._proc is not None
                and self._proc.poll() is None
                and self._loaded_base_key == base_key
            ):
                exact_match = (
                    self._loaded_parallel == req_seq_max
                    and self._loaded_ctx == req_ctx
                    and self._loaded_unified == req_unified
                )
                auto_match = (
                    req_auto
                    and self._loaded_auto
                    and not self._loaded_cold_single
                    and not cold_single
                )
                if exact_match or auto_match:
                    return self._proc

        self._ensure_worker_stopped()

        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("任务已取消")

        if on_status is not None:
            on_status("正在加载语音识别模型，请稍候...")

        self.paths.logs_dir.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        src_dir = str((self.paths.root / "src").resolve())
        env["PYTHONPATH"] = src_dir + os.pathsep + env.get("PYTHONPATH", "")
        env["PYTHONIOENCODING"] = "utf-8"
        if eff_backend != "vulkan":
            env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

        log_suffix = f"-gpu{self.gpu_index}" if self.gpu_index > 0 else ""
        log_path = self.paths.logs_dir / f"asr-worker{log_suffix}-{int(time.time())}.log"
        log_handle = log_path.open("a", encoding="utf-8")
        try:
            proc = subprocess.Popen(
                self._spawn_worker_command(),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=log_handle,
                text=True,
                encoding="utf-8",
                bufsize=1,
                env=env,
                **_no_window_kwargs(),
            )
        finally:
            log_handle.close()

        with self._lock:
            self._proc = proc
            self._worker_log_path = log_path
            self._loaded_base_key = None
            self._loaded_parallel = 1
            self._loaded_ctx = DEFAULT_BASE_N_CTX
            self._loaded_unified = False
            self._loaded_auto = False
            self._loaded_cold_single = False
        if self._slot_lock is not None:
            self._slot_lock.mark_asr_resident(True)

        resp = self._send_command(
            proc,
            {
                "op": "load",
                "runtime_dir": str(runtime_dir),
                "model_path": str(model_path),
                "mmproj_path": str(mmproj_path),
                "gpu_index": int(gpu_index),
                "gpu_device_name": eff_dev_name,
                "expected_gpu_name": eff_exp_name,
                "expected_gpu_total_mb": eff_exp_vram,
                "backend": eff_backend,
                "allow_non_amd_vulkan": bool(allow_non_amd_vulkan),
                "n_seq_max": req_seq_max,
                "n_ctx": req_ctx,
                "kv_unified": req_unified,
                "auto_fallback_parallel": req_auto,
            },
            timeout_s=180.0,
            cancel_event=cancel_event,
        )
        if not resp.get("ok"):
            self.shutdown(force=True)
            err = str(resp.get("error") or "ASR worker 模型加载失败")
            if is_oom_error_text(err):
                raise AppError("OUT_OF_MEMORY", err)
            if resp.get("fatal_cuda") or is_fatal_cuda_error(RuntimeError(err)):
                raise FatalCudaError(err)
            raise AppError("ASR_LOAD_FAILED", err)

        actual_parallel = max(1, int(resp.get("n_seq_max") or req_seq_max))
        actual_ctx = int(resp.get("n_ctx") or req_ctx)
        actual_unified = bool(
            resp.get("kv_unified") if "kv_unified" in resp else (actual_parallel > 1 and req_unified)
        )
        with self._lock:
            self._loaded_base_key = base_key
            self._loaded_parallel = actual_parallel
            self._loaded_ctx = actual_ctx
            self._loaded_unified = actual_unified
            self._loaded_auto = req_auto
            self._loaded_cold_single = bool(cold_single)
        if on_status is not None:
            if actual_parallel > 1:
                on_status(f"语音识别引擎已就绪（{actual_parallel} 路并发）")
            else:
                on_status("语音识别引擎已就绪")
        return proc

    def _current_worker_log_offset(self) -> int:
        with self._lock:
            log_path = self._worker_log_path
        if log_path is None:
            return 0
        try:
            return max(0, int(log_path.stat().st_size))
        except OSError:
            return 0

    def _build_worker_crash_error(
        self,
        proc: subprocess.Popen[str],
        exit_code: int | None = None,
        *,
        log_offset: int = 0,
    ) -> AppError:
        code = exit_code if exit_code is not None else proc.poll()
        if code is None:
            try:
                code = proc.wait(timeout=1.0)
            except Exception:
                code = proc.poll()
        with self._lock:
            log_path = self._worker_log_path
        tail_lower = ""
        if log_path is not None and log_path.is_file():
            try:
                with log_path.open("rb") as fh:
                    fh.seek(0, os.SEEK_END)
                    size = fh.tell()
                    eff_offset = int(log_offset) if 0 <= int(log_offset) <= size else 0
                    start = max(eff_offset, size - 4096)
                    if start < size:
                        fh.seek(start)
                        tail_lower = fh.read(size - start).decode("utf-8", errors="replace").lower()
            except OSError:
                tail_lower = ""
        if (
            "provided ptx was compiled with an unsupported toolchain" in tail_lower
            or "driver version is insufficient" in tail_lower
        ):
            return FatalCudaError(
                "NVIDIA 显卡驱动版本过旧，不支持当前 CUDA 13 推理运行库。"
                "请更新至最新官方 NVIDIA 驱动并重启电脑（或在 config/config.json 中将 GPU_BACKEND 设为 vulkan）。"
            )
        if not is_fatal_ntstatus_exit_code(code) and (
            "out of memory" in tail_lower
            or "outofdevicememory" in tail_lower
            or "out_of_device_memory" in tail_lower
        ):
            return AppError(
                "OUT_OF_MEMORY",
                "显卡显存不足，请关闭其他占用显存的程序后重试（需 ≥ 8 GB 显存）。",
            )
        if code is None:
            return FatalCudaError(
                "ASR GPU 子进程通信意外中断（暂未获取退出码），请查看 logs/asr-worker-*.log。"
            )
        code_str = format_exit_code(code)
        return FatalCudaError(
            f"ASR GPU 子进程异常中断（退出状态：{code_str}），请查看 logs/asr-worker-*.log。"
        )

    def _send_command(
        self,
        proc: subprocess.Popen[str],
        payload: dict[str, Any],
        *,
        timeout_s: float,
        cancel_event: threading.Event | None,
    ) -> dict[str, Any]:
        result_box: dict[str, Any] = {}
        err_box: list[BaseException] = []
        log_offset = self._current_worker_log_offset()

        def _io() -> None:
            try:
                assert proc.stdin is not None and proc.stdout is not None
                proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
                proc.stdin.flush()
                line = proc.stdout.readline()
                if not line:
                    raise self._build_worker_crash_error(proc, log_offset=log_offset)
                try:
                    parsed = json.loads(line)
                except json.JSONDecodeError as exc:
                    snippet = line.strip()[:160]
                    raise FatalCudaError(
                        f"ASR GPU 子进程协议输出损坏（非 JSON）：{snippet!r}"
                    ) from exc
                result_box.update(parsed)
            except BaseException as exc:
                err_box.append(exc)

        worker_thread = threading.Thread(target=_io, daemon=True)
        worker_thread.start()
        deadline = time.monotonic() + max(1.0, float(timeout_s))

        while worker_thread.is_alive():
            if cancel_event is not None and cancel_event.is_set():
                self.shutdown(force=True)
                raise JobCancelledError("任务已取消")
            if time.monotonic() >= deadline:
                self._ensure_worker_stopped(force=True)
                action_label = "模型加载超时" if payload.get("op") == "load" else "单块转写超时"
                return {"ok": False, "timeout": True, "error": f"{action_label} (>{timeout_s:.0f}s)"}
            worker_thread.join(timeout=0.1)

        if err_box:
            self.shutdown(force=True)
            raise err_box[0]
        return result_box

    def _send_batch_command(
        self,
        proc: subprocess.Popen[str],
        payload: dict[str, Any],
        *,
        activity_timeout_s: float,
        cancel_event: threading.Event | None,
        on_chunk_done: Callable[[dict[str, Any]], None],
    ) -> dict[str, Any]:
        line_queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        log_offset = self._current_worker_log_offset()

        def _io() -> None:
            try:
                assert proc.stdin is not None and proc.stdout is not None
                proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
                proc.stdin.flush()
                while True:
                    line = proc.stdout.readline()
                    if not line:
                        line_queue.put(("eof", proc.poll()))
                        return
                    try:
                        msg = json.loads(line)
                    except json.JSONDecodeError as exc:
                        snippet = line.strip()[:160]
                        raise FatalCudaError(
                            f"ASR GPU 子进程批量协议输出损坏（非 JSON）：{snippet!r}"
                        ) from exc
                    line_queue.put(("msg", msg))
                    event = msg.get("event")
                    if event in ("batch_done", "batch_error") or (
                        event is None and "ok" in msg
                    ):
                        return
            except BaseException as exc:
                line_queue.put(("err", exc))

        reader = threading.Thread(target=_io, daemon=True)
        reader.start()
        last_activity = time.monotonic()
        timeout_limit = max(1.0, float(activity_timeout_s))

        while True:
            if cancel_event is not None and cancel_event.is_set():
                self.shutdown(force=True)
                raise JobCancelledError("任务已取消")
            if (time.monotonic() - last_activity) >= timeout_limit:
                self._ensure_worker_stopped(force=True)
                return {
                    "ok": False,
                    "timeout": True,
                    "error": f"批量转写超时无响应 (>{timeout_limit:.0f}s)",
                }
            try:
                kind, value = line_queue.get(timeout=0.1)
            except queue.Empty:
                if not reader.is_alive():
                    crash_err = self._build_worker_crash_error(proc, log_offset=log_offset)
                    self.shutdown(force=True)
                    raise crash_err from None
                continue

            if kind == "err":
                self.shutdown(force=True)
                raise value
            if kind == "eof":
                crash_err = self._build_worker_crash_error(
                    proc,
                    exit_code=value,
                    log_offset=log_offset,
                )
                self.shutdown(force=True)
                raise crash_err

            msg = value
            event = msg.get("event")
            if event == "chunk_progress":
                last_activity = time.monotonic()
                continue
            if event == "chunk_done":
                last_activity = time.monotonic()
                try:
                    on_chunk_done(msg)
                except BaseException:
                    self.shutdown(force=True)
                    raise
                continue
            return msg

    def transcribe_chunks(
        self,
        chunks: list[AudioChunkSpec],
        snapshot: ConfigSnapshot,
        *,
        cancel_event: threading.Event | None = None,
        on_stage: Callable[[str, int, int], None] | None = None,
        on_status: Callable[[str], None] | None = None,
        on_warning: Callable[[str], None] | None = None,
        out_degraded_ranges: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """Transcribe audio chunks on GPU (CUDA / Vulkan) with content-addressed caching."""
        if not chunks:
            return []
        with AsrChunkCache(
            self.paths.asr_cache_dir,
            enabled=bool(snapshot.get("ASR_RESULT_CACHE_ENABLED", True)),
        ) as cache:
            return self._transcribe_chunks_with_cache(
                chunks,
                snapshot,
                cache,
                cancel_event=cancel_event,
                on_stage=on_stage,
                on_status=on_status,
                on_warning=on_warning,
                out_degraded_ranges=out_degraded_ranges,
            )

    def _transcribe_chunks_with_cache(
        self,
        chunks: list[AudioChunkSpec],
        snapshot: ConfigSnapshot,
        cache: AsrChunkCache,
        *,
        cancel_event: threading.Event | None = None,
        on_stage: Callable[[str, int, int], None] | None = None,
        on_status: Callable[[str], None] | None = None,
        on_warning: Callable[[str], None] | None = None,
        out_degraded_ranges: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        # Inspect local active model identity strictly offline before touching GPU or Hub.
        local_pair = inspect_local_asr_pair(self.paths, snapshot, allow_compute_hash=True)
        sig = (
            compute_asr_signature(
                snapshot,
                model_sha256=local_pair.model_sha256,
                mmproj_sha256=local_pair.mmproj_sha256,
            )
            if local_pair is not None
            else ""
        )
        source_lang = snapshot.asr_source_lang
        has_custom_prompt = bool(snapshot.raw("ASR_PROMPT").strip())
        total = len(chunks)

        by_index, uncached = hydrate_cached_chunks(
            chunks,
            cache,
            sig,
            source_lang=source_lang,
            has_custom_prompt=has_custom_prompt,
        )

        pre_seams: list[dict[str, Any]] = []
        if not uncached:
            global_map = chunks_to_global_map(chunks, by_index)
            pre_seams = prepare_suspect_seams(
                chunks,
                global_map,
                cache,
                sig,
                source_lang=source_lang,
                has_custom_prompt=has_custom_prompt,
            )
            if not any(item["cached_segs"] is None for item in pre_seams):
                try:
                    apply_seam_repairs(global_map, pre_seams)
                finally:
                    cleanup_seam_wavs(pre_seams)
                if on_stage is not None:
                    on_stage("asr_transcribing", total, total)
                return flatten_global_segments(chunks, global_map)

        min_vram = int(snapshot.get("GPU_MIN_PHYSICAL_VRAM_MB", DEFAULT_MIN_PHYSICAL_VRAM_MB))
        selected_gpu = require_cuda_gpu(
            gpu_index=self.gpu_index,
            gpu_target=self.gpu_target,
            min_physical_vram_mb=min_vram,
            snapshot=snapshot,
        )
        (
            worker_backend,
            worker_gpu_index,
            worker_gpu_name,
            expected_vk_name,
            expected_vk_vram,
        ) = resolve_gpu_binding(
            selected_gpu,
            gpu_index=self.gpu_index,
            gpu_target=self.gpu_target,
        )

        if on_stage is not None:
            on_stage("asr_loading", 0, 1)

        runtime_dir = ensure_llama_runtime(
            self.paths,
            snapshot,
            require_ggml_dlls=True,
            cancel_event=cancel_event,
            on_status=on_status,
        )
        active_pair = (
            local_pair
            if local_pair is not None
            else ensure_asr_model_pair(
                self.paths,
                snapshot,
                cancel_event=cancel_event,
                on_status=on_status,
            )
        )
        model_path = active_pair.model_path
        mmproj_path = active_pair.mmproj_path
        model_sha256 = active_pair.model_sha256
        mmproj_sha256 = active_pair.mmproj_sha256
        if not sig:
            sig = compute_asr_signature(
                snapshot,
                model_sha256=model_sha256,
                mmproj_sha256=mmproj_sha256,
            )

        prompt = build_moss_prompt(
            snapshot.raw("ASR_PROMPT"),
            snapshot.raw("ASR_HOTWORDS"),
            source_lang=source_lang,
        )
        timeout_s = float(snapshot.get("ASR_TRANSCRIPTION_TIMEOUT_S", 600.0))
        tok_per_s = float(snapshot.get("ASR_DECODE_TOKENS_PER_SECOND", 22.0))
        explicit_cap = snapshot.get("ASR_MAX_NEW_TOKENS")
        rep_pen = float(snapshot.get("ASR_REPETITION_PENALTY", 1.10))
        rec_win = int(snapshot.get("ASR_RECENT_REPEAT_WINDOW", 160))
        rec_min = int(snapshot.get("ASR_RECENT_REPEAT_MIN_COUNT", 5))
        rec_pen = float(snapshot.get("ASR_RECENT_REPEAT_PENALTY", 0.60))

        seams: list[dict[str, Any]] = pre_seams
        global_map: dict[int, list[dict[str, Any]]] = {}

        allow_non_amd_vk = allow_all_vulkan_discrete_devices(snapshot)
        raw_asr_parallel = snapshot.get("ASR_PARALLEL", "auto")
        base_key = (
            str(runtime_dir),
            str(model_path),
            str(mmproj_path),
            str(model_sha256 or "").lower(),
            str(mmproj_sha256 or "").lower(),
            int(worker_gpu_index),
            worker_gpu_name,
            expected_vk_name,
            expected_vk_vram,
            worker_backend,
            bool(allow_non_amd_vk),
        )

        tracker = ChunkDegradedTracker(
            chunks=chunks,
            by_index=by_index,
            cache=cache,
            sig=sig,
            snapshot=snapshot,
            source_lang=source_lang,
            has_custom_prompt=has_custom_prompt,
            get_diag_context=lambda: (worker_backend, self._loaded_parallel, self._loaded_ctx),
            on_stage=on_stage,
            on_status=on_status,
            on_warning=on_warning,
        )

        with (
            self.gpu.lease(
                "asr",
                cancel_event=cancel_event,
                timeout_s=float(snapshot.get("LOCAL_BACKEND_WAIT_TIMEOUT_S", 600.0)),
            ),
            self._busy_guard(),
        ):
            reused = self._try_reuse_warm_worker(
                base_key,
                raw_parallel=raw_asr_parallel,
                uncached_count=len(uncached),
            )
            if reused is not None:
                proc, asr_plan = reused
            else:
                with self._lock:
                    had_old_worker = self._proc is not None and self._proc.poll() is None
                if had_old_worker:
                    self._ensure_worker_stopped()
                plan_gpu = selected_gpu
                if selected_gpu is not None and (had_old_worker or raw_asr_parallel == "auto"):
                    refreshed = require_cuda_gpu(
                        gpu_index=self.gpu_index,
                        gpu_target=self.gpu_target,
                        min_physical_vram_mb=min_vram,
                        snapshot=snapshot,
                    )
                    if refreshed is not None:
                        plan_gpu = refreshed
                        (
                            worker_backend,
                            worker_gpu_index,
                            worker_gpu_name,
                            expected_vk_name,
                            expected_vk_vram,
                        ) = resolve_gpu_binding(
                            refreshed,
                            gpu_index=self.gpu_index,
                            gpu_target=self.gpu_target,
                        )
                asr_plan = plan_asr_concurrency(
                    plan_gpu,
                    raw_asr_parallel,
                    model_path=model_path,
                    mmproj_path=mmproj_path,
                )
                is_cold_single = False
                if asr_plan.auto and asr_plan.parallel > 1 and len(uncached) <= 1:
                    asr_plan = AsrConcurrencyPlan(
                        parallel=1,
                        n_ctx=DEFAULT_BASE_N_CTX,
                        kv_unified=False,
                        estimated_vram_mib=estimate_moss_vram_mib(
                            1,
                            DEFAULT_BASE_N_CTX,
                            backend=str(getattr(plan_gpu, "backend", "cuda") or "cuda"),
                        ),
                        auto=True,
                    )
                    is_cold_single = True
                proc = self._ensure_worker_loaded(
                    runtime_dir,
                    model_path,
                    mmproj_path,
                    model_sha256=model_sha256,
                    mmproj_sha256=mmproj_sha256,
                    gpu_index=worker_gpu_index,
                    gpu_device_name=worker_gpu_name,
                    expected_gpu_name=expected_vk_name,
                    expected_gpu_total_mb=expected_vk_vram,
                    backend=worker_backend,
                    allow_non_amd_vulkan=allow_non_amd_vk,
                    n_seq_max=asr_plan.parallel,
                    n_ctx=asr_plan.n_ctx,
                    kv_unified=asr_plan.kv_unified,
                    auto_fallback_parallel=asr_plan.auto,
                    cold_single=is_cold_single,
                    cancel_event=cancel_event,
                    on_status=on_status,
                )
            if on_stage is not None:
                on_stage("asr_transcribing", tracker.done_count, total)

            def _transcribe_with_restart(
                wav_path: Path,
                duration_s: float,
                max_new_tokens: int,
                *,
                cmd_timeout_s: float,
                attempts: int,
                label: str,
                start_frame: int | None = None,
                end_frame: int | None = None,
            ) -> tuple[ChunkResult | None, str]:
                nonlocal proc
                err_msg = ""
                for attempt in range(attempts):
                    if cancel_event is not None and cancel_event.is_set():
                        raise JobCancelledError("任务已取消")
                    if proc is None or (hasattr(proc, "poll") and proc.poll() is not None):
                        proc = self._ensure_worker_loaded(
                            runtime_dir,
                            model_path,
                            mmproj_path,
                            model_sha256=model_sha256,
                            mmproj_sha256=mmproj_sha256,
                            gpu_index=worker_gpu_index,
                            gpu_device_name=worker_gpu_name,
                            expected_gpu_name=expected_vk_name,
                            expected_gpu_total_mb=expected_vk_vram,
                            backend=worker_backend,
                            allow_non_amd_vulkan=allow_non_amd_vk,
                            n_seq_max=1,
                            n_ctx=DEFAULT_BASE_N_CTX,
                            kv_unified=False,
                            auto_fallback_parallel=False,
                            cold_single=True,
                            cancel_event=cancel_event,
                        )
                    cmd_payload: dict[str, Any] = {
                        "op": "transcribe",
                        "wav_path": str(wav_path),
                        "duration_s": duration_s,
                        "prompt": prompt,
                        "max_new_tokens": max_new_tokens,
                        "tokens_per_second": tok_per_s,
                        "repetition_penalty": rep_pen,
                        "recent_repeat_window": rec_win,
                        "recent_repeat_min_count": rec_min,
                        "recent_repeat_penalty": rec_pen,
                        "source_lang": source_lang,
                        "has_custom_prompt": has_custom_prompt,
                    }
                    if start_frame is not None:
                        cmd_payload["start_frame"] = int(start_frame)
                    if end_frame is not None:
                        cmd_payload["end_frame"] = int(end_frame)
                    resp = self._send_command(
                        proc,
                        cmd_payload,
                        timeout_s=cmd_timeout_s,
                        cancel_event=cancel_event,
                    )
                    if resp.get("ok"):
                        return (ChunkResult.from_payload(resp, duration_s), "")
                    err_msg = str(resp.get("error") or "未知转写异常")
                    if is_oom_error_text(err_msg):
                        self.shutdown(force=True)
                        raise AppError("OUT_OF_MEMORY", err_msg)
                    if resp.get("fatal_cuda") or is_fatal_cuda_error(RuntimeError(err_msg)):
                        self.shutdown(force=True)
                        raise FatalCudaError(err_msg)
                    if resp.get("timeout"):
                        proc = None
                    if attempt + 1 < attempts:
                        logger.warning("%s failed on attempt %d, retrying: %s", label, attempt + 1, err_msg)
                return (None, err_msg)

            try:
                serial_queue: list[AudioChunkSpec] = list(uncached)
                use_batch = (
                    asr_plan.parallel > 1
                    and self._loaded_parallel > 1
                    and len(uncached) > 1
                )
                if use_batch:
                    remaining_by_id: dict[int, AudioChunkSpec] = {ch.index: ch for ch in uncached}
                    batch_items_payload: list[dict[str, Any]] = []
                    for ch in uncached:
                        item_entry: dict[str, Any] = {
                            "item_id": int(ch.index),
                            "wav_path": str(ch.wav_path),
                            "duration_s": float(ch.duration_s),
                            "max_new_tokens": int(
                                compute_moss_max_new_tokens(
                                    ch.duration_s,
                                    explicit_cap=explicit_cap,
                                    tokens_per_second=tok_per_s,
                                )
                            ),
                        }
                        if ch.start_frame is not None:
                            item_entry["start_frame"] = int(ch.start_frame)
                        if ch.end_frame is not None:
                            item_entry["end_frame"] = int(ch.end_frame)
                        batch_items_payload.append(item_entry)

                    def _on_batch_chunk(msg: dict[str, Any]) -> None:
                        item_id = int(msg["item_id"])
                        ch_done = remaining_by_id.pop(item_id, None)
                        if ch_done is not None:
                            tracker.handle_result(ch_done, ChunkResult.from_payload(msg, ch_done.duration_s))

                    batch_resp = self._send_batch_command(
                        proc,
                        {
                            "op": "transcribe_batch",
                            "items": batch_items_payload,
                            "prompt": prompt,
                            "tokens_per_second": tok_per_s,
                            "repetition_penalty": rep_pen,
                            "recent_repeat_window": rec_win,
                            "recent_repeat_min_count": rec_min,
                            "recent_repeat_penalty": rec_pen,
                            "source_lang": source_lang,
                            "has_custom_prompt": has_custom_prompt,
                        },
                        activity_timeout_s=timeout_s,
                        cancel_event=cancel_event,
                        on_chunk_done=_on_batch_chunk,
                    )
                    if not batch_resp.get("ok"):
                        err_msg = str(batch_resp.get("error") or "批量转写异常")
                        if is_oom_error_text(err_msg):
                            self.shutdown(force=True)
                            raise AppError("OUT_OF_MEMORY", err_msg)
                        if batch_resp.get("fatal_cuda") or is_fatal_cuda_error(RuntimeError(err_msg)):
                            self.shutdown(force=True)
                            raise FatalCudaError(err_msg)
                        logger.warning(
                            "ASR concurrent batch interrupted with %d remaining chunks, falling back to serial recovery: %s",
                            len(remaining_by_id),
                            err_msg,
                        )
                        self._ensure_worker_stopped()
                        proc = None
                    serial_queue = [ch for ch in uncached if ch.index in remaining_by_id]

                for ch in serial_queue:
                    max_tokens = compute_moss_max_new_tokens(
                        ch.duration_s,
                        explicit_cap=explicit_cap,
                        tokens_per_second=tok_per_s,
                    )
                    resp, err_msg = _transcribe_with_restart(
                        ch.wav_path,
                        ch.duration_s,
                        max_tokens,
                        cmd_timeout_s=timeout_s,
                        attempts=2,
                        label=f"ASR chunk {ch.index} ({ch.start_s:.1f}s-{ch.end_s:.1f}s)",
                        start_frame=ch.start_frame,
                        end_frame=ch.end_frame,
                    )
                    if resp is None:
                        raise AppError(
                            "ASR_CHUNK_FAILED",
                            f"语音分块 #{ch.index + 1}（{ch.start_s:.1f}s–{ch.end_s:.1f}s）重试后仍转写失败：{err_msg}。"
                            "其余已完成分块已缓存，排查异常后可点击重试复用。",
                        )
                    tracker.handle_result(ch, resp)

                has_empty_degraded = any(r["empty"] for r in tracker.global_degraded_ranges)
                has_any_valid_segment = any(
                    str(seg.get("text") or "").strip()
                    for seg_list in by_index.values()
                    for seg in seg_list
                )
                if has_empty_degraded and not has_any_valid_segment:
                    raise AppError(
                        "ASR_CHUNK_FAILED",
                        "语音识别存在未恢复的解码循环或截断区间，且全片未产出任何有效字幕，任务已中止。该异常分块未写入缓存，请检查音频内容。",
                    )

                global_map = chunks_to_global_map(chunks, by_index)
                if not seams:
                    seams = prepare_suspect_seams(
                        chunks,
                        global_map,
                        cache,
                        sig,
                        source_lang=source_lang,
                        has_custom_prompt=has_custom_prompt,
                    )

                for item in seams:
                    if item["cached_segs"] is not None:
                        continue
                    seam_dur = float(item["duration_s"])
                    seam_max_tokens = compute_moss_max_new_tokens(
                        seam_dur,
                        explicit_cap=explicit_cap,
                        tokens_per_second=tok_per_s,
                    )
                    resp, err_msg = _transcribe_with_restart(
                        Path(item["wav_path"]),
                        seam_dur,
                        seam_max_tokens,
                        cmd_timeout_s=min(timeout_s, 120.0),
                        attempts=1,
                        label=f"ASR seam {item['left'].index}->{item['right'].index}",
                        start_frame=item.get("start_frame"),
                        end_frame=item.get("end_frame"),
                    )
                    if (
                        resp is None
                        or resp.truncated_at_cap
                        or resp.loop_detected
                        or resp.degraded_ranges
                    ):
                        logger.warning(
                            "Skipping failed seam repair %s->%s: %s",
                            item["left"].index,
                            item["right"].index,
                            err_msg or "接缝复听触发截断或重复循环",
                        )
                        continue
                    seam_segs = resp.segments
                    item["cached_segs"] = seam_segs
                    if resp.allow_cache:
                        cache.put(
                            sig,
                            str(item["pcm_sha256"]),
                            seam_segs,
                            source_lang=source_lang,
                            has_custom_prompt=has_custom_prompt,
                        )
            finally:
                cleanup_seam_wavs(seams)
                with self._lock:
                    self._busy = False
                max_idle = float(snapshot.get("ASR_WORKER_MAX_IDLE_S", 300.0))
                self._schedule_idle_shutdown(max_idle)

        if out_degraded_ranges is not None and tracker.global_degraded_ranges:
            tracker.global_degraded_ranges.sort(key=lambda item: (item["start"], item["end"]))
            out_degraded_ranges.extend(tracker.global_degraded_ranges)

        apply_seam_repairs(global_map, seams)
        return flatten_global_segments(chunks, global_map)


def run_worker_stdio_loop() -> int:
    """Child process entrypoint executing `MossGgmlEngine` over JSON lines."""
    from asr.moss_ggml_engine import MossBatchItem, MossGgmlEngine
    from core.media import load_wav_16k_float32

    # Isolate JSONL protocol stream on a duplicated fd so native CUDA/Vulkan DLL stdout noise
    # redirects to stderr (asr-worker-*.log) without corrupting parent JSONL framing.
    proto_out: Any = sys.stdout
    isolated_out: Any = None
    try:
        stdout_fd = sys.stdout.fileno()
        stderr_fd = sys.stderr.fileno()
        if stdout_fd >= 0 and stderr_fd >= 0:
            sys.stdout.flush()
            dup_fd = os.dup(stdout_fd)
            try:
                os.dup2(stderr_fd, stdout_fd)
                isolated_out = os.fdopen(dup_fd, "w", encoding="utf-8", buffering=1)
                proto_out = isolated_out
            except BaseException:
                os.close(dup_fd)
                raise
    except (AttributeError, io.UnsupportedOperation, OSError, ValueError):
        proto_out = sys.stdout

    def _emit_proto(obj: dict[str, Any]) -> None:
        proto_out.write(json.dumps(obj, ensure_ascii=False) + "\n")
        proto_out.flush()

    engine: MossGgmlEngine | None = None
    try:
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            op: Any = None
            try:
                req = json.loads(line)
                op = req.get("op")
                if op == "shutdown":
                    if engine is not None:
                        engine.close()
                        engine = None
                    _emit_proto({"ok": True})
                    return 0

                if op == "load":
                    if engine is not None:
                        engine.close()
                        engine = None
                    engine = MossGgmlEngine(
                        runtime_dir=Path(req["runtime_dir"]),
                        model_path=Path(req["model_path"]),
                        mmproj_path=Path(req["mmproj_path"]),
                        n_ctx=int(req.get("n_ctx", DEFAULT_BASE_N_CTX)),
                        n_seq_max=int(req.get("n_seq_max", 1)),
                        kv_unified=bool(req.get("kv_unified", False)),
                        auto_fallback_parallel=bool(req.get("auto_fallback_parallel", False)),
                        gpu_device_index=int(req.get("gpu_index", 0)),
                        gpu_device_name=str(req.get("gpu_device_name", "")),
                        expected_gpu_name=str(req.get("expected_gpu_name", "")),
                        expected_gpu_total_mb=int(req.get("expected_gpu_total_mb", 0) or 0),
                        backend=str(req.get("backend", "")),
                        allow_non_amd_vulkan=bool(req.get("allow_non_amd_vulkan", False)),
                    )
                    _emit_proto(
                        {
                            "ok": True,
                            "n_seq_max": int(engine.base_n_seq_max),
                            "n_ctx": int(engine.base_n_ctx),
                            "kv_unified": bool(engine.base_kv_unified),
                        }
                    )
                    continue

                if op == "transcribe":
                    if engine is None:
                        raise RuntimeError("MOSS engine is not loaded")
                    audio = load_wav_16k_float32(
                        req["wav_path"],
                        start_frame=req.get("start_frame"),
                        end_frame=req.get("end_frame"),
                    )
                    duration_s = float(req.get("duration_s") or (len(audio) / 16000.0))
                    res = transcribe_audio_with_bisect(
                        engine,
                        audio,
                        duration_s=duration_s,
                        prompt=str(req["prompt"]),
                        max_new_tokens=int(req["max_new_tokens"]),
                        tokens_per_second=float(
                            req.get("tokens_per_second", DEFAULT_MOSS_DECODE_TOKENS_PER_SECOND)
                        ),
                        repetition_penalty=float(req.get("repetition_penalty", 1.10)),
                        recent_repeat_window=int(req.get("recent_repeat_window", 160)),
                        recent_repeat_min_count=int(req.get("recent_repeat_min_count", 5)),
                        recent_repeat_penalty=float(req.get("recent_repeat_penalty", 0.60)),
                        source_lang=str(req.get("source_lang") or ""),
                        has_custom_prompt=bool(req.get("has_custom_prompt", False)),
                    )
                    _emit_proto({"ok": True, **res.to_payload()})
                    continue

                if op == "transcribe_batch":
                    if engine is None:
                        raise RuntimeError("MOSS engine is not loaded")
                    raw_items = list(req.get("items") or [])
                    prompt_str = str(req["prompt"])
                    tok_per_s = float(
                        req.get("tokens_per_second", DEFAULT_MOSS_DECODE_TOKENS_PER_SECOND)
                    )
                    rep_pen = float(req.get("repetition_penalty", 1.10))
                    rec_win = int(req.get("recent_repeat_window", 160))
                    rec_min = int(req.get("recent_repeat_min_count", 5))
                    rec_pen = float(req.get("recent_repeat_penalty", 0.60))
                    source_lang = str(req.get("source_lang") or "")
                    has_custom_prompt = bool(req.get("has_custom_prompt", False))

                    meta_by_id: dict[int, dict[str, Any]] = {}
                    batch_items: list[MossBatchItem] = []

                    def _make_loader(entry_ref: dict[str, Any]) -> Callable[[], Any]:
                        return lambda: load_wav_16k_float32(
                            entry_ref["wav_path"],
                            start_frame=entry_ref.get("start_frame"),
                            end_frame=entry_ref.get("end_frame"),
                        )

                    for entry in raw_items:
                        item_id = int(entry["item_id"])
                        meta_by_id[item_id] = entry
                        batch_items.append(
                            MossBatchItem(
                                item_id=item_id,
                                prompt=prompt_str,
                                max_new_tokens=int(entry["max_new_tokens"]),
                                audio_loader=_make_loader(entry),
                                repetition_penalty=rep_pen,
                                recent_repeat_window=rec_win,
                                recent_repeat_min_count=rec_min,
                                recent_repeat_penalty=rec_pen,
                            )
                        )

                    needs_bisect: list[tuple[dict[str, Any], Any]] = []
                    empty_candidates: list[tuple[dict[str, Any], Any]] = []
                    is_concurrent_batch = (
                        int(getattr(engine, "base_n_seq_max", 1)) > 1
                        and len(batch_items) > 1
                    )

                    def _emit_chunk_progress(item_id: int) -> None:
                        _emit_proto({"event": "chunk_progress", "item_id": int(item_id)})

                    def _emit_chunk_done(item_id: int, result: ChunkResult) -> None:
                        _emit_proto({"event": "chunk_done", "ok": True, "item_id": item_id, **result.to_payload()})

                    def _on_first_pass_done(
                        item_id: int,
                        out: Any,
                        *,
                        _meta: dict[int, dict[str, Any]] = meta_by_id,
                        _bisect: list[tuple[dict[str, Any], Any]] = needs_bisect,
                        _empty_candidates: list[tuple[dict[str, Any], Any]] = empty_candidates,
                        _concurrent: bool = is_concurrent_batch,
                        _source_lang: str = source_lang,
                        _has_custom_prompt: bool = has_custom_prompt,
                    ) -> None:
                        entry_ref = _meta[item_id]
                        dur_s = float(entry_ref.get("duration_s") or 0.0)
                        segments, issues = evaluate_decode(
                            out,
                            dur_s,
                            source_lang=_source_lang,
                            has_custom_prompt=_has_custom_prompt,
                        )
                        if issues:
                            _bisect.append((entry_ref, out))
                            _emit_chunk_progress(item_id)
                            return
                        if not segments and _concurrent:
                            _empty_candidates.append((entry_ref, out))
                            _emit_chunk_progress(item_id)
                            return
                        _emit_chunk_done(
                            item_id,
                            ChunkResult(raw_text=out.text, segments=segments, generated_tokens=int(out.generated_tokens)),
                        )

                    engine.transcribe_batch(batch_items, on_item_done=_on_first_pass_done)

                    def _recover_item(
                        entry_ref: dict[str, Any],
                        initial_out: Any,
                        *,
                        empty: bool,
                        _engine: Any = engine,
                        _prompt: str = prompt_str,
                        _tok_per_s: float = tok_per_s,
                        _rep_pen: float = rep_pen,
                        _rec_win: int = rec_win,
                        _rec_min: int = rec_min,
                        _rec_pen: float = rec_pen,
                        _source_lang: str = source_lang,
                        _has_custom_prompt: bool = has_custom_prompt,
                        _concurrent: bool = is_concurrent_batch,
                    ) -> None:
                        audio = load_wav_16k_float32(
                            entry_ref["wav_path"],
                            start_frame=entry_ref.get("start_frame"),
                            end_frame=entry_ref.get("end_frame"),
                        )
                        dur_s = float(entry_ref.get("duration_s") or (len(audio) / 16000.0))
                        res = transcribe_audio_with_bisect(
                            _engine,
                            audio,
                            duration_s=dur_s,
                            prompt=_prompt,
                            max_new_tokens=int(entry_ref["max_new_tokens"]),
                            tokens_per_second=_tok_per_s,
                            repetition_penalty=_rep_pen,
                            recent_repeat_window=_rec_win,
                            recent_repeat_min_count=_rec_min,
                            recent_repeat_penalty=_rec_pen,
                            source_lang=_source_lang,
                            has_custom_prompt=_has_custom_prompt,
                            allow_drift_recheck=_concurrent,
                            initial_out=None if empty else initial_out,
                        )
                        _emit_chunk_done(
                            int(entry_ref["item_id"]),
                            replace(
                                res,
                                serial_empty_rechecked=empty,
                                initial_generated_tokens=int(initial_out.generated_tokens),
                            ),
                        )

                    for entry_ref, initial_out in needs_bisect:
                        _recover_item(entry_ref, initial_out, empty=False)

                    if empty_candidates:
                        empty_candidates.sort(
                            key=lambda pair: (
                                0 if not str(pair[1].text or "").strip() else 1,
                                int(pair[0]["item_id"]),
                            )
                        )
                        recheck_targets = empty_candidates[:_BATCH_EMPTY_RECHECK_MAX_CHUNKS]
                        passthrough_empty = empty_candidates[_BATCH_EMPTY_RECHECK_MAX_CHUNKS:]

                        for entry_ref, initial_out in recheck_targets:
                            _recover_item(entry_ref, initial_out, empty=True)

                        for entry_ref, initial_out in passthrough_empty:
                            _emit_chunk_done(
                                int(entry_ref["item_id"]),
                                ChunkResult(
                                    raw_text=initial_out.text,
                                    segments=[],
                                    generated_tokens=int(initial_out.generated_tokens),
                                ),
                            )

                    _emit_proto({"event": "batch_done", "ok": True})
                    continue

                _emit_proto({"ok": False, "error": f"Unknown op: {op!r}"})
            except Exception as exc:
                fatal = is_fatal_cuda_error(exc)
                err_envelope: dict[str, Any] = {
                    "ok": False,
                    "fatal_cuda": fatal,
                    "error": f"{type(exc).__name__}: {exc}",
                }
                if op == "transcribe_batch":
                    err_envelope["event"] = "batch_error"
                _emit_proto(err_envelope)
    finally:
        if engine is not None:
            try:
                engine.close()
            except Exception:
                pass
        if isolated_out is not None:
            try:
                isolated_out.close()
            except OSError:
                pass
    return 0


def run_device_probe_cli(runtime_dir: Path) -> int:
    """Short-lived CLI probe returning discrete `GGML_BACKEND_DEVICE_TYPE_GPU` devices as JSON."""
    from asr.moss_abi import enumerate_ggml_gpu_devices
    from core.llama_runtime import GGML_PROBE_JSON_PREFIX

    try:
        devices = enumerate_ggml_gpu_devices(runtime_dir)
        payload = {"ok": True, "devices": devices}
        sys.stdout.write(f"{GGML_PROBE_JSON_PREFIX}{json.dumps(payload, ensure_ascii=False)}\n")
        sys.stdout.flush()
        return 0
    except Exception as exc:
        payload = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        sys.stdout.write(f"{GGML_PROBE_JSON_PREFIX}{json.dumps(payload, ensure_ascii=False)}\n")
        sys.stdout.flush()
        return 1


def run_trial_load_cli(
    runtime_dir: Path,
    model_path: Path,
    mmproj_path: Path,
    *,
    gpu_index: int = 0,
    gpu_device_name: str = "",
    expected_gpu_name: str = "",
    expected_gpu_total_mb: int = 0,
    backend: str = "",
    allow_non_amd_vulkan: bool = False,
) -> int:
    """Short-lived CLI entrypoint verifying GGUF + mmproj compatibility in an isolated subprocess."""
    from asr.moss_ggml_engine import MossGgmlEngine

    engine: MossGgmlEngine | None = None
    try:
        engine = MossGgmlEngine(
            runtime_dir=runtime_dir,
            model_path=model_path,
            mmproj_path=mmproj_path,
            gpu_device_index=int(gpu_index),
            gpu_device_name=str(gpu_device_name or ""),
            expected_gpu_name=str(expected_gpu_name or ""),
            expected_gpu_total_mb=max(0, int(expected_gpu_total_mb or 0)),
            backend=backend,
            allow_non_amd_vulkan=allow_non_amd_vulkan,
        )
        return 0
    except Exception as exc:
        sys.stderr.write(f"{type(exc).__name__}: {exc}\n")
        sys.stderr.flush()
        return 1
    finally:
        if engine is not None:
            try:
                engine.close()
            except Exception:
                pass


def _parse_trial_load_flags(extra_args: list[str]) -> tuple[int, str, bool]:
    gpu_index = 0
    backend = ""
    allow_non_amd = False
    i = 0
    while i < len(extra_args):
        arg = extra_args[i]
        if arg == "--allow-non-amd-vulkan":
            allow_non_amd = True
            i += 1
        elif arg == "--gpu-index" and i + 1 < len(extra_args):
            try:
                gpu_index = max(0, int(extra_args[i + 1]))
            except ValueError:
                gpu_index = 0
            i += 2
        elif arg in ("--gpu-device-name", "--expected-gpu-name", "--expected-gpu-vram-mb") and i + 1 < len(extra_args):
            i += 2
        elif arg == "--backend" and i + 1 < len(extra_args):
            backend = str(extra_args[i + 1]).strip().lower()
            i += 2
        else:
            i += 1
    return (gpu_index, backend, allow_non_amd)


def _parse_trial_load_device_identity(extra_args: list[str]) -> tuple[str, str, int]:
    gpu_device_name = ""
    expected_name = ""
    expected_vram = 0
    i = 0
    while i < len(extra_args):
        arg = extra_args[i]
        if arg == "--gpu-device-name" and i + 1 < len(extra_args):
            gpu_device_name = str(extra_args[i + 1]).strip()
            i += 2
        elif arg == "--expected-gpu-name" and i + 1 < len(extra_args):
            expected_name = str(extra_args[i + 1]).strip()
            i += 2
        elif arg == "--expected-gpu-vram-mb" and i + 1 < len(extra_args):
            try:
                expected_vram = max(0, int(extra_args[i + 1]))
            except ValueError:
                expected_vram = 0
            i += 2
        else:
            i += 1
    return (gpu_device_name, expected_name, expected_vram)


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--probe-devices":
        raise SystemExit(run_device_probe_cli(Path(sys.argv[2])))
    if len(sys.argv) >= 5 and sys.argv[1] == "--trial-load":
        _gpu_idx, _backend, _allow_non_amd = _parse_trial_load_flags(sys.argv[5:])
        _gpu_dev_name, _exp_name, _exp_vram = _parse_trial_load_device_identity(sys.argv[5:])
        raise SystemExit(
            run_trial_load_cli(
                Path(sys.argv[2]),
                Path(sys.argv[3]),
                Path(sys.argv[4]),
                gpu_index=_gpu_idx,
                gpu_device_name=_gpu_dev_name,
                expected_gpu_name=_exp_name,
                expected_gpu_total_mb=_exp_vram,
                backend=_backend,
                allow_non_amd_vulkan=_allow_non_amd,
            )
        )
    raise SystemExit(run_worker_stdio_loop())
