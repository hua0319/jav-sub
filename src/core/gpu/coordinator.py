"""In-process and cross-process GPU lease arbitration, slot locks, and subprocess cleanup."""

from __future__ import annotations

import contextlib
import logging
import os
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterator

from filelock import FileLock, Timeout as FileLockTimeout

from core.errors import AppError, JobCancelledError
from core.gpu.policy import GpuTarget
from core.paths import find_windows_system_exe, no_window_kwargs as _no_window_kwargs

if TYPE_CHECKING:
    from core.paths import WorkspacePaths

logger = logging.getLogger(__name__)


def terminate_process_tree(proc: subprocess.Popen[Any] | None, *, timeout_s: float = 5.0) -> bool:
    if proc is None:
        return True
    if proc.poll() is not None:
        return True
    pid = proc.pid
    if os.name == "nt" and pid > 0:
        taskkill_exe = find_windows_system_exe("taskkill") or "taskkill"
        try:
            subprocess.run(
                [taskkill_exe, "/F", "/T", "/PID", str(pid)],
                capture_output=True,
                timeout=max(2.0, timeout_s),
                **_no_window_kwargs(),
            )
        except (OSError, subprocess.SubprocessError):
            pass
    try:
        proc.kill()
    except OSError:
        pass
    try:
        proc.wait(timeout=max(0.5, timeout_s))
    except subprocess.TimeoutExpired:
        return proc.poll() is not None
    return True


@dataclass
class StuckProcessRecord:
    resource_id: str
    kind: str
    pid: int
    proc: subprocess.Popen[Any]
    stop_fn: Callable[[], bool] | None = None


class GpuCoordinator:
    """Single mutex/condition coordinator arbitrating ASR worker vs llama-server VRAM."""

    def __init__(self, *, on_change: Callable[[dict[str, Any]], None] | None = None) -> None:
        self._cond = threading.Condition(threading.Lock())
        self._active_kind: str | None = None  # "asr" | "llm" | None
        self._active_leases: int = 0
        self._evict_hooks: dict[str, Callable[[], bool]] = {}
        self._stuck: dict[str, StuckProcessRecord] = {}
        self._draining_llm: bool = False
        self._on_change = on_change

    def _emit_change(self) -> None:
        cb = self._on_change
        if cb is not None:
            try:
                cb(self.status_snapshot())
            except Exception:
                pass

    def register_evict_hook(self, kind: str, hook: Callable[[], bool]) -> None:
        with self._cond:
            self._evict_hooks[kind] = hook

    def set_llm_draining(self, draining: bool) -> None:
        changed = False
        with self._cond:
            next_val = bool(draining)
            if self._draining_llm != next_val:
                self._draining_llm = next_val
                changed = True
            self._cond.notify_all()
        if changed:
            self._emit_change()

    def record_stuck_process(
        self,
        kind: str,
        proc: subprocess.Popen[Any],
        *,
        stop_fn: Callable[[], bool] | None = None,
    ) -> None:
        with self._cond:
            rid = f"{kind}-{proc.pid}"
            self._stuck[rid] = StuckProcessRecord(
                resource_id=rid,
                kind=kind,
                pid=proc.pid,
                proc=proc,
                stop_fn=stop_fn,
            )
            if kind == "llm":
                self._draining_llm = False
            self._cond.notify_all()
        self._emit_change()

    def status_snapshot(self) -> dict[str, Any]:
        with self._cond:
            for rid, rec in list(self._stuck.items()):
                if rec.proc.poll() is not None:
                    del self._stuck[rid]
            stuck_list = [
                {"id": rec.resource_id, "kind": rec.kind, "pid": rec.pid}
                for rec in self._stuck.values()
            ]
            has_stuck = bool(stuck_list)
            msg = ""
            if has_stuck:
                pids = ", ".join(str(item["pid"]) for item in stuck_list)
                msg = f"GPU 子进程尚未确认退出（PID: {pids}），新任务已暂停派发。"
            elif self._draining_llm:
                msg = "已取消的本地翻译实例正在后台收尾释放显存。"
            return {
                "busy": self._active_leases > 0,
                "owner": self._active_kind or "",
                "active_leases": self._active_leases,
                "stuck": has_stuck,
                "stuck_processes": stuck_list,
                "draining": self._draining_llm,
                "message": msg,
            }

    def retry_cleanup(self, *, emit: bool = True) -> dict[str, Any]:
        with self._cond:
            records = list(self._stuck.values())
        for rec in records:
            stopped = False
            if rec.stop_fn is not None:
                try:
                    stopped = bool(rec.stop_fn())
                except Exception:
                    stopped = False
            if not stopped:
                stopped = terminate_process_tree(rec.proc, timeout_s=4.0)
            if stopped or rec.proc.poll() is not None:
                with self._cond:
                    self._stuck.pop(rec.resource_id, None)
                    if rec.kind == "llm" and not any(r.kind == "llm" for r in self._stuck.values()):
                        self._draining_llm = False
                    self._cond.notify_all()
        snap = self.status_snapshot()
        if emit:
            self._emit_change()
        return snap

    @contextlib.contextmanager
    def lease(
        self,
        kind: str,
        *,
        cancel_event: threading.Event | None = None,
        timeout_s: float = 600.0,
    ) -> Iterator[None]:
        if kind not in ("asr", "llm"):
            raise ValueError(f"Unknown GPU lease kind: {kind!r}")
        other_kind = "llm" if kind == "asr" else "asr"
        deadline = time.monotonic() + max(1.0, float(timeout_s))

        while True:
            evict_hook: Callable[[], bool] | None = None
            with self._cond:
                for rid, rec in list(self._stuck.items()):
                    if rec.proc.poll() is not None:
                        del self._stuck[rid]

                if cancel_event is not None and cancel_event.is_set():
                    raise JobCancelledError("任务已取消")

                if self._stuck:
                    pids = ", ".join(str(r.pid) for r in self._stuck.values())
                    raise AppError(
                        "GPU_CLEANUP_PENDING",
                        f"上一个 GPU 进程（PID: {pids}）尚未释放显存，请点击页面顶部「重试清理」或关闭残留进程后重试。",
                    )

                if self._active_leases == 0:
                    if other_kind in self._evict_hooks:
                        evict_hook = self._evict_hooks[other_kind]
                    self._active_kind = kind
                    self._active_leases = 1
                    if evict_hook is None:
                        break
                else:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise AppError(
                            "GPU_WAIT_TIMEOUT",
                            f"等待 GPU 资源超时（{timeout_s:.0f}s），请稍后重试。",
                        )
                    self._cond.wait(timeout=min(0.25, remaining))
                    continue

            if evict_hook is not None:
                ok = False
                try:
                    ok = bool(evict_hook())
                except Exception:
                    logger.warning("Failed evicting idle %s GPU owner", other_kind, exc_info=True)
                if not ok:
                    with self._cond:
                        self._active_leases -= 1
                        if self._active_leases <= 0:
                            self._active_leases = 0
                            self._active_kind = None
                        self._cond.notify_all()
                    raise AppError(
                        "GPU_CLEANUP_PENDING",
                        f"切换 GPU 阶段时未能关闭旧的 {other_kind} 进程，请点击「重试清理」后重试。",
                    )
                break

        try:
            yield
        finally:
            with self._cond:
                self._active_leases = max(0, self._active_leases - 1)
                if self._active_leases == 0:
                    self._active_kind = None
                self._cond.notify_all()


class GpuPoolCoordinator:
    """Aggregates `N` independent per-GPU `GpuCoordinator` slots behind one unified status/lease API."""

    def __init__(
        self,
        slot_count: int = 1,
        *,
        on_change: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        count = max(1, int(slot_count))
        self._on_change = on_change
        self._slots: list[GpuCoordinator] = [
            GpuCoordinator(on_change=self._handle_slot_change) for _ in range(count)
        ]

    @property
    def slot_count(self) -> int:
        return len(self._slots)

    def slot(self, slot_index: int = 0) -> GpuCoordinator:
        idx = max(0, min(len(self._slots) - 1, int(slot_index)))
        return self._slots[idx]

    def _handle_slot_change(self, _slot_snap: dict[str, Any]) -> None:
        cb = self._on_change
        if cb is not None:
            try:
                cb(self.status_snapshot())
            except Exception:
                pass

    def status_snapshot(self) -> dict[str, Any]:
        snaps = [s.status_snapshot() for s in self._slots]
        stuck_list: list[dict[str, Any]] = []
        active_leases = 0
        owners: list[str] = []
        draining = False
        for idx, snap in enumerate(snaps):
            active_leases += int(snap.get("active_leases") or 0)
            if snap.get("owner"):
                owners.append(str(snap["owner"]))
            if snap.get("draining"):
                draining = True
            for rec in snap.get("stuck_processes") or ():
                item = dict(rec)
                if len(snaps) > 1:
                    item["gpu_slot"] = idx
                stuck_list.append(item)
        has_stuck = bool(stuck_list)
        msg = ""
        if has_stuck:
            pids = ", ".join(str(item["pid"]) for item in stuck_list)
            msg = f"GPU 子进程尚未确认退出（PID: {pids}），新任务已暂停派发。"
        elif draining:
            msg = "已取消的本地翻译实例正在后台收尾释放显存。"
        return {
            "busy": active_leases > 0,
            "owner": owners[0] if owners else "",
            "active_leases": active_leases,
            "gpu_count": len(self._slots),
            "stuck": has_stuck,
            "stuck_processes": stuck_list,
            "draining": draining,
            "message": msg,
        }

    def retry_cleanup(self) -> dict[str, Any]:
        for s in self._slots:
            s.retry_cleanup(emit=False)
        snap = self.status_snapshot()
        self._handle_slot_change(snap)
        return snap

    @contextlib.contextmanager
    def lease(
        self,
        kind: str,
        *,
        cancel_event: threading.Event | None = None,
        timeout_s: float = 600.0,
    ) -> Iterator[None]:
        """Acquire exclusive lease across ALL GPU slots in fixed index order (deadlock-free)."""
        with contextlib.ExitStack() as stack:
            for s in self._slots:
                stack.enter_context(
                    s.lease(kind, cancel_event=cancel_event, timeout_s=timeout_s)
                )
            yield


class WorkspaceGpuLock:
    """Cross-process workspace GPU lock directory under `tmp/launcher/gpu/`."""

    def __init__(self, paths: WorkspacePaths) -> None:
        self.lock_dir = paths.launcher_tmp_dir / "gpu"
        self.admission_lock_path = self.lock_dir / "admission.lock"
        self.shared_lock_path = self.lock_dir / "gpu-shared.lock"

    def lock_path_for(self, target: GpuTarget | None, *, fallback_slot: int = 0) -> Path:
        stem = target.lock_key if target is not None else f"gpu-slot-{max(0, int(fallback_slot))}"
        return self.lock_dir / f"{stem}.lock"

    @staticmethod
    def _is_lock_busy(path: Path) -> bool:
        if not path.exists():
            return False
        probe = FileLock(str(path))
        try:
            probe.acquire(timeout=0.0)
        except FileLockTimeout:
            return True
        except OSError:
            return True
        else:
            WorkspaceGpuLock.release(probe)
            return False

    def try_acquire(self, target: GpuTarget | None, *, fallback_slot: int = 0) -> FileLock | None:
        self.lock_dir.mkdir(parents=True, exist_ok=True)
        admission = FileLock(str(self.admission_lock_path))
        try:
            admission.acquire(timeout=0.05)
        except FileLockTimeout:
            return None
        try:
            target_path = self.lock_path_for(target, fallback_slot=fallback_slot)
            if target_path == self.shared_lock_path:
                shared = FileLock(str(self.shared_lock_path))
                try:
                    shared.acquire(timeout=0.0)
                except FileLockTimeout:
                    return None
                for entry in sorted(self.lock_dir.glob("gpu-*.lock")):
                    if entry == self.shared_lock_path:
                        continue
                    if self._is_lock_busy(entry):
                        self.release(shared)
                        return None
                return shared

            if self._is_lock_busy(self.shared_lock_path):
                return None
            dev_lock = FileLock(str(target_path))
            try:
                dev_lock.acquire(timeout=0.0)
                return dev_lock
            except FileLockTimeout:
                return None
        finally:
            self.release(admission)

    @staticmethod
    def release(lock: FileLock | None) -> None:
        if lock is None:
            return
        try:
            lock.release()
        except OSError:
            pass


class SlotFileLockGuard:
    """In-process single owner of one GPU slot's workspace `FileLock` across active jobs and idle ASR."""

    def __init__(
        self,
        ws_lock: WorkspaceGpuLock,
        target: GpuTarget | None,
        *,
        fallback_slot: int = 0,
    ) -> None:
        self._ws_lock = ws_lock
        self._target = target
        self._fallback_slot = max(0, int(fallback_slot))
        self._mu = threading.Lock()
        self._lock: FileLock | None = None
        self._job_held = False
        self._asr_resident = False

    def is_job_held(self) -> bool:
        with self._mu:
            return self._job_held

    def is_held(self) -> bool:
        with self._mu:
            return self._lock is not None

    def try_acquire_for_job(self) -> bool:
        with self._mu:
            if self._lock is not None:
                self._job_held = True
                return True
            lock = self._ws_lock.try_acquire(self._target, fallback_slot=self._fallback_slot)
            if lock is None:
                return False
            self._lock = lock
            self._job_held = True
            return True

    def release_without_job(self) -> None:
        """Undo `try_acquire_for_job()` when no job ended up starting on this slot."""
        to_release: FileLock | None = None
        with self._mu:
            self._job_held = False
            if not self._asr_resident and self._lock is not None:
                to_release = self._lock
                self._lock = None
        WorkspaceGpuLock.release(to_release)

    def mark_asr_resident(self, alive: bool) -> None:
        to_release: FileLock | None = None
        with self._mu:
            self._asr_resident = bool(alive)
            if not self._asr_resident and not self._job_held and self._lock is not None:
                to_release = self._lock
                self._lock = None
        WorkspaceGpuLock.release(to_release)

    def release_for_job(
        self,
        *,
        has_peers: bool = False,
        shutdown_asr: Callable[[], bool] | None = None,
    ) -> None:
        """Release job ownership; if peer workspace instances exist, evict idle ASR before freeing the lock."""
        evicted_ok = True
        if has_peers and shutdown_asr is not None:
            try:
                evicted_ok = bool(shutdown_asr())
            except Exception:
                logger.debug("Peer-triggered idle ASR shutdown failed", exc_info=True)
                evicted_ok = False
        to_release: FileLock | None = None
        with self._mu:
            self._job_held = False
            if has_peers and evicted_ok:
                self._asr_resident = False
            if not self._asr_resident and self._lock is not None:
                to_release = self._lock
                self._lock = None
        WorkspaceGpuLock.release(to_release)

    def force_release(self) -> None:
        to_release: FileLock | None = None
        with self._mu:
            self._job_held = False
            self._asr_resident = False
            if self._lock is not None:
                to_release = self._lock
                self._lock = None
        WorkspaceGpuLock.release(to_release)
