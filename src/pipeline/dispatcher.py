"""Unified single-coordinator multi-GPU FIFO dispatcher shared by WebRuntime and CLI."""

from __future__ import annotations

import logging
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable

from core.errors import FatalCudaError, classify_job_error
from core.events import AppEvent, EventBus
from core.gpu import GpuTarget, SlotFileLockGuard
from core.store import JobStore
from pipeline.runner import JobRunResult, PipelineRunner

logger = logging.getLogger(__name__)

_ISOLATABLE_ERROR_CODES: frozenset[str] = frozenset({"CUDA_FATAL", "CUDA_ERROR"})


def safe_release_foreground(prefetch: Any | None, key: str | None) -> None:
    """Release a foreground AudioScheduler reservation without aborting terminal cleanup on failure."""
    if prefetch is None or not key:
        return
    try:
        prefetch.release_foreground(key)
    except Exception:
        logger.warning("Failed releasing foreground audio reservation for %s", key, exc_info=True)


def finalize_unhandled_claimed_job(
    store: JobStore,
    event_bus: EventBus | None,
    claimed: dict[str, Any],
    error: BaseException,
) -> dict[str, Any] | None:
    """Atomically transition an active claimed job to terminal failed/cancelled on unexpected worker error.

    Uses `finish_run(..., only_if_active=True)` inside a single SQLite transaction so already-finished
    (`done` / `export_failed` / `failed` / `cancelled`) jobs are never overwritten and `cancelling`
    preserves cancel priority. Shared identically by WebRuntime and CLI.
    """
    job_id = str(claimed.get("job_id") or "")
    run_id = str(claimed.get("run_id") or "")
    if not job_id or not run_id:
        return None
    err_code, err_msg = classify_job_error(error)
    try:
        rec = store.finish_run(
            job_id,
            run_id,
            status="failed",
            error_code=err_code,
            error_message=err_msg,
            only_if_active=True,
        )
    except Exception:
        logger.warning("Failed atomic terminal fallback for job %s (run %s)", job_id, run_id, exc_info=True)
        return None
    if rec is not None and event_bus is not None:
        event_bus.publish(
            AppEvent(
                kind="job",
                job_id=job_id,
                run_id=run_id,
                stage=str(rec["stage"]),
                label=str(rec["stage_label"]),
                percent=float(rec["progress"]),
                revision=int(rec["revision"]),
                epoch=store.epoch,
                extra={"job": rec},
            )
        )
    return rec


@dataclass
class DispatchSlot:
    """One execution slot bound to a dedicated GPU target, runner, and workspace lock guard."""

    slot_index: int
    runner: PipelineRunner
    target: GpuTarget | None = None
    lock_guard: SlotFileLockGuard | None = None
    busy: bool = False
    isolated: bool = False
    isolated_reason: str = ""

    @property
    def label(self) -> str:
        if self.runner.gpu_label:
            return self.runner.gpu_label
        if self.target is not None:
            return f"GPU #{self.slot_index + 1} ({self.target.name})"
        return f"GPU #{self.slot_index + 1}"


def _fatal_slot_error_reason(result: Any, error: BaseException | None) -> str:
    if isinstance(error, FatalCudaError):
        return str(error)
    if isinstance(result, JobRunResult) and result.status == "failed":
        if result.error_code in _ISOLATABLE_ERROR_CODES:
            return result.error_message or result.error_code
    return ""


class JobDispatcher:
    """Single coordinator + fixed ordered GPU slots + Future completion notifications.

    Guarantees:
    - Deterministic primary-GPU preference (lowest healthy free `slot_index` first).
    - Dynamic `worker_limit` enforcement (`GPU_MAX_WORKERS` 2 -> 1 or 1 -> 2 while running).
    - Cross-process non-blocking GPU lock arbitration (skips busy GPU, never blocks under queue/gate lock).
    - Centralized Future exception harvesting so worker exceptions never vanish silently.
    - Fatal GPU slot isolation when other healthy slots exist.
    """

    def __init__(
        self,
        slots: list[DispatchSlot],
        *,
        get_worker_limit: Callable[[], int],
        can_dispatch: Callable[[], bool] | None = None,
        has_pending: Callable[[], bool] | None = None,
        claim_next: Callable[[DispatchSlot], Any | None],
        execute_item: Callable[[DispatchSlot, Any], Any],
        on_item_done: Callable[[DispatchSlot, Any, Any, BaseException | None], None],
        on_claim_error: Callable[[DispatchSlot, BaseException], None] | None = None,
        on_slot_isolated: Callable[[DispatchSlot, str], None] | None = None,
        on_all_slots_isolated: Callable[[str], None] | None = None,
        has_peers: Callable[[], bool] | None = None,
        should_stop: Callable[[], bool] | None = None,
        stop_when_idle: bool = False,
        idle_poll_s: float = 1.0,
        lock_retry_s: float = 0.2,
        thread_name: str = "job-dispatcher",
    ) -> None:
        if not slots:
            raise ValueError("JobDispatcher requires at least one DispatchSlot")
        self._slots: list[DispatchSlot] = sorted(slots, key=lambda s: s.slot_index)
        self._get_worker_limit = get_worker_limit
        self._can_dispatch = can_dispatch
        self._has_pending = has_pending
        self._claim_next = claim_next
        self._execute_item = execute_item
        self._on_item_done = on_item_done
        self._on_claim_error = on_claim_error
        self._on_slot_isolated = on_slot_isolated
        self._on_all_slots_isolated = on_all_slots_isolated
        self._has_peers = has_peers
        self._should_stop = should_stop
        self._stop_when_idle = bool(stop_when_idle)
        self._idle_poll_s = max(0.05, float(idle_poll_s))
        self._lock_retry_s = max(0.05, float(lock_retry_s))
        self._thread_name = str(thread_name or "job-dispatcher")

        self._cv = threading.Condition(threading.Lock())
        self._completed: list[tuple[DispatchSlot, Any, Future[Any]]] = []
        self._in_flight: int = 0
        self._closed: bool = False
        self._all_isolated_notified: bool = False
        self._pool = ThreadPoolExecutor(
            max_workers=len(self._slots),
            thread_name_prefix=f"{self._thread_name}-slot",
        )
        self._thread: threading.Thread | None = None

    @property
    def thread(self) -> threading.Thread | None:
        return self._thread

    def notify(self) -> None:
        with self._cv:
            self._cv.notify_all()

    @property
    def all_slots_isolated(self) -> bool:
        with self._cv:
            return all(slot.isolated for slot in self._slots)

    def start(self) -> threading.Thread:
        with self._cv:
            if self._thread is not None and self._thread.is_alive():
                return self._thread
            t = threading.Thread(
                target=self._run_loop,
                name=self._thread_name,
                daemon=True,
            )
            self._thread = t
            t.start()
            return t

    def run_blocking(self) -> None:
        """Execute the dispatch loop synchronously on the calling thread (CLI mode)."""
        self._run_loop()

    def stop(self, *, wait: bool = True, timeout_s: float = 6.0) -> None:
        with self._cv:
            self._closed = True
            self._cv.notify_all()
            worker_t = self._thread
        if wait and worker_t is not None and worker_t.is_alive() and worker_t is not threading.current_thread():
            worker_t.join(timeout=max(0.5, float(timeout_s)))
        try:
            self._pool.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass

    def _enqueue_completion(self, slot: DispatchSlot, item: Any, fut: Future[Any]) -> None:
        with self._cv:
            self._completed.append((slot, item, fut))
            self._cv.notify_all()

    def _check_peers(self) -> bool:
        if self._has_peers is None:
            return False
        try:
            return bool(self._has_peers())
        except Exception:
            return False

    def _drain_completions(self) -> int:
        with self._cv:
            batch = list(self._completed)
            self._completed.clear()
        if not batch:
            return 0

        for slot, item, fut in batch:
            result: Any = None
            error: BaseException | None = None
            try:
                result = fut.result()
            except BaseException as exc:
                error = exc

            fatal_reason = _fatal_slot_error_reason(result, error)
            should_isolate = False
            healthy_others = 0
            if fatal_reason:
                with self._cv:
                    if not slot.isolated:
                        slot.isolated = True
                        slot.isolated_reason = fatal_reason
                        should_isolate = True
                        healthy_others = sum(1 for other in self._slots if not other.isolated)

            if slot.lock_guard is not None:
                try:
                    slot.lock_guard.release_for_job(
                        has_peers=self._check_peers(),
                        shutdown_asr=slot.runner.asr_worker.shutdown,
                    )
                except Exception:
                    logger.warning("Failed releasing workspace GPU lock for %s", slot.label, exc_info=True)

            with self._cv:
                slot.busy = False
                self._in_flight = max(0, self._in_flight - 1)
                self._cv.notify_all()

            if should_isolate and healthy_others >= 1:
                logger.warning(
                    "Isolated %s after fatal GPU error; remaining healthy GPUs will continue queue: %s",
                    slot.label,
                    fatal_reason,
                )
                if self._on_slot_isolated is not None:
                    try:
                        self._on_slot_isolated(slot, fatal_reason)
                    except Exception:
                        logger.debug("on_slot_isolated callback failed", exc_info=True)

            try:
                self._on_item_done(slot, item, result, error)
            except Exception:
                logger.exception("Unhandled error in dispatcher on_item_done callback for %s", slot.label)

            if should_isolate and healthy_others == 0 and not self._all_isolated_notified:
                self._all_isolated_notified = True
                logger.error("All GPU slots are now isolated after fatal hardware/driver error: %s", fatal_reason)
                if self._on_all_slots_isolated is not None:
                    try:
                        self._on_all_slots_isolated(fatal_reason)
                    except Exception:
                        logger.debug("on_all_slots_isolated callback failed", exc_info=True)

        return len(batch)

    def _run_loop(self) -> None:
        try:
            while True:
                self._drain_completions()

                with self._cv:
                    closed = self._closed
                    in_flight = self._in_flight
                stop_req = closed or (self._should_stop is not None and self._should_stop())

                if stop_req:
                    if in_flight == 0:
                        return
                    with self._cv:
                        if not self._completed:
                            self._cv.wait(timeout=self._lock_retry_s)
                    continue

                can_run = True if self._can_dispatch is None else bool(self._can_dispatch())
                if not can_run:
                    if self._stop_when_idle and in_flight == 0:
                        return
                    with self._cv:
                        if not self._completed:
                            self._cv.wait(timeout=self._lock_retry_s)
                    continue

                limit = max(1, min(len(self._slots), int(self._get_worker_limit())))
                busy_count = sum(1 for s in self._slots if s.busy)

                dispatched_any = False
                lock_contended = False
                queue_empty = False
                claim_failed = False

                while busy_count < limit:
                    if self._closed or (self._should_stop is not None and self._should_stop()):
                        break
                    if self._can_dispatch is not None and not self._can_dispatch():
                        break
                    if self._has_pending is not None and not self._has_pending():
                        queue_empty = True
                        break

                    launched_this_pass = False
                    for slot in self._slots:
                        if slot.busy or slot.isolated:
                            continue
                        if slot.lock_guard is not None and not slot.lock_guard.try_acquire_for_job():
                            lock_contended = True
                            continue

                        try:
                            item = self._claim_next(slot)
                        except BaseException as exc:
                            if slot.lock_guard is not None:
                                slot.lock_guard.release_without_job()
                            claim_failed = True
                            if self._on_claim_error is not None:
                                self._on_claim_error(slot, exc)
                            else:
                                logger.warning("Dispatcher claim_next failed on %s", slot.label, exc_info=True)
                            break

                        if item is None:
                            if slot.lock_guard is not None:
                                slot.lock_guard.release_without_job()
                            queue_empty = True
                            break

                        with self._cv:
                            slot.busy = True
                            self._in_flight += 1
                        busy_count += 1
                        dispatched_any = True
                        launched_this_pass = True
                        accepted: Future[bool] = Future()

                        def _guarded_execute(
                            _slot: DispatchSlot = slot,
                            _item: Any = item,
                            _gate: Future[bool] = accepted,
                        ) -> Any:
                            if not _gate.result():
                                return None
                            return self._execute_item(_slot, _item)

                        try:
                            fut = self._pool.submit(_guarded_execute)
                        except BaseException as exc:
                            accepted.set_result(False)
                            if slot.lock_guard is not None:
                                slot.lock_guard.release_without_job()
                            with self._cv:
                                slot.busy = False
                                self._in_flight = max(0, self._in_flight - 1)
                            busy_count -= 1
                            try:
                                self._on_item_done(slot, item, None, exc)
                            except Exception:
                                logger.exception("on_item_done failed after submit error")
                            break
                        else:
                            accepted.set_result(True)
                        fut.add_done_callback(
                            lambda f, s=slot, it=item: self._enqueue_completion(s, it, f)
                        )
                        break

                    if not launched_this_pass or queue_empty or claim_failed:
                        break

                if dispatched_any:
                    continue

                with self._cv:
                    in_flight = self._in_flight
                    has_done = bool(self._completed)
                if has_done:
                    continue

                if self._stop_when_idle and in_flight == 0:
                    stop_now = self._closed or (self._should_stop is not None and self._should_stop())
                    if stop_now or queue_empty:
                        return
                    if not lock_contended and not claim_failed:
                        # No free healthy slot and nothing in flight (e.g. every slot isolated)
                        if all(s.isolated for s in self._slots):
                            return

                wait_s = self._lock_retry_s if lock_contended else self._idle_poll_s
                with self._cv:
                    if not self._completed and not self._closed:
                        self._cv.wait(timeout=wait_s)
        finally:
            try:
                self._pool.shutdown(wait=True, cancel_futures=False)
            except Exception:
                pass
