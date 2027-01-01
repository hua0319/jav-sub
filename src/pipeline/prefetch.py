"""Single-Writer bounded audio prefetch scheduler shared by Web queue and CLI batch sessions.

Architecture invariants:
1. Single Writer: ALL scheduling state is owned and mutated exclusively by `_scheduler_loop()`.
   No RLock or Condition guards scheduling state; callers and workers only post `AudioEvent`s.
2. Non-blocking Scheduler Thread: `_scheduler_loop()` never runs FFprobe/FFmpeg and never waits for
   worker threads to exit; blocking waits happen only on caller threads via `Future`/`Event`.
3. Parallel Probing + Strict Queue-Order Admission: probes run in parallel, while `_reconcile()`
   admits extractions strictly in queue order (`PROBING` or low disk stops downstream admission).
4. Strict Resource Ownership: every attempt uses a unique `attempt_id` directory; its slot, disk
   reservation, and workspace lock remain held until its own `PROBE_DONE`/`EXTRACT_DONE` event.
"""

from __future__ import annotations

import itertools
import logging
import os
import queue
import re
import shutil
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path
from typing import Any

from filelock import FileLock, Timeout as FileLockTimeout

from core.errors import AppError, JobCancelledError
from core.events import AppEvent, EventBus
from core.media import (
    MediaProbeInfo,
    compute_media_fingerprint,
    extract_audio_16k_wav,
    get_wav_duration,
    is_network_media_path,
    is_valid_16k_wav,
    probe_media_info,
)
from core.paths import WorkspacePaths, replace_atomically
from core.settings import ConfigSnapshot
from pipeline.audio import (
    AudioPlan,
    PreparedAudio,
    compute_audio_config_signature,
    extract_audio_plan,
    probe_audio_plan,
    validate_audio_plan,
    validate_prepared_audio,
)
from pipeline.audio_budget import AudioDiskBudget

logger = logging.getLogger(__name__)

MAX_PREFETCH_CONCURRENCY = 3
AUTO_SLOW_EXTRACT_MIN_ELAPSED_S = 15.0
AUTO_SLOW_EXTRACT_MAX_SPEED_X = 50.0
AUTO_WAIT_HINT_MIN_S = 30.0
_SAFE_KEY_RE = re.compile(r"[^A-Za-z0-9._-]+")
_NO_FALLBACK = object()

__all__ = [
    "AUTO_SLOW_EXTRACT_MAX_SPEED_X",
    "AUTO_SLOW_EXTRACT_MIN_ELAPSED_S",
    "AUTO_WAIT_HINT_MIN_S",
    "MAX_PREFETCH_CONCURRENCY",
    "AudioPhase",
    "AudioScheduler",
    "PrefetchCandidate",
    "source_scope_key",
]


class AudioPhase(str, Enum):
    QUEUED = "queued"
    PROBING = "probing"
    PLANNED = "planned"
    EXTRACTING = "extracting"
    READY = "ready"
    FAILED = "failed"


class AudioEvent(Enum):
    QUEUE_CHANGED = auto()
    CLAIM_FG = auto()
    RELEASE_FG = auto()
    BEGIN_ACQUIRE = auto()
    ABORT_FG_WAIT = auto()
    FG_ADOPTED = auto()
    FG_CLEARANCE = auto()
    ABORT_FG_CLEARANCE = auto()
    FG_EXTRACT_DONE = auto()
    PROBE_DONE = auto()
    EXTRACT_DONE = auto()
    CANCEL = auto()
    PAUSE = auto()
    RESUME = auto()
    SHUTDOWN = auto()
    QUERY = auto()


@dataclass(frozen=True)
class PrefetchCandidate:
    key: str
    video_path: Path
    snapshot: ConfigSnapshot
    job_kind: str = "video"
    has_generation: bool = False
    display_name: str = ""

    @property
    def label(self) -> str:
        return self.display_name or self.video_path.name


@dataclass
class _AudioTask:
    key: str
    candidate: PrefetchCandidate
    priority_rank: int
    phase: AudioPhase = AudioPhase.QUEUED
    auto_mode: bool = False
    attempt_id: str = ""
    work_dir: Path | None = None
    plan: AudioPlan | None = None
    result: PreparedAudio | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event)


@dataclass
class _ActiveWorker:
    attempt_id: str
    key: str
    kind: str  # "probe" | "extract"
    priority_rank: int
    work_dir: Path | None
    cancel_event: threading.Event


@dataclass
class _FgWaiter:
    kind: str  # "probe" | "extract"
    key: str
    attempt_id: str
    started_at: float
    auto_mode: bool
    was_moved_next: bool
    future: Future[Any]


@dataclass
class _FgClearance:
    key: str
    plan: AudioPlan
    dest_dir: Path
    needs_disk: bool
    extract_cap: int
    fg_token: str
    future: Future[None]


def source_scope_key(video_path: Path | str) -> str:
    """Derive a lightweight source-scope key (UNC share, mapped drive, or top folder) for adaptive auto mode."""
    raw = os.fspath(video_path).strip()
    norm_slash = raw.replace("/", "\\")
    lower = norm_slash.lower()
    if lower.startswith("\\\\?\\unc\\"):
        parts = [p for p in norm_slash[8:].split("\\") if p]
        return f"unc://{parts[0].lower()}/{parts[1].lower()}" if len(parts) >= 2 else f"unc://{lower[8:]}"
    if norm_slash.startswith("\\\\"):
        parts = [p for p in norm_slash[2:].split("\\") if p]
        return f"unc://{parts[0].lower()}/{parts[1].lower()}" if len(parts) >= 2 else f"unc://{lower[2:]}"
    try:
        resolved = Path(video_path).resolve()
    except OSError:
        resolved = Path(video_path)
    if is_network_media_path(resolved) and resolved.drive:
        return f"netdrive:{resolved.drive.lower()}"
    parts = resolved.parts
    if len(parts) >= 2:
        return "root:" + os.path.normcase(str(Path(parts[0]) / parts[1]))
    return "root:" + os.path.normcase(str(resolved.parent))


def _safe_dir_name(key: str) -> str:
    cleaned = _SAFE_KEY_RE.sub("_", str(key or "").strip()).strip("._")
    return cleaned[:96] or "item"


def _cleanup_attempt_dir(attempt_dir: Path, *, stop_at: Path) -> None:
    shutil.rmtree(attempt_dir, ignore_errors=True)
    parent = attempt_dir.parent
    try:
        if parent != stop_at and parent.is_dir():
            parent.rmdir()
    except OSError:
        pass


def _abort_event_waiter(payload: Any, exc: BaseException) -> None:
    target = payload[-1] if isinstance(payload, tuple) and payload else payload
    if isinstance(target, Future) and not target.done():
        target.set_exception(exc)
    elif isinstance(target, threading.Event):
        target.set()


class AudioScheduler:
    """Single-Writer event-loop audio prefetch scheduler (zero locks on scheduling state)."""

    def __init__(
        self,
        paths: WorkspacePaths,
        *,
        event_bus: EventBus | None = None,
        candidate_provider: Callable[[], list[PrefetchCandidate]] | None = None,
        disk_reserve_margin_bytes: int | None = None,
        wait_hint_min_s: float = AUTO_WAIT_HINT_MIN_S,
        probe_fn: Callable[..., MediaProbeInfo] | None = None,
        extract_fn: Callable[..., Path] | None = None,
        fingerprint_fn: Callable[[Path], str] | None = None,
        wav_duration_fn: Callable[[Path], float] | None = None,
    ) -> None:
        self.paths = paths
        self.event_bus = event_bus
        self._candidate_provider = candidate_provider
        self._budget = AudioDiskBudget(reserve_margin_bytes=disk_reserve_margin_bytes)
        self._wait_hint_min_s = float(wait_hint_min_s)
        self._probe_fn = probe_fn
        self._extract_fn = extract_fn
        self._fingerprint_fn = fingerprint_fn
        self._wav_duration_fn = wav_duration_fn

        self._session_id = f"{os.getpid()}-{uuid.uuid4().hex[:8]}"
        self._session_dir = self.paths.prefetch_tmp_dir / self._session_id

        self._events: queue.SimpleQueue[tuple[AudioEvent, Any]] = queue.SimpleQueue()
        self._seq_counter = itertools.count(1)
        self._live_cancel_snapshot: tuple[threading.Event, ...] = ()
        self._loop_exited = threading.Event()

        self._probe_pool = ThreadPoolExecutor(max_workers=MAX_PREFETCH_CONCURRENCY, thread_name_prefix="audio-probe")
        self._extract_pool = ThreadPoolExecutor(max_workers=MAX_PREFETCH_CONCURRENCY, thread_name_prefix="audio-prefetch")

        # --- State owned EXCLUSIVELY by `_scheduler_loop()` ---
        self._queue: list[PrefetchCandidate] = []
        self._applied_queue_seq = 0
        self._tasks: dict[str, _AudioTask] = {}
        self._active_probes: dict[str, _ActiveWorker] = {}
        self._active_extracts: dict[str, _ActiveWorker] = {}
        self._failed_keys: set[str] = set()
        self._source_slow: dict[str, bool] = {}
        self._moved_next_keys: set[str] = set()

        self._fg_needs_budget: dict[str, bool] = {}
        self._fg_extract_tokens: dict[str, str] = {}
        self._fg_waiters: dict[str, _FgWaiter] = {}
        self._fg_clearances: list[_FgClearance] = []

        self._key_drain_waiters: dict[str, list[threading.Event]] = {}
        self._idle_waiters: list[threading.Event] = []
        self._shutdown_waiters: list[threading.Event] = []

        self._paused = False
        self._closed = False
        self._wait_hint_emitted = False
        self._low_disk_warned = False
        self._lock_busy_logged = False
        self._ws_lock: FileLock | None = None
        self._ws_lock_held = False

        self._thread = threading.Thread(target=self._scheduler_loop, name="audio-scheduler", daemon=True)
        self._thread.start()

    @property
    def session_dir(self) -> Path:
        return self._session_dir

    # ------------------------------------------------------------------
    # Single-Writer Event Loop (the ONLY writer of scheduler state)
    # ------------------------------------------------------------------

    def _scheduler_loop(self) -> None:
        try:
            while True:
                kind, payload = self._events.get()
                try:
                    self._handle_event(kind, payload)
                except Exception as exc:
                    logger.exception("Unhandled error in AudioScheduler handling %s", kind.name)
                    _abort_event_waiter(payload, exc)
                if self._closed and not self._active_probes and not self._active_extracts:
                    self._finalize_shutdown()
                    return
        finally:
            self._loop_exited.set()

    def _emit_log(self, message: str, *, level: str = "info") -> None:
        if self.event_bus is not None and message:
            self.event_bus.publish(AppEvent(kind="log", message=message, level=level))

    def _count_ready(self) -> int:
        return sum(1 for t in self._tasks.values() if t.phase == AudioPhase.READY)

    def _refresh_queue_from_provider(self) -> None:
        if self._candidate_provider is None:
            return
        try:
            self._queue = list(self._candidate_provider())
        except Exception:
            logger.warning("Failed to refresh audio prefetch queue snapshot", exc_info=True)

    def _try_acquire_ws_lock(self) -> bool:
        if self._ws_lock_held:
            return True
        try:
            self.paths.prefetch_lock_path.parent.mkdir(parents=True, exist_ok=True)
            lock = FileLock(str(self.paths.prefetch_lock_path), timeout=0.0)
            lock.acquire()
            self._ws_lock, self._ws_lock_held, self._lock_busy_logged = lock, True, False
            return True
        except FileLockTimeout:
            if not self._lock_busy_logged:
                self._lock_busy_logged = True
                logger.info("Skipping background audio prefetch: another workspace process holds prefetch lock.")
            return False
        except OSError as exc:
            logger.debug("Unable to acquire prefetch lock: %s", exc)
            return False

    def _release_ws_lock_if_idle(self, *, ignore_ready: bool = False) -> None:
        if not self._ws_lock_held or self._active_probes or self._active_extracts:
            return
        if not ignore_ready and self._count_ready() > 0:
            return
        self._ws_lock_held = False
        lock, self._ws_lock = self._ws_lock, None
        if lock is not None:
            try:
                lock.release()
            except OSError:
                pass

    def _effective_concurrency(self, video_path: Path, snapshot: ConfigSnapshot) -> tuple[int, bool]:
        cfg = snapshot.audio_prefetch_concurrency
        if isinstance(cfg, int):
            return (max(0, min(MAX_PREFETCH_CONCURRENCY, cfg)), False)
        if is_network_media_path(video_path):
            return (1, True)
        return (1 if self._source_slow.get(source_scope_key(video_path), False) else 0, True)

    def _record_sample(self, prepared: PreparedAudio) -> None:
        if prepared.from_cache or prepared.extract_elapsed_s <= 0.0 or prepared.wav_dur <= 0.0:
            return
        elapsed, dur = float(prepared.extract_elapsed_s), float(prepared.wav_dur)
        self._source_slow[source_scope_key(prepared.video_path)] = (
            elapsed >= AUTO_SLOW_EXTRACT_MIN_ELAPSED_S and (dur / elapsed) < AUTO_SLOW_EXTRACT_MAX_SPEED_X
        )

    def _has_active_workers_for_key(self, key: str) -> bool:
        return any(w.key == key for w in (*self._active_probes.values(), *self._active_extracts.values()))

    def _notify_drain_waiters(self, key: str | None = None) -> None:
        if key is not None and key in self._key_drain_waiters and not self._has_active_workers_for_key(key):
            for ev in self._key_drain_waiters.pop(key, ()):
                ev.set()
        if not self._active_probes and not self._active_extracts:
            for ev in self._idle_waiters:
                ev.set()
            self._idle_waiters.clear()
            for evs in self._key_drain_waiters.values():
                for ev in evs:
                    ev.set()
            self._key_drain_waiters.clear()

    # ------------------------------------------------------------------
    # Stateless Workers (never touch scheduler state; only emit events)
    # ------------------------------------------------------------------

    def _sync_cancel_snapshot(self) -> None:
        self._live_cancel_snapshot = tuple(
            w.cancel_event for w in (*self._active_probes.values(), *self._active_extracts.values())
        )

    def _launch_probe(self, task: _AudioTask) -> bool:
        attempt_id, cancel_ev = uuid.uuid4().hex[:8], threading.Event()
        task.phase, task.attempt_id, task.cancel_event = AudioPhase.PROBING, attempt_id, cancel_ev
        worker = _ActiveWorker(attempt_id, task.key, "probe", task.priority_rank, None, cancel_ev)
        self._active_probes[attempt_id] = worker
        self._sync_cancel_snapshot()
        try:
            self._probe_pool.submit(self._run_probe_worker, worker, task.candidate)
            return True
        except Exception as exc:
            cancel_ev.set()
            logger.warning("Failed to submit background audio probe for %s: %s", task.key, exc)
            self._active_probes.pop(attempt_id, None)
            self._sync_cancel_snapshot()
            task.phase, task.attempt_id = AudioPhase.FAILED, ""
            self._failed_keys.add(task.key)
            return False

    def _launch_extract(self, task: _AudioTask) -> bool:
        assert task.plan is not None and task.plan.estimated_bytes is not None
        attempt_id, cancel_ev = uuid.uuid4().hex[:8], threading.Event()
        work_dir = self._session_dir / _safe_dir_name(task.key) / attempt_id
        task.phase, task.attempt_id, task.work_dir, task.cancel_event = (
            AudioPhase.EXTRACTING,
            attempt_id,
            work_dir,
            cancel_ev,
        )
        self._budget.reserve(attempt_id, int(task.plan.estimated_bytes))
        worker = _ActiveWorker(attempt_id, task.key, "extract", task.priority_rank, work_dir, cancel_ev)
        self._active_extracts[attempt_id] = worker
        self._sync_cancel_snapshot()
        try:
            self._extract_pool.submit(self._run_extract_worker, worker, task.plan, task.candidate.label)
            return True
        except Exception as exc:
            cancel_ev.set()
            logger.warning("Failed to submit background audio extract for %s: %s", task.key, exc)
            self._active_extracts.pop(attempt_id, None)
            self._budget.release(attempt_id)
            self._sync_cancel_snapshot()
            _cleanup_attempt_dir(work_dir, stop_at=self._session_dir)
            task.phase, task.attempt_id, task.work_dir = AudioPhase.FAILED, "", None
            self._failed_keys.add(task.key)
            return False

    def _run_probe_worker(self, worker: _ActiveWorker, cand: PrefetchCandidate) -> None:
        plan, failed, cancelled = None, False, False
        try:
            if worker.cancel_event.is_set():
                raise JobCancelledError("预取探测已取消")
            if not cand.video_path.is_file():
                failed = True
            else:
                plan = probe_audio_plan(
                    cand.video_path,
                    cand.snapshot,
                    paths=self.paths,
                    cancel_event=worker.cancel_event,
                    probe_fn=self._probe_fn or probe_media_info,
                    fingerprint_fn=self._fingerprint_fn or compute_media_fingerprint,
                )
        except JobCancelledError:
            cancelled = True
        except Exception as exc:
            logger.info("Background audio probe deferred for %s: %s", worker.key, exc)
            failed = True
        finally:
            self._events.put(
                (AudioEvent.PROBE_DONE, (worker.attempt_id, worker.key, plan, failed, cancelled or worker.cancel_event.is_set()))
            )

    def _run_extract_worker(self, worker: _ActiveWorker, plan: AudioPlan, label: str) -> None:
        assert worker.work_dir is not None
        prepared, failed, cancelled = None, False, False
        try:
            if worker.cancel_event.is_set():
                raise JobCancelledError("预取提取已取消")
            prepared = extract_audio_plan(
                plan,
                worker.work_dir,
                paths=self.paths,
                cancel_event=worker.cancel_event,
                extract_fn=self._extract_fn or extract_audio_16k_wav,
                wav_duration_fn=self._wav_duration_fn or get_wav_duration,
            )
        except JobCancelledError:
            cancelled = True
        except Exception as exc:
            logger.info("Background audio prefetch deferred for %s: %s", worker.key, exc)
            failed = True
        finally:
            self._events.put(
                (
                    AudioEvent.EXTRACT_DONE,
                    (worker.attempt_id, worker.key, worker.work_dir, prepared, failed, cancelled or worker.cancel_event.is_set(), label),
                )
            )

    # ------------------------------------------------------------------
    # Centralized Admission & Foreground Clearance (Scheduler Thread Only)
    # ------------------------------------------------------------------

    def _try_grant_fg_clearance(self) -> None:
        while self._fg_clearances:
            clr = self._fg_clearances[0]
            if clr.future.done():
                self._fg_clearances.pop(0)
                continue

            fg_active = len(self._fg_extract_tokens)
            bg_active = len(self._active_extracts)
            over_slots = (fg_active + bg_active + 1) > clr.extract_cap
            over_disk_with_bg = (
                clr.needs_disk
                and bool(self._active_extracts)
                and not self._budget.background_fits_with_foreground(
                    clr.dest_dir, clr.plan, fg_token=clr.fg_token
                )
            )

            # Tier 1: Enforce `F + B + 1 <= extract_cap` and 2 GiB background disk safety margin.
            if over_slots or over_disk_with_bg:
                uncancelled_bg = sorted(
                    (
                        w
                        for w in self._active_extracts.values()
                        if not w.cancel_event.is_set() and w.key not in self._fg_waiters
                    ),
                    key=lambda w: w.priority_rank,
                    reverse=True,
                )
                if uncancelled_bg:
                    needed_free = (fg_active + bg_active + 1) - clr.extract_cap if over_slots else 0
                    to_evict = max(1 if over_disk_with_bg else 0, needed_free)
                    for victim in uncancelled_bg[:to_evict]:
                        t = self._tasks.get(victim.key)
                        if t is not None and t.attempt_id == victim.attempt_id:
                            self._tasks.pop(victim.key, None)
                        victim.cancel_event.set()
                return  # Wait asynchronously for `EXTRACT_DONE` or `FG_EXTRACT_DONE` to call `_reconcile()`.

            # Tier 2: Reclaim lowest-priority READY audio if disk is insufficient for foreground itself.
            if clr.needs_disk:
                reclaim_target, hard_min_free = self._budget.foreground_targets(clr.plan)
                while True:
                    free_b = self._budget.probe_free_bytes(clr.dest_dir)
                    other_res = self._budget.reserved_excluding(clr.fg_token)
                    if free_b is None or (free_b - other_res) >= reclaim_target:
                        break
                    ready_tasks = sorted(
                        (
                            t
                            for t in self._tasks.values()
                            if t.phase == AudioPhase.READY and t.key not in self._fg_needs_budget
                        ),
                        key=lambda t: t.priority_rank,
                        reverse=True,
                    )
                    if not ready_tasks:
                        break
                    victim = ready_tasks[0]
                    if victim.work_dir is not None:
                        _cleanup_attempt_dir(victim.work_dir, stop_at=self._session_dir)
                    logger.info(
                        "Reclaimed ready prefetched audio (%s) to free disk space for foreground.",
                        victim.candidate.label,
                    )
                    victim.phase = AudioPhase.PLANNED if victim.plan is not None else AudioPhase.QUEUED
                    victim.result, victim.work_dir = None, None

                free_final = self._budget.probe_free_bytes(clr.dest_dir)
                other_res_final = self._budget.reserved_excluding(clr.fg_token)
                eff_free = (free_final - other_res_final) if free_final is not None else None
                if hard_min_free is not None and eff_free is not None and eff_free < hard_min_free:
                    # Wait for another active foreground's reservation to settle if raw free disk is still sufficient.
                    if fg_active > 0 and free_final is not None and free_final >= hard_min_free:
                        return
                    self._fg_clearances.pop(0)
                    if clr.key in self._fg_needs_budget:
                        self._fg_needs_budget[clr.key] = False
                    label = "超长音频" if clr.plan.use_raw_pcm else "音频"
                    clr.future.set_exception(
                        AppError(
                            "INSUFFICIENT_DISK_SPACE",
                            f"临时目录所在磁盘剩余空间不足（提取{label}需约 {hard_min_free / (1024**3):.2f} GiB，当前可用 {max(0, eff_free) / (1024**3):.2f} GiB）。",
                        )
                    )
                    continue

            # Atomic admission: reserve slot and disk budget strictly upon grant.
            self._fg_clearances.pop(0)
            self._fg_extract_tokens[clr.fg_token] = clr.key
            if clr.needs_disk and clr.plan.estimated_bytes is not None:
                self._budget.reserve(clr.fg_token, int(clr.plan.estimated_bytes))
            if clr.key in self._fg_needs_budget:
                self._fg_needs_budget[clr.key] = False
            self._refresh_queue_from_provider()
            clr.future.set_result(None)

    def _reconcile(self) -> int:
        started = 0
        # 1. Sync tasks with latest ordered queue snapshot (foreground tasks stay protected).
        queue_by_key = {c.key: (idx, c) for idx, c in enumerate(self._queue)}
        for k, task in list(self._tasks.items()):
            if k in self._fg_needs_budget:
                continue
            if k not in queue_by_key:
                self._tasks.pop(k, None)
                if task.phase == AudioPhase.READY and task.work_dir is not None:
                    _cleanup_attempt_dir(task.work_dir, stop_at=self._session_dir)
                else:
                    task.cancel_event.set()
            else:
                idx, cand = queue_by_key[k]
                task.priority_rank, task.candidate = idx, cand
                for pool_map in (self._active_extracts, self._active_probes):
                    if task.attempt_id in pool_map:
                        pool_map[task.attempt_id].priority_rank = idx
                if (
                    task.phase == AudioPhase.PLANNED
                    and task.plan is not None
                    and task.plan.config_sig != compute_audio_config_signature(cand.snapshot)
                ):
                    task.plan, task.phase = None, AudioPhase.QUEUED

        # 2. Foreground clearance always precedes background admission.
        self._try_grant_fg_clearance()

        # 3. Paused / closed guard.
        if self._closed or self._paused:
            for w in (*self._active_probes.values(), *self._active_extracts.values()):
                w.cancel_event.set()
            self._release_ws_lock_if_idle(ignore_ready=self._paused)
            return 0

        # 4. Block background admission while any foreground hasn't confirmed its disk budget/clearance.
        if any(self._fg_needs_budget.values()) or self._fg_clearances:
            self._release_ws_lock_if_idle()
            return 0

        # 5A. Launch bounded parallel probes for eligible head queued candidates.
        for idx, cand in enumerate(self._queue):
            if cand.key in self._fg_needs_budget or cand.job_kind != "video" or cand.has_generation or cand.key in self._failed_keys:
                continue
            eff_n, is_auto = self._effective_concurrency(cand.video_path, cand.snapshot)
            if eff_n <= 0:
                continue
            task = self._tasks.get(cand.key)
            if task is None:
                task = _AudioTask(cand.key, cand, idx, auto_mode=is_auto)
                self._tasks[cand.key] = task
            else:
                task.auto_mode = is_auto
            if task.phase != AudioPhase.QUEUED:
                continue
            planned_bg = sum(1 for t in self._tasks.values() if t.phase == AudioPhase.PLANNED and t.key not in self._fg_needs_budget)
            if len(self._active_probes) + len(self._active_extracts) + self._count_ready() + planned_bg >= eff_n:
                break
            if not self._try_acquire_ws_lock():
                break
            if not self._launch_probe(task):
                break
            started += 1

        # 5B. Strict queue-order extraction admission (probe completion order never changes admission).
        fg_extracting = len(self._fg_extract_tokens)
        for cand in self._queue:
            if cand.key in self._fg_needs_budget or cand.job_kind != "video" or cand.has_generation or cand.key in self._failed_keys:
                continue
            eff_n, _is_auto = self._effective_concurrency(cand.video_path, cand.snapshot)
            if eff_n <= 0:
                continue
            task = self._tasks.get(cand.key)
            if task is None or task.phase in (AudioPhase.FAILED, AudioPhase.READY, AudioPhase.EXTRACTING):
                continue
            if task.phase in (AudioPhase.QUEUED, AudioPhase.PROBING):
                break  # Head-of-line order: never admit lower-priority task while head is probing.
            b_cnt, r_cnt = len(self._active_extracts), self._count_ready()
            if b_cnt + r_cnt >= eff_n or fg_extracting + b_cnt >= eff_n:
                break
            plan = task.plan
            if plan is None or plan.estimated_bytes is None or plan.estimated_bytes <= 0:
                task.phase = AudioPhase.FAILED
                self._failed_keys.add(cand.key)
                continue
            if not self._budget.can_reserve_background(self._session_dir, plan):
                if not self._low_disk_warned:
                    self._low_disk_warned = True
                    self._emit_log("临时磁盘空间不足，已跳过后台音频准备。", level="warn")
                break  # Head-of-line disk guarantee: never leapfrog to smaller downstream task.
            if not self._try_acquire_ws_lock():
                break
            if not self._launch_extract(task):
                break
            started += 1
            self._emit_log(f"正在后台准备后续任务音频（{len(self._active_extracts)}/{eff_n}）：{cand.label}")

        self._release_ws_lock_if_idle()
        return started

    # ------------------------------------------------------------------
    # Event Handlers (Scheduler Thread Only)
    # ------------------------------------------------------------------

    def _handle_event(self, kind: AudioEvent, payload: Any) -> None:
        if kind == AudioEvent.QUERY:
            fn, reply = payload
            try:
                reply.set_result(fn())
            except BaseException as exc:
                reply.set_exception(exc)
        elif kind == AudioEvent.QUEUE_CHANGED:
            cands, seq, reply = payload
            if self._closed:
                if reply is not None and not reply.done():
                    reply.set_result(0)
                return
            if cands is not None:
                if seq >= self._applied_queue_seq:
                    self._applied_queue_seq = seq
                    self._queue = list(cands)
            elif self._candidate_provider is not None:
                self._applied_queue_seq = max(self._applied_queue_seq, seq)
                self._refresh_queue_from_provider()
            started = self._reconcile()
            if reply is not None and not reply.done():
                reply.set_result(started)
        elif kind == AudioEvent.CLAIM_FG:
            k, needs_audio = payload
            self._failed_keys.discard(k)
            self._queue = [c for c in self._queue if c.key != k]
            task = self._tasks.get(k)
            self._fg_needs_budget[k] = needs_audio and (
                task is None or task.phase not in (AudioPhase.EXTRACTING, AudioPhase.READY)
            )
            self._reconcile()
        elif kind == AudioEvent.RELEASE_FG:
            k, reply = payload
            self._queue = [c for c in self._queue if c.key != k]
            if k in self._fg_needs_budget:
                self._fg_needs_budget.pop(k, None)
                self._low_disk_warned = False
            waiter = self._fg_waiters.pop(k, None)
            if waiter is not None and not waiter.future.done():
                waiter.future.set_result(None)
            remaining_clearances: list[_FgClearance] = []
            for clr in self._fg_clearances:
                if clr.key == k:
                    self._budget.release(clr.fg_token)
                    self._fg_extract_tokens.pop(clr.fg_token, None)
                    if not clr.future.done():
                        clr.future.set_exception(JobCancelledError("任务已释放"))
                else:
                    remaining_clearances.append(clr)
            self._fg_clearances = remaining_clearances
            for tok in [t for t, owner in self._fg_extract_tokens.items() if owner == k]:
                self._fg_extract_tokens.pop(tok, None)
                self._budget.release(tok)
            self._reconcile()
            if reply is not None and not reply.done():
                reply.set_result(None)
        elif kind == AudioEvent.BEGIN_ACQUIRE:
            self._on_begin_acquire(*payload)
        elif kind == AudioEvent.ABORT_FG_WAIT:
            k = payload
            self._fg_waiters.pop(k, None)
            t = self._tasks.pop(k, None)
            if t is not None:
                t.cancel_event.set()
            for w in (*self._active_probes.values(), *self._active_extracts.values()):
                if w.key == k:
                    w.cancel_event.set()
            self._reconcile()
        elif kind == AudioEvent.FG_ADOPTED:
            k, waited_in_flight, auto_mode, wait_s, was_moved_next, snapshot, reply = payload
            if k in self._fg_needs_budget:
                self._fg_needs_budget[k] = False
            if (
                waited_in_flight
                and auto_mode
                and snapshot.audio_prefetch_concurrency == "auto"
                and wait_s >= self._wait_hint_min_s
                and not was_moved_next
                and not self._paused
                and not self._wait_hint_emitted
            ):
                self._wait_hint_emitted = True
                self._emit_log(
                    f"音频准备使当前任务额外等待了 {int(round(wait_s))} 秒。"
                    "如果使用支持多连接提速的网盘，可尝试将 AUDIO_PREFETCH_CONCURRENCY 调整为 2 或 3。"
                )
            self._refresh_queue_from_provider()
            self._reconcile()
            if reply is not None and not reply.done():
                reply.set_result(None)
        elif kind == AudioEvent.FG_CLEARANCE:
            k, plan, dest_dir, needs_disk, eff_n, fg_token, reply = payload
            if self._closed:
                reply.set_exception(JobCancelledError("调度器已关闭"))
                return
            self._fg_clearances.append(_FgClearance(k, plan, dest_dir, needs_disk, max(1, eff_n), fg_token, reply))
            self._reconcile()
        elif kind == AudioEvent.ABORT_FG_CLEARANCE:
            k, fg_token = payload
            self._fg_clearances = [c for c in self._fg_clearances if c.fg_token != fg_token]
            self._budget.release(fg_token)
            self._fg_extract_tokens.pop(fg_token, None)
            if k in self._fg_needs_budget:
                self._fg_needs_budget[k] = False
            self._reconcile()
        elif kind == AudioEvent.FG_EXTRACT_DONE:
            k, fg_token, prepared, reply = payload
            self._budget.release(fg_token)
            self._fg_extract_tokens.pop(fg_token, None)
            if k in self._fg_needs_budget:
                self._fg_needs_budget[k] = False
            if prepared is not None:
                self._record_sample(prepared)
            self._refresh_queue_from_provider()
            self._reconcile()
            if reply is not None and not reply.done():
                reply.set_result(None)
        elif kind == AudioEvent.PROBE_DONE:
            self._on_probe_done(*payload)
        elif kind == AudioEvent.EXTRACT_DONE:
            self._on_extract_done(*payload)
        elif kind == AudioEvent.CANCEL:
            self._on_cancel(*payload)
        elif kind == AudioEvent.PAUSE:
            self._on_pause(payload)
        elif kind == AudioEvent.RESUME:
            if not self._closed:
                self._paused, self._low_disk_warned = False, False
                self._refresh_queue_from_provider()
                self._reconcile()
        elif kind == AudioEvent.SHUTDOWN:
            self._on_shutdown(payload)

    def _on_begin_acquire(self, k: str, reply: Future[tuple[str, Any, bool]]) -> None:
        if self._closed:
            reply.set_exception(JobCancelledError("调度器已关闭"))
            return
        owned_fg = k not in self._fg_needs_budget
        self._fg_needs_budget.setdefault(k, False)
        self._failed_keys.discard(k)
        self._queue = [c for c in self._queue if c.key != k]
        was_moved_next = k in self._moved_next_keys
        self._moved_next_keys.discard(k)
        task = self._tasks.get(k)
        if task is not None and task.phase == AudioPhase.READY:
            self._fg_needs_budget[k] = True  # Cleared on FG_ADOPTED; protects fallback if adoption fails.
            self._tasks.pop(k, None)
            reply.set_result(("ready", (task.result, task.work_dir, False, 0.0, task.auto_mode, was_moved_next), owned_fg))
        elif task is not None and task.phase == AudioPhase.EXTRACTING and not task.cancel_event.is_set():
            wf: Future[Any] = Future()
            self._fg_waiters[k] = _FgWaiter("extract", k, task.attempt_id, time.monotonic(), task.auto_mode, was_moved_next, wf)
            reply.set_result(("wait_extract", wf, owned_fg))
        elif task is not None and task.phase == AudioPhase.PROBING and not task.cancel_event.is_set():
            self._fg_needs_budget[k] = True
            wf = Future()
            self._fg_waiters[k] = _FgWaiter("probe", k, task.attempt_id, time.monotonic(), task.auto_mode, was_moved_next, wf)
            reply.set_result(("wait_probe", wf, owned_fg))
        elif task is not None and task.plan is not None and task.phase in (AudioPhase.PLANNED, AudioPhase.EXTRACTING):
            self._fg_needs_budget[k] = True
            plan = task.plan
            self._tasks.pop(k, None)
            reply.set_result(("planned", plan, owned_fg))
        else:
            self._fg_needs_budget[k] = True
            if task is not None:
                self._tasks.pop(k, None)
            reply.set_result(("need_probe", None, owned_fg))

    def _on_probe_done(self, attempt_id: str, key: str, plan: AudioPlan | None, failed: bool, cancelled: bool) -> None:
        self._active_probes.pop(attempt_id, None)
        self._sync_cancel_snapshot()
        task = self._tasks.get(key)
        plan_for_waiter: AudioPlan | None = None
        if task is not None and task.attempt_id == attempt_id and task.phase == AudioPhase.PROBING:
            if plan is not None and not cancelled and not self._closed:
                task.plan, task.phase, plan_for_waiter = plan, AudioPhase.PLANNED, plan
            elif failed:
                task.phase = AudioPhase.FAILED
                self._failed_keys.add(key)
            else:
                task.phase = AudioPhase.QUEUED
        waiter = self._fg_waiters.get(key)
        if waiter is not None and waiter.kind == "probe" and waiter.attempt_id == attempt_id:
            self._fg_waiters.pop(key, None)
            self._tasks.pop(key, None)
            if not waiter.future.done():
                waiter.future.set_result(plan_for_waiter)
        self._reconcile()
        self._notify_drain_waiters(key)

    def _on_extract_done(
        self,
        attempt_id: str,
        key: str,
        work_dir: Path,
        prepared: PreparedAudio | None,
        failed: bool,
        cancelled: bool,
        label: str,
    ) -> None:
        self._budget.release(attempt_id)
        self._active_extracts.pop(attempt_id, None)
        self._sync_cancel_snapshot()
        task = self._tasks.get(key)
        promoted = False
        if task is not None and task.attempt_id == attempt_id and task.phase == AudioPhase.EXTRACTING:
            if prepared is not None and not cancelled and not self._closed:
                task.result, task.phase, self._low_disk_warned, promoted = prepared, AudioPhase.READY, False, True
            elif failed:
                task.phase, task.work_dir = AudioPhase.FAILED, None
                self._failed_keys.add(key)
            else:
                task.phase = AudioPhase.PLANNED if task.plan is not None else AudioPhase.QUEUED
                task.work_dir = None
        if promoted and prepared is not None:
            self._record_sample(prepared)
            self._emit_log(f"后续任务音频已准备完成：{label}")
        else:
            _cleanup_attempt_dir(work_dir, stop_at=self._session_dir)

        waiter = self._fg_waiters.get(key)
        if waiter is not None and waiter.kind == "extract" and waiter.attempt_id == attempt_id:
            self._fg_waiters.pop(key, None)
            if key in self._fg_needs_budget:
                self._fg_needs_budget[key] = True  # Cleared on FG_ADOPTED; protects fallback if adoption fails or extract failed.
            wait_s = max(0.0, time.monotonic() - waiter.started_at)
            if promoted and prepared is not None:
                self._tasks.pop(key, None)
                payload: Any = (prepared, work_dir, True, wait_s, waiter.auto_mode, waiter.was_moved_next)
            else:
                payload = None
            if not waiter.future.done():
                waiter.future.set_result(payload)
        self._reconcile()
        self._notify_drain_waiters(key)

    def _on_cancel(self, k: str, done_ev: threading.Event) -> None:
        self._failed_keys.discard(k)
        self._moved_next_keys.discard(k)
        self._queue = [c for c in self._queue if c.key != k]
        task = self._tasks.pop(k, None)
        if task is not None:
            if task.phase == AudioPhase.READY and task.work_dir is not None:
                _cleanup_attempt_dir(task.work_dir, stop_at=self._session_dir)
            else:
                task.cancel_event.set()
        for w in (*self._active_probes.values(), *self._active_extracts.values()):
            if w.key == k:
                w.cancel_event.set()
        self._reconcile()
        if self._has_active_workers_for_key(k):
            self._key_drain_waiters.setdefault(k, []).append(done_ev)
        else:
            done_ev.set()

    def _on_pause(self, done_ev: threading.Event | None) -> None:
        self._paused = True
        for t in self._tasks.values():
            if t.phase in (AudioPhase.PROBING, AudioPhase.EXTRACTING):
                t.cancel_event.set()
        for w in (*self._active_probes.values(), *self._active_extracts.values()):
            w.cancel_event.set()
        self._reconcile()
        if done_ev is not None:
            if self._active_probes or self._active_extracts:
                self._idle_waiters.append(done_ev)
            else:
                done_ev.set()

    def _on_shutdown(self, done_ev: threading.Event) -> None:
        self._closed, self._paused = True, True
        self._shutdown_waiters.append(done_ev)
        for waiter in self._fg_waiters.values():
            if not waiter.future.done():
                waiter.future.set_exception(JobCancelledError("调度器已关闭"))
        self._fg_waiters.clear()
        for clr in self._fg_clearances:
            if not clr.future.done():
                clr.future.set_exception(JobCancelledError("调度器已关闭"))
        self._fg_clearances.clear()
        for t in self._tasks.values():
            t.cancel_event.set()
            if t.phase == AudioPhase.READY and t.work_dir is not None:
                _cleanup_attempt_dir(t.work_dir, stop_at=self._session_dir)
        self._tasks.clear()
        for w in (*self._active_probes.values(), *self._active_extracts.values()):
            w.cancel_event.set()

    def _finalize_shutdown(self) -> None:
        self._release_ws_lock_if_idle(ignore_ready=True)
        shutil.rmtree(self._session_dir, ignore_errors=True)
        for pool in (self._probe_pool, self._extract_pool):
            try:
                pool.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass
        self._notify_drain_waiters()
        for ev in self._shutdown_waiters:
            ev.set()
        self._shutdown_waiters.clear()

    # ------------------------------------------------------------------
    # Public Thread-Safe Intent API (posts events; never mutates state)
    # ------------------------------------------------------------------

    def _wait_future(
        self,
        fut: Future[Any],
        cancel_event: threading.Event | None = None,
        *,
        on_cancel: Callable[[], None] | None = None,
        fallback_on_exit: Any = _NO_FALLBACK,
    ) -> Any:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                if on_cancel is not None:
                    on_cancel()
                raise JobCancelledError("任务已取消")
            try:
                return fut.result(timeout=0.05)
            except FutureTimeoutError:
                if fut.done():
                    return fut.result()
                if self._loop_exited.is_set():
                    if fut.done():
                        return fut.result()
                    if fallback_on_exit is not _NO_FALLBACK:
                        return fallback_on_exit
                    raise JobCancelledError("调度器已关闭") from None

    def _query(self, fn: Callable[[], Any], fallback: Any) -> Any:
        if self._loop_exited.is_set():
            return fallback
        fut: Future[Any] = Future()
        self._events.put((AudioEvent.QUERY, (fn, fut)))
        return self._wait_future(fut, fallback_on_exit=fallback)

    def is_paused(self) -> bool:
        return bool(self._query(lambda: self._paused, True))

    def has_active_workers(self) -> bool:
        return bool(self._query(lambda: bool(self._active_extracts or self._active_probes), False))

    def is_workspace_lock_held(self) -> bool:
        return bool(self._query(lambda: self._ws_lock_held, False))

    def task_phase(self, key: str) -> AudioPhase | None:
        return self._query(lambda: self._tasks[key].phase if key in self._tasks else None, None)

    def task_work_dir(self, key: str) -> Path | None:
        return self._query(lambda: self._tasks[key].work_dir if key in self._tasks else None, None)

    def task_result(self, key: str) -> PreparedAudio | None:
        return self._query(lambda: self._tasks[key].result if key in self._tasks else None, None)

    def ready_keys(self) -> set[str]:
        return set(self._query(lambda: {k for k, t in self._tasks.items() if t.phase == AudioPhase.READY}, set()))

    def stats(self) -> dict[str, int]:
        empty = {"foreground_extracting": 0, "probing": 0, "extracting": 0, "ready": 0, "reserved_bytes": 0}
        return self._query(
            lambda: {
                "foreground_extracting": len(self._fg_extract_tokens),
                "probing": len(self._active_probes),
                "extracting": len(self._active_extracts),
                "ready": self._count_ready(),
                "reserved_bytes": self._budget.total_reserved(),
            },
            empty,
        )

    def set_candidate_provider(self, provider: Callable[[], list[PrefetchCandidate]] | None) -> None:
        self._query(lambda: setattr(self, "_candidate_provider", provider), None)

    def mark_moved_next(self, key: str) -> None:
        self._query(lambda: self._moved_next_keys.add(str(key)), None)

    def effective_concurrency_for(self, video_path: Path, snapshot: ConfigSnapshot) -> tuple[int, bool]:
        return self._query(lambda: self._effective_concurrency(video_path, snapshot), (0, True))

    def record_extraction_sample(self, prepared: PreparedAudio) -> None:
        self._query(lambda: self._record_sample(prepared), None)

    def update_queue(
        self,
        candidates: list[PrefetchCandidate] | None = None,
        *,
        snapshot_seq: int | None = None,
    ) -> int:
        if self._loop_exited.is_set():
            return 0
        seq = next(self._seq_counter) if snapshot_seq is None else int(snapshot_seq)
        reply: Future[int] = Future()
        self._events.put((AudioEvent.QUEUE_CHANGED, (list(candidates) if candidates is not None else None, seq, reply)))
        return int(self._wait_future(reply, fallback_on_exit=0))

    def claim_foreground(self, key: str, *, needs_audio: bool = True) -> None:
        if not self._loop_exited.is_set():
            self._events.put((AudioEvent.CLAIM_FG, (str(key), bool(needs_audio))))

    def release_foreground(self, key: str) -> None:
        if self._loop_exited.is_set():
            return
        reply: Future[None] = Future()
        self._events.put((AudioEvent.RELEASE_FG, (str(key), reply)))
        self._wait_future(reply, fallback_on_exit=None)

    def acquire_audio(
        self,
        key: str,
        video_path: Path,
        target_audio_dir: Path,
        snapshot: ConfigSnapshot,
        *,
        cancel_event: threading.Event | None = None,
        on_progress: Callable[[float], None] | None = None,
        on_status: Callable[[str], None] | None = None,
        on_warning: Callable[[str], None] | None = None,
        before_extract: Callable[[MediaProbeInfo, Path, int | None], None] | None = None,
        on_wait_prefetch: Callable[[], None] | None = None,
        probe_fn: Callable[..., MediaProbeInfo] | None = None,
        extract_fn: Callable[..., Path] | None = None,
        fingerprint_fn: Callable[[Path], str] | None = None,
        wav_duration_fn: Callable[[Path], float] | None = None,
    ) -> PreparedAudio:
        """Acquire prepared audio for foreground `key` with strict slot & disk priority."""
        p_fn = probe_fn or self._probe_fn or probe_media_info
        e_fn = extract_fn or self._extract_fn or extract_audio_16k_wav
        fp_fn = fingerprint_fn or self._fingerprint_fn or compute_media_fingerprint
        wd_fn = wav_duration_fn or self._wav_duration_fn or get_wav_duration
        k = str(key)

        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("任务已取消")

        begin_fut: Future[tuple[str, Any, bool]] = Future()
        self._events.put((AudioEvent.BEGIN_ACQUIRE, (k, begin_fut)))
        begin_res = self._wait_future(begin_fut, fallback_on_exit=None)
        if begin_res is None:
            raise JobCancelledError("调度器已关闭")
        state_kind, payload, owned_fg = begin_res

        def _cleanup_late_extract_delivery(fut: Future[Any]) -> None:
            if not fut.cancelled() and fut.exception() is None:
                delivered = fut.result()
                if delivered is not None and delivered[1] is not None:
                    _cleanup_attempt_dir(delivered[1], stop_at=self._session_dir)

        try:
            if cancel_event is not None and cancel_event.is_set():
                if state_kind == "ready" and payload[1] is not None:
                    _cleanup_attempt_dir(payload[1], stop_at=self._session_dir)
                elif state_kind in ("wait_extract", "wait_probe"):
                    self._events.put((AudioEvent.ABORT_FG_WAIT, k))
                    if state_kind == "wait_extract":
                        payload.add_done_callback(_cleanup_late_extract_delivery)
                raise JobCancelledError("任务已取消")

            ready_tuple: tuple[Any, ...] | None = None
            reused_plan: AudioPlan | None = None

            if state_kind == "ready":
                ready_tuple = payload
            elif state_kind == "wait_extract":
                if on_wait_prefetch is not None:
                    on_wait_prefetch()
                if on_status is not None:
                    on_status("正在等待后台音频准备完成...")
                try:
                    ready_tuple = self._wait_future(
                        payload, cancel_event, on_cancel=lambda: self._events.put((AudioEvent.ABORT_FG_WAIT, k))
                    )
                except JobCancelledError:
                    payload.add_done_callback(_cleanup_late_extract_delivery)
                    raise
            elif state_kind == "wait_probe":
                reused_plan = self._wait_future(
                    payload, cancel_event, on_cancel=lambda: self._events.put((AudioEvent.ABORT_FG_WAIT, k))
                )
            elif state_kind == "planned":
                reused_plan = payload

            if ready_tuple is not None:
                prepared, work_dir, waited_in_flight, wait_s, auto_mode, was_moved_next = ready_tuple
                if prepared is not None and work_dir is not None:
                    if validate_prepared_audio(prepared, video_path, snapshot, fingerprint_fn=fp_fn):
                        adopted_wav: Path | None = None
                        try:
                            dest_wav = Path(target_audio_dir) / prepared.wav_name
                            dest_wav.parent.mkdir(parents=True, exist_ok=True)
                            if not is_valid_16k_wav(dest_wav):
                                replace_atomically(prepared.wav_path, dest_wav)
                            adopted_wav = dest_wav
                        except OSError as exc:
                            logger.warning("Failed to adopt prefetched audio for %s; falling back: %s", k, exc)
                            if on_warning is not None:
                                on_warning("复用后台准备的音频失败，已回退常规提取流程。")
                        finally:
                            _cleanup_attempt_dir(work_dir, stop_at=self._session_dir)

                        if adopted_wav is not None:
                            adopted = PreparedAudio(**{**prepared.__dict__, "wav_path": adopted_wav})
                            if on_status is not None:
                                on_status("已复用后台准备的音频")
                            if on_progress is not None:
                                on_progress(1.0)
                            adopted_ack: Future[None] = Future()
                            self._events.put(
                                (
                                    AudioEvent.FG_ADOPTED,
                                    (k, waited_in_flight, auto_mode, wait_s, was_moved_next, snapshot, adopted_ack),
                                )
                            )
                            self._wait_future(adopted_ack, fallback_on_exit=None)
                            return adopted
                    else:
                        _cleanup_attempt_dir(work_dir, stop_at=self._session_dir)

            if cancel_event is not None and cancel_event.is_set():
                raise JobCancelledError("任务已取消")

            if reused_plan is not None and not validate_audio_plan(reused_plan, video_path, snapshot, fingerprint_fn=fp_fn):
                reused_plan = None

            plan = reused_plan
            if plan is None:
                plan = probe_audio_plan(
                    video_path,
                    snapshot,
                    paths=self.paths,
                    cancel_event=cancel_event,
                    on_status=on_status,
                    probe_fn=p_fn,
                    fingerprint_fn=fp_fn,
                )
            elif len(plan.media_info.audio_streams) > 1 and plan.media_info.selected_audio is not None and on_status is not None:
                sel = plan.media_info.selected_audio
                desc_parts = [p for p in (sel.language, sel.title) if p]
                track_desc = f"（{' / '.join(desc_parts)}）" if desc_parts else ""
                on_status(f"检测到 {len(plan.media_info.audio_streams)} 条音轨，自动选择音轨 #{sel.audio_ordinal + 1}{track_desc}")

            eff_n, _is_auto = self.effective_concurrency_for(video_path, snapshot)
            fg_token = f"fg:{k}:{uuid.uuid4().hex[:8]}"
            dest_wav = Path(target_audio_dir) / plan.wav_name
            needs_disk = plan.estimated_bytes is not None and plan.estimated_bytes > 0 and not is_valid_16k_wav(dest_wav)

            clr_fut: Future[None] = Future()
            self._events.put((AudioEvent.FG_CLEARANCE, (k, plan, dest_wav.parent, needs_disk, eff_n, fg_token, clr_fut)))
            self._wait_future(
                clr_fut, cancel_event, on_cancel=lambda: self._events.put((AudioEvent.ABORT_FG_CLEARANCE, (k, fg_token)))
            )

            prepared_fg: PreparedAudio | None = None
            try:
                prepared_fg = extract_audio_plan(
                    plan,
                    target_audio_dir,
                    paths=self.paths,
                    cancel_event=cancel_event,
                    on_progress=on_progress,
                    on_status=on_status,
                    on_warning=on_warning,
                    before_extract=before_extract,
                    extract_fn=e_fn,
                    wav_duration_fn=wd_fn,
                )
                return prepared_fg
            finally:
                done_ack: Future[None] = Future()
                self._events.put((AudioEvent.FG_EXTRACT_DONE, (k, fg_token, prepared_fg, done_ack)))
                self._wait_future(done_ack, fallback_on_exit=None)
        finally:
            if owned_fg:
                self.release_foreground(k)

    def cancel(self, key: str, *, wait_timeout_s: float = 4.0) -> None:
        if self._loop_exited.is_set():
            return
        done = threading.Event()
        self._events.put((AudioEvent.CANCEL, (str(key), done)))
        done.wait(timeout=wait_timeout_s)

    def pause(self, *, wait_timeout_s: float = 4.0) -> None:
        if self._loop_exited.is_set():
            return
        done = threading.Event()
        self._events.put((AudioEvent.PAUSE, done))
        done.wait(timeout=wait_timeout_s)

    def resume(self) -> None:
        if not self._loop_exited.is_set():
            self._events.put((AudioEvent.RESUME, None))

    def signal_cancel(self) -> None:
        """Non-blocking cancellation signal safe to trigger from a SIGINT handler."""
        for ev in self._live_cancel_snapshot:
            ev.set()
        if not self._loop_exited.is_set():
            self._events.put_nowait((AudioEvent.PAUSE, None))

    def shutdown(self, *, wait_timeout_s: float = 4.0) -> None:
        if self._loop_exited.is_set():
            return
        done = threading.Event()
        self._events.put((AudioEvent.SHUTDOWN, done))
        if not done.wait(timeout=wait_timeout_s):
            for pool in (self._probe_pool, self._extract_pool):
                try:
                    pool.shutdown(wait=False, cancel_futures=True)
                except Exception:
                    pass
        self._thread.join(timeout=0.5)
