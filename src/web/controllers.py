"""Cohesive background controllers for MKV soft-subtitle muxing and workspace storage cleanup."""

from __future__ import annotations

import logging
import shutil
import threading
import time
from collections.abc import Callable
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any

from app.export import plan_mux_target
from app.jobs import build_workspace_storage_protection
from core.errors import AppError, JobCancelledError
from core.events import AppEvent, EventBus
from core.mux import (
    PreparedMuxTracks,
    acquire_mux_slot,
    prepare_mux_tracks_from_generation,
    run_mkv_mux,
)
from core.paths import WorkspaceInstanceLock, WorkspacePaths
from core.settings import SettingsManager
from core.storage import clean_storage, scan_storage, validate_cleanup_selection
from core.store import JobStore
from subtitles.options import SubtitleOptions

logger = logging.getLogger(__name__)


class MuxController:
    """Single-slot asynchronous MKV soft-subtitle mux controller owned by `WebRuntime`."""

    def __init__(
        self,
        paths: WorkspacePaths,
        settings: SettingsManager,
        store: JobStore,
        event_bus: EventBus,
        *,
        archive_read_guard: Callable[[str], AbstractContextManager[None]],
        is_software_updating: Callable[[], bool],
        is_model_updating: Callable[[], bool],
    ) -> None:
        self._paths = paths
        self._settings = settings
        self._store = store
        self._event_bus = event_bus
        self._archive_read_guard = archive_read_guard
        self._is_software_updating = is_software_updating
        self._is_model_updating = is_model_updating

        self._lock = threading.Lock()
        self._active = False
        self._thread: threading.Thread | None = None
        self._cancel_event: threading.Event | None = None
        self._seq = 0
        self._state: dict[str, Any] = {
            "seq": 0,
            "state": "idle",
            "mux_id": "",
            "job_id": "",
            "video_name": "",
            "mode": "",
            "progress": 0.0,
            "output_path": "",
            "output_name": "",
            "track_labels": [],
            "message": "",
            "error": "",
        }

    def is_running(self) -> bool:
        with self._lock:
            return bool(self._active)

    def status(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._state)

    def _update_state(self, seq: int, **fields: Any) -> dict[str, Any]:
        with self._lock:
            if self._seq != seq:
                return dict(self._state)
            self._state.update(fields)
            snap = dict(self._state)
        self._event_bus.publish(AppEvent(kind="mux", stage=str(snap.get("state") or ""), extra={"mux": snap}))
        return snap

    def start(self, job_id: str, *, mode: str = "", output_dir: str = "") -> dict[str, Any]:
        """Atomically reserve the single-slot mux gate, prepare SRT tracks, then run async MKV mux."""
        with self._lock:
            if self._active:
                raise AppError("MUX_BUSY", "当前已有 MKV 软字幕封装任务正在进行，请等待完成或取消后再试。")
            self._active = True

        prepared: PreparedMuxTracks | None = None
        published_seq: int | None = None
        handed_off = False
        try:
            if self._is_software_updating():
                raise AppError("UPDATE_IN_PROGRESS", "正在下载或准备版本升级，暂时无法封装 MKV。")
            if self._is_model_updating():
                raise AppError("MODEL_UPDATE_IN_PROGRESS", "正在更新语音识别模型，请等待完成后再封装 MKV。")
            with acquire_mux_slot(self._paths, timeout_s=0.05):
                pass

            with self._archive_read_guard("正在清理存储空间，请等待完成后再封装 MKV。"):
                job, _, _, _ = self._store.get_job(job_id)
                if job is None:
                    raise KeyError(job_id)
                mux_plan = plan_mux_target(
                    self._paths,
                    job,
                    mode=mode,
                    output_dir_arg=output_dir,
                )
                src_video = mux_plan.source_video
                dest_mkv = mux_plan.dest_mkv
                eff_mode = mux_plan.mode
                prepared = prepare_mux_tracks_from_generation(
                    self._paths,
                    mux_plan.generation_dir,
                    mode=eff_mode,
                    target_lang=mux_plan.target_lang,
                    options=SubtitleOptions.from_snapshot(self._settings.current()),
                )

            cancel_ev = threading.Event()
            with self._lock:
                self._seq += 1
                seq = self._seq
                published_seq = seq
                self._cancel_event = cancel_ev
                self._state = {
                    "seq": seq,
                    "state": "running",
                    "mux_id": prepared.mux_id,
                    "job_id": job_id,
                    "video_name": src_video.name,
                    "mode": eff_mode,
                    "progress": 0.0,
                    "output_path": "",
                    "output_name": dest_mkv.name,
                    "track_labels": [t.title for t in prepared.tracks],
                    "message": f"正在无损封装 MKV（{' + '.join(t.title for t in prepared.tracks)}）...",
                    "error": "",
                }
                worker = threading.Thread(
                    target=self._run_worker,
                    args=(seq, src_video, prepared, dest_mkv, cancel_ev),
                    name=f"mkv-mux-{prepared.mux_id}",
                    daemon=True,
                )
                self._thread = worker
                snap = dict(self._state)

            self._event_bus.publish(AppEvent(kind="mux", stage="running", extra={"mux": snap}))
            self._event_bus.publish(
                AppEvent(
                    kind="log",
                    message=f"[{src_video.name}] 开始无损封装 MKV（{' + '.join(t.title for t in prepared.tracks)}）...",
                    level="info",
                )
            )
            worker.start()
            handed_off = True
            return snap
        except BaseException as exc:
            if not handed_off:
                if prepared is not None:
                    shutil.rmtree(prepared.stage_dir, ignore_errors=True)
                err_snap: dict[str, Any] | None = None
                with self._lock:
                    self._active = False
                    self._cancel_event = None
                    if published_seq is not None and self._seq == published_seq:
                        err_msg = str(exc) or type(exc).__name__
                        self._state.update(
                            state="error",
                            message=f"启动 MKV 封装失败：{err_msg}",
                            error=err_msg,
                        )
                        err_snap = dict(self._state)
                if err_snap is not None:
                    self._event_bus.publish(AppEvent(kind="mux", stage="error", extra={"mux": err_snap}))
            raise

    def _run_worker(
        self,
        seq: int,
        src_video: Path,
        prepared: PreparedMuxTracks,
        dest_mkv: Path,
        cancel_ev: threading.Event,
    ) -> None:
        try:
            with acquire_mux_slot(self._paths, timeout_s=0.2):

                def _on_progress(pct: float) -> None:
                    self._update_state(
                        seq,
                        progress=round(float(pct), 3),
                        message=f"正在无损封装 MKV（{int(round(pct * 100))}%）...",
                    )

                res = run_mkv_mux(
                    src_video,
                    prepared,
                    dest_mkv,
                    paths=self._paths,
                    on_exists="rename",
                    forbidden_dir=self._paths.outputs_dir,
                    cancel_event=cancel_ev,
                    on_progress=_on_progress,
                )
            self._update_state(
                seq,
                state="done",
                progress=1.0,
                output_path=str(res.output_path),
                output_name=res.output_name,
                track_labels=list(res.track_labels),
                message=f"封装完成 -> {res.output_name}",
                error="",
            )
            extra_skip = (
                f"（已跳过不兼容旧字幕轨：{', '.join(res.skipped_subtitles)}）"
                if res.skipped_subtitles
                else ""
            )
            self._event_bus.publish(
                AppEvent(
                    kind="log",
                    message=(
                        f"[{src_video.name}] MKV 软字幕封装完成 -> {res.output_path}"
                        f"（{' + '.join(res.track_labels)}，耗时 {res.duration_s:.1f}s）{extra_skip}"
                    ),
                    level="info",
                )
            )
        except JobCancelledError:
            self._update_state(seq, state="cancelled", message="已取消 MKV 封装", error="")
            self._event_bus.publish(
                AppEvent(kind="log", message=f"[{src_video.name}] 已取消 MKV 封装。", level="warn")
            )
        except AppError as exc:
            self._update_state(seq, state="error", message=exc.user_message, error=exc.user_message)
            self._event_bus.publish(
                AppEvent(kind="log", message=f"[{src_video.name}] MKV 封装失败：{exc.user_message}", level="stage-error")
            )
        except Exception as exc:
            msg = str(exc) or type(exc).__name__
            self._update_state(seq, state="error", message=f"MKV 封装异常：{msg}", error=msg)
            self._event_bus.publish(
                AppEvent(kind="log", message=f"[{src_video.name}] MKV 封装异常：{msg}", level="stage-error")
            )
        finally:
            shutil.rmtree(prepared.stage_dir, ignore_errors=True)
            with self._lock:
                if self._seq == seq:
                    self._active = False
                    self._cancel_event = None

    def cancel(self, *, job_id: str = "", mux_id: str = "") -> dict[str, Any]:
        with self._lock:
            if self._state.get("state") == "running":
                active_jid = str(self._state.get("job_id") or "")
                active_mid = str(self._state.get("mux_id") or "")
                if (job_id and active_jid and job_id != active_jid) or (
                    mux_id and active_mid and mux_id != active_mid
                ):
                    raise AppError("MUX_JOB_MISMATCH", "当前正在封装另一个任务，已拒绝取消请求。")
                ev = self._cancel_event
                if ev is not None:
                    ev.set()
                    self._state["message"] = "正在取消 MKV 封装..."
            snap = dict(self._state)
        self._event_bus.publish(AppEvent(kind="mux", stage=str(snap.get("state") or ""), extra={"mux": snap}))
        return snap

    def signal_cancel(self) -> threading.Thread | None:
        with self._lock:
            if self._cancel_event is not None:
                self._cancel_event.set()
            return self._thread


class StorageController:
    """Asynchronous workspace storage scan and cleanup controller owned by `WebRuntime`."""

    def __init__(
        self,
        paths: WorkspacePaths,
        settings: SettingsManager,
        store: JobStore,
        event_bus: EventBus,
        *,
        mutation_lock: threading.RLock,
        peer_probe: WorkspaceInstanceLock,
        can_start_cleanup_locked: Callable[[], tuple[bool, str]],
        pause_prefetch: Callable[[], bool],
        resume_prefetch_if_allowed: Callable[[bool], None],
        evict_asr_workers: Callable[[], Any],
        notify_dispatcher: Callable[[], None],
        refresh_model_status: Callable[[], None],
    ) -> None:
        self._paths = paths
        self._settings = settings
        self._store = store
        self._event_bus = event_bus
        self._mutation_lock = mutation_lock
        self._peer_probe = peer_probe
        self._can_start_cleanup_locked = can_start_cleanup_locked
        self._pause_prefetch = pause_prefetch
        self._resume_prefetch_if_allowed = resume_prefetch_if_allowed
        self._evict_asr_workers = evict_asr_workers
        self._notify_dispatcher = notify_dispatcher
        self._refresh_model_status = refresh_model_status

        self._cleaning = False
        self._seq = 0
        self._last_result: dict[str, Any] | None = None
        self._thread: threading.Thread | None = None

    @property
    def is_cleaning(self) -> bool:
        return self._cleaning

    @is_cleaning.setter
    def is_cleaning(self, value: bool) -> None:
        self._cleaning = bool(value)

    def status(self) -> dict[str, Any]:
        with self._mutation_lock:
            return {
                "seq": int(self._seq),
                "cleaning": bool(self._cleaning),
                "last_result": dict(self._last_result) if self._last_result is not None else None,
            }

    def summary(self) -> dict[str, Any]:
        snap = self._settings.reload()
        prot = build_workspace_storage_protection(
            self._paths, snap, self._store, config_error=self._settings.file_error
        )
        summary = scan_storage(self._paths, snap, prot)
        with self._mutation_lock:
            can_clean, blocked_reason = self._can_start_cleanup_locked()
            cleaning = bool(self._cleaning)
            seq = int(self._seq)
            last_result = dict(self._last_result) if self._last_result is not None else None
        summary.update(
            {
                "seq": seq,
                "can_clean": can_clean,
                "blocked_reason": blocked_reason,
                "has_paused_jobs": self._store.has_paused_jobs(),
                "cleaning": cleaning,
                "last_result": last_result,
            }
        )
        return summary

    def start_cleanup(
        self,
        categories: list[str],
        model_item_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        clean_cats, clean_models = validate_cleanup_selection(categories, model_item_ids)
        with self._mutation_lock:
            ok, reason = self._can_start_cleanup_locked()
            if not ok:
                raise AppError("STORAGE_CLEANUP_BLOCKED", reason)
            self._cleaning = True
            self._seq += 1
            cleanup_seq = self._seq
            worker = threading.Thread(
                target=self._run_cleanup,
                args=(clean_cats, clean_models, cleanup_seq),
                name="storage-cleaner",
                daemon=True,
            )
            self._thread = worker
            status = self.status()
        self._event_bus.publish(AppEvent(kind="storage", stage="started", extra={"storage": status}))
        try:
            worker.start()
        except BaseException:
            with self._mutation_lock:
                self._cleaning = False
            self._notify_dispatcher()
            raise
        return status

    def _run_cleanup(self, categories: list[str], model_item_ids: list[str], cleanup_seq: int) -> None:
        result: dict[str, Any]
        was_prefetch_paused = self._pause_prefetch()
        try:
            with self._peer_probe.exclusive_maintenance(timeout_s=1.0):
                if "asr_cache" in categories or model_item_ids:
                    try:
                        self._evict_asr_workers()
                    except Exception:
                        logger.debug("Evicting idle ASR workers before storage cleanup failed", exc_info=True)
                snap = self._settings.reload()
                prot = build_workspace_storage_protection(
                    self._paths, snap, self._store, config_error=self._settings.file_error
                )
                result = clean_storage(
                    self._paths,
                    snap,
                    prot,
                    categories=categories,
                    model_item_ids=model_item_ids,
                )
        except Exception as exc:
            logger.warning("Storage cleanup failed: %s", exc)
            result = {
                "categories": list(categories),
                "model_item_ids": list(model_item_ids),
                "freed_bytes": 0,
                "freed_size_label": "0 B",
                "deleted_files": 0,
                "skipped_files": 0,
                "finished_at": time.time(),
                "error": str(exc),
            }
        finally:
            result["seq"] = cleanup_seq
            with self._mutation_lock:
                self._cleaning = False
                self._last_result = result
                status = self.status()
            self._notify_dispatcher()
            self._resume_prefetch_if_allowed(was_prefetch_paused)
            self._event_bus.publish(AppEvent(kind="storage", stage="finished", extra={"storage": status}))
            if model_item_ids and not result.get("error"):
                try:
                    self._refresh_model_status()
                except Exception:
                    logger.debug("Refresh model status after storage cleanup skipped", exc_info=True)

    def join(self, timeout_s: float = 4.0) -> None:
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=timeout_s)
