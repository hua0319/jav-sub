"""Dependency-injected Web runtime coordinating SQLite store, worker queue, GPU, and updater."""

from __future__ import annotations

import logging
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable

from app.diagnostics import build_model_readiness
from app.export import execute_reexport, load_job_subtitles, plan_retranslate_request
from app.jobs import cleanup_job_tmp_dir
from core.errors import AppError
from core.events import AppEvent, EventBus
from core.gpu import (
    GpuPoolCoordinator,
    GpuTarget,
    SlotFileLockGuard,
    WorkspaceGpuLock,
    build_gpu_inventory,
    resolve_gpu_worker_limit,
)
from core.llama_runtime import start_llama_runtime_prefetch
from core.media import SUBTITLE_EXTENSIONS
from core.model_updater import AsrModelUpdateManager
from core.paths import WorkspaceInstanceLock, WorkspacePaths, default_paths
from core.settings import SettingsManager
from core.store import (
    ACTIVE_STATUSES,
    VALID_ON_EXISTS,
    JobStore,
    NewJobRequest,
    plan_batch_outputs,
)
from core.updater import UpdateManager
from pipeline.dispatcher import (
    DispatchSlot,
    JobDispatcher,
    finalize_unhandled_claimed_job,
    safe_release_foreground,
)
from pipeline.prefetch import AudioScheduler, PrefetchCandidate
from pipeline.runner import PipelineRunner
from subtitles.options import SubtitleOptions
from web.controllers import MuxController, StorageController

logger = logging.getLogger(__name__)


class WebRuntime:
    """Single cohesive runtime owned by `app.state.runtime` (no module-global state)."""

    def __init__(
        self,
        paths: WorkspacePaths | None = None,
        settings: SettingsManager | None = None,
        instance_lock: WorkspaceInstanceLock | None = None,
        on_restart_for_update: Callable[[], None] | None = None,
        *,
        start_worker: bool = True,
    ) -> None:
        self.paths = paths or default_paths()
        self.paths.ensure_runtime_dirs()
        self.settings = settings or SettingsManager(self.paths)
        self.instance_lock = instance_lock
        self.event_bus = EventBus()
        init_snap = self.settings.current()
        self.gpu_inventory = build_gpu_inventory(init_snap)
        worker_targets = self.gpu_inventory.worker_targets(8)
        if len(worker_targets) >= 2:
            slot_specs: list[tuple[GpuTarget | None, int, str]] = [
                (target, target.probe_index, f"GPU #{slot_i + 1} ({target.name})")
                for slot_i, target in enumerate(worker_targets)
            ]
        elif len(worker_targets) == 1:
            t0 = worker_targets[0]
            slot_specs = [(t0, t0.probe_index, "")]
        else:
            slot_specs = [(None, 0, "")]

        self.gpu = GpuPoolCoordinator(
            slot_count=len(slot_specs),
            on_change=lambda snap: self.event_bus.publish(
                AppEvent(kind="gpu", extra={"gpu": snap})
            ),
        )
        peer_probe = instance_lock if instance_lock is not None else WorkspaceInstanceLock(self.paths)
        self._peer_probe = peer_probe
        had_prior_workspace = self.paths.web_db_path.is_file() or (
            self.paths.outputs_dir.is_dir() and any(self.paths.outputs_dir.iterdir())
        )
        self.store = JobStore(
            self.paths.web_db_path,
            recover_interrupted=peer_probe.active_peer_count() == 0,
        )
        self.prefetch = AudioScheduler(
            self.paths,
            event_bus=self.event_bus,
            candidate_provider=self._prefetch_candidates,
        )
        self._ws_gpu_lock = WorkspaceGpuLock(self.paths)
        self._slot_locks: list[SlotFileLockGuard] = [
            SlotFileLockGuard(self._ws_gpu_lock, target, fallback_slot=slot_idx)
            for slot_idx, (target, _probe_idx, _gpu_label) in enumerate(slot_specs)
        ]
        self._runners: list[PipelineRunner] = [
            PipelineRunner(
                self.paths,
                self.settings,
                self.store,
                gpu=self.gpu.slot(slot_idx),
                event_bus=self.event_bus,
                prefetch_manager=self.prefetch,
                gpu_index=probe_idx,
                gpu_target=target,
                gpu_label=gpu_label,
                slot_lock=self._slot_locks[slot_idx],
                has_peers_fn=self._has_workspace_peers,
            )
            for slot_idx, (target, probe_idx, gpu_label) in enumerate(slot_specs)
        ]
        self.runner = self._runners[0]
        self._dispatch_slots: list[DispatchSlot] = [
            DispatchSlot(
                slot_index=slot_idx,
                runner=self._runners[slot_idx],
                target=slot_specs[slot_idx][0],
                lock_guard=self._slot_locks[slot_idx],
            )
            for slot_idx in range(len(self._runners))
        ]

        self._mutation_lock = threading.RLock()
        self._cancel_events: dict[str, threading.Event] = {}
        self._pausing_job_ids: set[str] = set()
        self._active_job_ids: set[str] = set()
        self._resume_after_pause = False
        self._archive_reads_inflight = 0
        self.preserved_job_ids: set[str] | None = None
        self._closed = False
        self._shutdown_done = False

        self.updater = UpdateManager(
            self.paths,
            self.settings,
            self.event_bus,
            can_apply=self._can_start_update,
            on_ready_to_restart=on_restart_for_update,
            had_prior_workspace=had_prior_workspace,
            gate_holder=peer_probe,
        )
        self.model_updater = AsrModelUpdateManager(
            self.paths,
            self.settings,
            self.gpu,
            self.event_bus,
            can_apply=self._can_start_update,
            evict_asr_worker=self._evict_all_asr_workers,
        )
        self.mux_ctrl = MuxController(
            self.paths,
            self.settings,
            self.store,
            self.event_bus,
            archive_read_guard=self._archive_read_guard,
            is_software_updating=lambda: self.updater.is_updating(),
            is_model_updating=lambda: self.model_updater.is_updating(),
        )
        self.storage_ctrl = StorageController(
            self.paths,
            self.settings,
            self.store,
            self.event_bus,
            mutation_lock=self._mutation_lock,
            peer_probe=self._peer_probe,
            can_start_cleanup_locked=self._can_start_storage_cleanup_locked,
            pause_prefetch=self._pause_prefetch_for_storage,
            resume_prefetch_if_allowed=self._resume_prefetch_after_storage,
            evict_asr_workers=self._evict_all_asr_workers,
            notify_dispatcher=self._notify_dispatcher,
            refresh_model_status=lambda: self.model_updater.refresh_local_status(
                allow_compute_hash=False, emit=True
            ),
        )

        self._dispatcher: JobDispatcher = JobDispatcher(
            self._dispatch_slots,
            get_worker_limit=lambda: resolve_gpu_worker_limit(
                len(self._dispatch_slots), self.settings.current()
            ),
            can_dispatch=self._can_dispatch_next,
            has_pending=self._has_pending_queued_jobs,
            claim_next=self._claim_next_for_slot,
            execute_item=self._execute_claimed_on_slot,
            on_item_done=self._on_dispatched_job_done,
            on_claim_error=self._on_dispatch_claim_error,
            on_slot_isolated=self._on_slot_isolated,
            on_all_slots_isolated=self._on_all_slots_isolated,
            has_peers=self._has_workspace_peers,
            stop_when_idle=False,
            idle_poll_s=1.0,
            lock_retry_s=0.2,
            thread_name="job-dispatcher",
        )
        if start_worker:
            self._dispatcher.start()

    def start_dispatcher(self) -> threading.Thread:
        return self._dispatcher.start()

    def is_closed(self) -> bool:
        return self._closed

    @property
    def _worker_thread(self) -> threading.Thread | None:
        return self._dispatcher.thread

    def _has_workspace_peers(self) -> bool:
        try:
            return self._peer_probe.active_peer_count() > 0
        except Exception:
            return False

    def _notify_dispatcher(self) -> None:
        if self._dispatcher is not None:
            self._dispatcher.notify()

    def _evict_all_asr_workers(self) -> bool:
        ok = True
        for runner in self._runners:
            if not runner.asr_worker.shutdown():
                ok = False
        return ok

    def _pause_prefetch_for_storage(self) -> bool:
        was_paused = self.prefetch.is_paused()
        self.prefetch.pause()
        return was_paused

    def _resume_prefetch_after_storage(self, was_prefetch_paused: bool) -> None:
        with self._mutation_lock:
            should_resume = (
                not self._closed
                and not was_prefetch_paused
                and not self._pausing_job_ids
                and not self.store.has_paused_jobs()
            )
        if should_resume:
            self.prefetch.resume()

    def _prefetch_candidates(self) -> list[PrefetchCandidate]:
        # Invoked on AudioScheduler's single-writer thread: never acquire `_mutation_lock`
        # here to preserve strict lock ordering (`_mutation_lock` -> `AudioScheduler`).
        if (
            self._closed
            or self.storage_ctrl.is_cleaning
            or (bool(self._pausing_job_ids) and not self._resume_after_pause)
            or self._worker_thread is None
        ):
            return []
        try:
            queued = self.store.list_queued_jobs(limit=16)
        except Exception:
            return []
        if not queued:
            return []
        base_snap = self.settings.current()
        cands: list[PrefetchCandidate] = []
        for j in queued:
            vpath = Path(str(j["video_path"]))
            job_snap = base_snap.with_overrides(
                TRANSLATION_BACKEND=j["backend"],
                TARGET_LANG=j["target_lang"],
                TRANSLATION_MAX_WORKERS=j["max_workers"],
            )
            cands.append(
                PrefetchCandidate(
                    key=str(j["job_id"]),
                    video_path=vpath,
                    snapshot=job_snap,
                    job_kind=str(j.get("job_kind") or "video"),
                    has_generation=bool(str(j.get("generation_dir") or "").strip()),
                    display_name=vpath.name,
                )
            )
        return cands

    def save_settings_guarded(self, updates: dict[str, Any]) -> Any:
        """Persist settings while serializing against active storage cleanup / workspace maintenance."""
        with self._mutation_lock:
            if self.storage_ctrl.is_cleaning:
                raise AppError("STORAGE_CLEANUP_IN_PROGRESS", "正在清理存储空间，请等待完成后再修改设置。")
        try:
            with self._peer_probe.gate_lock(timeout_s=1.0):
                with self._mutation_lock:
                    if self.storage_ctrl.is_cleaning:
                        raise AppError("STORAGE_CLEANUP_IN_PROGRESS", "正在清理存储空间，请等待完成后再修改设置。")
                saved = self.settings.save(updates)
                self._notify_dispatcher()
                return saved
        except RuntimeError as exc:
            raise AppError("STORAGE_CLEANUP_IN_PROGRESS", str(exc)) from exc

    def start_background_tasks(self) -> None:
        snap = self.settings.current()
        for iss in snap.issues:
            self.event_bus.publish(
                AppEvent(
                    kind="log",
                    message=f"[WARN] 配置项 {iss.key}={iss.raw_value!r}：{iss.message}",
                    level="warn",
                )
            )
        if self.settings.file_error:
            self.event_bus.publish(
                AppEvent(
                    kind="log",
                    message=f"[ERROR] 读取 config/config.json 失败：{self.settings.file_error}",
                    level="stage-error",
                )
            )
        if snap.translation_backend == "llamacpp":
            start_llama_runtime_prefetch(self.paths, snap, self.event_bus)
        self.model_updater.start_background_refresh(check_remote=True)
        self.updater.start_background_check_if_enabled()

    def shutdown(self) -> None:
        with self._mutation_lock:
            if self._shutdown_done:
                return
            self._shutdown_done = True
            self._closed = True
            for ev in self._cancel_events.values():
                ev.set()
        self.event_bus.publish(AppEvent(kind="shutdown"))
        mux_t = self.mux_ctrl.signal_cancel()
        self.prefetch.shutdown()
        if self._dispatcher is not None:
            self._dispatcher.stop(wait=True, timeout_s=4.0)
        if mux_t is not None and mux_t.is_alive():
            mux_t.join(timeout=4.0)
        self.storage_ctrl.join(timeout_s=4.0)
        for runner in self._runners:
            runner.shutdown()
        try:
            self.preserved_job_ids = self.store.failed_job_ids()
        except Exception:
            logger.warning("Failed to snapshot preserved job IDs before store close", exc_info=True)
        self.store.close()

    def is_pausing(self) -> bool:
        with self._mutation_lock:
            return bool(self._pausing_job_ids) and not self._resume_after_pause

    def _publish_queue_resync(self, rev: int, *, stage: str) -> None:
        self.event_bus.publish(
            AppEvent(
                kind="job",
                stage=stage,
                revision=rev,
                epoch=self.store.epoch,
            )
        )

    def _can_start_update(self) -> tuple[bool, str]:
        with self._mutation_lock:
            if self.storage_ctrl.is_cleaning:
                return (False, "正在清理存储空间，请等待完成后再更新。")
            if self.is_mux_running():
                return (False, "正在封装 MKV 软字幕，请等待完成或取消后再更新。")
            if self._active_job_ids or self._pausing_job_ids or self.store.has_inflight_jobs():
                return (False, "队列中仍有运行中或排队中的任务，请等待完成或先点击「全部暂停」后再更新。")
            if self.prefetch.has_active_workers():
                return (False, "后台音频预提取正在退出，请稍候后再更新。")
            if self.instance_lock is not None and self.instance_lock.active_peer_count() > 0:
                return (False, "同目录下还有其他正在运行的 jav-sub 窗口，请先关闭后再升级。")
            return (True, "")

    def start_software_update(self) -> dict[str, Any]:
        with self._mutation_lock:
            if self.storage_ctrl.is_cleaning:
                raise AppError("STORAGE_CLEANUP_IN_PROGRESS", "正在清理存储空间，请等待完成后再更新。")
            if self.model_updater.is_updating():
                raise AppError("MODEL_UPDATE_IN_PROGRESS", "正在更新语音识别模型，请等待完成后再升级软件。")
            return self.updater.start_upgrade()

    def start_model_update(self) -> dict[str, Any]:
        with self._mutation_lock:
            if self.storage_ctrl.is_cleaning:
                raise AppError("STORAGE_CLEANUP_IN_PROGRESS", "正在清理存储空间，请等待完成后再更新。")
            if self.updater.is_updating():
                raise AppError("UPDATE_IN_PROGRESS", "正在下载或准备软件升级，请等待完成后再更新模型。")
            return self.model_updater.start_update()

    def _can_dispatch_next(self) -> bool:
        with self._mutation_lock:
            return (
                not self._closed
                and not self._pausing_job_ids
                and not self.storage_ctrl.is_cleaning
                and not self.updater.is_updating()
                and not self.model_updater.is_updating()
            )

    def _has_pending_queued_jobs(self) -> bool:
        try:
            return bool(self.store.list_queued_jobs(limit=1))
        except Exception:
            return True

    def _on_dispatch_claim_error(self, _slot: DispatchSlot, _exc: BaseException) -> None:
        logger.warning("Failed to claim next queued job; retrying shortly", exc_info=True)

    def _on_slot_isolated(self, slot: DispatchSlot, reason: str) -> None:
        self.event_bus.publish(
            AppEvent(
                kind="log",
                message=f"[WARN] {slot.label} 初始化或运行发生硬件异常，已暂时隔离该显卡，队列将由其余健康显卡继续处理：{reason}",
                level="warn",
            )
        )

    def _on_all_slots_isolated(self, reason: str) -> None:
        try:
            self.pause_all_jobs()
        except Exception:
            logger.warning("Failed auto-pausing queue after all GPUs were isolated", exc_info=True)
        self.event_bus.publish(
            AppEvent(
                kind="log",
                message=(
                    "[ERROR] 所有可用显卡均发生硬件或驱动异常，已自动暂停剩余队列（原顺序已保留），"
                    f"请检查显卡连接与驱动后重启程序：{reason}"
                ),
                level="stage-error",
            )
        )

    def _claim_next_for_slot(self, _slot: DispatchSlot) -> tuple[dict[str, Any], threading.Event] | None:
        with self._mutation_lock:
            if self._closed or self._pausing_job_ids or self.storage_ctrl.is_cleaning:
                return None
            has_paused = self.store.has_paused_jobs()
            claimed = self.store.claim_next_queued_job()
            if claimed is None:
                return None
            job_id = str(claimed["job_id"])
            cancel_ev = threading.Event()
            self._cancel_events[job_id] = cancel_ev
            self._active_job_ids.add(job_id)
            try:
                needs_audio = (
                    str(claimed.get("job_kind") or "video") == "video"
                    and not str(claimed.get("generation_dir") or "").strip()
                )
                self.prefetch.claim_foreground(job_id, needs_audio=needs_audio)
            except BaseException as exc:
                self._cancel_events.pop(job_id, None)
                self._active_job_ids.discard(job_id)
                safe_release_foreground(self.prefetch, job_id)
                finalize_unhandled_claimed_job(self.store, self.event_bus, claimed, exc)
                raise
        try:
            if not has_paused and self.prefetch.is_paused():
                self.prefetch.resume()
        except BaseException as exc:
            with self._mutation_lock:
                self._cancel_events.pop(job_id, None)
                self._active_job_ids.discard(job_id)
            safe_release_foreground(self.prefetch, job_id)
            finalize_unhandled_claimed_job(self.store, self.event_bus, claimed, exc)
            raise
        return (claimed, cancel_ev)

    def _execute_claimed_on_slot(
        self,
        slot: DispatchSlot,
        item: tuple[dict[str, Any], threading.Event],
    ) -> Any:
        claimed, cancel_ev = item
        job_id = str(claimed["job_id"])

        def _is_pause_req(jid: str = job_id) -> bool:
            with self._mutation_lock:
                return jid in self._pausing_job_ids

        return slot.runner.execute_job(
            job_id,
            cancel_event=cancel_ev,
            claimed_job=claimed,
            is_pause_requested=_is_pause_req,
        )

    def _on_dispatched_job_done(
        self,
        slot: DispatchSlot,
        item: tuple[dict[str, Any], threading.Event],
        res: Any,
        error: BaseException | None,
    ) -> None:
        claimed, _cancel_ev = item
        job_id = str(claimed["job_id"])
        if error is not None:
            logger.error("Unhandled error dispatching job %s on %s", job_id, slot.label, exc_info=error)
            finalize_unhandled_claimed_job(self.store, self.event_bus, claimed, error)
        safe_release_foreground(self.prefetch, job_id)
        resumed_count = 0
        resumed_rev = 0
        should_resume = False
        was_paused = res is not None and getattr(res, "status", "") == "paused"
        with self._mutation_lock:
            self._cancel_events.pop(job_id, None)
            self._pausing_job_ids.discard(job_id)
            self._active_job_ids.discard(job_id)
            if self._resume_after_pause and not self._pausing_job_ids:
                self._resume_after_pause = False
                should_resume = True
                try:
                    resumed_count, resumed_rev = self.store.resume_all()
                except Exception:
                    logger.warning("Failed to execute deferred resume_all", exc_info=True)
        if was_paused and not should_resume:
            try:
                slot.runner.asr_worker.shutdown()
            except Exception:
                logger.debug("ASR worker shutdown during pause ignored", exc_info=True)
        if resumed_count > 0:
            self._publish_queue_resync(resumed_rev, stage="resumed_all")
            self.prefetch.resume()
        self._notify_dispatcher()

    def submit_jobs(self, requests: list[NewJobRequest]) -> tuple[list[str], int]:
        with self._mutation_lock:
            if self.storage_ctrl.is_cleaning:
                raise AppError("STORAGE_CLEANUP_IN_PROGRESS", "正在清理存储空间，请等待完成后再提交任务。")
            if self.updater.is_updating():
                raise AppError("UPDATE_IN_PROGRESS", "正在下载或准备版本升级，暂时无法提交新任务。")
            if self.model_updater.is_updating():
                raise AppError("MODEL_UPDATE_IN_PROGRESS", "正在更新语音识别模型，请等待完成后再提交任务。")
            force_paused: bool | None = (
                True
                if (
                    self._dispatcher.all_slots_isolated
                    or (self._pausing_job_ids and not self._resume_after_pause)
                )
                else None
            )
            all_ids, new_ids, rev = self.store.submit_batch(requests, paused=force_paused)
            active_now = bool(self._active_job_ids)
        if new_ids:
            self._notify_dispatcher()
        if new_ids and active_now and self._worker_thread is not None:
            self.prefetch.update_queue()
        if len(new_ids) > 20:
            self._publish_queue_resync(rev, stage="submitted_batch")
        else:
            for jid in new_ids:
                job, _, epoch, _ = self.store.get_job(jid)
                if job is not None:
                    self.event_bus.publish(
                        AppEvent(
                            kind="job",
                            job_id=jid,
                            run_id=str(job["run_id"]),
                            stage=str(job["stage"]),
                            label=str(job["stage_label"]),
                            revision=rev,
                            epoch=epoch,
                            extra={"job": job},
                        )
                    )
        return (all_ids, rev)

    def preflight_jobs(
        self,
        input_paths: list[Path],
        *,
        mode: str,
        output_dir: str = "",
    ) -> dict[str, Any]:
        """Inspect disk, batch, and active-queue output collisions using the shared output planner."""
        snap = self.settings.current()
        plans = plan_batch_outputs(
            input_paths,
            mode=mode,
            output_dir=output_dir,
            target_lang=snap.target_lang,
            on_exists="skip",
            active_output_norms=self.store.active_output_srt_norms(),
            active_input_srt_norms=self.store.active_input_srt_norms(),
        )
        existing: list[dict[str, str]] = []
        srt_count = 0
        for item in plans:
            if item.job_kind == "srt":
                srt_count += 1
            if item.conflict:
                existing.append(
                    {
                        "input_path": str(item.input_path),
                        "input_name": item.input_path.name,
                        "output_path": str(item.base_srt),
                        "output_name": item.base_srt.name,
                        "reason": item.conflict_reason,
                    }
                )
        total = len(plans)
        return {
            "total": total,
            "existing_count": len(existing),
            "new_count": total - len(existing),
            "existing": existing,
            "srt_count": srt_count,
            "has_srt": srt_count > 0,
        }

    def submit_user_paths(
        self,
        input_paths: list[Path],
        *,
        mode: str,
        output_dir: str = "",
        max_workers: int = 4,
        on_exists: str = "overwrite",
    ) -> dict[str, Any]:
        """Submit video and/or `.srt` inputs applying `on_exists` (`overwrite` | `skip` | `rename`)."""
        strategy = str(on_exists or "overwrite").strip().lower()
        if strategy not in VALID_ON_EXISTS:
            raise ValueError(f"无效的已有字幕处理策略：{on_exists}")

        snap = self.settings.current()
        resolved_inputs = [Path(raw_p).expanduser().resolve() for raw_p in input_paths]
        for p in resolved_inputs:
            if p.suffix.lower() in SUBTITLE_EXTENSIONS and mode == "ja_only":
                raise AppError("INVALID_MODE", "导入日文 SRT 仅支持翻译导出（译文或双语模式），无法选择仅日文。")

        plans = plan_batch_outputs(
            resolved_inputs,
            mode=mode,
            output_dir=output_dir,
            target_lang=snap.target_lang,
            on_exists=strategy,
            active_output_norms=self.store.active_output_srt_norms(),
            active_input_srt_norms=self.store.active_input_srt_norms(),
        )
        reqs: list[NewJobRequest] = []
        skipped_paths: list[str] = []

        for item in plans:
            if item.skipped or item.resolved_srt is None:
                skipped_paths.append(str(item.input_path))
                continue
            explicit_out = (
                str(item.resolved_srt)
                if (item.protected_input_redirected or str(item.resolved_srt).lower() != str(item.base_srt).lower())
                else ""
            )
            reqs.append(
                NewJobRequest(
                    video_path=item.input_path,
                    output_dir=output_dir,
                    mode=mode,
                    target_lang=snap.target_lang,
                    backend=snap.translation_backend,
                    max_workers=max_workers,
                    job_kind=item.job_kind,
                    explicit_output_srt=explicit_out,
                    on_exists=strategy,
                )
            )

        if not reqs:
            return {
                "ids": [],
                "skipped_count": len(skipped_paths),
                "epoch": self.store.epoch,
                "revision": self.store.current_revision(),
            }

        ids, rev = self.submit_jobs(reqs)
        return {
            "ids": ids,
            "skipped_count": len(skipped_paths),
            "epoch": self.store.epoch,
            "revision": rev,
        }

    @contextmanager
    def _archive_read_guard(self, busy_message: str) -> Iterator[None]:
        """Prevent concurrent storage cleanup while reading or exporting a job archive."""
        with self._mutation_lock:
            if self.storage_ctrl.is_cleaning:
                raise AppError("STORAGE_CLEANUP_IN_PROGRESS", busy_message)
            self._archive_reads_inflight += 1
        try:
            yield
        finally:
            with self._mutation_lock:
                self._archive_reads_inflight = max(0, self._archive_reads_inflight - 1)

    def get_job_subtitles(self, job_id: str) -> tuple[dict[str, Any] | None, bool, int, int]:
        """Return verified structured bilingual subtitles for a completed job."""
        with self._archive_read_guard("正在清理存储空间，请等待完成后再读取归档字幕。"):
            job, is_tomb, epoch, rev = self.store.get_job(job_id)
            if job is None:
                return (None, is_tomb, epoch, rev)
            return (load_job_subtitles(job), False, epoch, rev)

    def reexport_job(
        self,
        job_id: str,
        *,
        mode: str,
        output_dir: str = "",
    ) -> dict[str, Any]:
        """Re-format and export a finished job's verified `.bilingual.json` archive without GPU."""
        with self._archive_read_guard("正在清理存储空间，请等待完成后再导出字幕。"):
            job, _, epoch, rev = self.store.get_job(job_id)
            if job is None:
                raise KeyError(job_id)
            res = execute_reexport(
                self.paths,
                self.store,
                job,
                mode=mode,
                output_dir_arg=output_dir,
                options=SubtitleOptions.from_snapshot(self.settings.current()),
            )
            if res.updated_job is not None:
                rev = int(res.updated_job["revision"])
                self.event_bus.publish(
                    AppEvent(
                        kind="job",
                        job_id=job_id,
                        run_id=str(res.updated_job["run_id"]),
                        stage="done",
                        label="已完成",
                        percent=100.0,
                        revision=rev,
                        epoch=self.store.epoch,
                        extra={"job": res.updated_job},
                    )
                )
            return {
                "ok": True,
                "job_id": job_id,
                "mode": res.mode,
                "output_path": str(res.output_path),
                "output_name": res.output_path.name,
                "cue_count": res.cue_count,
                "recovered": res.recovered,
                "epoch": epoch,
                "revision": rev,
            }

    def is_mux_running(self) -> bool:
        return self.mux_ctrl.is_running()

    def mux_status(self) -> dict[str, Any]:
        return self.mux_ctrl.status()

    def start_mux_job(self, job_id: str, *, mode: str = "", output_dir: str = "") -> dict[str, Any]:
        return self.mux_ctrl.start(job_id, mode=mode, output_dir=output_dir)

    def cancel_mux_job(self, *, job_id: str = "", mux_id: str = "") -> dict[str, Any]:
        return self.mux_ctrl.cancel(job_id=job_id, mux_id=mux_id)

    def retranslate_job(
        self,
        job_id: str,
        *,
        mode: str = "",
    ) -> dict[str, Any]:
        """Enqueue a translation-only job from a finished job's verified archive using current settings."""
        snap = self.settings.current()
        with self._archive_read_guard("正在清理存储空间，请等待完成后再重新翻译。"):
            job, _, _, _ = self.store.get_job(job_id)
            if job is None:
                raise KeyError(job_id)
            _plan, req = plan_retranslate_request(
                self.paths,
                self.store,
                job,
                mode=mode,
                target_lang=snap.target_lang,
                backend=snap.translation_backend,
                max_workers=int(snap.get("TRANSLATION_MAX_WORKERS", 4)),
            )
            assert req is not None
        ids, rev = self.submit_jobs([req])
        new_id = ids[0]
        new_job, _, epoch, _ = self.store.get_job(new_id)
        return {
            "id": new_id,
            "job": new_job,
            "epoch": epoch,
            "revision": rev,
        }

    def retry_job(self, job_id: str, *, mode: str = "") -> dict[str, Any]:
        snap = self.settings.current()
        with self._mutation_lock:
            if self.storage_ctrl.is_cleaning:
                raise AppError("STORAGE_CLEANUP_IN_PROGRESS", "正在清理存储空间，请等待完成后再重试任务。")
            if self.updater.is_updating():
                raise AppError("UPDATE_IN_PROGRESS", "正在下载或准备版本升级，暂时无法重试任务。")
            if self.model_updater.is_updating():
                raise AppError("MODEL_UPDATE_IN_PROGRESS", "正在更新语音识别模型，请等待完成后再重试任务。")
            force_paused: bool | None = (
                True
                if (
                    self._dispatcher.all_slots_isolated
                    or (self._pausing_job_ids and not self._resume_after_pause)
                )
                else None
            )
            updated = self.store.prepare_retry(
                job_id,
                backend=snap.translation_backend,
                target_lang=snap.target_lang,
                max_workers=int(snap.get("TRANSLATION_MAX_WORKERS", 4)),
                mode=mode,
                paused=force_paused,
                allow_done=False,
            )
            if updated is None:
                raise KeyError(job_id)
            active_now = bool(self._active_job_ids)
        self._notify_dispatcher()
        if active_now and self._worker_thread is not None:
            self.prefetch.update_queue()
        self.event_bus.publish(
            AppEvent(
                kind="job",
                job_id=job_id,
                run_id=str(updated["run_id"]),
                stage=str(updated["stage"]),
                label=str(updated["stage_label"]),
                revision=int(updated["revision"]),
                epoch=self.store.epoch,
                extra={"job": updated},
            )
        )
        return updated

    def retry_failed_jobs(self, *, mode: str = "") -> dict[str, Any]:
        snap = self.settings.current()
        with self._mutation_lock:
            if self.storage_ctrl.is_cleaning:
                raise AppError("STORAGE_CLEANUP_IN_PROGRESS", "正在清理存储空间，请等待完成后再重试任务。")
            if self.updater.is_updating():
                raise AppError("UPDATE_IN_PROGRESS", "正在下载或准备版本升级，暂时无法重试任务。")
            if self.model_updater.is_updating():
                raise AppError("MODEL_UPDATE_IN_PROGRESS", "正在更新语音识别模型，请等待完成后再重试任务。")
            force_paused: bool | None = (
                True
                if (
                    self._dispatcher.all_slots_isolated
                    or (self._pausing_job_ids and not self._resume_after_pause)
                )
                else None
            )
            retried, skipped, rev = self.store.prepare_retry_failed(
                backend=snap.translation_backend,
                target_lang=snap.target_lang,
                max_workers=int(snap.get("TRANSLATION_MAX_WORKERS", 4)),
                mode=mode,
                paused=force_paused,
            )
            active_now = bool(self._active_job_ids)
        if retried:
            self._notify_dispatcher()
            if active_now and self._worker_thread is not None:
                self.prefetch.update_queue()
            self._publish_queue_resync(rev, stage="retried_failed")
        return {
            "retried": len(retried),
            "ids": [str(j["id"]) for j in retried],
            "skipped": skipped,
            "skipped_count": len(skipped),
            "epoch": self.store.epoch,
            "revision": rev,
        }

    def pause_all_jobs(self) -> dict[str, Any]:
        with self._mutation_lock:
            self._resume_after_pause = False
            running_ids, queued_cnt, rev = self.store.pause_all()
            for rid in running_ids:
                if rid in self._active_job_ids:
                    self._pausing_job_ids.add(rid)
                    ev = self._cancel_events.get(rid)
                    if ev is not None:
                        ev.set()
            pausing_now = bool(self._pausing_job_ids)
            remote_running = any(rid not in self._active_job_ids for rid in running_ids)
        self.prefetch.pause()
        if queued_cnt > 0 or pausing_now:
            self._publish_queue_resync(rev, stage="paused_all")
        msg = ""
        if remote_running:
            prefix = "已暂停其余排队任务；" if queued_cnt > 0 else ""
            msg = f"{prefix}当前运行中的任务位于另一个窗口，请在对应窗口暂停或关闭多余窗口。"
        return {
            "paused_queued": queued_cnt,
            "pausing": pausing_now,
            "remote_running": remote_running,
            "message": msg,
            "epoch": self.store.epoch,
            "revision": rev,
        }

    def resume_all_jobs(self) -> dict[str, Any]:
        with self._mutation_lock:
            if self.storage_ctrl.is_cleaning:
                raise AppError("STORAGE_CLEANUP_IN_PROGRESS", "正在清理存储空间，请等待完成后再恢复任务。")
            if self.updater.is_updating():
                raise AppError("UPDATE_IN_PROGRESS", "正在下载或准备版本升级，暂时无法恢复任务。")
            if self.model_updater.is_updating():
                raise AppError("MODEL_UPDATE_IN_PROGRESS", "正在更新语音识别模型，请等待完成后再恢复任务。")
            if self._dispatcher.all_slots_isolated:
                raise AppError(
                    "CUDA_FATAL",
                    "所有可用显卡均因硬件或驱动异常已被隔离，无法恢复任务，请检查显卡连接与驱动后重启程序。",
                )
            resumed, rev = self.store.resume_all()
            if self._pausing_job_ids:
                self._resume_after_pause = True
            pausing_now = bool(self._pausing_job_ids) and not self._resume_after_pause
        self._notify_dispatcher()
        if not pausing_now:
            self.prefetch.resume()
        if resumed > 0:
            self._publish_queue_resync(rev, stage="resumed_all")
        return {
            "resumed": resumed,
            "pausing": pausing_now,
            "epoch": self.store.epoch,
            "revision": rev,
        }

    def move_job_next(self, job_id: str) -> dict[str, Any]:
        with self._mutation_lock:
            updated = self.store.move_job_next(job_id)
            if updated is None:
                raise KeyError(job_id)
            active_now = bool(self._active_job_ids)
        self.prefetch.mark_moved_next(job_id)
        if active_now and self._worker_thread is not None:
            self.prefetch.update_queue()
        rev = int(updated["revision"])
        self._publish_queue_resync(rev, stage="reordered")
        return updated

    def cancel_or_delete_job(self, job_id: str) -> dict[str, Any]:
        with self._mutation_lock:
            job, is_tomb, epoch, rev = self.store.get_job(job_id)
            if job is None:
                return {"action": "gone" if is_tomb else "missing", "epoch": epoch, "revision": rev}
            status = str(job["status"])
            if status in ACTIVE_STATUSES:
                # Single-job cancel always overrides any pending pause intent.
                self._pausing_job_ids.discard(job_id)
                ev = self._cancel_events.get(job_id)
                if ev is not None:
                    ev.set()
                action, updated = self.store.request_cancel(job_id)
                is_active_branch = True
            else:
                if self.storage_ctrl.is_cleaning:
                    raise AppError("STORAGE_CLEANUP_IN_PROGRESS", "正在清理存储空间，请等待完成后再删除任务记录。")
                action, updated = ("delete", None)
                deleted, new_rev = self.store.delete_job(job_id)
                is_active_branch = False
            active_now = bool(self._active_job_ids)
            should_resume_prefetch = (
                is_active_branch
                and not self._closed
                and not self.storage_ctrl.is_cleaning
                and not self._pausing_job_ids
                and not self.store.has_paused_jobs()
            )

        self.prefetch.cancel(job_id)
        if should_resume_prefetch and self.prefetch.is_paused():
            self.prefetch.resume()
        if is_active_branch:
            if active_now and self._worker_thread is not None:
                self.prefetch.update_queue()
            if updated is not None:
                self.event_bus.publish(
                    AppEvent(
                        kind="job",
                        job_id=job_id,
                        run_id=str(updated["run_id"]),
                        stage=str(updated["stage"]),
                        label=str(updated["stage_label"]),
                        percent=float(updated["progress"]),
                        revision=int(updated["revision"]),
                        epoch=self.store.epoch,
                        extra={"job": updated},
                    )
                )
            return {
                "action": action,
                "job": updated,
                "epoch": self.store.epoch,
                "revision": int(updated["revision"]) if updated else rev,
            }

        if deleted:
            cleanup_job_tmp_dir(self.paths, job_id)
            self.event_bus.publish(
                AppEvent(
                    kind="job",
                    job_id=job_id,
                    stage="deleted",
                    revision=new_rev,
                    epoch=self.store.epoch,
                    extra={"deleted": True},
                )
            )
        return {"action": "deleted", "epoch": self.store.epoch, "revision": new_rev}

    def storage_status(self) -> dict[str, Any]:
        return self.storage_ctrl.status()

    def _can_start_storage_cleanup_locked(self) -> tuple[bool, str]:
        if self.storage_ctrl.is_cleaning:
            return (False, "正在清理存储空间，请等待当前清理完成。")
        if self._archive_reads_inflight > 0:
            return (False, "正在读取或导出任务归档，请稍后再清理。")
        if self._active_job_ids or self._pausing_job_ids or self.store.has_inflight_jobs():
            return (False, "队列中仍有运行中或排队中的任务，请等待完成或先点击「全部暂停」后再清理。")
        if self.prefetch.has_active_workers():
            return (False, "后台音频预提取正在退出，请稍后再清理。")
        if self.updater.is_updating():
            return (False, "正在执行软件版本更新，请等待完成后再清理。")
        if self.model_updater.is_updating():
            return (False, "正在更新语音识别模型，请等待完成后再清理。")
        if self.is_mux_running():
            return (False, "正在封装 MKV 软字幕，请等待完成或取消后再清理。")
        if self._peer_probe.active_peer_count() > 0:
            return (False, "同目录下还有其他正在运行的 jav-sub 窗口，请先关闭后再清理。")
        return (True, "")

    def storage_summary(self) -> dict[str, Any]:
        return self.storage_ctrl.summary()

    def start_storage_cleanup(
        self,
        categories: list[str],
        model_item_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        return self.storage_ctrl.start_cleanup(categories, model_item_ids)

    def clear_finished(self) -> tuple[list[str], int]:
        with self._mutation_lock:
            if self.storage_ctrl.is_cleaning:
                raise AppError("STORAGE_CLEANUP_IN_PROGRESS", "正在清理存储空间，请等待完成后再清除任务记录。")
            removed, rev = self.store.clear_finished_jobs()
        for jid in removed:
            cleanup_job_tmp_dir(self.paths, jid)
        if removed:
            self.event_bus.publish(
                AppEvent(
                    kind="job",
                    stage="cleared_finished",
                    revision=rev,
                    epoch=self.store.epoch,
                    extra={"deleted_ids": removed},
                )
            )
        return (removed, rev)

    def model_readiness(self, *, include_cuda_probe: bool = True) -> dict[str, Any]:
        snap = self.settings.current()
        model_update_state = self.model_updater.status(refresh=True)
        return build_model_readiness(
            self.paths,
            snap,
            include_cuda_probe=include_cuda_probe,
            model_update_state=model_update_state,
        )
