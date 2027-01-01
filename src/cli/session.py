"""Headless CLI batch execution session coordinating GPU dispatch, prefetch, and clean cancellation."""

from __future__ import annotations

import json
import signal
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from cli.output import emit_error, emit_json
from core.errors import AppError, OutputConflictError, redact_sensitive_text
from core.events import AppEvent, EventBus
from core.gpu import (
    GpuPoolCoordinator,
    GpuTarget,
    SlotFileLockGuard,
    WorkspaceGpuLock,
    build_gpu_inventory,
    resolve_gpu_worker_limit,
)
from core.paths import WorkspaceInstanceLock, WorkspacePaths
from core.settings import ConfigSnapshot, SettingsManager
from core.store import JobStore, NewJobRequest
from pipeline.dispatcher import (
    DispatchSlot,
    JobDispatcher,
    finalize_unhandled_claimed_job,
    safe_release_foreground,
)
from pipeline.prefetch import AudioScheduler, PrefetchCandidate
from pipeline.runner import PipelineRunner

RunPlanner = Callable[[JobStore], tuple[list[NewJobRequest], list[dict[str, Any]], int]]
RetryPlanner = Callable[[JobStore], tuple[list[dict[str, Any]], list[dict[str, Any]], int]]


def run_cli_session(
    ws: WorkspacePaths,
    settings: SettingsManager,
    planner: RunPlanner | None,
    *,
    snapshot_overrides: dict[str, str],
    json_output: bool,
    retry_planner: RetryPlanner | None = None,
    plan_before_recover: bool = False,
    empty_retry_message: str = "",
) -> int:
    bus = EventBus()
    emit_lock = threading.Lock()
    if json_output:

        def _emit_ev(ev: Any) -> None:
            with emit_lock:
                print(json.dumps(ev.to_dict(), ensure_ascii=False), flush=True)

        bus.subscribe_sync(_emit_ev)
    else:

        def _emit_log(ev: Any) -> None:
            if ev.kind == "log" and ev.message:
                with emit_lock:
                    print(ev.message, flush=True)

        bus.subscribe_sync(_emit_log)

    instance_lock = WorkspaceInstanceLock(ws)
    try:
        instance_lock.acquire()
    except RuntimeError as exc:
        return emit_error(str(exc), code="WORKSPACE_BUSY", json_output=json_output, stream=True)
    store: JobStore | None = None
    runners: list[PipelineRunner] = []
    prefetch: AudioScheduler | None = None
    prev_sigint = signal.getsignal(signal.SIGINT)

    exit_code = 0
    try:
        should_recover = instance_lock.active_peer_count() == 0
        store = JobStore(
            ws.web_db_path,
            recover_interrupted=should_recover and not plan_before_recover,
        )
        if retry_planner is not None:
            retry_specs_list, pre_skipped, plan_rc = retry_planner(store)
            reqs: list[NewJobRequest] = []
        else:
            assert planner is not None
            reqs, pre_skipped, plan_rc = planner(store)
            retry_specs_list = []
        if should_recover and plan_before_recover:
            store.recover_interrupted_jobs()
        if plan_rc != 0:
            return plan_rc

        if retry_planner is not None and not retry_specs_list:
            if json_output:
                emit_json({"kind": "summary", "ok": True, "results": list(pre_skipped)}, stream=True)
            elif pre_skipped:
                print(f"未重试任何失败任务（跳过 {len(pre_skipped)} 个冲突/不支持项）。", flush=True)
            elif empty_retry_message:
                print(empty_retry_message, flush=True)
            return 0

        indexed_reqs = [(f"cli-{idx}", req) for idx, req in enumerate(reqs)]
        next_req_idx = [0]
        fifo_lock = threading.Lock()
        eff_session_snap = settings.current().with_overrides(**(snapshot_overrides or {}))

        gpu_inventory = build_gpu_inventory(eff_session_snap)
        eligible_targets = gpu_inventory.worker_targets(8)
        total_work = len(retry_specs_list) + len(indexed_reqs)
        max_allowed_workers = resolve_gpu_worker_limit(len(eligible_targets), eff_session_snap)
        worker_count = (
            min(total_work, max_allowed_workers)
            if total_work >= 2 and len(eligible_targets) >= 2
            else 1
        )
        slot_targets: list[GpuTarget | None] = (
            list(eligible_targets)
            if eligible_targets
            else [None]
        )

        use_bg_prefetch = len(indexed_reqs) >= 2 and eff_session_snap.audio_prefetch_concurrency != 0
        if use_bg_prefetch or worker_count >= 2:
            _CLI_PREFETCH_WINDOW = 16

            def _cli_candidates() -> list[PrefetchCandidate]:
                base_snap = settings.current()
                snap_cache: dict[tuple[str, str, int], ConfigSnapshot] = {}
                cands: list[PrefetchCandidate] = []
                with fifo_lock:
                    start = next_req_idx[0]
                for pf_key, r in indexed_reqs[start : start + _CLI_PREFETCH_WINDOW]:
                    cache_key = (str(r.backend), str(r.target_lang), int(r.max_workers))
                    job_snap = snap_cache.get(cache_key)
                    if job_snap is None:
                        merged: dict[str, Any] = dict(snapshot_overrides or {})
                        merged.update(
                            TRANSLATION_BACKEND=r.backend,
                            TARGET_LANG=r.target_lang,
                            TRANSLATION_MAX_WORKERS=r.max_workers,
                        )
                        job_snap = base_snap.with_overrides(**merged)
                        snap_cache[cache_key] = job_snap
                    cands.append(
                        PrefetchCandidate(
                            key=pf_key,
                            video_path=Path(r.video_path),
                            snapshot=job_snap,
                            job_kind=str(r.job_kind or "video"),
                            has_generation=False,
                            display_name=Path(r.video_path).name,
                        )
                    )
                return cands

            prefetch = AudioScheduler(
                ws,
                event_bus=bus,
                candidate_provider=_cli_candidates if use_bg_prefetch else None,
            )

        gpu_pool = GpuPoolCoordinator(slot_count=len(slot_targets))
        ws_gpu_lock = WorkspaceGpuLock(ws)

        def _has_peers() -> bool:
            return instance_lock.active_peer_count() > 0

        dispatch_slots: list[DispatchSlot] = []
        for slot_idx, target in enumerate(slot_targets):
            probe_idx = target.probe_index if target is not None else 0
            gpu_lbl = (
                f"GPU #{slot_idx + 1} ({target.name})"
                if (target is not None and worker_count > 1)
                else ""
            )
            slot_lock = SlotFileLockGuard(ws_gpu_lock, target, fallback_slot=slot_idx)
            runner = PipelineRunner(
                ws,
                settings,
                store,
                gpu=gpu_pool.slot(slot_idx),
                event_bus=bus,
                prefetch_manager=prefetch,
                gpu_index=probe_idx,
                gpu_target=target,
                gpu_label=gpu_lbl,
                slot_lock=slot_lock,
                has_peers_fn=_has_peers,
            )
            runners.append(runner)
            dispatch_slots.append(
                DispatchSlot(
                    slot_index=slot_idx,
                    runner=runner,
                    target=target,
                    lock_guard=slot_lock,
                )
            )
        cancel_ev = threading.Event()
        stop_dispatch_ev = threading.Event()

        def _on_sigint(*_a: Any) -> None:
            cancel_ev.set()
            stop_dispatch_ev.set()
            if prefetch is not None:
                prefetch.signal_cancel()

        signal.signal(signal.SIGINT, _on_sigint)
        results = list(pre_skipped)
        results_lock = threading.Lock()
        claim_failure: list[tuple[str, str, int]] = []
        unhandled_err: list[str] = []

        work_items: list[tuple[str, Any, str | None, int]] = (
            [("retry_spec", spec, None, -1) for spec in retry_specs_list]
            + [("req", req, pf_key, idx) for idx, (pf_key, req) in enumerate(indexed_reqs)]
        )
        cursor = [0]

        def _cli_has_pending() -> bool:
            with fifo_lock:
                return cursor[0] < len(work_items)

        def _cli_claim_next(_slot: DispatchSlot) -> tuple[str, dict[str, Any], str | None] | None:
            while True:
                with fifo_lock:
                    if cancel_ev.is_set() or stop_dispatch_ev.is_set() or cursor[0] >= len(work_items):
                        return None
                    kind, item_obj, pf_key, req_idx = work_items[cursor[0]]
                    cursor[0] += 1
                    if kind == "req":
                        next_req_idx[0] = max(next_req_idx[0], req_idx + 1)
                if kind == "retry_spec":
                    spec = item_obj
                    jid = str(spec["job_id"])
                    fail_fast = bool(spec.get("fail_fast", False))
                    try:
                        claimed_retry = store.prepare_retry(
                            jid,
                            backend=str(spec["backend"]),
                            target_lang=str(spec["target_lang"]),
                            max_workers=int(spec["max_workers"]),
                            mode=str(spec["mode"]),
                            paused=False,
                            start_immediately=True,
                            expected_run_id=str(spec.get("expected_run_id") or ""),
                            allow_done=False,
                        )
                    except OutputConflictError as exc:
                        if fail_fast:
                            with fifo_lock:
                                claim_failure.append(
                                    ("OUTPUT_CONFLICT", f"输出路径与队列中未结束任务冲突：{exc.output_path}。", 2)
                                )
                            cancel_ev.set()
                            stop_dispatch_ev.set()
                            return None
                        with results_lock:
                            results.append(
                                {
                                    "job_id": jid,
                                    "run_id": "",
                                    "status": "skipped",
                                    "srt_path": "",
                                    "cue_count": 0,
                                    "duration_s": 0.0,
                                    "error_code": exc.code,
                                    "error_message": exc.user_message,
                                }
                            )
                        continue
                    except AppError as exc:
                        if fail_fast:
                            with fifo_lock:
                                claim_failure.append((exc.code, exc.user_message, 2))
                            cancel_ev.set()
                            stop_dispatch_ev.set()
                            return None
                        with results_lock:
                            results.append(
                                {
                                    "job_id": jid,
                                    "run_id": "",
                                    "status": "skipped",
                                    "srt_path": "",
                                    "cue_count": 0,
                                    "duration_s": 0.0,
                                    "error_code": exc.code,
                                    "error_message": exc.user_message,
                                }
                            )
                        continue
                    except ValueError as exc:
                        msg = str(exc)
                        if fail_fast:
                            code = (
                                "JOB_ALREADY_DONE"
                                if "已完成" in msg
                                else ("JOB_STATE_CHANGED" if "发生变化" in msg else "JOB_ACTIVE")
                            )
                            with fifo_lock:
                                claim_failure.append((code, msg, 2))
                            cancel_ev.set()
                            stop_dispatch_ev.set()
                            return None
                        with results_lock:
                            results.append(
                                {
                                    "job_id": jid,
                                    "run_id": "",
                                    "status": "skipped",
                                    "srt_path": "",
                                    "cue_count": 0,
                                    "duration_s": 0.0,
                                    "error_code": "SKIPPED",
                                    "error_message": msg,
                                }
                            )
                        continue
                    if claimed_retry is None:
                        if fail_fast:
                            with fifo_lock:
                                claim_failure.append(("JOB_NOT_FOUND", f"找不到任务 ID：{jid}", 2))
                            cancel_ev.set()
                            stop_dispatch_ev.set()
                            return None
                        continue
                    return ("retry_spec", claimed_retry, None)
                req = item_obj
                try:
                    claimed = store.submit_and_start(req)
                except OutputConflictError as exc:
                    msg = (
                        f"[{req.video_path.name}] 与队列中未结束任务输出路径冲突：{exc.output_path}。"
                        "请先等待/取消对应任务，或改用 --on-exists rename / skip。"
                    )
                    with fifo_lock:
                        claim_failure.append(("OUTPUT_CONFLICT", msg, 2))
                    cancel_ev.set()
                    stop_dispatch_ev.set()
                    raise
                try:
                    if prefetch is not None and pf_key is not None:
                        prefetch.claim_foreground(
                            pf_key,
                            needs_audio=(str(req.job_kind or "video") == "video"),
                        )
                except BaseException as exc:
                    safe_release_foreground(prefetch, pf_key)
                    finalize_unhandled_claimed_job(store, bus, claimed, exc)
                    raise
                return ("req", claimed, pf_key)

        def _cli_on_claim_error(_slot: DispatchSlot, exc: BaseException) -> None:
            nonlocal exit_code
            if isinstance(exc, OutputConflictError):
                return
            msg = f"提交或领取任务失败：{redact_sensitive_text(str(exc)) or type(exc).__name__}"
            with results_lock:
                unhandled_err.append(msg)
                if exit_code == 0:
                    exit_code = 1
            cancel_ev.set()
            stop_dispatch_ev.set()

        def _cli_execute_item(
            slot: DispatchSlot,
            work: tuple[str, dict[str, Any], str | None],
        ) -> Any:
            _kind, claimed, pf_key = work
            exec_kw: dict[str, Any] = {
                "cancel_event": cancel_ev,
                "claimed_job": claimed,
            }
            if snapshot_overrides:
                exec_kw["snapshot_overrides"] = snapshot_overrides
            if prefetch is not None and pf_key is not None:
                exec_kw["prefetch_key"] = pf_key
            return slot.runner.execute_job(str(claimed["job_id"]), **exec_kw)

        def _cli_on_item_done(
            _slot: DispatchSlot,
            work: tuple[str, dict[str, Any], str | None],
            res: Any,
            exc: BaseException | None,
        ) -> None:
            nonlocal exit_code
            kind, claimed, pf_key = work
            if kind == "req":
                safe_release_foreground(prefetch, pf_key)
            if exc is not None:
                finalize_unhandled_claimed_job(store, bus, claimed, exc)
                label = Path(str(claimed.get("video_path") or "")).name or str(claimed.get("job_id") or "")
                msg = f"[{label}] 执行发生未预期异常：{redact_sensitive_text(str(exc)) or type(exc).__name__}"
                with results_lock:
                    unhandled_err.append(msg)
                    if exit_code == 0:
                        exit_code = 1
                cancel_ev.set()
                stop_dispatch_ev.set()
                return
            if res is not None:
                with results_lock:
                    results.append(res.__dict__)
                    if res.status == "cancelled":
                        exit_code = 130
                        stop_dispatch_ev.set()
                    elif res.status != "done" and exit_code == 0:
                        exit_code = 4

        def _cli_on_slot_isolated(slot: DispatchSlot, reason: str) -> None:
            msg = f"[WARN] {slot.label} 发生硬件异常，已自动隔离该设备，其余显卡将继续处理：{reason}"
            if json_output:
                bus.publish(AppEvent(kind="log", message=msg, level="warn"))
            else:
                with emit_lock:
                    print(msg, flush=True)

        def _cli_on_all_slots_isolated(reason: str) -> None:
            nonlocal exit_code
            with results_lock:
                if exit_code == 0:
                    exit_code = 4
            stop_dispatch_ev.set()
            msg = f"[ERROR] 所有可用显卡均发生硬件或驱动异常，已停止继续领取剩余任务，请检查显卡连接与驱动：{reason}"
            if json_output:
                bus.publish(AppEvent(kind="log", message=msg, level="stage-error"))
            else:
                with emit_lock:
                    print(msg, file=sys.stderr, flush=True)

        dispatcher = JobDispatcher(
            dispatch_slots,
            get_worker_limit=lambda: worker_count,
            has_pending=_cli_has_pending,
            claim_next=_cli_claim_next,
            execute_item=_cli_execute_item,
            on_item_done=_cli_on_item_done,
            on_claim_error=_cli_on_claim_error,
            on_slot_isolated=_cli_on_slot_isolated,
            on_all_slots_isolated=_cli_on_all_slots_isolated,
            has_peers=_has_peers,
            should_stop=lambda: cancel_ev.is_set() or stop_dispatch_ev.is_set(),
            stop_when_idle=True,
            idle_poll_s=0.2,
            lock_retry_s=0.2,
            thread_name="cli-dispatcher",
        )
        dispatcher.run_blocking()

        if claim_failure:
            err_code, err_msg, err_rc = claim_failure[0]
            return emit_error(err_msg, code=err_code, json_output=json_output, stream=True, exit_code=err_rc)
        if unhandled_err:
            return emit_error(
                unhandled_err[0],
                code="CLI_EXECUTION_ERROR",
                json_output=json_output,
                stream=True,
                exit_code=max(1, exit_code),
            )
        if cancel_ev.is_set() and exit_code == 0:
            exit_code = 130

        if json_output:
            emit_json({"kind": "summary", "ok": exit_code == 0, "results": results}, stream=True)
    finally:
        signal.signal(signal.SIGINT, prev_sigint)
        failed_ids: set[str] = set()
        can_sweep = False
        if prefetch is not None:
            prefetch.shutdown()
        for slot_runner in runners:
            slot_runner.shutdown()
        if store is not None:
            try:
                failed_ids = store.failed_job_ids()
                can_sweep = True
            except Exception:
                pass
            store.close()
        instance_lock.release(preserve_job_ids=failed_ids, sweep_tmp=can_sweep)

    return exit_code
