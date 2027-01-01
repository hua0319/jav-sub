"""CLI `jobs` subcommands (`list`, `show`, `subtitles`, `reexport`, `mux`, `retranslate`, `retry`, `delete`)."""

from __future__ import annotations

import argparse
import shutil
import signal
import threading
from pathlib import Path
from typing import Any

from app.export import (
    execute_reexport,
    load_job_subtitles,
    plan_mux_target,
    plan_retranslate_request,
    validate_output_dir,
)
from app.jobs import cleanup_job_tmp_dir
from cli.output import emit_error, emit_json, mask_overrides_for_output
from cli.parser import resolve_effective_backend_and_overrides, resolve_max_workers, split_csv_arg
from cli.session import run_cli_session
from core.errors import AppError, JobCancelledError, OutputConflictError
from core.mux import (
    acquire_mux_slot,
    prepare_mux_tracks_from_generation,
    run_mkv_mux,
)
from core.paths import WorkspaceInstanceLock, WorkspacePaths
from core.settings import SettingsManager
from core.store import ACTIVE_STATUSES, JobStore, NewJobRequest
from subtitles.options import SubtitleOptions

_MUX_VALIDATION_CODES = frozenset(
    {
        "INVALID_ARGS",
        "INVALID_MODE",
        "INVALID_OUTPUT_PATH",
        "OUTPUT_CONFLICT",
        "CORRUPT_GENERATION",
        "EMPTY_ARCHIVE",
        "NO_TRANSLATION_IN_ARCHIVE",
        "MUX_UNSUPPORTED_SOURCE",
        "SOURCE_VIDEO_MISSING",
        "INSUFFICIENT_DISK_SPACE",
        "TARGET_EXISTS",
        "MUX_BUSY",
        "JOB_NOT_DONE",
    }
)


def _load_job_or_error(
    store: JobStore,
    job_id: str,
    *,
    json_output: bool,
    stream: bool = False,
) -> tuple[dict[str, Any] | None, int]:
    job, deleted, _epoch, _rev = store.get_job(job_id)
    if job is not None:
        return (job, 0)
    if deleted:
        rc = emit_error(
            f"任务记录已被删除：{job_id}",
            code="JOB_DELETED",
            json_output=json_output,
            stream=stream,
        )
        return (None, rc)
    rc = emit_error(
        f"找不到任务 ID：{job_id}",
        code="JOB_NOT_FOUND",
        json_output=json_output,
        stream=stream,
    )
    return (None, rc)


def _plan_retranslate_cli(
    ws: WorkspacePaths,
    store: JobStore,
    args: argparse.Namespace,
    *,
    backend: str,
    target_lang: str,
    workers: int,
    stream: bool,
) -> tuple[dict[str, Any] | None, NewJobRequest | None, int]:
    src_job, err_rc = _load_job_or_error(
        store,
        args.job_id,
        json_output=args.json_output,
        stream=stream,
    )
    if src_job is None:
        return (None, None, err_rc)
    try:
        plan, req = plan_retranslate_request(
            ws,
            store,
            src_job,
            mode=str(args.mode or ""),
            target_lang=target_lang,
            backend=backend,
            max_workers=workers,
            explicit_output=str(args.output or ""),
            output_dir_arg=str(args.output_dir or ""),
            on_exists=str(args.on_exists or ""),
        )
    except AppError as exc:
        rc = emit_error(
            exc.user_message,
            code=exc.code,
            json_output=args.json_output,
            stream=stream,
        )
        return (None, None, rc)

    info = {
        "source_job_id": str(src_job["job_id"]),
        "source_generation_dir": str(src_job.get("generation_dir") or ""),
        "mode": plan.mode,
        "base_srt": str(plan.base_srt),
        "output_path": str(plan.resolved_srt) if plan.resolved_srt is not None else str(plan.base_srt),
        "on_exists": plan.on_exists,
        "conflict": plan.conflict,
        "conflict_reason": plan.conflict_reason,
        "skipped": plan.skipped,
    }
    return (info, req, 0)


def handle_jobs_retranslate(ws: WorkspacePaths, settings: SettingsManager, args: argparse.Namespace) -> int:
    stream = not bool(args.dry_run)
    if args.output and args.output_dir:
        return emit_error(
            "--output 与 --output-dir 不能同时使用。",
            code="INVALID_ARGS",
            json_output=args.json_output,
            stream=stream,
        )
    try:
        validate_output_dir(args.output_dir, forbidden_dir=ws.outputs_dir)
    except AppError as exc:
        return emit_error(exc.user_message, code=exc.code, json_output=args.json_output, stream=stream)

    snap = settings.current()
    backend, overrides, eff_snap = resolve_effective_backend_and_overrides(args, ws, snap)
    target_lang = args.target_lang or eff_snap.target_lang
    workers = resolve_max_workers(args, eff_snap)

    if args.dry_run:
        ro_store = JobStore(ws.web_db_path, recover_interrupted=False, advance_epoch=False)
        try:
            info, _req, err_rc = _plan_retranslate_cli(
                ws,
                ro_store,
                args,
                backend=backend,
                target_lang=target_lang,
                workers=workers,
                stream=False,
            )
            if err_rc != 0 or info is None:
                return err_rc
        finally:
            ro_store.close()
        plan_payload = {
            "ok": True,
            "dry_run": True,
            **info,
            "backend": backend,
            "target_lang": target_lang,
            "max_workers": workers,
            "overrides": mask_overrides_for_output(overrides),
        }
        if args.json_output:
            emit_json(plan_payload)
        else:
            status_note = "跳过（已存在）" if info["skipped"] else f"输出 -> {info['output_path']}"
            print(f"[DRY-RUN] 重译任务 {info['source_job_id']} ({info['mode']}, {backend}, {target_lang}): {status_note}")
        return 0

    def _planner(store: JobStore) -> tuple[list[NewJobRequest], list[dict[str, Any]], int]:
        info, req, err_rc = _plan_retranslate_cli(
            ws,
            store,
            args,
            backend=backend,
            target_lang=target_lang,
            workers=workers,
            stream=True,
        )
        if err_rc != 0 or info is None:
            return ([], [], err_rc)
        if req is None:
            skip_res = {
                "job_id": "",
                "run_id": "",
                "status": "skipped",
                "srt_path": info["base_srt"],
                "cue_count": 0,
                "duration_s": 0.0,
                "error_code": "",
                "error_message": "",
            }
            if not args.json_output:
                print(f"目标字幕已存在 {Path(info['base_srt']).name}，按 --on-exists skip 跳过", flush=True)
            return ([], [skip_res], 0)
        return ([req], [], 0)

    return run_cli_session(
        ws,
        settings,
        _planner,
        snapshot_overrides=overrides,
        json_output=args.json_output,
    )


def handle_jobs_retry(ws: WorkspacePaths, settings: SettingsManager, args: argparse.Namespace) -> int:
    stream = not bool(args.dry_run)
    jid_arg = str(getattr(args, "job_id", "") or "").strip()
    retry_all_failed = bool(getattr(args, "failed", False))
    if bool(jid_arg) == retry_all_failed:
        return emit_error(
            "请指定单个 job_id 或 --failed（二选一）。",
            code="INVALID_ARGS",
            json_output=args.json_output,
            stream=stream,
        )

    snap = settings.current()
    backend, overrides, eff_snap = resolve_effective_backend_and_overrides(args, ws, snap)
    target_lang = args.target_lang or eff_snap.target_lang
    workers = resolve_max_workers(args, eff_snap)
    req_mode = str(getattr(args, "mode", "") or "").strip()

    if retry_all_failed:
        if args.dry_run:
            ro_store = JobStore(ws.web_db_path, recover_interrupted=False, advance_epoch=False)
            try:
                planned, skipped = ro_store.plan_retry_failed(
                    backend=backend,
                    target_lang=target_lang,
                    max_workers=workers,
                    mode=req_mode,
                )
            finally:
                ro_store.close()
            payload = {
                "ok": True,
                "dry_run": True,
                "failed_batch": True,
                "count": len(planned),
                "skipped_count": len(skipped),
                "items": planned,
                "skipped": skipped,
                "overrides": mask_overrides_for_output(overrides),
            }
            if args.json_output:
                emit_json(payload)
            else:
                print(
                    f"[DRY-RUN] 将按原队列顺序重试 {len(planned)} 个失败任务"
                    + (f"（跳过 {len(skipped)} 个冲突/不支持项）" if skipped else "")
                )
                for item in planned:
                    print(f"  - {item['job_id']} (order={item['queue_order']}, {item['mode']}) -> {item['output_path']}")
            return 0

        def _plan_failed_retries(store: JobStore) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
            planned, skipped = store.plan_retry_failed(
                backend=backend,
                target_lang=target_lang,
                max_workers=workers,
                mode=req_mode,
            )
            skipped_results = [
                {
                    "job_id": str(item["job_id"]),
                    "run_id": "",
                    "status": "skipped",
                    "srt_path": "",
                    "cue_count": 0,
                    "duration_s": 0.0,
                    "error_code": str(item.get("code") or ""),
                    "error_message": str(item.get("reason") or ""),
                }
                for item in skipped
            ]
            lazy_specs = [
                {
                    "job_id": str(item["job_id"]),
                    "expected_run_id": str(item["run_id"]),
                    "backend": backend,
                    "target_lang": target_lang,
                    "max_workers": workers,
                    "mode": req_mode,
                }
                for item in planned
            ]
            return (lazy_specs, skipped_results, 0)

        return run_cli_session(
            ws,
            settings,
            None,
            retry_planner=_plan_failed_retries,
            plan_before_recover=True,
            empty_retry_message="当前没有可重试的失败任务。",
            snapshot_overrides=overrides,
            json_output=args.json_output,
        )

    def _validate_retryable(store: JobStore) -> tuple[dict[str, Any] | None, int]:
        src_job, err_rc = _load_job_or_error(
            store,
            args.job_id,
            json_output=args.json_output,
            stream=stream,
        )
        if src_job is None:
            return (None, err_rc)
        status = str(src_job.get("status") or "")
        if status in ACTIVE_STATUSES:
            rc = emit_error(
                f"任务尚未结束（当前状态：{status}），无法重试。",
                code="JOB_ACTIVE",
                json_output=args.json_output,
                stream=stream,
            )
            return (None, rc)
        if status == "done":
            rc = emit_error(
                "任务已完成，如需重新导出或重译请使用 jobs reexport 或 jobs retranslate。",
                code="JOB_ALREADY_DONE",
                json_output=args.json_output,
                stream=stream,
            )
            return (None, rc)
        return (src_job, 0)

    if args.dry_run:
        ro_store = JobStore(ws.web_db_path, recover_interrupted=False, advance_epoch=False)
        try:
            src_job, err_rc = _validate_retryable(ro_store)
            if err_rc != 0 or src_job is None:
                return err_rc
            try:
                _, plan = ro_store.plan_retry(
                    args.job_id,
                    backend=backend,
                    target_lang=target_lang,
                    max_workers=workers,
                    mode=req_mode,
                )
            except AppError as exc:
                return emit_error(
                    exc.user_message,
                    code=exc.code,
                    json_output=args.json_output,
                    stream=False,
                )
            if plan is None:
                return emit_error(
                    f"找不到任务 ID：{args.job_id}",
                    code="JOB_NOT_FOUND",
                    json_output=args.json_output,
                    stream=False,
                )
            is_export_retry = bool(plan["is_export_retry"])
            eff_mode = str(plan["mode"])
            eff_backend = str(plan["backend"])
            eff_lang = str(plan["target_lang"])
            eff_workers = int(plan["max_workers"])
            expected_srt = str(plan["output_path"])
            has_conflict = bool(plan["conflict"])
        finally:
            ro_store.close()

        plan_payload = {
            "ok": not has_conflict,
            "dry_run": True,
            "job_id": str(src_job["job_id"]),
            "previous_status": str(src_job["status"]),
            "is_export_retry": is_export_retry,
            "mode": eff_mode,
            "backend": eff_backend,
            "target_lang": eff_lang,
            "max_workers": eff_workers,
            "output_path": expected_srt,
            "conflict": has_conflict,
            "overrides": mask_overrides_for_output(overrides),
        }
        if args.json_output:
            emit_json(plan_payload)
        else:
            kind_note = (
                "复用已有归档重新导出"
                if is_export_retry
                else ("仅日文" if eff_mode == "ja_only" else f"{eff_mode} / {eff_backend} / {eff_lang}")
            )
            conflict_note = " [CONFLICT]" if has_conflict else ""
            print(f"[DRY-RUN] 重试任务 {src_job['job_id']} ({kind_note}): -> {expected_srt}{conflict_note}")
        return 0 if not has_conflict else 2

    def _plan_single_retry(store: JobStore) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
        src_job, err_rc = _validate_retryable(store)
        if err_rc != 0 or src_job is None:
            return ([], [], err_rc)
        try:
            _, plan = store.plan_retry(
                args.job_id,
                backend=backend,
                target_lang=target_lang,
                max_workers=workers,
                mode=req_mode,
            )
        except AppError as exc:
            return ([], [], emit_error(exc.user_message, code=exc.code, json_output=args.json_output, stream=True))
        if plan is None:
            rc = emit_error(f"找不到任务 ID：{args.job_id}", code="JOB_NOT_FOUND", json_output=args.json_output, stream=True)
            return ([], [], rc)
        if plan["conflict"]:
            rc = emit_error(
                f"输出路径与队列中未结束任务冲突：{plan['output_path']}。",
                code="OUTPUT_CONFLICT",
                json_output=args.json_output,
                stream=True,
            )
            return ([], [], rc)
        spec = {
            "job_id": str(src_job["job_id"]),
            "expected_run_id": str(src_job["run_id"]),
            "backend": backend,
            "target_lang": target_lang,
            "max_workers": workers,
            "mode": req_mode,
            "fail_fast": True,
        }
        return ([spec], [], 0)

    return run_cli_session(
        ws,
        settings,
        None,
        retry_planner=_plan_single_retry,
        snapshot_overrides=overrides,
        json_output=args.json_output,
    )


def handle_jobs(ws: WorkspacePaths, settings: SettingsManager, args: argparse.Namespace) -> int:
    action = args.jobs_action
    if action == "retranslate":
        return handle_jobs_retranslate(ws, settings, args)
    if action == "retry":
        return handle_jobs_retry(ws, settings, args)

    store = JobStore(ws.web_db_path, recover_interrupted=False, advance_epoch=False)
    try:
        if action == "delete":
            target_id = str(args.job_id or "").strip()
            clear_all = bool(args.finished)
            if bool(target_id) == clear_all:
                return emit_error(
                    "请指定单个 job_id，或使用 --finished 批量清除已结束任务（二者不可同时使用）。",
                    code="INVALID_ARGS",
                    json_output=args.json_output,
                )
            try:
                with WorkspaceInstanceLock(ws).gate_lock(timeout_s=1.0):
                    if clear_all:
                        removed, rev = store.clear_finished_jobs()
                        for jid in removed:
                            cleanup_job_tmp_dir(ws, jid)
                        payload = {
                            "ok": True,
                            "removed": removed,
                            "count": len(removed),
                            "revision": rev,
                        }
                        if args.json_output:
                            emit_json(payload)
                        else:
                            print(f"已清除 {len(removed)} 条已结束任务记录。")
                        return 0

                    job, err_rc = _load_job_or_error(store, target_id, json_output=args.json_output)
                    if job is None:
                        return err_rc
                    try:
                        deleted, rev = store.delete_job(target_id)
                    except ValueError as exc:
                        return emit_error(str(exc), code="JOB_ACTIVE", json_output=args.json_output)
                    if deleted:
                        cleanup_job_tmp_dir(ws, target_id)
                    payload = {
                        "ok": True,
                        "job_id": target_id,
                        "deleted": bool(deleted),
                        "revision": rev,
                    }
                    if args.json_output:
                        emit_json(payload)
                    else:
                        print(f"已删除任务记录：{target_id}")
                    return 0
            except RuntimeError as exc:
                return emit_error(str(exc), code="WORKSPACE_BUSY", json_output=args.json_output)

        if action == "list":
            jobs, epoch, rev = store.list_jobs()
            wanted_statuses = {s.lower() for s in split_csv_arg(args.status)}
            if wanted_statuses:
                jobs = [j for j in jobs if str(j.get("status") or "").lower() in wanted_statuses]
            total_matched = len(jobs)
            limit = int(args.limit)
            if limit > 0:
                jobs = jobs[:limit]
            payload = {
                "ok": True,
                "epoch": epoch,
                "revision": rev,
                "total": total_matched,
                "jobs": jobs,
            }
            if args.json_output:
                emit_json(payload)
            else:
                if not jobs:
                    print("暂无匹配的任务记录。")
                for j in jobs:
                    print(
                        f"{j['job_id']}  {j['status']:<13}  {j['mode']:<9}  "
                        f"{j['video_name']} -> {j['output_path']}"
                    )
            return 0

        job, err_rc = _load_job_or_error(store, args.job_id, json_output=args.json_output)
        if job is None:
            return err_rc

        if action == "show":
            if args.json_output:
                emit_json({"ok": True, "job": job})
            else:
                print(f"job_id     : {job['job_id']}")
                print(f"status     : {job['status']} ({job['stage_label']})")
                print(f"job_kind   : {job['job_kind']}")
                print(f"mode       : {job['mode']} / {job['target_lang']} ({job['backend']})")
                print(f"input      : {job['video_path']}")
                print(f"output     : {job['output_path']}")
                print(f"archive    : {'可用' if job['archive_available'] else '不可用'}")
                if job["error"]:
                    print(f"error      : [{job['error_code']}] {job['error']}")
            return 0

        if action == "subtitles":
            try:
                sub_payload = load_job_subtitles(job)
            except AppError as exc:
                return emit_error(exc.user_message, code=exc.code, json_output=args.json_output)

            if args.json_output:
                emit_json(sub_payload)
            else:
                print(
                    f"任务 {sub_payload['job_id']}（版本 {sub_payload['generation_id']}，"
                    f"共 {sub_payload['cue_count']} 条，已导出 {sub_payload['exported_cue_count']} 条）"
                )
                for cue in sub_payload["cues"]:
                    tr = f" | {cue['translation']}" if cue["translation"] else ""
                    print(f"  [{cue['start']:.2f}s -> {cue['end']:.2f}s] {cue['ja']}{tr}")
            return 0

        if action == "mux":
            snap = settings.current()
            sub_opts = SubtitleOptions.from_snapshot(
                snap,
                strip_punctuation=args.strip_punctuation,
                wrap_lines=args.wrap_lines,
            )
            prepared = None
            try:
                mux_plan = plan_mux_target(
                    ws,
                    job,
                    mode=str(args.mode or ""),
                    explicit_output=str(args.output or ""),
                    output_dir_arg=str(args.output_dir or ""),
                    on_exists=str(args.on_exists or "rename"),
                )
                if args.dry_run:
                    with WorkspaceInstanceLock(ws).gate_lock(timeout_s=1.0):
                        prepared = prepare_mux_tracks_from_generation(
                            ws,
                            mux_plan.generation_dir,
                            mode=mux_plan.mode,
                            target_lang=mux_plan.target_lang,
                            options=sub_opts,
                        )
                    plan_payload = {
                        "ok": True,
                        "dry_run": True,
                        "job_id": str(job["job_id"]),
                        "source_video": str(mux_plan.source_video),
                        "mode": mux_plan.mode,
                        "output_path": str(mux_plan.dest_mkv),
                        "on_exists": args.on_exists,
                        "strip_punctuation": sub_opts.strip_punctuation,
                        "wrap_lines": sub_opts.wrap_lines,
                        "tracks": [
                            {"language": t.language, "title": t.title, "default": t.default}
                            for t in prepared.tracks
                        ],
                    }
                    if args.json_output:
                        emit_json(plan_payload)
                    else:
                        t_desc = " + ".join(t.title for t in prepared.tracks)
                        print(f"[预演] {mux_plan.source_video.name} -> {mux_plan.dest_mkv}（轨道：{t_desc}）")
                    return 0

                cancel_ev = threading.Event()
                prev_handler = signal.getsignal(signal.SIGINT)

                def _on_sigint(_sig: int, _frame: Any) -> None:
                    cancel_ev.set()

                signal.signal(signal.SIGINT, _on_sigint)
                try:
                    with acquire_mux_slot(ws, timeout_s=0.2):
                        with WorkspaceInstanceLock(ws).gate_lock(timeout_s=1.0):
                            prepared = prepare_mux_tracks_from_generation(
                                ws,
                                mux_plan.generation_dir,
                                mode=mux_plan.mode,
                                target_lang=mux_plan.target_lang,
                                options=sub_opts,
                            )
                        res = run_mkv_mux(
                            mux_plan.source_video,
                            prepared,
                            mux_plan.dest_mkv,
                            paths=ws,
                            on_exists=args.on_exists,
                            forbidden_dir=ws.outputs_dir,
                            cancel_event=cancel_ev,
                        )
                finally:
                    signal.signal(signal.SIGINT, prev_handler)
            except JobCancelledError:
                return emit_error("已取消 MKV 封装。", code="CANCELLED", json_output=args.json_output, exit_code=130)
            except AppError as exc:
                rc = 2 if exc.code in _MUX_VALIDATION_CODES else 4
                return emit_error(exc.user_message, code=exc.code, json_output=args.json_output, exit_code=rc)
            except OSError as exc:
                return emit_error(
                    f"文件系统读写失败：{exc}",
                    code="EXPORT_FAILED",
                    json_output=args.json_output,
                    exit_code=4,
                )
            except RuntimeError as exc:
                return emit_error(str(exc), code="WORKSPACE_BUSY", json_output=args.json_output)
            finally:
                if prepared is not None:
                    shutil.rmtree(prepared.stage_dir, ignore_errors=True)

            out_payload = {
                "ok": True,
                "job_id": str(job["job_id"]),
                "mode": res.mode,
                "output_path": str(res.output_path),
                "output_name": res.output_name,
                "track_count": res.track_count,
                "track_labels": list(res.track_labels),
                "size_bytes": res.size_bytes,
                "duration_s": res.duration_s,
                "skipped_subtitles": list(res.skipped_subtitles),
                "strip_punctuation": sub_opts.strip_punctuation,
                "wrap_lines": sub_opts.wrap_lines,
            }
            if args.json_output:
                emit_json(out_payload)
            else:
                print(
                    f"已无损封装 MKV（{' + '.join(res.track_labels)}，耗时 {res.duration_s:.1f}s）-> {res.output_path}"
                )
            return 0

        # action == "reexport"
        snap = settings.current()
        sub_opts = SubtitleOptions.from_snapshot(
            snap,
            strip_punctuation=args.strip_punctuation,
            wrap_lines=args.wrap_lines,
        )
        try:
            with WorkspaceInstanceLock(ws).gate_lock(timeout_s=1.0):
                reexp = execute_reexport(
                    ws,
                    store,
                    job,
                    mode=str(args.mode or ""),
                    explicit_output=str(args.output or ""),
                    output_dir_arg=str(args.output_dir or ""),
                    on_exists=str(args.on_exists or ""),
                    options=sub_opts,
                )
        except OutputConflictError as exc:
            return emit_error(exc.user_message, code=exc.code, json_output=args.json_output)
        except AppError as exc:
            rc = (
                2
                if exc.code
                in (
                    "INVALID_ARGS",
                    "INVALID_MODE",
                    "INVALID_OUTPUT_PATH",
                    "OUTPUT_CONFLICT",
                    "JOB_NOT_DONE",
                    "CORRUPT_GENERATION",
                    "EMPTY_ARCHIVE",
                    "NO_TRANSLATION_IN_ARCHIVE",
                    "TARGET_EXISTS",
                )
                else 4
            )
            return emit_error(exc.user_message, code=exc.code, json_output=args.json_output, exit_code=rc)
        except RuntimeError as exc:
            return emit_error(str(exc), code="WORKSPACE_BUSY", json_output=args.json_output)

        out_payload = {
            "ok": True,
            "job_id": str(job["job_id"]),
            "mode": reexp.mode,
            "output_path": str(reexp.output_path),
            "cue_count": reexp.cue_count,
            "strip_punctuation": sub_opts.strip_punctuation,
            "wrap_lines": sub_opts.wrap_lines,
            "recovered": reexp.recovered,
        }
        if args.json_output:
            emit_json(out_payload)
        else:
            print(f"已重新导出 {reexp.cue_count} 条字幕 -> {reexp.output_path}")
        return 0
    finally:
        store.close()
