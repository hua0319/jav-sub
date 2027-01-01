"""CLI `models` subcommands (`status`, `list-api`, `check`, `update`, `prepare`)."""

from __future__ import annotations

import argparse
import signal
import sys
import threading
from pathlib import Path
from typing import Any

from app.diagnostics import build_models_status
from app.network import list_remote_api_models
from cli.output import CliUsageError, emit_error, emit_json
from cli.parser import parse_set_pairs
from core.errors import AppError, JobCancelledError, classify_job_error
from core.hub import format_network_error, resolve_gguf_files
from core.llama_runtime import (
    describe_runtime_missing_reason,
    ensure_llama_runtime,
    select_runtime_spec,
    verify_llama_runtime_devices,
)
from core.model_updater import (
    acquire_model_update_lock,
    apply_asr_model_update,
    check_asr_model_update,
    ensure_asr_model_pair,
)
from core.paths import WorkspaceInstanceLock, WorkspacePaths
from core.settings import VALID_TRANSLATION_BACKENDS, SettingsManager
from core.store import JobStore


def handle_models(ws: WorkspacePaths, settings: SettingsManager, args: argparse.Namespace) -> int:
    snap = settings.current()
    if args.models_action == "status":
        status = build_models_status(ws, snap)
        if args.json_output:
            emit_json(status)
        else:
            rt = status["runtime"]
            asr = status["asr"]
            llm = status["local_llm"]
            rt_missing = describe_runtime_missing_reason(rt["missing_reason"])
            rt_status = "已就绪" if rt["ready"] else f"未就绪（{rt_missing}）"
            print(f"GPU 后端        : {status['gpu']['backend']}")
            print(f"推理运行库 ({rt['display_name']}) : {rt_status}")
            print(f"ASR 模型        : {'已就绪' if asr['ready'] else '未下载'} ({asr['repo']} / {asr['model_file']})")
            print(f"本地翻译模型    : {'已就绪' if llm['ready'] else '未下载'} ({llm['repo']} / {llm['model_file']})")
        return 0

    if args.models_action == "list-api":
        overrides = parse_set_pairs(args.set_pairs) if args.set_pairs else {}
        try:
            safe_base, models = list_remote_api_models(
                snap,
                overrides=overrides,
                base_url_override=args.base_url,
                allow_env_key=True,
            )
        except ValueError as exc:
            return emit_error(str(exc), code="INVALID_BASE_URL", json_output=args.json_output)
        except AppError as exc:
            rc = 2 if exc.code == "API_KEY_MISSING" else 4
            return emit_error(exc.user_message, code=exc.code, json_output=args.json_output, exit_code=rc)

        payload = {
            "ok": True,
            "base_url": safe_base,
            "count": len(models),
            "models": models,
        }
        if args.json_output:
            emit_json(payload)
        else:
            if not models:
                print(f"API 端点 {safe_base} 未返回可用模型。")
            else:
                print(f"共获取 {len(models)} 个可用模型（{safe_base}）：")
                for m in models:
                    print(f"  {m}")
        return 0

    if args.models_action == "check":
        overrides = parse_set_pairs(args.set_pairs) if args.set_pairs else {}
        eff_snap = snap.with_overrides(**overrides)
        try:
            state, _target = check_asr_model_update(ws, eff_snap)
        except Exception as exc:
            msg, detail = format_network_error(exc, action="检查模型更新")
            if args.json_output:
                emit_json({"ok": False, "code": "MODEL_CHECK_FAILED", "message": msg, "detail": detail})
            else:
                print(f"{msg}（{detail}）" if detail else msg, file=sys.stderr)
            return 4

        payload = {"ok": True, **state}
        if args.json_output:
            emit_json(payload)
        else:
            print(state.get("active_summary") or "语音识别模型状态")
            print(state.get("message") or "")
            if state.get("update_available"):
                print(
                    f"可更新至：{state.get('target_revision', '')[:7]}"
                    f"（预计下载 {state.get('download_size_label', '')}）"
                )
        return 0

    if args.models_action == "update":
        stream = not bool(args.dry_run)
        overrides = parse_set_pairs(args.set_pairs) if args.set_pairs else {}
        eff_snap = snap.with_overrides(**overrides)
        try:
            state, target = check_asr_model_update(ws, eff_snap, use_bundled=bool(args.bundled))
        except Exception as exc:
            msg, detail = format_network_error(exc, action="检查模型更新")
            full_msg = f"{msg}（{detail}）" if detail else msg
            return emit_error(
                full_msg,
                code="MODEL_CHECK_FAILED",
                json_output=args.json_output,
                stream=stream,
                exit_code=4,
            )

        if state.get("is_custom") or target is None:
            return emit_error(
                "当前使用自定义语音模型路径或仓库，不支持在线覆盖更新。",
                code="MODEL_CUSTOM_CONFIG",
                json_output=args.json_output,
                stream=stream,
            )

        if args.dry_run:
            plan = {
                "ok": True,
                "dry_run": True,
                "target_source": target.source,
                "update_available": bool(state.get("update_available")),
                "active_revision": str(state.get("active_revision") or ""),
                "target_revision": target.revision,
                "changed_files": list(state.get("changed_files") or []),
                "download_bytes": int(state.get("download_bytes") or 0),
                "download_size_label": str(state.get("download_size_label") or ""),
                "message": str(state.get("message") or ""),
            }
            if args.json_output:
                emit_json(plan)
            else:
                print(f"[DRY-RUN] {plan['message']}")
            return 0

        if not state.get("update_available"):
            summary = {
                "kind": "summary",
                "ok": True,
                "updated": False,
                "already_up_to_date": True,
                "repo": target.repo,
                "revision": str(state.get("active_revision") or target.revision),
                "message": str(state.get("message") or "当前已是最新版本"),
            }
            if args.json_output:
                emit_json(summary, stream=True)
            else:
                print(summary["message"])
            return 0

        instance_lock = WorkspaceInstanceLock(ws)

        def _check_can_activate() -> None:
            if instance_lock.active_peer_count() > 0:
                raise AppError(
                    "MODEL_UPDATE_BLOCKED",
                    "同目录下还有其他正在运行的 jav-sub 窗口，请先关闭后再更新语音识别模型。",
                )
            st = JobStore(ws.web_db_path, recover_interrupted=False, advance_epoch=False)
            try:
                if st.has_inflight_jobs():
                    raise AppError("JOBS_INFLIGHT", "当前队列存在运行中或排队中的任务，无法更新语音识别模型。")
            finally:
                st.close()

        def _emit_progress(pct: float, msg: str) -> None:
            if args.json_output:
                emit_json({"kind": "progress", "percent": round(float(pct), 1), "message": msg}, stream=True)
            elif msg:
                print(f"[{pct:5.1f}%] {msg}", flush=True)

        cancel_ev = threading.Event()
        prev_sigint = signal.getsignal(signal.SIGINT)
        try:
            try:
                instance_lock.acquire()
            except RuntimeError as exc:
                return emit_error(str(exc), code="WORKSPACE_BUSY", json_output=args.json_output, stream=True)
            with acquire_model_update_lock(ws, timeout_s=0.2):
                _check_can_activate()
                signal.signal(signal.SIGINT, lambda *_a: cancel_ev.set())
                result = apply_asr_model_update(
                    ws,
                    eff_snap,
                    target,
                    cancel_event=cancel_ev,
                    on_progress=_emit_progress,
                    before_activate=_check_can_activate,
                )
            summary = {"kind": "summary", "ok": True, **result}
            if args.json_output:
                emit_json(summary, stream=True)
            else:
                print(result["message"])
            return 0
        except (JobCancelledError, KeyboardInterrupt):
            return emit_error(
                "已取消模型更新，继续使用本地已有权重。",
                code="CANCELLED",
                json_output=args.json_output,
                stream=True,
                exit_code=130,
            )
        except AppError as exc:
            rc = (
                2
                if exc.code
                in ("MODEL_CUSTOM_CONFIG", "JOBS_INFLIGHT", "MODEL_UPDATE_BLOCKED", "MODEL_UPDATE_IN_PROGRESS")
                else 4
            )
            return emit_error(
                exc.user_message,
                code=exc.code,
                json_output=args.json_output,
                stream=True,
                exit_code=rc,
            )
        except BaseException as exc:
            if cancel_ev.is_set():
                return emit_error(
                    "已取消模型更新，继续使用本地已有权重。",
                    code="CANCELLED",
                    json_output=args.json_output,
                    stream=True,
                    exit_code=130,
                )
            code, user_msg = classify_job_error(exc)
            return emit_error(user_msg, code=code, json_output=args.json_output, stream=True, exit_code=4)
        finally:
            signal.signal(signal.SIGINT, prev_sigint)
            instance_lock.release(sweep_tmp=False)

    # action == "prepare"
    if args.runtime_only and args.ja_only:
        raise CliUsageError("INVALID_ARGS", "--runtime-only 与 --ja-only 不能同时使用。")
    if args.runtime_only and args.backend:
        raise CliUsageError(
            "INVALID_ARGS",
            "--runtime-only 仅准备并自检本地推理运行库，不能与 --backend（翻译后端）同时使用；"
            "如需指定 GPU 后端，请使用 --set GPU_BACKEND=cuda|vulkan。",
        )
    overrides = parse_set_pairs(args.set_pairs) if args.set_pairs else {}
    eff_backend = args.backend or overrides.get("TRANSLATION_BACKEND") or snap.translation_backend
    if not args.runtime_only and eff_backend not in VALID_TRANSLATION_BACKENDS:
        raise CliUsageError(
            "INVALID_ARGS",
            f"无效的翻译后端 {eff_backend!r}，允许取值：{', '.join(VALID_TRANSLATION_BACKENDS)}",
        )
    eff_snap = snap.with_overrides(
        **({**overrides, "TRANSLATION_BACKEND": eff_backend} if not args.runtime_only else overrides)
    )

    def _emit_status(msg: str) -> None:
        if not msg:
            return
        if args.json_output:
            emit_json({"kind": "log", "message": msg}, stream=True)
        else:
            print(msg, flush=True)

    instance_lock = WorkspaceInstanceLock(ws)
    try:
        instance_lock.acquire()
    except RuntimeError as exc:
        return emit_error(str(exc), code="WORKSPACE_BUSY", json_output=args.json_output, stream=True)
    cancel_ev = threading.Event()
    prev_sigint = signal.getsignal(signal.SIGINT)
    try:
        signal.signal(signal.SIGINT, lambda *_a: cancel_ev.set())

        def _check_cancel() -> None:
            if cancel_ev.is_set():
                raise JobCancelledError("任务已取消")

        if args.runtime_only:
            selected_rt = select_runtime_spec(eff_snap, ws)
            rt_spec, _ = selected_rt
            probed_devices: list[dict[str, Any]] = []
            runtime_dir = ensure_llama_runtime(
                ws,
                eff_snap,
                require_ggml_dlls=True,
                cancel_event=cancel_ev,
                on_status=_emit_status,
                probe_devices_out=probed_devices,
                selected_runtime=selected_rt,
            )
            _check_cancel()
            if not probed_devices:
                _emit_status(f"正在自检本地 {rt_spec.display_name} 推理运行库...")
                probed_devices = verify_llama_runtime_devices(
                    runtime_dir,
                    eff_snap,
                    backend=rt_spec.backend,
                )
                _check_cancel()
            devices_payload = [
                {
                    "name": str(d.get("name") or ""),
                    "description": str(d.get("description") or ""),
                    "backend": str(d.get("backend") or rt_spec.backend),
                    "total_mb": int(d.get("total_mb") or 0),
                    "free_mb": int(d.get("free_mb") or 0),
                }
                for d in probed_devices
            ]
            summary = {
                "kind": "summary",
                "ok": True,
                "runtime_only": True,
                "gpu_backend": rt_spec.backend,
                "display_name": rt_spec.display_name,
                "runtime_dir": str(runtime_dir),
                "devices": devices_payload,
                "asr": {"prepared": False},
                "local_llm": {"prepared": False, "paths": []},
            }
            if args.json_output:
                emit_json(summary, stream=True)
            else:
                print(f"本地 {rt_spec.display_name} 推理运行库自检通过（{runtime_dir}）：")
                for dev in devices_payload:
                    label = dev["description"] or dev["name"]
                    print(f"  - {dev['name']}: {label} ({dev['total_mb']} MiB, 空闲 {dev['free_mb']} MiB)")
            return 0

        runtime_dir = ensure_llama_runtime(
            ws,
            eff_snap,
            require_ggml_dlls=True,
            cancel_event=cancel_ev,
            on_status=_emit_status,
        )
        _check_cancel()
        asr_pair = ensure_asr_model_pair(
            ws,
            eff_snap,
            cancel_event=cancel_ev,
            on_status=_emit_status,
        )
        _check_cancel()
        llm_paths: list[Path] = []
        if eff_backend == "llamacpp" and not args.ja_only:
            llm_paths = resolve_gguf_files(
                ws,
                eff_snap,
                str(eff_snap.get("LOCAL_TRANSLATION_MODEL_REPO")),
                (str(eff_snap.get("LOCAL_TRANSLATION_MODEL_FILE")),),
                (eff_snap.raw("LOCAL_TRANSLATION_GGUF_PATH"),),
                file_labels=("本地翻译模型",),
                cancel_event=cancel_ev,
                on_status=_emit_status,
            )
            _check_cancel()
        summary = {
            "kind": "summary",
            "ok": True,
            "backend": eff_backend,
            "runtime_dir": str(runtime_dir),
            "asr": {
                "repo": asr_pair.repo,
                "model_path": str(asr_pair.model_path),
                "mmproj_path": str(asr_pair.mmproj_path),
                "revision": asr_pair.revision,
            },
            "local_llm": {
                "prepared": bool(llm_paths),
                "paths": [str(p) for p in llm_paths],
            },
        }
        if args.json_output:
            emit_json(summary, stream=True)
        elif llm_paths:
            print("运行库、语音识别与本地翻译模型已全部准备就绪。")
        else:
            print("运行库与语音识别模型已准备就绪。")
        return 0
    except (JobCancelledError, KeyboardInterrupt):
        cancel_msg = "操作已取消" if args.runtime_only else "下载已取消"
        return emit_error(cancel_msg, code="CANCELLED", json_output=args.json_output, stream=True, exit_code=130)
    except BaseException as exc:
        if cancel_ev.is_set():
            cancel_msg = "操作已取消" if args.runtime_only else "下载已取消"
            return emit_error(cancel_msg, code="CANCELLED", json_output=args.json_output, stream=True, exit_code=130)
        code, user_msg = classify_job_error(exc)
        return emit_error(user_msg, code=code, json_output=args.json_output, stream=True, exit_code=4)
    finally:
        signal.signal(signal.SIGINT, prev_sigint)
        instance_lock.release(sweep_tmp=False)
