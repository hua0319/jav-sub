"""CLI command handlers (`doctor`, `config`, `storage`, `run`)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from app.diagnostics import build_doctor_report
from app.export import validate_explicit_output_srt, validate_output_dir
from app.jobs import build_workspace_storage_protection, expand_run_inputs
from app.network import test_proxy_connectivity
from cli.output import emit_error, emit_json, mask_overrides_for_output
from cli.parser import (
    parse_set_pairs,
    resolve_effective_backend_and_overrides,
    resolve_max_workers,
    split_csv_arg,
)
from cli.session import run_cli_session
from core.errors import AppError
from core.llama_runtime import runtime_spec_for_backend
from core.media import SUBTITLE_EXTENSIONS
from core.paths import WorkspaceInstanceLock, WorkspacePaths
from core.settings import (
    SPEC_BY_KEY,
    SettingsManager,
    mask_secret,
    settings_schema_list,
)
from core.storage import (
    STORAGE_CATEGORIES,
    clean_storage,
    scan_storage,
    validate_cleanup_selection,
)
from core.store import (
    JobStore,
    NewJobRequest,
    compute_unique_output_srt_path,
    plan_batch_outputs,
)


def handle_doctor(ws: WorkspacePaths, settings: SettingsManager, args: argparse.Namespace) -> int:
    report = build_doctor_report(ws, settings)
    if args.json_output:
        emit_json(report)
    else:
        print(f"jav-sub v{report['version']} 环境自检")
        print(f"  FFmpeg / FFprobe : {'正常' if report['ffmpeg']['ok'] else '缺失'}")
        devs = report["cuda"]["devices"]
        active_backend = str(report["cuda"].get("backend") or "cuda")
        if devs:
            d0 = devs[0]
            if d0.get("backend") == "vulkan":
                vendor = str(d0.get("vendor") or "").lower()
                if vendor == "amd":
                    gpu_label = "AMD GPU (Vulkan) "
                elif vendor == "intel":
                    gpu_label = "Intel GPU (Vulkan)"
                elif vendor == "nvidia":
                    gpu_label = "NVIDIA (Vulkan)  "
                else:
                    gpu_label = "GPU (Vulkan)     "
            else:
                gpu_label = "NVIDIA GPU       "
            print(f"  {gpu_label}: {d0['name']} ({d0['total_mb']} MiB, 空闲 {d0['free_mb']} MiB)")
            for extra_i, d_extra in enumerate(devs[1:], start=2):
                print(
                    f"  GPU #{extra_i:<12}: {d_extra['name']} "
                    f"({d_extra['total_mb']} MiB, 空闲 {d_extra['free_mb']} MiB)"
                )
            par_gpus = int(report["cuda"].get("parallel_gpu_workers") or 0)
            if par_gpus >= 2:
                print(f"  多卡并行调度     : {par_gpus} 卡并行（统一 FIFO 队列，单卡独立任务）")
            if report["cuda"].get("warning"):
                print(f"  [WARN] GPU       : {report['cuda']['warning']}")
        else:
            print("  可用独立显卡     : 未检测到可用的 NVIDIA (CUDA) 或 AMD / Intel (Vulkan) 独立显卡")
        m = report["models"]
        rt_name = runtime_spec_for_backend(active_backend).display_name
        rt_label = f"{rt_name} 推理运行库".ljust(12)
        if m["llama_cpp_runtime_ready"]:
            rt_status = "已就绪"
        elif bool(settings.current().get("LLAMACPP_AUTO_DOWNLOAD", True)):
            rt_status = "首次使用时自动下载"
        else:
            rt_status = "未就绪（已关闭自动下载）"
        print(f"  {rt_label}: {rt_status}")
        print(f"  MOSS 识别模型    : {'已就绪' if m['asr_gguf_ready'] else '首次转录时自动下载'}")
        print(f"  Hy-MT3 翻译模型  : {'已就绪' if m['local_llm_gguf_ready'] else '首次本地翻译时自动下载'}")
        if report["config"]["file_error"]:
            print(f"  配置文件错误     : {report['config']['file_error']}")
        for iss in report["config"]["issues"]:
            print(f"  [WARN] {iss['key']}={iss['raw']!r}: {iss['message']}")
    return 0 if report["ok"] else 3


def _handle_config_test_proxy(ws: WorkspacePaths, settings: SettingsManager, args: argparse.Namespace) -> int:
    if args.pairs:
        return emit_error(
            "config test-proxy 请使用 --protocol / --host / --port 指定代理参数，不要传位置参数。",
            code="INVALID_ARGS",
            json_output=args.json_output,
        )
    snap = settings.current()
    proto = args.protocol or str(snap.get("PROXY_PROTOCOL") or "http")
    raw_host = args.host if args.host else snap.raw("PROXY_HOST")
    raw_port = args.port if args.port else snap.raw("PROXY_PORT")
    try:
        res = test_proxy_connectivity(snap, protocol=proto, host=raw_host, port=raw_port)
    except AppError as exc:
        return emit_error(exc.user_message, code=exc.code, json_output=args.json_output)

    saved = False
    if res["ok"] and args.save:
        try:
            with WorkspaceInstanceLock(ws).gate_lock(timeout_s=1.0):
                settings.save(
                    {
                        "PROXY_PROTOCOL": res["protocol"],
                        "PROXY_HOST": res["host"],
                        "PROXY_PORT": res["port"],
                    }
                )
            saved = True
        except RuntimeError as exc:
            return emit_error(str(exc), code="WORKSPACE_BUSY", json_output=args.json_output)
        except ValueError as exc:
            return emit_error(str(exc), code="INVALID_CONFIG", json_output=args.json_output)

    payload: dict[str, Any] = {
        "ok": res["ok"],
        "proxy": res["proxy"],
        "target": res["target"],
        "latency_ms": res["latency_ms"],
        "saved": saved,
        "message": res["message"],
    }
    if not res["ok"]:
        payload["code"] = "PROXY_TEST_FAILED"

    if args.json_output:
        emit_json(payload)
    else:
        if res["ok"]:
            suffix = "（已保存至 config/config.json）" if saved else ""
            print(f"代理测试通过：{res['proxy']} -> {res['message']}{suffix}")
        else:
            print(f"代理测试失败：{res['proxy']} -> {res['message']}", file=sys.stderr)
    return 0 if res["ok"] else 4


def handle_config(ws: WorkspacePaths, settings: SettingsManager, args: argparse.Namespace) -> int:
    has_proxy_flags = bool(args.protocol or args.host or args.port or args.save)
    if args.action != "test-proxy" and has_proxy_flags:
        return emit_error(
            "--protocol / --host / --port / --save 仅支持用于 config test-proxy。",
            code="INVALID_ARGS",
            json_output=args.json_output,
        )
    if args.action == "test-proxy":
        return _handle_config_test_proxy(ws, settings, args)

    if args.action == "schema":
        schema_items = settings_schema_list()
        if args.json_output:
            emit_json({"ok": True, "settings": schema_items})
        else:
            for item in schema_items:
                extra: list[str] = [item["kind"]]
                if "choices" in item:
                    extra.append("/".join(item["choices"]))
                if item.get("ui_writable"):
                    extra.append("ui")
                if item.get("secret"):
                    extra.append("secret")
                print(f"{item['key']} ({', '.join(extra)}) default={item['default']!r}")
        return 0

    reset_keys: list[str] = []
    if args.action == "set":
        if not args.pairs:
            return emit_error("用法: jav-sub config set KEY=VALUE ...", json_output=args.json_output)
        updates = parse_set_pairs(args.pairs)
        try:
            with WorkspaceInstanceLock(ws).gate_lock(timeout_s=1.0):
                snap = settings.save(updates)
        except RuntimeError as exc:
            return emit_error(str(exc), code="WORKSPACE_BUSY", json_output=args.json_output)
        except ValueError as exc:
            return emit_error(str(exc), code="INVALID_CONFIG", json_output=args.json_output)
    elif args.action == "reset":
        if not args.pairs:
            return emit_error("用法: jav-sub config reset KEY ...", json_output=args.json_output)
        reset_keys = [k.strip() for k in args.pairs if k.strip()]
        try:
            with WorkspaceInstanceLock(ws).gate_lock(timeout_s=1.0):
                snap = settings.reset(reset_keys)
        except RuntimeError as exc:
            return emit_error(str(exc), code="WORKSPACE_BUSY", json_output=args.json_output)
        except ValueError as exc:
            return emit_error(str(exc), code="INVALID_CONFIG", json_output=args.json_output)
    else:
        snap = settings.current()

    view = {
        spec.key: (mask_secret(snap.raw(spec.key)) if spec.secret else snap.get(spec.key))
        for spec in SPEC_BY_KEY.values()
    }
    payload: dict[str, Any] = {
        "ok": not bool(settings.file_error) and not bool(snap.issues),
        "file_error": settings.file_error,
        "issues": [
            {"key": iss.key, "raw": iss.raw_value, "message": iss.message}
            for iss in snap.issues
        ],
        "settings": view,
    }
    if reset_keys:
        payload["reset_keys"] = reset_keys
    if args.action in ("set", "reset"):
        payload["api_key_cleared"] = bool(snap.api_key_cleared_by_origin_change)

    if args.json_output:
        emit_json(payload)
    else:
        if args.action == "validate":
            if payload["ok"]:
                print("配置校验通过。")
            else:
                if settings.file_error:
                    print(f"[ERROR] {settings.file_error}")
                for iss in payload["issues"]:
                    print(f"[WARN] {iss['key']}={iss['raw']!r}: {iss['message']}")
        elif args.action == "reset":
            print(f"已重置配置项：{', '.join(reset_keys)}")
            if snap.api_key_cleared_by_origin_change:
                print("提示：API 地址来源已变更，已自动清除旧 API Key，请重新配置。")
        else:
            for k, v in view.items():
                print(f"{k}={v}")
            if args.action == "set" and snap.api_key_cleared_by_origin_change:
                print("提示：API 地址来源已变更，已自动清除旧 API Key，请重新配置。")
    if args.action == "validate":
        return 0 if payload["ok"] else 2
    return 0 if not settings.file_error else 2


def handle_storage(ws: WorkspacePaths, settings: SettingsManager, args: argparse.Namespace) -> int:
    snap = settings.current()
    if args.storage_action == "summary":
        store = JobStore(ws.web_db_path, recover_interrupted=False, advance_epoch=False)
        try:
            protection = build_workspace_storage_protection(
                ws, snap, store, config_error=settings.file_error
            )
            summary = scan_storage(ws, snap, protection)
        finally:
            store.close()
        payload = {"ok": True, **summary}
        if args.json_output:
            emit_json(payload)
        else:
            print(f"可安全推荐清理 : {summary['recommended_size_label']}（{summary['recommended_files']} 个文件）")
            print(f"总计可释放空间 : {summary['total_reclaimable_size_label']}（{summary['total_reclaimable_files']} 个文件）")
            print(f"受保护现役模型 : {summary['protected_models']['size_label']}")
            for cat in summary["categories"]:
                mark = "[推荐]" if cat["default_checked"] else "[进阶]"
                print(f"  {mark} {cat['id']:<20} {cat['size_label']:>10}  ({cat['files']} 文件)  {cat['label']}")
            for item in summary["obsolete_models"]:
                print(f"  [模型] {item['id']:<20} {item['size_label']:>10}  {item['label']}")
        return 0

    # action == "clean"
    if not args.yes:
        return emit_error(
            "storage clean 会删除磁盘文件，请确认目标分类后追加 --yes 参数执行。",
            code="CONFIRMATION_REQUIRED",
            json_output=args.json_output,
        )

    categories = split_csv_arg(args.categories)
    if args.recommended:
        for spec in STORAGE_CATEGORIES:
            if spec.default_checked and spec.id not in categories:
                categories.append(spec.id)
    model_items = split_csv_arg(args.model_items)

    try:
        clean_cats, clean_models = validate_cleanup_selection(categories, model_items)
    except ValueError as exc:
        return emit_error(str(exc), code="INVALID_SELECTION", json_output=args.json_output)

    instance_lock = WorkspaceInstanceLock(ws)
    store: JobStore | None = None
    try:
        try:
            instance_lock.acquire()
            with instance_lock.exclusive_maintenance(timeout_s=0.5):
                store = JobStore(ws.web_db_path, recover_interrupted=False, advance_epoch=False)
                if store.has_inflight_jobs():
                    return emit_error(
                        "当前队列存在运行中或排队中的任务，无法执行存储清理。",
                        code="JOBS_INFLIGHT",
                        json_output=args.json_output,
                    )
                fresh_snap = settings.reload()
                protection = build_workspace_storage_protection(
                    ws, fresh_snap, store, config_error=settings.file_error
                )
                result = clean_storage(
                    ws,
                    fresh_snap,
                    protection,
                    categories=clean_cats,
                    model_item_ids=clean_models,
                )
        except RuntimeError as exc:
            return emit_error(str(exc), code="WORKSPACE_BUSY", json_output=args.json_output)
        payload = {"ok": True, **result}
        if args.json_output:
            emit_json(payload)
        else:
            print(
                f"清理完成：释放 {result['freed_size_label']}，"
                f"删除 {result['deleted_files']} 个文件（跳过 {result['skipped_files']} 个）。"
            )
        return 0
    finally:
        if store is not None:
            store.close()
        instance_lock.release(sweep_tmp=False)


def _plan_run_requests(
    ws: WorkspacePaths,
    store: JobStore,
    raw_paths: list[Path],
    args: argparse.Namespace,
    *,
    backend: str,
    target_lang: str,
    workers: int,
    stream: bool,
) -> tuple[list[NewJobRequest], list[dict[str, Any]], list[dict[str, Any]], bool, int]:
    active_outs = store.active_output_srt_norms()
    active_in_srts = store.active_input_srt_norms()

    reqs: list[NewJobRequest] = []
    pre_skipped: list[dict[str, Any]] = []
    dry_items: list[dict[str, Any]] = []
    has_blocking_conflict = False

    if args.output:
        inp = raw_paths[0]
        is_srt = inp.suffix.lower() in SUBTITLE_EXTENSIONS
        protected_srts = set(active_in_srts)
        if is_srt:
            protected_srts.add(str(inp).lower())
        protected_inputs = set(protected_srts) | {str(inp).lower()}
        try:
            out_path = validate_explicit_output_srt(
                args.output,
                protected_inputs=protected_inputs,
                forbidden_dir=ws.outputs_dir,
            )
        except AppError as exc:
            rc = emit_error(exc.user_message, code=exc.code, json_output=args.json_output, stream=stream)
            return ([], [], [], True, rc)

        norm = str(out_path).lower()
        in_active = norm in active_outs
        on_disk = out_path.is_file()
        reason = "active" if in_active else ("disk" if on_disk else "")
        resolved: Path | None = out_path
        skipped = False
        if reason:
            if args.on_exists == "skip":
                resolved = None
                skipped = True
            elif args.on_exists == "rename":
                resolved = compute_unique_output_srt_path(out_path, active_outs | protected_srts)
            elif in_active:
                has_blocking_conflict = True
                if not args.dry_run:
                    rc = emit_error(
                        f"[{inp.name}] 与队列中未结束任务的输出路径冲突：{out_path}。"
                        "请使用 --on-exists rename（自动编号另存）或 --on-exists skip。",
                        code="OUTPUT_CONFLICT",
                        json_output=args.json_output,
                        stream=stream,
                    )
                    return ([], [], [], True, rc)
        dry_items.append(
            {
                "input_path": str(inp),
                "job_kind": "srt" if is_srt else "video",
                "base_srt": str(out_path),
                "output_path": str(resolved) if resolved is not None else str(out_path),
                "conflict": bool(reason),
                "conflict_reason": reason,
                "skipped": skipped,
            }
        )
        if skipped or resolved is None:
            pre_skipped.append(
                {
                    "job_id": "",
                    "run_id": "",
                    "status": "skipped",
                    "srt_path": str(out_path),
                    "cue_count": 0,
                    "duration_s": 0.0,
                    "error_code": "",
                    "error_message": "",
                }
            )
            if not args.json_output and not args.dry_run:
                print(f"[{inp.name}] 已存在字幕 {out_path.name}，按 --on-exists skip 跳过", flush=True)
        else:
            reqs.append(
                NewJobRequest(
                    video_path=inp,
                    output_dir="",
                    mode=args.mode,
                    target_lang=target_lang,
                    backend=backend,
                    max_workers=workers,
                    job_kind="srt" if is_srt else "video",
                    explicit_output_srt=str(resolved),
                    on_exists=args.on_exists,
                )
            )
    else:
        planned = plan_batch_outputs(
            raw_paths,
            mode=args.mode,
            output_dir=args.output_dir,
            target_lang=target_lang,
            on_exists=args.on_exists,
            active_output_norms=active_outs,
            active_input_srt_norms=active_in_srts,
        )
        for item in planned:
            is_blocking = item.conflict_reason in ("batch", "active") and not item.skipped and args.on_exists == "overwrite"
            dry_items.append(
                {
                    "input_path": str(item.input_path),
                    "job_kind": item.job_kind,
                    "base_srt": str(item.base_srt),
                    "output_path": str(item.resolved_srt) if item.resolved_srt is not None else str(item.base_srt),
                    "conflict": item.conflict,
                    "conflict_reason": item.conflict_reason,
                    "skipped": item.skipped,
                }
            )
            if is_blocking:
                has_blocking_conflict = True
                if not args.dry_run:
                    reason_desc = (
                        "与本批次其他任务输出路径冲突"
                        if item.conflict_reason == "batch"
                        else "与队列中未结束任务的输出路径冲突"
                    )
                    msg = (
                        f"[{item.input_path.name}] {reason_desc}：{item.base_srt}。"
                        "请使用 --on-exists rename（自动编号另存）或 --on-exists skip。"
                    )
                    rc = emit_error(msg, code="OUTPUT_CONFLICT", json_output=args.json_output, stream=stream)
                    return ([], [], [], True, rc)
                continue
            if item.skipped or item.resolved_srt is None:
                pre_skipped.append(
                    {
                        "job_id": "",
                        "run_id": "",
                        "status": "skipped",
                        "srt_path": str(item.base_srt),
                        "cue_count": 0,
                        "duration_s": 0.0,
                        "error_code": "",
                        "error_message": "",
                    }
                )
                if not args.json_output and not args.dry_run:
                    print(
                        f"[{item.input_path.name}] 已存在字幕 {item.base_srt.name}，按 --on-exists skip 跳过",
                        flush=True,
                    )
                continue
            explicit_out = (
                str(item.resolved_srt)
                if (item.protected_input_redirected or str(item.resolved_srt).lower() != str(item.base_srt).lower())
                else ""
            )
            reqs.append(
                NewJobRequest(
                    video_path=item.input_path,
                    output_dir=args.output_dir,
                    mode=args.mode,
                    target_lang=target_lang,
                    backend=backend,
                    max_workers=workers,
                    job_kind=item.job_kind,
                    explicit_output_srt=explicit_out,
                    on_exists=args.on_exists,
                )
            )
    return (reqs, pre_skipped, dry_items, has_blocking_conflict, 0)


def handle_run(ws: WorkspacePaths, settings: SettingsManager, args: argparse.Namespace) -> int:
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

    try:
        raw_paths = expand_run_inputs(args.videos, recursive=bool(args.recursive))
    except AppError as exc:
        return emit_error(exc.user_message, code=exc.code, json_output=args.json_output, stream=stream)

    if args.output and len(raw_paths) != 1:
        return emit_error(
            f"--output 仅支持单文件输入，当前解析出 {len(raw_paths)} 个输入文件；批量处理请改用 --output-dir。",
            code="INVALID_ARGS",
            json_output=args.json_output,
            stream=stream,
        )

    for vp in raw_paths:
        if vp.suffix.lower() in SUBTITLE_EXTENSIONS and args.mode == "ja_only":
            msg = f"[{vp.name}] 导入日文 SRT 仅支持译文或双语模式，无法使用 --mode ja_only"
            return emit_error(msg, code="INVALID_MODE", json_output=args.json_output, stream=stream)

    snap = settings.current()
    backend, overrides, eff_snap = resolve_effective_backend_and_overrides(args, ws, snap)
    target_lang = args.target_lang or eff_snap.target_lang
    workers = resolve_max_workers(args, eff_snap)

    if args.dry_run:
        ro_store = JobStore(ws.web_db_path, recover_interrupted=False, advance_epoch=False)
        try:
            _reqs, _pre_skipped, dry_items, has_blocking_conflict, err_rc = _plan_run_requests(
                ws,
                ro_store,
                raw_paths,
                args,
                backend=backend,
                target_lang=target_lang,
                workers=workers,
                stream=False,
            )
            if err_rc != 0:
                return err_rc
        finally:
            ro_store.close()
        payload = {
            "ok": not has_blocking_conflict,
            "dry_run": True,
            "mode": args.mode,
            "backend": backend,
            "source_lang": eff_snap.asr_source_lang,
            "target_lang": target_lang,
            "max_workers": workers,
            "on_exists": args.on_exists,
            "overrides": mask_overrides_for_output(overrides),
            "items": dry_items,
        }
        if args.json_output:
            emit_json(payload)
        else:
            print(
                f"[DRY-RUN] 共 {len(dry_items)} 个输入（模式={args.mode}，后端={backend}，"
                f"源语言={eff_snap.asr_source_lang or '默认(日语)'}，目标语言={target_lang}）"
            )
            for item in dry_items:
                tag = (
                    "SKIP"
                    if item["skipped"]
                    else (
                        "CONFLICT"
                        if item["conflict_reason"] in ("batch", "active") and args.on_exists == "overwrite"
                        else "PLAN"
                    )
                )
                print(f"  [{tag}] {item['input_path']} -> {item['output_path']}")
        return 0 if not has_blocking_conflict else 2

    def _planner(store: JobStore) -> tuple[list[NewJobRequest], list[dict[str, Any]], int]:
        reqs, pre_skipped, _dry, _conflict, err_rc = _plan_run_requests(
            ws,
            store,
            raw_paths,
            args,
            backend=backend,
            target_lang=target_lang,
            workers=workers,
            stream=True,
        )
        return (reqs, pre_skipped, err_rc)

    return run_cli_session(
        ws,
        settings,
        _planner,
        snapshot_overrides=overrides,
        json_output=args.json_output,
    )
