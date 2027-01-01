"""Unified archive-based target path planning, subtitle reading, and export execution for Web and CLI."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.archive import build_job_subtitles_payload, extract_source_cues_from_archive
from core.errors import AppError, OutputConflictError
from core.media import SUBTITLE_EXTENSIONS
from core.mux import (
    VALID_MUX_MODES,
    check_mux_disk_space,
    compute_mux_output_mkv_path,
    validate_mux_inputs,
)
from core.paths import WorkspacePaths
from core.store import (
    JobStore,
    NewJobRequest,
    compute_output_srt_path,
    compute_unique_output_srt_path,
)
from pipeline.publisher import reexport_from_generation
from subtitles.options import SubtitleOptions


@dataclass(frozen=True)
class ArchivedSrtPlan:
    mode: str
    base_srt: Path
    resolved_srt: Path | None
    output_dir: str
    on_exists: str
    conflict: bool
    conflict_reason: str
    skipped: bool
    explicit_output_srt: str
    protected_inputs: frozenset[str]


@dataclass(frozen=True)
class ArchivedMuxPlan:
    source_video: Path
    dest_mkv: Path
    mode: str
    target_lang: str
    generation_dir: Path


@dataclass(frozen=True)
class ReexportResult:
    mode: str
    output_path: Path
    cue_count: int
    recovered: bool
    updated_job: dict[str, Any] | None


def validate_output_dir(raw_output_dir: str, *, forbidden_dir: Path) -> str:
    """Validate an optional output directory path (cannot be a file or inside `outputs/`)."""
    cleaned = str(raw_output_dir or "").strip()
    if not cleaned:
        return ""
    out_dir = Path(cleaned).expanduser()
    if out_dir.is_file():
        raise AppError("INVALID_OUTPUT_PATH", f"输出目录不能是已有文件：{cleaned}")
    resolved = out_dir.resolve()
    if resolved.is_relative_to(forbidden_dir.expanduser().resolve()):
        raise AppError("INVALID_OUTPUT_PATH", f"输出目录不能指向程序内部归档目录：{resolved}")
    return cleaned


def validate_explicit_output_srt(
    raw_output: str,
    *,
    protected_inputs: set[str],
    forbidden_dir: Path | None = None,
) -> Path:
    """Validate an explicit `.srt` destination path."""
    out_path = Path(raw_output).expanduser().resolve()
    if out_path.is_dir():
        raise AppError("INVALID_ARGS", f"目标输出路径必须是 .srt 文件路径，不能是目录：{out_path}")
    if out_path.suffix.lower() != ".srt":
        raise AppError("INVALID_ARGS", f"目标输出文件必须以 .srt 结尾：{out_path}")
    if forbidden_dir is not None and out_path.is_relative_to(forbidden_dir.expanduser().resolve()):
        raise AppError("INVALID_OUTPUT_PATH", f"目标输出路径不能指向程序内部归档目录：{out_path}")
    if str(out_path).lower() in protected_inputs:
        raise AppError("OUTPUT_CONFLICT", f"目标输出路径不能覆盖源文件或受保护的输入字幕：{out_path}")
    return out_path


def _is_srt_job(job: dict[str, Any], orig_video: Path) -> bool:
    return str(job.get("job_kind") or "") == "srt" or orig_video.suffix.lower() in SUBTITLE_EXTENSIONS


def _resolve_archive_srt_base(
    ws: WorkspacePaths,
    store: JobStore,
    job: dict[str, Any],
    *,
    eff_mode: str,
    target_lang: str,
    explicit_output: str,
    output_dir_arg: str,
    preserve_custom_out_only: bool,
) -> tuple[Path, Path, Path | None, str, str, bool, set[str], set[str]]:
    """Shared base-path and protection resolution for retranslate and reexport."""
    out_dir_clean = validate_output_dir(output_dir_arg, forbidden_dir=ws.outputs_dir)
    orig_video = Path(str(job["video_path"])).expanduser().resolve()
    orig_out_str = str(job.get("output_path") or "").strip()
    orig_out = Path(orig_out_str).expanduser().resolve() if orig_out_str else None
    orig_out_dir = str(job.get("output_dir") or "").strip()
    orig_mode = str(job.get("mode") or "zh")
    orig_lang = str(job.get("target_lang") or target_lang)
    is_srt_src = _is_srt_job(job, orig_video)
    path_kind = "srt" if is_srt_src else "video"

    protected_srts = store.active_input_srt_norms()
    if is_srt_src:
        protected_srts.add(str(orig_video).lower())
    protected_inputs = set(protected_srts) | {str(orig_video).lower()}

    default_for_orig = compute_output_srt_path(
        orig_video,
        orig_out_dir,
        mode=orig_mode,
        target_lang=orig_lang,
        job_kind=path_kind,
    )
    was_custom_out = bool(orig_out is not None and str(orig_out).lower() != str(default_for_orig).lower())
    same_slot = eff_mode == orig_mode or (
        not is_srt_src and eff_mode in ("zh", "bilingual") and orig_mode in ("zh", "bilingual")
    )

    if out_dir_clean:
        eff_out_dir = out_dir_clean
    elif orig_out_dir:
        eff_out_dir = orig_out_dir
    elif preserve_custom_out_only and orig_out is not None and not was_custom_out:
        eff_out_dir = ""
    elif orig_out is not None:
        eff_out_dir = str(orig_out.parent)
    else:
        eff_out_dir = ""

    if explicit_output:
        base_srt = validate_explicit_output_srt(
            explicit_output,
            protected_inputs=protected_inputs,
            forbidden_dir=ws.outputs_dir,
        )
    elif out_dir_clean:
        base_srt = compute_output_srt_path(
            orig_video,
            out_dir_clean,
            mode=eff_mode,
            target_lang=target_lang,
            job_kind=path_kind,
        )
    elif orig_out is not None and same_slot and (was_custom_out if preserve_custom_out_only else True):
        base_srt = orig_out
    else:
        base_srt = compute_output_srt_path(
            orig_video,
            eff_out_dir,
            mode=eff_mode,
            target_lang=target_lang,
            job_kind=path_kind,
        )

    if not explicit_output and base_srt.is_relative_to(ws.outputs_dir.expanduser().resolve()):
        raise AppError("INVALID_OUTPUT_PATH", f"目标输出路径不能指向程序内部归档目录：{base_srt}")

    return (
        orig_video,
        base_srt,
        orig_out,
        out_dir_clean,
        eff_out_dir,
        was_custom_out,
        protected_srts,
        protected_inputs,
    )


def load_job_subtitles(job: dict[str, Any]) -> dict[str, Any]:
    """Validate a finished job's archive and return its structured bilingual subtitle payload."""
    if job.get("status") != "done":
        raise AppError(
            "JOB_NOT_DONE",
            f"任务尚未完成（当前状态：{job.get('status')}），无法读取结构化字幕。",
        )
    gen_dir_str = str(job.get("generation_dir") or "").strip()
    if not gen_dir_str:
        raise AppError("CORRUPT_GENERATION", "该任务缺少内部字幕归档目录，无法读取结构化字幕。")
    return build_job_subtitles_payload(job, Path(gen_dir_str))


def plan_retranslate_request(
    ws: WorkspacePaths,
    store: JobStore,
    job: dict[str, Any],
    *,
    mode: str = "",
    target_lang: str,
    backend: str,
    max_workers: int,
    explicit_output: str = "",
    output_dir_arg: str = "",
    on_exists: str = "",
) -> tuple[ArchivedSrtPlan, NewJobRequest | None]:
    """Single source of truth for planning a translation-only job from a finished job's archive."""
    if explicit_output and output_dir_arg:
        raise AppError("INVALID_ARGS", "目标输出路径与输出目录不能同时指定。")
    if job.get("status") != "done":
        raise AppError(
            "JOB_NOT_DONE",
            f"源任务尚未完成（当前状态：{job.get('status')}），无法重新翻译。",
        )
    gen_dir_str = str(job.get("generation_dir") or "").strip()
    if not gen_dir_str:
        raise AppError("CORRUPT_GENERATION", "源任务内部归档已被清理或校验失败，无法重新翻译。")
    extract_source_cues_from_archive(Path(gen_dir_str))

    orig_mode = str(job.get("mode") or "zh")
    eff_mode = str(mode or "").strip()
    if not eff_mode:
        eff_mode = "bilingual" if orig_mode == "bilingual" else "zh"
    if eff_mode not in ("zh", "bilingual"):
        raise AppError("INVALID_MODE", "重新翻译仅支持译文或双语模式。")

    (
        orig_video,
        base_srt,
        orig_out,
        _out_dir_clean,
        eff_out_dir,
        was_custom_out,
        protected_srts,
        protected_inputs,
    ) = _resolve_archive_srt_base(
        ws,
        store,
        job,
        eff_mode=eff_mode,
        target_lang=target_lang,
        explicit_output=explicit_output,
        output_dir_arg=output_dir_arg,
        preserve_custom_out_only=True,
    )

    active_outs = store.active_output_srt_norms()
    same_target_as_orig = bool(
        orig_out is not None
        and str(base_srt).lower() == str(orig_out).lower()
        and str(base_srt).lower() not in protected_inputs
    )
    eff_on_exists = str(on_exists or "").strip() or ("overwrite" if same_target_as_orig else "rename")

    norm = str(base_srt).lower()
    is_protected = norm in protected_inputs
    in_active = norm in active_outs
    on_disk = base_srt.is_file()
    conflict_reason = "active" if in_active else ("disk" if (on_disk or is_protected) else "")
    resolved_srt: Path | None = base_srt
    skipped = False

    if is_protected and not explicit_output and eff_on_exists != "rename":
        raise AppError("OUTPUT_CONFLICT", f"目标输出路径不能覆盖源文件或受保护的源 SRT 文件：{base_srt}")

    if conflict_reason:
        if eff_on_exists == "skip":
            resolved_srt = None
            skipped = True
        elif eff_on_exists == "rename":
            resolved_srt = compute_unique_output_srt_path(base_srt, active_outs | protected_srts)
        elif in_active:
            raise OutputConflictError(
                str(base_srt),
                existing_job_id=None,
                message=f"输出路径与队列中未结束任务冲突：{base_srt}。请选择其他路径或改用自动重命名。",
            )

    explicit_out_for_req = ""
    if resolved_srt is not None:
        if explicit_output or str(resolved_srt).lower() != str(base_srt).lower():
            explicit_out_for_req = str(resolved_srt)
        elif was_custom_out and same_target_as_orig:
            explicit_out_for_req = str(resolved_srt)

    plan = ArchivedSrtPlan(
        mode=eff_mode,
        base_srt=base_srt,
        resolved_srt=resolved_srt,
        output_dir="" if explicit_output else eff_out_dir,
        on_exists=eff_on_exists,
        conflict=bool(conflict_reason),
        conflict_reason=conflict_reason,
        skipped=skipped,
        explicit_output_srt=explicit_out_for_req,
        protected_inputs=frozenset(protected_srts),
    )
    if skipped or resolved_srt is None:
        return (plan, None)

    req = NewJobRequest(
        video_path=orig_video,
        output_dir=plan.output_dir,
        mode=eff_mode,
        target_lang=target_lang,
        backend=backend,
        max_workers=max_workers,
        job_kind="retranslate",
        source_generation_dir=gen_dir_str,
        explicit_output_srt=plan.explicit_output_srt,
        on_exists=eff_on_exists,
    )
    return (plan, req)


def plan_reexport_target(
    ws: WorkspacePaths,
    store: JobStore,
    job: dict[str, Any],
    *,
    mode: str = "",
    explicit_output: str = "",
    output_dir_arg: str = "",
    on_exists: str = "",
    active_output_norms: set[str] | None = None,
) -> ArchivedSrtPlan:
    """Single source of truth for computing re-export destination and overwrite/rename policy."""
    if explicit_output and output_dir_arg:
        raise AppError("INVALID_ARGS", "目标输出路径与输出目录不能同时指定。")
    if job.get("status") not in ("done", "export_failed"):
        raise AppError(
            "JOB_NOT_DONE",
            f"任务尚未完成（当前状态：{job.get('status')}），无法重新导出。",
        )
    gen_dir_str = str(job.get("generation_dir") or "").strip()
    if not gen_dir_str:
        raise AppError("CORRUPT_GENERATION", "该任务缺少内部字幕归档目录，无法重新导出。")

    orig_mode = str(job.get("mode") or "zh")
    eff_mode = str(mode or "").strip() or orig_mode
    orig_lang = str(job.get("target_lang") or "简体中文")

    (
        _orig_video,
        target_srt,
        orig_out,
        out_dir_clean,
        _eff_out_dir,
        _was_custom_out,
        protected_srts,
        protected_inputs,
    ) = _resolve_archive_srt_base(
        ws,
        store,
        job,
        eff_mode=eff_mode,
        target_lang=orig_lang,
        explicit_output=explicit_output,
        output_dir_arg=output_dir_arg,
        preserve_custom_out_only=False,
    )

    if not explicit_output and str(target_srt).lower() in protected_inputs:
        raise AppError("OUTPUT_CONFLICT", f"目标输出路径不能覆盖源文件或受保护的源 SRT 文件：{target_srt}")

    same_target_as_orig = bool(
        orig_out is not None and str(target_srt).lower() == str(orig_out).lower()
    )
    if on_exists:
        eff_on_exists = on_exists
    elif job.get("status") == "export_failed":
        orig_policy = str(job.get("on_exists") or "overwrite")
        if same_target_as_orig and not out_dir_clean:
            eff_on_exists = orig_policy
        else:
            eff_on_exists = "skip" if orig_policy == "skip" else "rename"
    elif out_dir_clean:
        eff_on_exists = "rename"
    else:
        eff_on_exists = "overwrite" if same_target_as_orig else "rename"

    active_outs = (
        active_output_norms
        if active_output_norms is not None
        else store.active_output_srt_norms()
    )
    in_active = str(target_srt).lower() in active_outs
    has_conflict = in_active and eff_on_exists != "rename"
    return ArchivedSrtPlan(
        mode=eff_mode,
        base_srt=target_srt,
        resolved_srt=target_srt,
        output_dir="" if explicit_output else (out_dir_clean or str(job.get("output_dir") or "")),
        on_exists=eff_on_exists,
        conflict=has_conflict,
        conflict_reason="active" if has_conflict else "",
        skipped=False,
        explicit_output_srt=str(target_srt) if explicit_output else "",
        protected_inputs=frozenset(protected_srts),
    )


def execute_reexport(
    ws: WorkspacePaths,
    store: JobStore,
    job: dict[str, Any],
    *,
    mode: str = "",
    explicit_output: str = "",
    output_dir_arg: str = "",
    on_exists: str = "",
    options: SubtitleOptions,
) -> ReexportResult:
    """Plan, execute, and (when recovering `export_failed`) record an archive re-export."""
    active_outs = store.active_output_srt_norms()
    plan = plan_reexport_target(
        ws,
        store,
        job,
        mode=mode,
        explicit_output=explicit_output,
        output_dir_arg=output_dir_arg,
        on_exists=on_exists,
        active_output_norms=active_outs,
    )
    if plan.conflict:
        raise OutputConflictError(
            str(plan.base_srt),
            existing_job_id=None,
            message=f"目标路径与进行中任务冲突：{plan.base_srt}。请选择其他路径或改用自动重命名。",
        )

    gen_dir_str = str(job.get("generation_dir") or "").strip()
    orig_lang = str(job.get("target_lang") or "简体中文")
    actual_dest, cue_count = reexport_from_generation(
        Path(gen_dir_str),
        mode=plan.mode,
        target_srt_path=plan.base_srt,
        target_lang=orig_lang,
        on_exists=plan.on_exists,
        protected_norms=set(plan.protected_inputs),
        reserved_output_norms=active_outs,
        options=options,
        forbidden_dir=ws.outputs_dir,
    )
    updated_job: dict[str, Any] | None = None
    if job.get("status") == "export_failed":
        updated_job = store.mark_export_recovered(
            str(job["job_id"]),
            str(job["run_id"]),
            mode=plan.mode,
            output_dir=plan.output_dir,
            output_srt_path=str(actual_dest),
            subtitle_cue_count=cue_count,
        )
    return ReexportResult(
        mode=plan.mode,
        output_path=actual_dest,
        cue_count=cue_count,
        recovered=updated_job is not None,
        updated_job=updated_job,
    )


def plan_mux_target(
    ws: WorkspacePaths,
    job: dict[str, Any],
    *,
    mode: str = "",
    explicit_output: str = "",
    output_dir_arg: str = "",
    on_exists: str = "overwrite",
) -> ArchivedMuxPlan:
    """Single source of truth for validating an archived job before MKV soft-subtitle muxing."""
    if explicit_output and output_dir_arg:
        raise AppError("INVALID_ARGS", "目标输出路径与输出目录不能同时指定。")
    out_dir_clean = validate_output_dir(output_dir_arg, forbidden_dir=ws.outputs_dir)
    if job.get("status") != "done":
        raise AppError(
            "JOB_NOT_DONE",
            f"任务尚未完成（当前状态：{job.get('status')}），无法封装 MKV。",
        )
    gen_dir_str = str(job.get("generation_dir") or "").strip()
    if not gen_dir_str:
        raise AppError("CORRUPT_GENERATION", "该任务缺少内部字幕归档目录，无法封装 MKV。")

    eff_mode = str(mode or "").strip() or str(job.get("mode") or "zh")
    if eff_mode not in VALID_MUX_MODES:
        raise AppError("INVALID_MODE", f"不支持的封装模式：{eff_mode}")

    orig_video = Path(str(job["video_path"])).expanduser().resolve()
    orig_kind = str(job.get("job_kind") or "video")
    orig_lang = str(job.get("target_lang") or "简体中文")
    target_mkv = (
        Path(explicit_output).expanduser().resolve()
        if explicit_output
        else compute_mux_output_mkv_path(orig_video, out_dir_clean)
    )
    src_video, dest_mkv, src_size = validate_mux_inputs(
        orig_video,
        target_mkv,
        forbidden_dir=ws.outputs_dir,
        job_kind=orig_kind,
    )
    if on_exists == "skip" and dest_mkv.exists():
        raise AppError("TARGET_EXISTS", f"目标 MKV 已存在，已跳过写入：{dest_mkv.name}")
    check_mux_disk_space(dest_mkv.parent, src_size)
    return ArchivedMuxPlan(
        source_video=src_video,
        dest_mkv=dest_mkv,
        mode=eff_mode,
        target_lang=orig_lang,
        generation_dir=Path(gen_dir_str),
    )
