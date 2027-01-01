"""Atomic durable output generation staging, manifest verification, and SRT export."""

from __future__ import annotations

import os
import shutil
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core.archive import (
    GENERATION_MANIFEST_SCHEMA,
    is_safe_archive_member_name,
    render_srt_from_generation,
    verify_generation_dir,
)
from core.errors import AppError
from core.paths import (
    WorkspacePaths,
    clear_windows_hidden_attr,
    move_exclusive_no_overwrite,
    replace_atomically,
    sha256_file as _sha256_file,
    write_bytes_atomic,
    write_json_atomic,
)
from subtitles.options import SubtitleOptions
from subtitles.srt import build_srt_and_bilingual_records, write_bilingual_sidecar, write_srt_file


@dataclass(frozen=True)
class PublishedOutput:
    generation_dir: Path
    exported_srt_path: Path
    cue_count: int
    export_error: str = ""
    export_error_code: str = ""
    skipped_empty_export: bool = False
    source_cue_count: int = 0


def _split_numbered_stem(base_path: Path) -> tuple[str, int, str]:
    name = base_path.name
    if name.lower().endswith(".ja.srt") and len(name) > 7:
        stem, ext = name[:-7], name[-7:]
    else:
        stem, ext = base_path.stem, base_path.suffix or ".srt"
    if "." in stem:
        head, tail = stem.rsplit(".", 1)
        # Only treat canonical small positive counters (1..999 without leading zeros) as rename indices
        # so year/resolution/part suffixes like `.2025`, `.1080`, `.01` are never incremented.
        if head and tail.isascii() and tail.isdigit() and 1 <= len(tail) <= 3 and tail == str(int(tail)):
            num = int(tail)
            if 1 <= num <= 999:
                return (head, num, ext)
    return (stem, 0, ext)


def _numbered_sibling(base_path: Path, offset: int) -> Path:
    stem, start_num, ext = _split_numbered_stem(base_path)
    return base_path.with_name(f"{stem}.{start_num + offset}{ext}").resolve()


def _publish_exclusive_from_tmp(tmp_path: Path, dest: Path, raw_bytes: bytes) -> None:
    """Atomically publish `tmp_path` to `dest` ONLY if `dest` does not exist (raises FileExistsError)."""
    try:
        move_exclusive_no_overwrite(tmp_path, dest)
        return
    except (FileExistsError, PermissionError):
        raise
    except OSError:
        pass

    # Fallback for filesystems where rename/link fails with non-existence OSError (e.g. odd SMB mounts).
    fd = os.open(str(dest), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(raw_bytes)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        try:
            dest.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _infer_archive_forbidden_dir(gen_dir: Path, forbidden_dir: Path | None) -> Path:
    if forbidden_dir is not None:
        return Path(forbidden_dir).expanduser().resolve()
    gen_res = Path(gen_dir).expanduser().resolve()
    if gen_res.parent.name == "generations" and len(gen_res.parents) >= 3:
        return gen_res.parents[2]
    return gen_res.parent


def write_srt_with_policy(
    raw_bytes: bytes,
    target_srt_path: Path,
    *,
    on_exists: str = "overwrite",
    protected_norms: set[str] | None = None,
    reserved_output_norms: set[str] | None = None,
    forbidden_dir: Path | None = None,
) -> Path:
    """Publish SRT bytes obeying `on_exists` (`overwrite` | `skip` | `rename`), input protection, and active reservations."""
    strategy = str(on_exists or "overwrite").strip().lower()
    if strategy not in ("overwrite", "skip", "rename"):
        strategy = "overwrite"
    protected = {str(p).lower() for p in (protected_norms or set())}
    reserved_outs = {str(p).lower() for p in (reserved_output_norms or set())}
    blocked_for_rename = protected | reserved_outs
    dest = Path(target_srt_path).expanduser().resolve()
    if forbidden_dir is not None and dest.is_relative_to(Path(forbidden_dir).expanduser().resolve()):
        raise AppError(
            "INVALID_OUTPUT_PATH",
            f"目标输出路径不能指向程序内部归档目录：{dest}",
        )
    dest.parent.mkdir(parents=True, exist_ok=True)

    # Hard boundary: never overwrite a protected input `.srt` under any strategy.
    dest_protected = str(dest).lower() in protected
    if dest_protected:
        if strategy == "skip":
            raise AppError(
                "TARGET_EXISTS",
                f"目标路径与受保护的输入字幕冲突，已跳过写入并保留内部归档：{dest.name}",
            )
        strategy = "rename"

    # Use a short ASCII sibling temp name so long multibyte filenames on Linux/SMB NAS shares
    # stay well below 255-byte NAME_MAX, without a leading dot (avoiding Samba `hide dot files`).
    unique_nonce = uuid.uuid4().hex[:12]
    tmp_export = dest.with_name(f"javsub_srt_{unique_nonce}.tmp")
    fd = os.open(str(tmp_export), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(raw_bytes)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        try:
            tmp_export.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    try:
        if strategy == "overwrite":
            replace_atomically(tmp_export, dest)
            clear_windows_hidden_attr(dest)
            return dest

        if strategy == "skip":
            try:
                _publish_exclusive_from_tmp(tmp_export, dest, raw_bytes)
                clear_windows_hidden_attr(dest)
                return dest
            except FileExistsError as exc:
                raise AppError(
                    "TARGET_EXISTS",
                    f"导出时检测到目标字幕已存在，按跳过策略保留原文件（结果已归档至 outputs/）：{dest.name}",
                ) from exc

        # strategy == "rename": try target first (unless protected/reserved), then numbered siblings exclusively.
        if str(dest).lower() not in blocked_for_rename:
            try:
                _publish_exclusive_from_tmp(tmp_export, dest, raw_bytes)
                clear_windows_hidden_attr(dest)
                return dest
            except FileExistsError:
                pass
        idx = 1
        while True:
            cand = _numbered_sibling(dest, idx)
            idx += 1
            if str(cand).lower() in blocked_for_rename:
                continue
            try:
                _publish_exclusive_from_tmp(tmp_export, cand, raw_bytes)
                clear_windows_hidden_attr(cand)
                return cand
            except FileExistsError:
                continue
    finally:
        try:
            tmp_export.unlink(missing_ok=True)
        except OSError:
            pass


def reexport_from_generation(
    gen_dir: Path,
    *,
    mode: str,
    target_srt_path: Path,
    target_lang: str | None = None,
    on_exists: str = "overwrite",
    protected_norms: set[str] | None = None,
    reserved_output_norms: set[str] | None = None,
    strip_punctuation: bool = False,
    wrap_lines: bool = True,
    options: SubtitleOptions | None = None,
    source_lang: str | None = None,
    forbidden_dir: Path | None = None,
) -> tuple[Path, int]:
    """Re-format and atomically export a verified generation archive in `zh` / `bilingual` / `ja_only` mode."""
    if mode not in ("zh", "bilingual", "ja_only"):
        raise AppError("INVALID_MODE", f"不支持的导出模式：{mode}")
    eff_forbidden = _infer_archive_forbidden_dir(gen_dir, forbidden_dir)
    if Path(target_srt_path).expanduser().resolve().is_relative_to(eff_forbidden):
        raise AppError("INVALID_OUTPUT_PATH", "目标输出路径不能指向程序内部归档目录。")
    eff_opts = options or SubtitleOptions(
        strip_punctuation=strip_punctuation,
        wrap_lines=wrap_lines,
    )
    srt_content, exported_cues, _eff_lang, _eff_src = render_srt_from_generation(
        gen_dir,
        mode=mode,
        target_lang=target_lang,
        options=eff_opts,
        source_lang=source_lang,
    )
    if exported_cues <= 0:
        raise AppError(
            "EMPTY_ARCHIVE",
            "该任务归档中没有可导出的有效字幕（共 0 条），未生成空字幕文件。",
        )
    try:
        actual_dest = write_srt_with_policy(
            srt_content.encode("utf-8"),
            target_srt_path,
            on_exists=on_exists,
            protected_norms=protected_norms,
            reserved_output_norms=reserved_output_norms,
            forbidden_dir=eff_forbidden,
        )
    except AppError:
        raise
    except OSError as exc:
        raise AppError("EXPORT_FAILED", f"无法写入目标字幕路径 {target_srt_path}：{exc}") from exc
    return (actual_dest, exported_cues)


def export_verified_generation(
    gen_dir: Path,
    target_srt_path: Path,
    *,
    on_exists: str = "overwrite",
    protected_norms: set[str] | None = None,
    reserved_output_norms: set[str] | None = None,
    forbidden_dir: Path | None = None,
) -> tuple[Path, int]:
    manifest = verify_generation_dir(gen_dir)
    if manifest is None:
        raise AppError("CORRUPT_GENERATION", "已保存的正式产物校验失败或已被删除，无法直接重导出。")
    srt_name = str(manifest.get("srt_filename") or "")
    files = manifest.get("files") if isinstance(manifest.get("files"), dict) else {}
    staged_srt = Path(gen_dir) / srt_name
    if not is_safe_archive_member_name(srt_name) or srt_name not in files or not staged_srt.is_file():
        raise AppError("CORRUPT_GENERATION", "正式产物目录中缺少字幕文件或校验清单不完整。")
    saved_cues = int(manifest.get("cue_count") or 0)
    if saved_cues <= 0:
        raise AppError(
            "EMPTY_ARCHIVE",
            "该任务归档中没有可导出的有效字幕（共 0 条），未生成空字幕文件。",
        )
    try:
        actual_dest = write_srt_with_policy(
            staged_srt.read_bytes(),
            target_srt_path,
            on_exists=on_exists,
            protected_norms=protected_norms,
            reserved_output_norms=reserved_output_norms,
            forbidden_dir=_infer_archive_forbidden_dir(gen_dir, forbidden_dir),
        )
    except AppError:
        raise
    except OSError as exc:
        raise AppError("EXPORT_FAILED", f"无法写入目标字幕路径 {target_srt_path}：{exc}") from exc
    return (actual_dest, int(manifest.get("cue_count") or 0))


def publish_job_outputs(
    paths: WorkspacePaths,
    *,
    job_id: str,
    run_id: str,
    video_path: Path,
    target_srt_path: Path,
    mode: str,
    target_lang: str,
    cues: list[dict[str, Any]],
    translations: list[str] | None,
    run_log_path: Path | None,
    metadata: dict[str, Any] | None = None,
    on_exists: str = "overwrite",
    protected_norms: set[str] | None = None,
    reserved_output_norms: set[str] | None = None,
    strip_punctuation: bool = False,
    wrap_lines: bool = True,
    options: SubtitleOptions | None = None,
    source_lang: str = "",
    on_empty_export_log: Callable[[int], None] | None = None,
) -> PublishedOutput:
    eff_opts = options or SubtitleOptions(
        strip_punctuation=strip_punctuation,
        wrap_lines=wrap_lines,
    )
    srt_content, records = build_srt_and_bilingual_records(
        cues,
        translations,
        mode=mode,
        target_lang=target_lang,
        options=eff_opts,
        source_lang=source_lang,
    )
    exported_cues = sum(1 for r in records if r.get("exported"))
    source_cues = sum(1 for r in records if str(r.get("ja") or "").strip())
    degraded_meta = (metadata or {}).get("asr_degraded_ranges")
    degraded_entries = [r for r in degraded_meta if isinstance(r, dict)] if isinstance(degraded_meta, list) else []
    degraded_count = len(degraded_entries)
    degraded_empty_count = sum(1 for r in degraded_entries if bool(r.get("empty")))
    if exported_cues == 0 and any(bool(r.get("empty")) for r in degraded_entries):
        raise AppError(
            "ASR_CHUNK_FAILED",
            "语音识别存在未恢复区间，且最终没有可导出的有效字幕，已中止导出以避免覆盖原有字幕。",
        )

    job_out_root = paths.outputs_dir / job_id
    generations_root = job_out_root / "generations"
    generations_root.mkdir(parents=True, exist_ok=True)

    stage_dir = generations_root / f".staging-{run_id}"
    shutil.rmtree(stage_dir, ignore_errors=True)
    stage_dir.mkdir(parents=True, exist_ok=True)

    stem = video_path.stem
    default_srt_name = f"{stem}.ja.srt" if mode == "ja_only" else f"{stem}.srt"
    srt_filename = target_srt_path.name if target_srt_path.name.lower().endswith(".srt") else default_srt_name
    bilingual_filename = f"{stem}.bilingual.json"
    log_filename = f"{stem}.run.log"
    has_translation = any(bool(str(r.get("translation") or "").strip()) for r in records)

    try:
        staged_srt = stage_dir / srt_filename
        staged_bilingual = stage_dir / bilingual_filename
        write_srt_file(staged_srt, srt_content)
        write_bilingual_sidecar(
            staged_bilingual,
            records,
            metadata={
                "job_id": job_id,
                "run_id": run_id,
                "mode": mode,
                "target_lang": target_lang,
                **({"source_lang": source_lang} if source_lang else {}),
                "cue_count": exported_cues,
                **(metadata or {}),
            },
        )
        file_hashes: dict[str, str] = {
            srt_filename: _sha256_file(staged_srt),
            bilingual_filename: _sha256_file(staged_bilingual),
        }
        if exported_cues <= 0 and on_empty_export_log is not None:
            on_empty_export_log(source_cues)
        if run_log_path is not None and run_log_path.is_file():
            staged_log = stage_dir / log_filename
            write_bytes_atomic(staged_log, run_log_path.read_bytes())
            file_hashes[log_filename] = _sha256_file(staged_log)

        manifest = {
            "schema": GENERATION_MANIFEST_SCHEMA,
            "job_id": job_id,
            "run_id": run_id,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "mode": mode,
            "target_lang": target_lang,
            "has_translation": has_translation,
            "srt_filename": srt_filename,
            "bilingual_filename": bilingual_filename,
            "cue_count": exported_cues,
            "source_cue_count": source_cues,
            "asr_degraded_count": degraded_count,
            "asr_degraded_empty_count": degraded_empty_count,
            "files": file_hashes,
        }
        write_json_atomic(stage_dir / "manifest.json", manifest)

        final_gen_dir = generations_root / f"gen-{run_id}"
        if final_gen_dir.exists():
            shutil.rmtree(final_gen_dir, ignore_errors=True)
        replace_atomically(stage_dir, final_gen_dir)
        write_json_atomic(
            job_out_root / "latest.json",
            {"generation": final_gen_dir.name, "manifest": manifest},
        )
    except BaseException:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise

    if exported_cues <= 0:
        return PublishedOutput(
            generation_dir=final_gen_dir,
            exported_srt_path=target_srt_path,
            cue_count=0,
            skipped_empty_export=True,
            source_cue_count=source_cues,
        )

    export_err = ""
    export_err_code = ""
    actual_exported = target_srt_path
    try:
        actual_exported = write_srt_with_policy(
            (final_gen_dir / srt_filename).read_bytes(),
            target_srt_path,
            on_exists=on_exists,
            protected_norms=protected_norms,
            reserved_output_norms=reserved_output_norms,
            forbidden_dir=paths.outputs_dir,
        )
    except AppError as exc:
        export_err = exc.user_message
        export_err_code = exc.code
    except OSError as exc:
        export_err = f"字幕生成已完成并归档至 outputs/，但导出到目标路径失败：{exc}"
        export_err_code = "EXPORT_FAILED"

    return PublishedOutput(
        generation_dir=final_gen_dir,
        exported_srt_path=actual_exported,
        cue_count=exported_cues,
        export_error=export_err,
        export_error_code=export_err_code,
        source_cue_count=source_cues,
    )
