"""Read-only generation archive schema, SHA-256 verification, and subtitle extraction/rendering."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from core.errors import AppError
from core.paths import sha256_file as _sha256_file
from subtitles.options import SubtitleOptions
from subtitles.srt import build_srt_and_bilingual_records

GENERATION_MANIFEST_SCHEMA = "output_generation_v2"


def is_safe_archive_member_name(name: str) -> bool:
    return (
        bool(name)
        and name not in (".", "..")
        and "/" not in name
        and "\\" not in name
        and Path(name).name == name
    )


def verify_generation_dir(gen_dir: Path) -> dict[str, Any] | None:
    manifest_path = Path(gen_dir) / "manifest.json"
    if not manifest_path.is_file():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(manifest, dict) or manifest.get("schema") != GENERATION_MANIFEST_SCHEMA:
        return None
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        return None
    for rel_name, expected_sha in files.items():
        if not isinstance(rel_name, str) or not is_safe_archive_member_name(rel_name):
            return None
        if not isinstance(expected_sha, str) or not expected_sha:
            return None
        fpath = Path(gen_dir) / rel_name
        if not fpath.is_file() or _sha256_file(fpath) != expected_sha:
            return None
    return manifest


def _manifest_count(manifest: dict[str, Any], key: str) -> int:
    """Read a non-negative integer counter from a manifest, tolerating legacy/malformed values as 0."""
    value = manifest.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return 0
    return value


def peek_generation_archive(gen_dir_str: str) -> tuple[bool, bool, bool, int, int]:
    """Fast non-hashing check returning `(archive_available, has_translation, has_source, degraded_count, degraded_empty_count)` for UI menus."""
    raw = str(gen_dir_str or "").strip()
    if not raw:
        return (False, False, False, 0, 0)
    gen_dir = Path(raw)
    manifest_path = gen_dir / "manifest.json"
    if not manifest_path.is_file():
        return (False, False, False, 0, 0)
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return (False, False, False, 0, 0)
    if not isinstance(manifest, dict) or manifest.get("schema") != GENERATION_MANIFEST_SCHEMA:
        return (False, False, False, 0, 0)
    bilingual_name = str(manifest.get("bilingual_filename") or "")
    if not is_safe_archive_member_name(bilingual_name) or not (gen_dir / bilingual_name).is_file():
        return (False, False, False, 0, 0)
    raw_count = manifest.get("source_cue_count") if "source_cue_count" in manifest else manifest.get("cue_count")
    if isinstance(raw_count, bool):
        return (False, False, False, 0, 0)
    try:
        has_source = int(raw_count or 0) > 0
    except (TypeError, ValueError):
        return (False, False, False, 0, 0)
    return (
        True,
        bool(manifest.get("has_translation")),
        has_source,
        _manifest_count(manifest, "asr_degraded_count"),
        _manifest_count(manifest, "asr_degraded_empty_count"),
    )


def load_verified_bilingual_archive(gen_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify a generation directory's SHA-256 manifest and load its `.bilingual.json` archive."""
    manifest = verify_generation_dir(gen_dir)
    if manifest is None:
        raise AppError(
            "CORRUPT_GENERATION",
            "该任务内部归档已被清理或校验失败，无法重新导出或重新翻译。",
        )
    bilingual_name = str(manifest.get("bilingual_filename") or "")
    files = manifest.get("files") if isinstance(manifest.get("files"), dict) else {}
    bilingual_path = Path(gen_dir) / bilingual_name
    if (
        not is_safe_archive_member_name(bilingual_name)
        or bilingual_name not in files
        or not bilingual_path.is_file()
    ):
        raise AppError("CORRUPT_GENERATION", "正式产物目录中缺少双语归档文件或校验清单不完整。")
    try:
        archive = json.loads(bilingual_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise AppError("CORRUPT_GENERATION", f"读取归档字幕文件失败：{exc}") from exc
    if not isinstance(archive, dict) or not isinstance(archive.get("cues"), list):
        raise AppError("CORRUPT_GENERATION", "归档字幕文件格式损坏。")
    return (manifest, archive)


def build_job_subtitles_payload(job: dict[str, Any], gen_dir: Path) -> dict[str, Any]:
    """Validate a finished job's `.bilingual.json` archive and return the `schema_version: 1` payload."""
    manifest, archive = load_verified_bilingual_archive(gen_dir)
    meta = archive.get("metadata") if isinstance(archive.get("metadata"), dict) else {}
    raw_cues = archive.get("cues") or []
    cues: list[dict[str, Any]] = []
    for idx, rec in enumerate(raw_cues):
        if not isinstance(rec, dict):
            raise AppError("CORRUPT_GENERATION", "归档字幕条目格式损坏。")
        raw_id = rec.get("id", idx)
        raw_start = rec.get("start")
        raw_end = rec.get("end")
        if not isinstance(raw_id, int) or isinstance(raw_id, bool):
            raise AppError("CORRUPT_GENERATION", "归档字幕条目编号无效。")
        if isinstance(raw_start, bool) or isinstance(raw_end, bool):
            raise AppError("CORRUPT_GENERATION", "归档字幕条目类型无效。")
        try:
            cue_id = raw_id
            start_s = float(raw_start)
            end_s = float(raw_end)
        except (TypeError, ValueError, OverflowError) as exc:
            raise AppError("CORRUPT_GENERATION", "归档字幕时间轴格式损坏。") from exc
        if not (math.isfinite(start_s) and math.isfinite(end_s)):
            raise AppError("CORRUPT_GENERATION", "归档字幕时间轴包含无效数值。")
        cues.append(
            {
                "id": cue_id,
                "start": start_s,
                "end": end_s,
                "speaker": str(rec.get("speaker") or ""),
                "ja": str(rec.get("ja") or ""),
                "translation": str(rec.get("translation") or ""),
                "exported": bool(rec.get("exported", False)),
            }
        )

    raw_degraded = meta.get("asr_degraded_ranges")
    asr_degraded_ranges: list[dict[str, Any]] = []
    if raw_degraded is not None:
        if not isinstance(raw_degraded, list):
            raise AppError("CORRUPT_GENERATION", "归档降级区间元数据格式损坏。")
        for item in raw_degraded:
            if not isinstance(item, dict):
                raise AppError("CORRUPT_GENERATION", "归档降级区间条目格式损坏。")
            d_start = item.get("start")
            d_end = item.get("end")
            d_reason = item.get("reason")
            d_empty = item.get("empty")
            if (
                isinstance(d_start, bool)
                or isinstance(d_end, bool)
                or not isinstance(d_empty, bool)
                or d_reason not in ("loop_detected", "truncated_at_cap")
            ):
                raise AppError("CORRUPT_GENERATION", "归档降级区间条目类型或枚举无效。")
            try:
                ds = float(d_start)
                de = float(d_end)
            except (TypeError, ValueError, OverflowError) as exc:
                raise AppError("CORRUPT_GENERATION", "归档降级区间时间轴格式损坏。") from exc
            if not (math.isfinite(ds) and math.isfinite(de)) or ds < 0.0 or de <= ds:
                raise AppError("CORRUPT_GENERATION", "归档降级区间时间轴范围无效。")
            asr_degraded_ranges.append(
                {
                    "start": ds,
                    "end": de,
                    "reason": d_reason,
                    "empty": d_empty,
                }
            )

    gen_id = str(job.get("generation_id") or gen_dir.name)
    has_translation = bool(manifest.get("has_translation"))
    return {
        "schema_version": 1,
        "job_id": str(job["job_id"]),
        "run_id": str(job["run_id"]),
        "generation_id": gen_id,
        "job_kind": str(job.get("job_kind") or "video"),
        "video_path": str(job["video_path"]),
        "output_path": str(job["output_path"]),
        "mode": str(manifest.get("mode") or job.get("mode") or ""),
        "target_lang": str(
            manifest.get("target_lang")
            or meta.get("target_lang")
            or job.get("target_lang")
            or ""
        ),
        "has_translation": has_translation,
        "asr_degraded": bool(asr_degraded_ranges),
        "asr_degraded_ranges": asr_degraded_ranges,
        "cue_count": len(cues),
        "exported_cue_count": sum(1 for c in cues if c["exported"]),
        "cues": cues,
    }


def extract_source_cues_from_archive(gen_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load verified source cues and archive metadata from an existing generation."""
    _manifest, archive = load_verified_bilingual_archive(gen_dir)
    raw_cues = archive.get("cues") or []
    cues: list[dict[str, Any]] = []
    for rec in raw_cues:
        if not isinstance(rec, dict):
            continue
        ja_text = str(rec.get("ja") or "").strip()
        if not ja_text:
            continue
        try:
            start_s = float(rec.get("start", 0.0))
            end_raw = float(rec.get("end", start_s + 0.05))
        except (TypeError, ValueError, OverflowError) as exc:
            raise AppError("CORRUPT_GENERATION", "归档字幕时间轴格式损坏。") from exc
        if not (math.isfinite(start_s) and math.isfinite(end_raw)):
            raise AppError("CORRUPT_GENERATION", "归档字幕时间轴包含无效数值。")
        end_s = max(start_s + 0.05, end_raw)
        cues.append(
            {
                "id": len(cues),
                "start": round(start_s, 4),
                "end": round(end_s, 4),
                "speaker": str(rec.get("speaker") or ""),
                "text": ja_text,
                "continues_from_previous": False,
                "continues_into_next": False,
            }
        )
    if not cues:
        raise AppError("EMPTY_ARCHIVE", "历史归档中没有可重新翻译的原文。")
    meta = archive.get("metadata") if isinstance(archive.get("metadata"), dict) else {}
    return (cues, dict(meta))


def render_srt_from_archive(
    archive: dict[str, Any],
    *,
    mode: str,
    target_lang: str | None = None,
    strip_punctuation: bool = False,
    wrap_lines: bool = True,
    options: SubtitleOptions | None = None,
    source_lang: str | None = None,
) -> tuple[str, int, str, str]:
    """Render SRT text from an already-loaded, verified `.bilingual.json` archive dict."""
    if mode not in ("zh", "bilingual", "ja_only"):
        raise AppError("INVALID_MODE", f"不支持的导出模式：{mode}")
    raw_cues = archive.get("cues") or []
    meta = archive.get("metadata") if isinstance(archive.get("metadata"), dict) else {}

    cues: list[dict[str, Any]] = []
    translations: list[str] = []
    for rec in raw_cues:
        if not isinstance(rec, dict):
            continue
        raw_start = rec.get("start", 0.0)
        raw_end = rec.get("end")
        if isinstance(raw_start, bool) or isinstance(raw_end, bool):
            raise AppError("CORRUPT_GENERATION", "归档字幕时间轴类型无效。")
        try:
            start_s = float(raw_start)
            end_raw = float(raw_end if raw_end is not None else start_s + 0.05)
        except (TypeError, ValueError, OverflowError) as exc:
            raise AppError("CORRUPT_GENERATION", "归档字幕时间轴格式损坏。") from exc
        if not (math.isfinite(start_s) and math.isfinite(end_raw)):
            raise AppError("CORRUPT_GENERATION", "归档字幕时间轴包含无效数值。")
        end_s = max(start_s + 0.05, end_raw)
        cues.append(
            {
                "start": start_s,
                "end": end_s,
                "speaker": str(rec.get("speaker") or ""),
                "text": str(rec.get("ja") or ""),
            }
        )
        translations.append(str(rec.get("translation") or ""))

    if not any(c["text"].strip() for c in cues):
        raise AppError(
            "EMPTY_ARCHIVE",
            "该任务归档中没有可导出的有效字幕（共 0 条），未生成空字幕文件。",
        )

    if mode != "ja_only" and not any(t.strip() for t in translations):
        raise AppError(
            "NO_TRANSLATION_IN_ARCHIVE",
            "该任务归档中仅包含原文，暂无译文，请先使用「重新翻译」。",
        )

    eff_lang = (target_lang or str(meta.get("target_lang") or "")).strip() or "简体中文"
    eff_source_lang = (
        str(source_lang).strip()
        if source_lang is not None
        else str(meta.get("source_lang") or "").strip()
    )
    eff_opts = options or SubtitleOptions(
        strip_punctuation=strip_punctuation,
        wrap_lines=wrap_lines,
    )
    srt_content, records = build_srt_and_bilingual_records(
        cues,
        None if mode == "ja_only" else translations,
        mode=mode,
        target_lang=eff_lang,
        options=eff_opts,
        source_lang=eff_source_lang,
    )
    exported_cues = sum(1 for r in records if r.get("exported"))
    return (srt_content, exported_cues, eff_lang, eff_source_lang)


def render_srt_from_generation(
    gen_dir: Path,
    *,
    mode: str,
    target_lang: str | None = None,
    strip_punctuation: bool = False,
    wrap_lines: bool = True,
    options: SubtitleOptions | None = None,
    source_lang: str | None = None,
) -> tuple[str, int, str, str]:
    """Load a verified archive and render SRT text for `zh` / `bilingual` / `ja_only`.

    Returns `(srt_content, exported_cues, effective_target_lang, effective_source_lang)`.
    """
    if mode not in ("zh", "bilingual", "ja_only"):
        raise AppError("INVALID_MODE", f"不支持的导出模式：{mode}")
    _manifest, archive = load_verified_bilingual_archive(gen_dir)
    return render_srt_from_archive(
        archive,
        mode=mode,
        target_lang=target_lang,
        strip_punctuation=strip_punctuation,
        wrap_lines=wrap_lines,
        options=options,
        source_lang=source_lang,
    )
