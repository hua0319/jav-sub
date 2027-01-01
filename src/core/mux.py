"""Lossless-video MKV soft-subtitle muxing via managed FFmpeg/FFprobe.

Audio and video streams are always stream-copied (`-c:v copy -c:a copy`) with zero
re-encoding. Existing compatible subtitle streams and MKV font attachments are preserved;
`mov_text` streams from MP4 sources are converted to UTF-8 SRT so Matroska accepts them.
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from filelock import FileLock, Timeout

from core.archive import load_verified_bilingual_archive, render_srt_from_archive
from core.errors import AppError, JobCancelledError
from core.media import (
    AUDIO_EXTENSIONS,
    SUBTITLE_EXTENSIONS,
    VIDEO_EXTENSIONS,
    find_media_tool,
    run_cancellable_command,
)
from core.paths import (
    WorkspacePaths,
    clear_windows_hidden_attr,
    default_paths,
    move_exclusive_no_overwrite as _move_no_overwrite,
    replace_atomically,
)
from subtitles.options import SubtitleOptions

logger = logging.getLogger(__name__)

VALID_MUX_MODES: tuple[str, ...] = ("zh", "bilingual", "ja_only", "dual")
MUX_EXTRA_SPACE_BYTES: int = 256 * 1024 * 1024

_MKV_COPY_SUB_CODECS: frozenset[str] = frozenset(
    {
        "subrip",
        "srt",
        "ass",
        "ssa",
        "webvtt",
        "hdmv_pgs_subtitle",
        "dvd_subtitle",
        "dvb_subtitle",
    }
)
_MKV_TRANSCODE_SRT_CODECS: frozenset[str] = frozenset(
    {
        "mov_text",
        "tx3g",
        "text",
        "ttml",
    }
)

_SOURCE_LANG_METADATA: dict[str, tuple[str, str]] = {
    "": ("jpn", "日本語"),
    "ja": ("jpn", "日本語"),
    "jp": ("jpn", "日本語"),
    "jpn": ("jpn", "日本語"),
    "japanese": ("jpn", "日本語"),
    "日语": ("jpn", "日本語"),
    "日文": ("jpn", "日本語"),
    "日語": ("jpn", "日本語"),
    "日本語": ("jpn", "日本語"),
    "en": ("eng", "English"),
    "eng": ("eng", "English"),
    "english": ("eng", "English"),
    "英语": ("eng", "English"),
    "英文": ("eng", "English"),
    "ru": ("rus", "Русский"),
    "rus": ("rus", "Русский"),
    "russian": ("rus", "Русский"),
    "俄语": ("rus", "Русский"),
    "ko": ("kor", "한국어"),
    "kor": ("kor", "한국어"),
    "korean": ("kor", "한국어"),
    "韩语": ("kor", "한국어"),
    "韩文": ("kor", "한국어"),
    "zh": ("chi", "中文"),
    "zho": ("chi", "中文"),
    "chi": ("chi", "中文"),
    "cmn": ("chi", "中文"),
    "chinese": ("chi", "中文"),
    "中文": ("chi", "中文"),
    "汉语": ("chi", "中文"),
    "fr": ("fre", "Français"),
    "fra": ("fre", "Français"),
    "fre": ("fre", "Français"),
    "french": ("fre", "Français"),
    "法语": ("fre", "Français"),
    "de": ("ger", "Deutsch"),
    "deu": ("ger", "Deutsch"),
    "ger": ("ger", "Deutsch"),
    "german": ("ger", "Deutsch"),
    "德语": ("ger", "Deutsch"),
    "es": ("spa", "Español"),
    "spa": ("spa", "Español"),
    "spanish": ("spa", "Español"),
    "西班牙语": ("spa", "Español"),
    "pt": ("por", "Português"),
    "por": ("por", "Português"),
    "portuguese": ("por", "Português"),
    "it": ("ita", "Italiano"),
    "ita": ("ita", "Italiano"),
    "italian": ("ita", "Italiano"),
    "th": ("tha", "ไทย"),
    "tha": ("tha", "ไทย"),
    "thai": ("tha", "ไทย"),
    "vi": ("vie", "Tiếng Việt"),
    "vie": ("vie", "Tiếng Việt"),
    "vietnamese": ("vie", "Tiếng Việt"),
    "auto": ("und", "原文"),
}

_TARGET_LANG_METADATA: dict[str, tuple[str, str]] = {
    "简体中文": ("chi", "简体中文"),
    "繁体中文": ("chi", "繁體中文"),
    "繁體中文": ("chi", "繁體中文"),
    "中文": ("chi", "中文"),
    "zh": ("chi", "简体中文"),
    "zh-cn": ("chi", "简体中文"),
    "zh-tw": ("chi", "繁體中文"),
    "english": ("eng", "English"),
    "en": ("eng", "English"),
    "日语": ("jpn", "日本語"),
    "日本語": ("jpn", "日本語"),
    "ja": ("jpn", "日本語"),
    "韩语": ("kor", "한국어"),
    "ko": ("kor", "한국어"),
}


@dataclass(frozen=True)
class MuxSubtitleTrack:
    path: Path
    language: str
    title: str
    default: bool = False


@dataclass(frozen=True)
class SourceStreamSummary:
    duration_s: float
    video_indices: tuple[int, ...]
    audio_indices: tuple[int, ...]
    subtitle_streams: tuple[tuple[int, str], ...]  # (stream_index, "copy" | "srt")
    attachment_indices: tuple[int, ...]
    skipped_subtitles: tuple[str, ...] = ()


@dataclass(frozen=True)
class PreparedMuxTracks:
    mux_id: str
    stage_dir: Path
    mode: str
    tracks: tuple[MuxSubtitleTrack, ...]


@dataclass(frozen=True)
class MuxResult:
    output_path: Path
    output_name: str
    mode: str
    track_count: int
    track_labels: tuple[str, ...]
    size_bytes: int
    duration_s: float
    skipped_subtitles: tuple[str, ...] = ()


def resolve_source_track_metadata(source_lang: str) -> tuple[str, str]:
    key = str(source_lang or "").strip().lower()
    if key in _SOURCE_LANG_METADATA:
        return _SOURCE_LANG_METADATA[key]
    return ("und", str(source_lang).strip() or "原文")


def resolve_target_track_metadata(target_lang: str) -> tuple[str, str]:
    raw = str(target_lang or "").strip() or "简体中文"
    hit = _TARGET_LANG_METADATA.get(raw) or _TARGET_LANG_METADATA.get(raw.lower())
    if hit is not None:
        return hit
    return ("und", raw)


@contextmanager
def acquire_mux_slot(paths: WorkspacePaths, *, timeout_s: float = 0.2) -> Iterator[None]:
    """Cross-process single-slot lock shared by Web and CLI so large MKV mux jobs never thrash disk."""
    lock_path = paths.mux_lock_path
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock = FileLock(str(lock_path), timeout=max(0.05, float(timeout_s)))
    try:
        lock.acquire()
    except Timeout as exc:
        raise AppError(
            "MUX_BUSY",
            "当前已有 MKV 软字幕封装任务正在进行，请等待完成或取消后再试。",
        ) from exc
    try:
        yield
    finally:
        try:
            lock.release()
        except OSError:
            pass


def compute_mux_output_mkv_path(
    video_path: Path,
    output_dir: str = "",
) -> Path:
    """Compute default non-overwriting MKV output path `<stem>.sub.mkv`."""
    vp = Path(video_path).expanduser().resolve()
    base_dir = Path(output_dir).expanduser().resolve() if str(output_dir or "").strip() else vp.parent
    candidate = (base_dir / f"{vp.stem}.sub.mkv").resolve()
    if str(candidate).lower() == str(vp).lower():
        candidate = (base_dir / f"{vp.stem}.sub.1.mkv").resolve()
    return candidate


def validate_mux_inputs(
    video_path: Path,
    target_mkv_path: Path,
    *,
    forbidden_dir: Path | None = None,
    job_kind: str = "video",
) -> tuple[Path, Path, int]:
    """Validate source video existence, `.mkv` target safety, and non-overwrite invariants."""
    vp = Path(video_path).expanduser().resolve()
    if str(job_kind or "").strip().lower() == "srt" or vp.suffix.lower() in SUBTITLE_EXTENSIONS:
        raise AppError("MUX_UNSUPPORTED_SOURCE", "纯字幕翻译任务没有源视频，无法封装 MKV。")
    if vp.suffix.lower() in AUDIO_EXTENSIONS:
        raise AppError("MUX_UNSUPPORTED_SOURCE", "纯音频任务没有源视频，无法封装 MKV。")
    if vp.suffix.lower() not in VIDEO_EXTENSIONS:
        raise AppError("MUX_UNSUPPORTED_SOURCE", f"不支持的源视频格式：{vp.name}")
    if not vp.is_file():
        raise AppError("SOURCE_VIDEO_MISSING", f"源视频文件不存在或已被移动：{vp}")

    dest = Path(target_mkv_path).expanduser().resolve()
    if dest.suffix.lower() != ".mkv":
        raise AppError("INVALID_OUTPUT_PATH", f"MKV 封装输出路径必须以 .mkv 结尾：{dest}")
    if dest.exists() and dest.is_dir():
        raise AppError("INVALID_OUTPUT_PATH", f"目标路径不能是已存在的文件夹：{dest}")
    if str(dest).lower() == str(vp).lower():
        raise AppError("OUTPUT_CONFLICT", f"封装输出路径不能覆盖源视频：{dest}")
    if forbidden_dir is not None and dest.is_relative_to(Path(forbidden_dir).expanduser().resolve()):
        raise AppError("INVALID_OUTPUT_PATH", f"目标输出路径不能指向程序内部归档目录：{dest}")

    try:
        src_size = int(vp.stat().st_size)
    except OSError as exc:
        raise AppError("SOURCE_VIDEO_MISSING", f"无法读取源视频大小：{exc}") from exc
    if src_size <= 0:
        raise AppError("SOURCE_VIDEO_MISSING", f"源视频文件为空：{vp}")
    return (vp, dest, src_size)


def check_mux_disk_space(target_dir: Path, source_size_bytes: int) -> None:
    """Ensure the destination volume has enough free space (`source_size + 256 MiB`)."""
    probe_dir = Path(target_dir).expanduser().resolve()
    while not probe_dir.exists() and probe_dir.parent != probe_dir:
        probe_dir = probe_dir.parent
    try:
        usage = shutil.disk_usage(probe_dir)
    except OSError:
        return
    required = int(source_size_bytes) + MUX_EXTRA_SPACE_BYTES
    if int(usage.free) < required:
        need_gb = required / (1024**3)
        free_gb = usage.free / (1024**3)
        raise AppError(
            "INSUFFICIENT_DISK_SPACE",
            f"目标磁盘剩余空间不足（封装需要约 {need_gb:.2f} GB，当前可用 {free_gb:.2f} GB）。",
        )


def prepare_mux_tracks_from_generation(
    paths: WorkspacePaths,
    gen_dir: Path,
    *,
    mode: str,
    target_lang: str | None = None,
    strip_punctuation: bool = False,
    wrap_lines: bool = True,
    options: SubtitleOptions | None = None,
    source_lang: str | None = None,
) -> PreparedMuxTracks:
    """Render verified archive cues into temporary UTF-8 SRT file(s) under `tmp/mux/<mux_id>/`.

    Callers should invoke this inside a brief archive-read / `workspace.gate` guard, then
    release the guard before running the potentially long FFmpeg remux.
    """
    if mode not in VALID_MUX_MODES:
        raise AppError("INVALID_MODE", f"不支持的封装模式：{mode}")

    eff_opts = options or SubtitleOptions(
        strip_punctuation=strip_punctuation,
        wrap_lines=wrap_lines,
    )
    mux_id = uuid.uuid4().hex[:12]
    stage_dir = (paths.mux_tmp_dir / mux_id).resolve()
    tracks: list[MuxSubtitleTrack] = []
    eff_target_lang = str(target_lang or "").strip() or "简体中文"
    eff_source_lang = str(source_lang or "").strip()

    try:
        stage_dir.mkdir(parents=True, exist_ok=True)
        _manifest, archive = load_verified_bilingual_archive(gen_dir)
        if mode == "dual":
            tr_srt, tr_n, eff_target_lang, eff_source_lang = render_srt_from_archive(
                archive,
                mode="zh",
                target_lang=target_lang,
                options=eff_opts,
                source_lang=source_lang,
            )
            orig_srt, orig_n, _tl2, eff_source_lang = render_srt_from_archive(
                archive,
                mode="ja_only",
                target_lang=eff_target_lang,
                options=eff_opts,
                source_lang=eff_source_lang,
            )
            if tr_n <= 0 or orig_n <= 0:
                raise AppError(
                    "EMPTY_ARCHIVE",
                    "该任务归档中没有可封装的有效字幕（共 0 条），无法封装 MKV。",
                )
            tr_iso, tr_title = resolve_target_track_metadata(eff_target_lang)
            src_iso, src_title = resolve_source_track_metadata(eff_source_lang)

            tr_path = stage_dir / "track_0_translated.srt"
            orig_path = stage_dir / "track_1_original.srt"
            tr_path.write_text(tr_srt, encoding="utf-8")
            orig_path.write_text(orig_srt, encoding="utf-8")
            tracks.append(MuxSubtitleTrack(path=tr_path, language=tr_iso, title=tr_title, default=True))
            tracks.append(MuxSubtitleTrack(path=orig_path, language=src_iso, title=src_title, default=False))
        else:
            srt_text, cue_cnt, eff_target_lang, eff_source_lang = render_srt_from_archive(
                archive,
                mode=mode,
                target_lang=target_lang,
                options=eff_opts,
                source_lang=source_lang,
            )
            if cue_cnt <= 0:
                raise AppError(
                    "EMPTY_ARCHIVE",
                    "该任务归档中没有可封装的有效字幕（共 0 条），无法封装 MKV。",
                )
            if mode == "ja_only":
                iso, title = resolve_source_track_metadata(eff_source_lang)
            elif mode == "bilingual":
                iso, t_title = resolve_target_track_metadata(eff_target_lang)
                title = f"双语 ({t_title})"
            else:
                iso, title = resolve_target_track_metadata(eff_target_lang)

            srt_path = stage_dir / f"track_0_{mode}.srt"
            srt_path.write_text(srt_text, encoding="utf-8")
            tracks.append(MuxSubtitleTrack(path=srt_path, language=iso, title=title, default=True))
    except BaseException:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise

    return PreparedMuxTracks(
        mux_id=mux_id,
        stage_dir=stage_dir,
        mode=mode,
        tracks=tuple(tracks),
    )


def probe_mux_streams(
    video_path: Path,
    paths: WorkspacePaths | None = None,
    *,
    cancel_event: threading.Event | None = None,
) -> SourceStreamSummary:
    """Inspect source video streams via `ffprobe` for lossless MKV stream mapping."""
    ffprobe = find_media_tool("ffprobe", paths)
    cmd = [
        str(ffprobe),
        "-v",
        "error",
        "-show_entries",
        "format=duration:stream=index,codec_type,codec_name:stream_disposition=attached_pic",
        "-of",
        "json",
        str(video_path),
    ]
    try:
        proc = run_cancellable_command(cmd, cancel_event=cancel_event, timeout_s=30.0)
    except JobCancelledError:
        raise
    except (OSError, subprocess.SubprocessError) as exc:
        raise AppError("FFPROBE_FAILED", f"无法分析源视频流结构：{exc}") from exc
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()[:240]
        raise AppError("FFPROBE_FAILED", f"分析源视频失败：{detail or f'exit={proc.returncode}'}")

    try:
        payload = json.loads(proc.stdout or "{}")
    except ValueError as exc:
        raise AppError("FFPROBE_FAILED", f"ffprobe 输出无法解析：{exc}") from exc

    fmt = payload.get("format") if isinstance(payload.get("format"), dict) else {}
    try:
        duration_s = max(0.0, float(fmt.get("duration") or 0.0))
    except (TypeError, ValueError):
        duration_s = 0.0

    video_indices: list[int] = []
    audio_indices: list[int] = []
    sub_streams: list[tuple[int, str]] = []
    attach_indices: list[int] = []
    skipped_subs: list[str] = []

    for st in payload.get("streams") or []:
        if not isinstance(st, dict):
            continue
        raw_idx = st.get("index")
        if not isinstance(raw_idx, int):
            continue
        ctype = str(st.get("codec_type") or "").strip().lower()
        cname = str(st.get("codec_name") or "").strip().lower()
        disp = st.get("disposition") if isinstance(st.get("disposition"), dict) else {}

        if ctype == "video":
            if int(disp.get("attached_pic", 0) or 0) == 1:
                continue
            video_indices.append(raw_idx)
        elif ctype == "audio":
            audio_indices.append(raw_idx)
        elif ctype == "subtitle":
            if cname in _MKV_COPY_SUB_CODECS:
                sub_streams.append((raw_idx, "copy"))
            elif cname in _MKV_TRANSCODE_SRT_CODECS:
                sub_streams.append((raw_idx, "srt"))
            else:
                skipped_subs.append(f"#{raw_idx}({cname or 'unknown'})")
        elif ctype == "attachment":
            attach_indices.append(raw_idx)

    if not video_indices:
        raise AppError("MUX_UNSUPPORTED_SOURCE", "源文件中未检测到可封装的视频轨。")

    return SourceStreamSummary(
        duration_s=duration_s,
        video_indices=tuple(video_indices),
        audio_indices=tuple(audio_indices),
        subtitle_streams=tuple(sub_streams),
        attachment_indices=tuple(attach_indices),
        skipped_subtitles=tuple(skipped_subs),
    )


def build_mkv_mux_command(
    ffmpeg_exe: Path,
    video_path: Path,
    summary: SourceStreamSummary,
    tracks: tuple[MuxSubtitleTrack, ...],
    tmp_output_path: Path,
) -> list[str]:
    """Build deterministic FFmpeg command for zero-reencode MKV soft-subtitle muxing."""
    cmd: list[str] = [
        str(ffmpeg_exe),
        "-hide_banner",
        "-y",
        "-loglevel",
        "error",
        "-progress",
        "pipe:1",
        "-nostats",
        "-i",
        str(video_path),
    ]
    for track in tracks:
        cmd.extend(["-sub_charenc", "UTF-8", "-i", str(track.path)])

    for vi in summary.video_indices:
        cmd.extend(["-map", f"0:{vi}"])
    for ai in summary.audio_indices:
        cmd.extend(["-map", f"0:{ai}"])
    for si, _action in summary.subtitle_streams:
        cmd.extend(["-map", f"0:{si}"])
    for ti in summary.attachment_indices:
        cmd.extend(["-map", f"0:{ti}"])
    for i in range(len(tracks)):
        cmd.extend(["-map", f"{i + 1}:0"])

    cmd.extend(["-c:v", "copy", "-c:a", "copy"])
    if summary.attachment_indices:
        cmd.extend(["-c:t", "copy"])

    existing_count = len(summary.subtitle_streams)
    for out_idx, (_si, action) in enumerate(summary.subtitle_streams):
        cmd.extend([f"-c:s:{out_idx}", action])
        # Clear only `default` on pre-existing subtitle streams while keeping `forced` and other flags.
        cmd.extend([f"-disposition:s:{out_idx}", "-default"])

    for i, track in enumerate(tracks):
        out_idx = existing_count + i
        cmd.extend([f"-c:s:{out_idx}", "srt"])
        cmd.extend([f"-metadata:s:s:{out_idx}", f"language={track.language}"])
        cmd.extend([f"-metadata:s:s:{out_idx}", f"title={track.title}"])
        cmd.extend([f"-disposition:s:{out_idx}", "default" if track.default else "0"])

    cmd.extend(["-f", "matroska", str(tmp_output_path)])
    return cmd


def _next_mkv_candidate(base_dest: Path, counter: int) -> Path:
    if counter <= 0:
        return base_dest
    name = base_dest.name
    if name.lower().endswith(".sub.mkv"):
        stem = name[: -len(".sub.mkv")]
        return base_dest.with_name(f"{stem}.sub.{counter}.mkv")
    return base_dest.with_name(f"{base_dest.stem}.{counter}{base_dest.suffix}")


def _commit_mux_file(
    tmp_mkv: Path,
    target_mkv: Path,
    *,
    source_video: Path,
    on_exists: str = "rename",
) -> Path:
    """Commit `tmp_mkv` to `target_mkv` without overwriting `source_video` or racing concurrent writers."""
    strategy = str(on_exists or "rename").strip().lower()
    if strategy not in ("rename", "overwrite", "skip"):
        strategy = "rename"
    src_norm = str(source_video.resolve()).lower()
    base = target_mkv.resolve()
    base.parent.mkdir(parents=True, exist_ok=True)

    if strategy == "overwrite":
        if str(base).lower() == src_norm:
            raise AppError("OUTPUT_CONFLICT", f"封装输出路径不能覆盖源视频：{base}")
        replace_atomically(tmp_mkv, base)
        clear_windows_hidden_attr(base)
        return base

    if strategy == "skip":
        if str(base).lower() == src_norm or base.exists():
            raise AppError("TARGET_EXISTS", f"目标 MKV 已存在，已跳过写入：{base.name}")
        try:
            _move_no_overwrite(tmp_mkv, base)
        except FileExistsError as exc:
            raise AppError("TARGET_EXISTS", f"目标 MKV 已存在，已跳过写入：{base.name}") from exc
        except OSError as exc:
            raise AppError("EXPORT_FAILED", f"无法写入目标 MKV 文件 {base}：{exc}") from exc
        clear_windows_hidden_attr(base)
        return base

    # Default `rename`: atomic non-overwriting commit so concurrent writers never clobber an existing file.
    for counter in range(10000):
        candidate = _next_mkv_candidate(base, counter)
        if str(candidate.resolve()).lower() == src_norm:
            continue
        if candidate.exists():
            continue
        try:
            _move_no_overwrite(tmp_mkv, candidate)
        except FileExistsError:
            continue
        except OSError as exc:
            raise AppError("EXPORT_FAILED", f"无法写入目标 MKV 文件 {candidate}：{exc}") from exc
        clear_windows_hidden_attr(candidate)
        return candidate
    raise AppError("EXPORT_FAILED", f"无法在目录中分配可用的 MKV 输出文件名：{base.parent}")


def run_mkv_mux(
    video_path: Path,
    prepared: PreparedMuxTracks,
    target_mkv_path: Path,
    *,
    paths: WorkspacePaths | None = None,
    on_exists: str = "rename",
    forbidden_dir: Path | None = None,
    cancel_event: threading.Event | None = None,
    on_progress: Callable[[float], None] | None = None,
) -> MuxResult:
    """Execute FFmpeg soft-subtitle MKV muxing, check space, report progress, and commit safely."""
    ws = paths or default_paths()
    tmp_mkv: Path | None = None
    try:
        src_video, dest_mkv, src_size = validate_mux_inputs(
            video_path,
            target_mkv_path,
            forbidden_dir=forbidden_dir,
        )
        if str(on_exists or "rename").strip().lower() == "skip" and dest_mkv.exists():
            raise AppError("TARGET_EXISTS", f"目标 MKV 已存在，已跳过写入：{dest_mkv.name}")

        dest_mkv.parent.mkdir(parents=True, exist_ok=True)
        check_mux_disk_space(dest_mkv.parent, src_size)

        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("封装任务已取消")

        summary = probe_mux_streams(src_video, ws, cancel_event=cancel_event)
        ffmpeg_exe = find_media_tool("ffmpeg", ws)

        # Keep temp file without leading dot so NAS/Samba shares never mark it Hidden.
        tmp_mkv = dest_mkv.parent / f"javsub_mux_{prepared.mux_id}.tmp.mkv"
        cmd = build_mkv_mux_command(ffmpeg_exe, src_video, summary, prepared.tracks, tmp_mkv)

        started_t = time.monotonic()
        dur_us = max(1.0, summary.duration_s * 1_000_000.0) if summary.duration_s > 0 else 0.0
        progress_state = {"pct": 0.0}
        last_reported = {"pct": -1.0, "t": started_t}

        def _on_progress_line(raw: str) -> None:
            line = raw.strip()
            if line.startswith("out_time_us=") and dur_us > 0.0:
                val_s = line.split("=", 1)[1].strip()
                if val_s.lstrip("-").isdigit():
                    us = max(0, int(val_s))
                    progress_state["pct"] = min(0.99, us / dur_us)
            elif line == "progress=end":
                progress_state["pct"] = 0.99

        def _on_poll() -> None:
            if on_progress is None:
                return
            now = time.monotonic()
            pct = progress_state["pct"]
            if pct - last_reported["pct"] >= 0.05 or (
                pct > last_reported["pct"] and now - last_reported["t"] >= 2.0
            ):
                last_reported["pct"] = pct
                last_reported["t"] = now
                on_progress(pct)

        try:
            proc = run_cancellable_command(
                cmd,
                cancel_event=cancel_event,
                timeout_s=None,
                on_stdout_line=_on_progress_line,
                on_poll=_on_poll,
            )
        except JobCancelledError as exc:
            raise JobCancelledError("封装任务已取消") from exc
        except (OSError, subprocess.SubprocessError) as exc:
            raise AppError("MUX_FAILED", f"无法启动 FFmpeg 封装 MKV：{exc}") from exc

        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("封装任务已取消")

        if proc.returncode != 0:
            err_tail = (proc.stderr or "").strip()[-320:]
            raise AppError(
                "MUX_FAILED",
                f"FFmpeg 封装 MKV 失败（退出码 {proc.returncode}）：{err_tail or '请检查源视频与目标目录权限。'}",
            )

        if not tmp_mkv.is_file() or tmp_mkv.stat().st_size <= 0:
            raise AppError("MUX_FAILED", "FFmpeg 封装未生成有效的 MKV 文件。")

        final_path = _commit_mux_file(
            tmp_mkv,
            dest_mkv,
            source_video=src_video,
            on_exists=on_exists,
        )
        tmp_mkv = None
        if on_progress is not None:
            try:
                on_progress(1.0)
            except Exception:
                pass
        return MuxResult(
            output_path=final_path,
            output_name=final_path.name,
            mode=prepared.mode,
            track_count=len(prepared.tracks),
            track_labels=tuple(t.title for t in prepared.tracks),
            size_bytes=int(final_path.stat().st_size),
            duration_s=round(time.monotonic() - started_t, 2),
            skipped_subtitles=summary.skipped_subtitles,
        )
    finally:
        if tmp_mkv is not None:
            try:
                tmp_mkv.unlink(missing_ok=True)
            except OSError:
                pass
        shutil.rmtree(prepared.stage_dir, ignore_errors=True)
