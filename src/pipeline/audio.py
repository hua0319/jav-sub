"""Two-stage stateless audio preparation (`probe_audio_plan` -> `extract_audio_plan`) and validation."""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.media import (
    MediaProbeInfo,
    compute_foreground_audio_min_free_bytes,
    compute_media_fingerprint,
    estimate_audio_extract_bytes,
    extract_audio_16k_wav,
    get_wav_duration,
    is_valid_16k_wav,
    probe_media_info,
    should_use_raw_pcm_audio,
    should_use_sequential_audio_read,
)
from core.paths import WorkspacePaths
from core.settings import ConfigSnapshot


@dataclass(frozen=True)
class AudioPrepConfigSignature:
    asr_source_lang: str
    audio_dynaudnorm: bool
    audio_loudnorm: bool


@dataclass(frozen=True)
class AudioPlan:
    """Immutable result of Stage A (`probe_audio_plan`): media metadata, output filename and disk budget."""

    video_path: Path
    media_info: MediaProbeInfo
    media_fp: str
    wav_name: str
    selected_ordinal: int | None
    use_raw_pcm: bool
    seq_video_read: bool
    skipped_seq_for_network: bool
    estimated_bytes: int | None
    minimum_free_bytes: int | None
    config_sig: AudioPrepConfigSignature
    source_size: int
    source_mtime_ns: int
    audio_duration_s: float | None


@dataclass(frozen=True)
class PreparedAudio:
    """Immutable result of Stage B (`extract_audio_plan`): verified audio path and real FFmpeg timing."""

    video_path: Path
    wav_path: Path
    wav_name: str
    media_fp: str
    media_info: MediaProbeInfo
    selected_ordinal: int | None
    wav_dur: float
    use_raw_pcm: bool
    seq_video_read: bool
    skipped_seq_for_network: bool
    config_sig: AudioPrepConfigSignature
    source_size: int
    source_mtime_ns: int
    from_cache: bool
    extract_elapsed_s: float
    estimated_bytes: int


def compute_audio_config_signature(snapshot: ConfigSnapshot) -> AudioPrepConfigSignature:
    return AudioPrepConfigSignature(
        asr_source_lang=snapshot.asr_source_lang,
        audio_dynaudnorm=bool(snapshot.get("AUDIO_DYNAUDNORM", True)),
        audio_loudnorm=bool(snapshot.get("AUDIO_LOUDNORM", False)),
    )


def compute_wav_filename(
    media_fp: str,
    snapshot: ConfigSnapshot,
    *,
    selected_ordinal: int | None,
    use_raw_pcm: bool,
) -> str:
    audio_ext = ".pcm" if use_raw_pcm else ".wav"
    use_dynaud = bool(snapshot.get("AUDIO_DYNAUDNORM", True))
    use_loud = bool(snapshot.get("AUDIO_LOUDNORM", False))
    filter_tag = f".f{int(use_dynaud)}{int(use_loud)}" if (not use_dynaud or use_loud) else ""
    if selected_ordinal is not None:
        return f"{media_fp}.a{selected_ordinal}{filter_tag}{audio_ext}"
    return f"{media_fp}{filter_tag}{audio_ext}"


def validate_audio_plan(
    plan: AudioPlan,
    video_path: Path,
    snapshot: ConfigSnapshot,
    *,
    fingerprint_fn: Callable[[Path], str] = compute_media_fingerprint,
) -> bool:
    """Verify an in-memory `AudioPlan` still matches the source file and active audio settings."""
    try:
        resolved = Path(video_path).resolve()
        if os.path.normcase(str(resolved)) != os.path.normcase(str(plan.video_path)):
            return False
        if plan.config_sig != compute_audio_config_signature(snapshot):
            return False
        st = resolved.stat()
        if int(st.st_size) != int(plan.source_size) or int(st.st_mtime_ns) != int(plan.source_mtime_ns):
            return False
        expected_name = compute_wav_filename(
            plan.media_fp,
            snapshot,
            selected_ordinal=plan.selected_ordinal,
            use_raw_pcm=plan.use_raw_pcm,
        )
        if expected_name != plan.wav_name:
            return False
        if fingerprint_fn(resolved) != plan.media_fp:
            return False
        return True
    except OSError:
        return False


def validate_prepared_audio(
    prepared: PreparedAudio,
    video_path: Path,
    snapshot: ConfigSnapshot,
    *,
    fingerprint_fn: Callable[[Path], str] = compute_media_fingerprint,
) -> bool:
    """Verify an in-memory `PreparedAudio` still matches the source file, config, and disk integrity."""
    try:
        resolved = Path(video_path).resolve()
        if os.path.normcase(str(resolved)) != os.path.normcase(str(prepared.video_path)):
            return False
        if prepared.config_sig != compute_audio_config_signature(snapshot):
            return False
        st = resolved.stat()
        if int(st.st_size) != int(prepared.source_size) or int(st.st_mtime_ns) != int(prepared.source_mtime_ns):
            return False
        expected_name = compute_wav_filename(
            prepared.media_fp,
            snapshot,
            selected_ordinal=prepared.selected_ordinal,
            use_raw_pcm=prepared.use_raw_pcm,
        )
        if expected_name != prepared.wav_name:
            return False
        if not is_valid_16k_wav(prepared.wav_path):
            return False
        if fingerprint_fn(resolved) != prepared.media_fp:
            return False
        return True
    except OSError:
        return False


def probe_audio_plan(
    video_path: Path,
    snapshot: ConfigSnapshot,
    *,
    paths: WorkspacePaths | None = None,
    cancel_event: threading.Event | None = None,
    on_status: Callable[[str], None] | None = None,
    probe_fn: Callable[..., MediaProbeInfo] = probe_media_info,
    fingerprint_fn: Callable[[Path], str] = compute_media_fingerprint,
) -> AudioPlan:
    """Stage A: stateless media fingerprint, FFprobe, track selection, and disk budget calculation."""
    resolved_video = Path(video_path).resolve()
    st = resolved_video.stat()
    source_size = int(st.st_size)
    source_mtime_ns = int(st.st_mtime_ns)
    config_sig = compute_audio_config_signature(snapshot)

    media_fp = fingerprint_fn(resolved_video)
    probe_timeout_s = float(snapshot.get("FFPROBE_TIMEOUT_S", 60.0))
    media_info = probe_fn(
        resolved_video,
        paths=paths,
        timeout_s=probe_timeout_s,
        preferred_lang=snapshot.asr_source_lang,
        cancel_event=cancel_event,
    )
    duration_s = media_info.duration_s
    audio_streams = media_info.audio_streams
    selected_audio = media_info.selected_audio

    selected_ordinal: int | None = None
    if len(audio_streams) > 1 and selected_audio is not None:
        selected_ordinal = selected_audio.audio_ordinal
        if on_status is not None:
            desc_parts = [p for p in (selected_audio.language, selected_audio.title) if p]
            track_desc = f"（{' / '.join(desc_parts)}）" if desc_parts else ""
            on_status(
                f"检测到 {len(audio_streams)} 条音轨，自动选择音轨 #{selected_ordinal + 1}{track_desc}"
            )

    audio_dur = selected_audio.duration_s if selected_audio is not None else None
    use_raw_pcm = should_use_raw_pcm_audio(duration_s, audio_dur)
    wav_name = compute_wav_filename(
        media_fp,
        snapshot,
        selected_ordinal=selected_ordinal,
        use_raw_pcm=use_raw_pcm,
    )
    est_bytes = estimate_audio_extract_bytes(duration_s, audio_dur)
    min_free_bytes = compute_foreground_audio_min_free_bytes(
        raw_pcm=use_raw_pcm,
        duration_s=duration_s,
        audio_duration_s=audio_dur,
        est_bytes=est_bytes,
    )
    seq_video_read = should_use_sequential_audio_read(media_info, resolved_video)
    skipped_seq_for_network = not seq_video_read and should_use_sequential_audio_read(media_info)

    return AudioPlan(
        video_path=resolved_video,
        media_info=media_info,
        media_fp=media_fp,
        wav_name=wav_name,
        selected_ordinal=selected_ordinal,
        use_raw_pcm=use_raw_pcm,
        seq_video_read=seq_video_read,
        skipped_seq_for_network=skipped_seq_for_network,
        estimated_bytes=est_bytes,
        minimum_free_bytes=min_free_bytes,
        config_sig=config_sig,
        source_size=source_size,
        source_mtime_ns=source_mtime_ns,
        audio_duration_s=audio_dur,
    )


def extract_audio_plan(
    plan: AudioPlan,
    audio_dir: Path,
    *,
    paths: WorkspacePaths | None = None,
    cancel_event: threading.Event | None = None,
    on_progress: Callable[[float], None] | None = None,
    on_status: Callable[[str], None] | None = None,
    on_warning: Callable[[str], None] | None = None,
    before_extract: Callable[[MediaProbeInfo, Path, int | None], None] | None = None,
    extract_fn: Callable[..., Path] = extract_audio_16k_wav,
    wav_duration_fn: Callable[[Path], float] = get_wav_duration,
) -> PreparedAudio:
    """Stage B: stateless FFmpeg extraction for an approved `AudioPlan`, returning real extraction timing."""
    wav_path = Path(audio_dir) / plan.wav_name
    if before_extract is not None:
        before_extract(plan.media_info, wav_path, plan.estimated_bytes)

    if plan.use_raw_pcm and on_status is not None:
        est_hours = max(plan.media_info.duration_s, plan.audio_duration_s or 0.0) / 3600.0
        on_status(f"源媒体时长约 {est_hours:.1f} 小时，自动切换原始 PCM16 提取以突破 4 GiB WAV 上限")

    if plan.skipped_seq_for_network and on_status is not None:
        on_status("检测到网络路径（UNC / 映射网络盘），提取音频时跳过顺序视频轨读取以减少网络传输")

    extract_kw: dict[str, Any] = {
        "paths": paths,
        "dynaudnorm": plan.config_sig.audio_dynaudnorm,
        "loudnorm": plan.config_sig.audio_loudnorm,
        "sequential_video_read": plan.seq_video_read,
        "duration_s": plan.media_info.duration_s,
        "audio_duration_s": plan.audio_duration_s,
        "on_progress": on_progress,
        "on_warning": on_warning,
        "cancel_event": cancel_event,
    }
    if plan.selected_ordinal is not None:
        extract_kw["audio_stream_ordinal"] = plan.selected_ordinal

    extract_stats: dict[str, Any] = {}
    if extract_fn is extract_audio_16k_wav:
        extract_kw["out_stats"] = extract_stats
        extract_fn(plan.video_path, wav_path, **extract_kw)
        from_cache = bool(extract_stats.get("from_cache", False))
        extract_elapsed_s = float(extract_stats.get("extract_elapsed_s", 0.0))
    else:
        existed_before = is_valid_16k_wav(wav_path)
        t0 = time.monotonic()
        extract_fn(plan.video_path, wav_path, **extract_kw)
        wall_elapsed = max(0.0, time.monotonic() - t0)
        from_cache = existed_before
        extract_elapsed_s = 0.0 if existed_before else wall_elapsed

    wav_dur = wav_duration_fn(wav_path) or plan.media_info.duration_s
    return PreparedAudio(
        video_path=plan.video_path,
        wav_path=wav_path,
        wav_name=plan.wav_name,
        media_fp=plan.media_fp,
        media_info=plan.media_info,
        selected_ordinal=plan.selected_ordinal,
        wav_dur=wav_dur,
        use_raw_pcm=plan.use_raw_pcm,
        seq_video_read=plan.seq_video_read,
        skipped_seq_for_network=plan.skipped_seq_for_network,
        config_sig=plan.config_sig,
        source_size=plan.source_size,
        source_mtime_ns=plan.source_mtime_ns,
        from_cache=from_cache,
        extract_elapsed_s=extract_elapsed_s,
        estimated_bytes=int(plan.estimated_bytes or 0),
    )


def prepare_job_audio(
    video_path: Path,
    audio_dir: Path,
    snapshot: ConfigSnapshot,
    *,
    paths: WorkspacePaths | None = None,
    cancel_event: threading.Event | None = None,
    on_progress: Callable[[float], None] | None = None,
    on_status: Callable[[str], None] | None = None,
    on_warning: Callable[[str], None] | None = None,
    before_extract: Callable[[MediaProbeInfo, Path, int | None], None] | None = None,
    probe_fn: Callable[..., MediaProbeInfo] = probe_media_info,
    extract_fn: Callable[..., Path] = extract_audio_16k_wav,
    fingerprint_fn: Callable[[Path], str] = compute_media_fingerprint,
    wav_duration_fn: Callable[[Path], float] = get_wav_duration,
) -> PreparedAudio:
    """Convenience single-call audio preparation (`probe_audio_plan` + `extract_audio_plan`)."""
    plan = probe_audio_plan(
        video_path,
        snapshot,
        paths=paths,
        cancel_event=cancel_event,
        on_status=on_status,
        probe_fn=probe_fn,
        fingerprint_fn=fingerprint_fn,
    )
    return extract_audio_plan(
        plan,
        audio_dir,
        paths=paths,
        cancel_event=cancel_event,
        on_progress=on_progress,
        on_status=on_status,
        on_warning=on_warning,
        before_extract=before_extract,
        extract_fn=extract_fn,
        wav_duration_fn=wav_duration_fn,
    )
