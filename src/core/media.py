"""FFmpeg/FFprobe discovery, cancellable media subprocesses, and 16 kHz WAV / raw PCM16 I/O."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import shutil
import subprocess
import threading
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from core.errors import AppError, JobCancelledError
from core.gpu import terminate_process_tree
from core.paths import WorkspacePaths, default_paths, no_window_kwargs as _no_window_kwargs, replace_atomically
from core.settings import is_default_japanese_source

logger = logging.getLogger(__name__)

VIDEO_EXTENSIONS: frozenset[str] = frozenset(
    {".mp4", ".mkv", ".avi", ".mov", ".wmv", ".flv", ".webm", ".ts", ".m2ts", ".m4v", ".mpg", ".mpeg"}
)
AUDIO_EXTENSIONS: frozenset[str] = frozenset(
    {".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".wma"}
)
MEDIA_EXTENSIONS: frozenset[str] = VIDEO_EXTENSIONS | AUDIO_EXTENSIONS
SUBTITLE_EXTENSIONS: frozenset[str] = frozenset({".srt"})
INPUT_EXTENSIONS: frozenset[str] = MEDIA_EXTENSIONS | SUBTITLE_EXTENSIONS
_JAPANESE_LANG_TAGS: frozenset[str] = frozenset({"jpn", "ja", "jap", "japanese"})
_COMMENTARY_KEYWORDS: tuple[str, ...] = (
    "commentary",
    "audio description",
    "director",
    "副音声",
    "コメンタリー",
    "评论",
    "評論",
    "解说",
    "解說",
    "导评",
)
_JAPANESE_TITLE_KEYWORDS: tuple[str, ...] = ("日本語", "日语", "日語", "japanese", "jpn")
_AUDIO_LANG_ALIASES: tuple[tuple[frozenset[str], tuple[str, ...]], ...] = (
    (_JAPANESE_LANG_TAGS, _JAPANESE_TITLE_KEYWORDS),
    (frozenset({"en", "eng", "english", "英语", "英語", "英文"}), ("english", "eng", "英语", "英語", "英文")),
    (frozenset({"ru", "rus", "russian", "俄语", "俄語", "俄文", "русский"}), ("russian", "rus", "俄语", "俄語", "俄文", "русск")),
    (frozenset({"ko", "kor", "korean", "韩语", "韓語", "韩文", "한국어"}), ("korean", "kor", "韩语", "韓語", "한국어")),
    (frozenset({"zh", "zho", "chi", "cmn", "chinese", "中文", "汉语", "漢語", "国语", "國語", "普通话"}), ("chinese", "mandarin", "中文", "国语", "國語", "普通话")),
    (frozenset({"fr", "fra", "fre", "french", "法语", "法語", "français"}), ("french", "fra", "法语", "法語", "français")),
    (frozenset({"de", "deu", "ger", "german", "德语", "德語", "deutsch"}), ("german", "deu", "德语", "德語", "deutsch")),
    (frozenset({"es", "spa", "spanish", "西班牙语", "西班牙語", "español"}), ("spanish", "spa", "西班牙语", "español")),
    (frozenset({"pt", "por", "portuguese", "葡萄牙语", "葡萄牙語"}), ("portuguese", "por", "葡萄牙语")),
    (frozenset({"it", "ita", "italian", "意大利语", "義大利語"}), ("italian", "ita", "意大利语")),
    (frozenset({"th", "tha", "thai", "泰语", "泰語"}), ("thai", "tha", "泰语")),
    (frozenset({"vi", "vie", "vietnamese", "越南语", "越南語"}), ("vietnamese", "vie", "越南语")),
)


@dataclass(frozen=True)
class AudioStreamInfo:
    stream_index: int
    audio_ordinal: int
    language: str = ""
    title: str = ""
    codec_name: str = ""
    channels: int = 0
    is_default: bool = False
    is_comment: bool = False
    duration_s: float | None = None


@dataclass(frozen=True)
class MediaProbeInfo:
    duration_s: float
    audio_streams: tuple[AudioStreamInfo, ...] = ()
    selected_audio: AudioStreamInfo | None = None
    format_name: str = ""
    has_video_stream: bool = False


WAV_MAX_STANDARD_BYTES: int = 1 << 32
RAW_PCM_SWITCH_BYTES: int = int(3.5 * (1 << 30))
RAW_PCM_MAX_BYTES: int = 16 * (1 << 30)
RAW_PCM_DISK_MARGIN_BYTES: int = 256 * (1 << 20)
_SEQUENTIAL_READ_FORMAT_TOKENS: frozenset[str] = frozenset(
    {"mov", "mp4", "m4v", "3gp", "3g2", "mj2", "f4v"}
)
_NON_RETRYABLE_FFMPEG_ERRORS: tuple[str, ...] = (
    "no space left",
    "permission denied",
    "access is denied",
    "no such file or directory",
    "cannot find the file",
    "device is not ready",
)
_SEQUENTIAL_VIDEO_FALLBACK_PATTERNS: tuple[str, ...] = (
    "value '0:v:0' for option 'map'",
    "stream map '0:v:",
    "output file -",
    "output file #1",
    "output stream 1:",
    "in stream 1:",
    "[vost#1:",
    "[ost#1:",
    "[out#1/",
    "format 'null'",
    "output format for '-'",
    "mp4toannexb",
)


_DRIVE_REMOTE = 4


def _get_windows_drive_type(root_path: str) -> int | None:
    if os.name != "nt":
        return None
    try:
        import ctypes

        return int(ctypes.windll.kernel32.GetDriveTypeW(root_path))
    except Exception:
        return None


def is_network_media_path(path: Path | str | None) -> bool:
    """Return True for UNC shares (incl. `\\\\?\\UNC\\...`) and Windows mapped network drives (`DRIVE_REMOTE`)."""
    if path is None:
        return False
    raw = os.fspath(path).strip()
    if not raw:
        return False
    norm_slash = raw.replace("/", "\\")
    lower = norm_slash.lower()
    if lower.startswith("\\\\?\\unc\\"):
        return True
    if norm_slash.startswith("\\\\?\\") or norm_slash.startswith("\\\\.\\"):
        inner = norm_slash[4:]
        if len(inner) >= 2 and inner[0].isalpha() and inner[1] == ":":
            return _get_windows_drive_type(f"{inner[:2]}\\") == _DRIVE_REMOTE
        return False
    if norm_slash.startswith("\\\\"):
        return True
    if len(norm_slash) >= 2 and norm_slash[0].isalpha() and norm_slash[1] == ":":
        return _get_windows_drive_type(f"{norm_slash[:2]}\\") == _DRIVE_REMOTE
    return False


def should_use_sequential_audio_read(
    media_info: MediaProbeInfo,
    video_path: Path | str | None = None,
) -> bool:
    """Enable sequential video consumption for local MP4/MOV-family containers with a real video track."""
    if not media_info.has_video_stream:
        return False
    tokens = {tok.strip().lower() for tok in media_info.format_name.split(",") if tok.strip()}
    if not (tokens & _SEQUENTIAL_READ_FORMAT_TOKENS):
        return False
    if video_path is not None and is_network_media_path(video_path):
        return False
    return True


def _effective_pcm_estimate_bytes(
    duration_s: float | None,
    audio_duration_s: float | None = None,
) -> int | None:
    candidates = [
        float(d)
        for d in (duration_s, audio_duration_s)
        if d is not None and math.isfinite(d) and d > 0.0
    ]
    if not candidates:
        return None
    return int(round(max(candidates) * 16000 * 2))


def should_use_raw_pcm_audio(
    duration_s: float | None,
    audio_duration_s: float | None = None,
) -> bool:
    """Switch to headerless 16 kHz mono PCM16 (`.pcm`) when audio approaches the 4 GiB WAV ceiling."""
    est = _effective_pcm_estimate_bytes(duration_s, audio_duration_s)
    return est is not None and est >= RAW_PCM_SWITCH_BYTES


def _compute_audio_fs_limit(
    *,
    raw_pcm: bool,
    duration_s: float | None,
    audio_duration_s: float | None = None,
) -> int:
    if not raw_pcm:
        return WAV_MAX_STANDARD_BYTES
    est = _effective_pcm_estimate_bytes(duration_s, audio_duration_s) or RAW_PCM_SWITCH_BYTES
    dynamic = max(WAV_MAX_STANDARD_BYTES, int(est * 1.25) + (64 * 1024 * 1024))
    return min(RAW_PCM_MAX_BYTES, dynamic)


PREFETCH_DISK_RESERVE_BYTES = 2 * 1024 * 1024 * 1024
WAV_DISK_MARGIN_BYTES = 16 * 1024 * 1024


def estimate_audio_extract_bytes(
    duration_s: float | None,
    audio_duration_s: float | None = None,
) -> int | None:
    """Estimate extracted 16 kHz mono PCM16 audio bytes (bounded by format fs limit), or None if unknown."""
    est = _effective_pcm_estimate_bytes(duration_s, audio_duration_s)
    if est is None:
        return None
    raw_pcm = should_use_raw_pcm_audio(duration_s, audio_duration_s)
    fs_limit = _compute_audio_fs_limit(
        raw_pcm=raw_pcm,
        duration_s=duration_s,
        audio_duration_s=audio_duration_s,
    )
    overhead = 0 if raw_pcm else 44
    return min(fs_limit, est + overhead)


def compute_foreground_audio_min_free_bytes(
    *,
    raw_pcm: bool,
    duration_s: float | None,
    audio_duration_s: float | None = None,
    est_bytes: int | None = None,
) -> int | None:
    """Single source of truth for minimum free disk bytes required before starting foreground extraction."""
    if raw_pcm:
        base_est = (
            int(est_bytes)
            if est_bytes is not None and est_bytes > 0
            else (_effective_pcm_estimate_bytes(duration_s, audio_duration_s) or RAW_PCM_SWITCH_BYTES)
        )
        fs_limit = _compute_audio_fs_limit(
            raw_pcm=True,
            duration_s=duration_s,
            audio_duration_s=audio_duration_s,
        )
        required = min(base_est + (16 * 1024 * 1024), fs_limit)
        return required + RAW_PCM_DISK_MARGIN_BYTES
    base_est = (
        int(est_bytes)
        if est_bytes is not None and est_bytes > 0
        else estimate_audio_extract_bytes(duration_s, audio_duration_s)
    )
    if base_est is None or base_est <= 0:
        return None
    return base_est + WAV_DISK_MARGIN_BYTES


def check_prefetch_disk_space(
    target_dir: Path,
    required_bytes: int,
    *,
    reserved_bytes: int = 0,
    min_free_margin_bytes: int = PREFETCH_DISK_RESERVE_BYTES,
) -> tuple[bool, int, int]:
    """Check whether disk space covers `required_bytes + reserved_bytes + min_free_margin_bytes`."""
    req = max(0, int(required_bytes))
    res = max(0, int(reserved_bytes))
    margin = max(0, int(min_free_margin_bytes))
    needed = req + margin
    probe_dir = Path(target_dir).expanduser().resolve()
    while not probe_dir.exists() and probe_dir.parent != probe_dir:
        probe_dir = probe_dir.parent
    try:
        usage = shutil.disk_usage(probe_dir)
    except OSError:
        return (False, 0, needed + res)
    effective_free = int(usage.free) - res
    return (effective_free >= needed, effective_free, needed)


def _check_audio_extract_disk_space(
    target_dir: Path,
    min_free_bytes: int,
    *,
    raw_pcm: bool = True,
) -> int | None:
    """Verify minimum free disk space before extraction and return safe write ceiling for raw PCM."""
    probe_dir = Path(target_dir).expanduser().resolve()
    while not probe_dir.exists() and probe_dir.parent != probe_dir:
        probe_dir = probe_dir.parent
    try:
        usage = shutil.disk_usage(probe_dir)
    except OSError:
        return None
    needed = max(0, int(min_free_bytes))
    if int(usage.free) < needed:
        need_gb = needed / (1024**3)
        free_gb = usage.free / (1024**3)
        label = "超长音频" if raw_pcm else "音频"
        raise AppError(
            "INSUFFICIENT_DISK_SPACE",
            f"临时目录所在磁盘剩余空间不足（提取{label}需约 {need_gb:.2f} GiB，当前可用 {free_gb:.2f} GiB）。",
        )
    if raw_pcm:
        return max(0, int(usage.free) - RAW_PCM_DISK_MARGIN_BYTES)
    return None


class _RawPcm16Reader:
    """Minimal `wave.Wave_read`-compatible reader for headerless 16 kHz mono s16le `.pcm` files."""

    def __init__(self, path: Path) -> None:
        self._fh = Path(path).open("rb")
        self._fh.seek(0, os.SEEK_END)
        self._byte_size = int(self._fh.tell())
        self._fh.seek(0, os.SEEK_SET)
        # Round up so odd-byte truncated `.pcm` files expose a short final read and fail loudly as AUDIO_CORRUPT.
        self._nframes = (self._byte_size + 1) // 2
        self._pos = 0

    def __enter__(self) -> _RawPcm16Reader:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._fh.close()

    def getnchannels(self) -> int:
        return 1

    def getsampwidth(self) -> int:
        return 2

    def getframerate(self) -> int:
        return 16000

    def getnframes(self) -> int:
        return self._nframes

    def setpos(self, pos: int) -> None:
        if pos < 0 or pos > self._nframes:
            raise wave.Error("position not in range")
        self._fh.seek(int(pos) * 2, os.SEEK_SET)
        self._pos = int(pos)

    def readframes(self, nframes: int) -> bytes:
        take = max(0, min(int(nframes), self._nframes - self._pos))
        if take <= 0:
            return b""
        data = self._fh.read(take * 2)
        self._pos += len(data) // 2
        return data


def open_pcm16_audio(audio_path: Path | str) -> Any:
    """Open a 16 kHz PCM16 audio file (`.wav` via `wave.open`, or headerless `.pcm`)."""
    p = Path(audio_path)
    if p.suffix.lower() == ".pcm":
        return _RawPcm16Reader(p)
    return wave.open(str(p), "rb")


def _is_video_stream_fallback_error(stderr: str) -> bool:
    """Return True only when FFmpeg stderr clearly points to a video/null-output failure."""
    lower = (stderr or "").lower()
    if not lower:
        return False
    if any(marker in lower for marker in _NON_RETRYABLE_FFMPEG_ERRORS):
        return False
    return any(pattern in lower for pattern in _SEQUENTIAL_VIDEO_FALLBACK_PATTERNS)
def find_media_tool(name: str, paths: WorkspacePaths | None = None) -> Path:
    ws = paths or default_paths()
    env_key = "JAV_SUB_FFMPEG_EXE" if "ffmpeg" in name.lower() else "JAV_SUB_FFPROBE_EXE"
    override = os.getenv(env_key, "").strip()
    exe_names = (f"{name}.exe", name) if os.name == "nt" else (name,)

    candidates: list[Path] = []
    if override:
        candidates.append(Path(override).expanduser())
    for exe_name in exe_names:
        candidates.append(ws.bin_dir / exe_name)
    found = shutil.which(name)
    if found:
        candidates.append(Path(found))

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    raise AppError(
        "FFMPEG_MISSING",
        f"未找到 {name} 可执行文件，请确认程序目录 bin/ 完整或已将 FFmpeg 加入系统 PATH。",
    )


def run_cancellable_command(
    cmd: list[str],
    *,
    cancel_event: threading.Event | None = None,
    timeout_s: float | None = None,
    env: dict[str, str] | None = None,
    on_stdout_line: Callable[[str], None] | None = None,
    on_poll: Callable[[], None] | None = None,
) -> subprocess.CompletedProcess[str]:
    if cancel_event is not None and cancel_event.is_set():
        raise JobCancelledError("任务已取消")

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        **_no_window_kwargs(),
    )

    out_chunks: list[str] = []
    err_chunks: list[str] = []

    def _drain_stdout(stream: Any) -> None:
        if stream is None:
            return
        try:
            if on_stdout_line is not None:
                for line in stream:
                    try:
                        on_stdout_line(line)
                    except Exception:
                        pass
            else:
                out_chunks.append(stream.read())
        except Exception:
            pass

    def _drain(stream: Any, sink: list[str]) -> None:
        if stream is None:
            return
        try:
            sink.append(stream.read())
        except Exception:
            pass

    t_out = threading.Thread(target=_drain_stdout, args=(proc.stdout,), daemon=True)
    t_err = threading.Thread(target=_drain, args=(proc.stderr, err_chunks), daemon=True)
    t_out.start()
    t_err.start()

    deadline = (
        time.monotonic() + float(timeout_s)
        if timeout_s is not None and timeout_s > 0
        else None
    )
    try:
        while proc.poll() is None:
            if cancel_event is not None and cancel_event.is_set():
                terminate_process_tree(proc, timeout_s=4.0)
                raise JobCancelledError("任务已取消")
            if deadline is not None and time.monotonic() >= deadline:
                terminate_process_tree(proc, timeout_s=4.0)
                raise AppError(
                    "MEDIA_TIMEOUT",
                    f"媒体处理命令执行超时（>{timeout_s:.0f}s）：{Path(cmd[0]).name}",
                )
            if on_poll is not None:
                try:
                    on_poll()
                except Exception:
                    pass
            time.sleep(0.1)
    except BaseException:
        if proc.poll() is None:
            terminate_process_tree(proc, timeout_s=3.0)
        raise
    finally:
        t_out.join(timeout=2.0)
        t_err.join(timeout=2.0)

    return subprocess.CompletedProcess(
        args=cmd,
        returncode=proc.returncode or 0,
        stdout="".join(out_chunks),
        stderr="".join(err_chunks),
    )


def compute_media_fingerprint(video_path: Path) -> str:
    """Fast content hash combining file byte length and head/tail 4 MiB samples."""
    sample_bytes = 4 * 1024 * 1024
    path = Path(video_path).resolve()
    size = path.stat().st_size
    hasher = hashlib.blake2b(digest_size=16)
    hasher.update(f"size:{size}\n".encode("ascii"))
    with path.open("rb") as handle:
        if size <= sample_bytes * 2:
            while chunk := handle.read(1024 * 1024):
                hasher.update(chunk)
        else:
            hasher.update(handle.read(sample_bytes))
            handle.seek(size - sample_bytes)
            hasher.update(handle.read(sample_bytes))
    return hasher.hexdigest()


def _is_commentary_stream(stream: AudioStreamInfo) -> bool:
    if stream.is_comment:
        return True
    title_l = stream.title.lower()
    return any(kw in title_l for kw in _COMMENTARY_KEYWORDS)


def _title_contains_keyword(title_lower: str, kw: str) -> bool:
    if not kw:
        return False
    if kw.isascii():
        return re.search(rf"(?<![a-z0-9]){re.escape(kw)}(?![a-z0-9])", title_lower) is not None
    return kw in title_lower


def _is_japanese_stream(stream: AudioStreamInfo) -> bool:
    lang = stream.language.strip().lower()
    if lang in _JAPANESE_LANG_TAGS or lang.startswith("ja-"):
        return True
    title_l = stream.title.lower()
    return any(_title_contains_keyword(title_l, kw) for kw in _JAPANESE_TITLE_KEYWORDS)


def _stream_matches_language(stream: AudioStreamInfo, preferred_lang: str) -> bool:
    raw = str(preferred_lang or "").strip().lower()
    if not raw or raw == "auto":
        return False
    if is_default_japanese_source(raw):
        return _is_japanese_stream(stream)
    stream_lang = stream.language.strip().lower()
    title_l = stream.title.lower()
    for tags, title_kws in _AUDIO_LANG_ALIASES:
        if raw in tags or any(raw.startswith(f"{t}-") for t in tags if len(t) == 2):
            if stream_lang in tags or any(stream_lang.startswith(f"{t}-") for t in tags if len(t) == 2):
                return True
            return any(_title_contains_keyword(title_l, kw) for kw in title_kws)
    if stream_lang and (stream_lang == raw or stream_lang.startswith(f"{raw}-")):
        return True
    return _title_contains_keyword(title_l, raw)


def select_preferred_audio_stream(
    streams: list[AudioStreamInfo] | tuple[AudioStreamInfo, ...],
    *,
    preferred_lang: str = "",
) -> AudioStreamInfo | None:
    """Pick the best non-commentary audio track matching `preferred_lang` (defaulting to Japanese)."""
    if not streams:
        return None
    if len(streams) == 1:
        return streams[0]

    pref = str(preferred_lang or "").strip()
    if pref.lower() != "auto":
        effective_lang = pref or "ja"
        matched = [
            s
            for s in streams
            if _stream_matches_language(s, effective_lang) and not _is_commentary_stream(s)
        ]
        if matched:
            matched.sort(key=lambda s: (0 if s.is_default else 1, s.audio_ordinal))
            return matched[0]

    defaults = [s for s in streams if s.is_default and not _is_commentary_stream(s)]
    if defaults:
        return defaults[0]

    non_comment = [s for s in streams if not _is_commentary_stream(s)]
    if non_comment:
        return non_comment[0]

    return streams[0]


def probe_media_info(
    video_path: Path,
    *,
    paths: WorkspacePaths | None = None,
    timeout_s: float = 60.0,
    preferred_lang: str = "",
    cancel_event: threading.Event | None = None,
) -> MediaProbeInfo:
    """Probe media duration and audio stream metadata in a single ffprobe call."""
    ffprobe = find_media_tool("ffprobe", paths)
    res = run_cancellable_command(
        [
            str(ffprobe),
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_entries",
            "format=duration,format_name:stream=index,codec_type,codec_name,channels,duration:stream_disposition=default,comment,attached_pic:stream_tags=language,title",
            str(video_path),
        ],
        cancel_event=cancel_event,
        timeout_s=timeout_s,
    )
    if res.returncode != 0:
        detail = res.stderr.strip()[-240:]
        raise AppError("MEDIA_PROBE_FAILED", f"无法读取媒体时长或文件已损坏：{detail}")
    try:
        payload = json.loads(res.stdout or "{}")
    except ValueError as exc:
        raise AppError("MEDIA_PROBE_FAILED", f"ffprobe 返回了无效的媒体元数据：{res.stdout[:120]!r}") from exc

    fmt = payload.get("format") if isinstance(payload.get("format"), dict) else {}
    raw_dur = fmt.get("duration")
    format_name = str(fmt.get("format_name") or "").strip().lower()

    streams: list[AudioStreamInfo] = []
    has_video_stream = False
    audio_ord = 0
    for st in payload.get("streams") or []:
        if not isinstance(st, dict):
            continue
        ctype = st.get("codec_type")
        disp = st.get("disposition") if isinstance(st.get("disposition"), dict) else {}
        if ctype == "video":
            if not bool(disp.get("attached_pic")):
                has_video_stream = True
            continue
        if ctype != "audio":
            continue
        tags = st.get("tags") if isinstance(st.get("tags"), dict) else {}
        lang = str(tags.get("language") or tags.get("LANGUAGE") or "").strip().lower()
        title = str(tags.get("title") or tags.get("TITLE") or "").strip()
        stream_dur: float | None = None
        raw_stream_dur = st.get("duration")
        if raw_stream_dur is not None:
            try:
                parsed_dur = float(raw_stream_dur)
                if math.isfinite(parsed_dur) and parsed_dur > 0.0:
                    stream_dur = parsed_dur
            except (TypeError, ValueError):
                stream_dur = None
        streams.append(
            AudioStreamInfo(
                stream_index=int(st.get("index") or 0),
                audio_ordinal=audio_ord,
                language=lang,
                title=title,
                codec_name=str(st.get("codec_name") or ""),
                channels=int(st.get("channels") or 0),
                is_default=bool(disp.get("default")),
                is_comment=bool(disp.get("comment")),
                duration_s=stream_dur,
            )
        )
        audio_ord += 1

    stream_tuple = tuple(streams)
    selected = select_preferred_audio_stream(stream_tuple, preferred_lang=preferred_lang)

    duration: float | None = None
    if raw_dur is not None:
        try:
            parsed_fmt_dur = float(raw_dur)
            if math.isfinite(parsed_fmt_dur):
                duration = parsed_fmt_dur
        except (TypeError, ValueError):
            duration = None
    if (duration is None or duration <= 0.0) and selected is not None and selected.duration_s is not None:
        duration = selected.duration_s
    if duration is None:
        raise AppError("MEDIA_PROBE_FAILED", f"ffprobe 返回了无效的媒体时长：{raw_dur!r}")
    if duration <= 0.0:
        raise AppError("MEDIA_EMPTY", "媒体时长为 0 秒，无法提取音轨。")

    return MediaProbeInfo(
        duration_s=duration,
        audio_streams=stream_tuple,
        selected_audio=selected,
        format_name=format_name,
        has_video_stream=has_video_stream,
    )


def get_wav_duration(wav_path: Path) -> float:
    with open_pcm16_audio(wav_path) as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
    return float(frames) / float(rate) if rate > 0 else 0.0


def is_valid_16k_wav(wav_path: Path, *, max_bytes: int | None = None) -> bool:
    if not wav_path.is_file():
        return False
    try:
        file_size = wav_path.stat().st_size
        if wav_path.suffix.lower() == ".pcm":
            limit = max_bytes if max_bytes is not None else RAW_PCM_MAX_BYTES
            return file_size > 0 and (file_size % 2 == 0) and file_size < limit
        limit = max_bytes if max_bytes is not None else WAV_MAX_STANDARD_BYTES
        if file_size >= limit:
            return False
        with wave.open(str(wav_path), "rb") as wf:
            nframes = wf.getnframes()
            if not (
                wf.getnchannels() == 1
                and wf.getsampwidth() == 2
                and wf.getframerate() == 16000
                and nframes > 0
            ):
                return False
            wf.setpos(nframes - 1)
            return len(wf.readframes(1)) == 2
    except (OSError, wave.Error, RuntimeError, EOFError):
        return False


def _build_extract_audio_cmd(
    ffmpeg: Path,
    video_path: Path,
    partial: Path,
    *,
    filters: list[str],
    audio_stream_ordinal: int | None,
    sequential_video_read: bool,
    raw_pcm: bool = False,
    fs_limit: int = WAV_MAX_STANDARD_BYTES,
) -> list[str]:
    cmd = [
        str(ffmpeg),
        "-hide_banner",
        "-nostdin",
        "-y",
        "-loglevel",
        "warning",
        "-progress",
        "pipe:1",
        "-nostats",
        "-i",
        str(video_path),
    ]
    if audio_stream_ordinal is not None:
        cmd.extend(["-map", f"0:a:{int(audio_stream_ordinal)}"])
    cmd.extend(
        [
            "-vn",
            "-sn",
            "-dn",
            "-af",
            ",".join(filters),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
        ]
    )
    if raw_pcm:
        cmd.extend(["-f", "s16le"])
    cmd.extend(["-fs", str(fs_limit), str(partial)])
    if sequential_video_read:
        cmd.extend(["-map", "0:V:0", "-c:v", "copy", "-f", "null", "-"])
    return cmd


def extract_audio_16k_wav(
    video_path: Path,
    output_wav: Path,
    *,
    paths: WorkspacePaths | None = None,
    dynaudnorm: bool = True,
    loudnorm: bool = False,
    audio_stream_ordinal: int | None = None,
    sequential_video_read: bool = False,
    duration_s: float | None = None,
    audio_duration_s: float | None = None,
    on_progress: Callable[[float], None] | None = None,
    on_warning: Callable[[str], None] | None = None,
    stall_warn_s: float = 180.0,
    cancel_event: threading.Event | None = None,
    out_stats: dict[str, Any] | None = None,
) -> Path:
    """Extract 16 kHz mono PCM16 WAV via `.partial.wav` and publish atomically."""
    target = Path(output_wav).resolve()
    raw_pcm = target.suffix.lower() == ".pcm"
    fs_limit = _compute_audio_fs_limit(
        raw_pcm=raw_pcm,
        duration_s=duration_s,
        audio_duration_s=audio_duration_s,
    )

    def _emit_warn(msg: str) -> None:
        logger.warning("%s", msg)
        if on_warning is not None:
            on_warning(msg)

    def _warn_if_audio_short(wav_file: Path, stderr_text: str = "") -> None:
        if (
            audio_duration_s is None
            or not math.isfinite(audio_duration_s)
            or audio_duration_s < 10.0
        ):
            return
        wav_dur = get_wav_duration(wav_file)
        gap_s = audio_duration_s - wav_dur
        if wav_dur > 0.0 and wav_dur < audio_duration_s * 0.90 and gap_s >= 5.0:
            stderr_tail = stderr_text.strip()[-320:]
            stderr_note = f"；FFmpeg 告警：{stderr_tail}" if stderr_tail else ""
            _emit_warn(
                f"实际提取音频时长（{wav_dur:.1f}s）明显短于所选音轨声明时长（{audio_duration_s:.1f}s，"
                f"缺少 {gap_s:.1f}s），源视频可能不完整或存在损坏，将继续使用已提取音频生成字幕{stderr_note}"
            )

    if is_valid_16k_wav(target, max_bytes=fs_limit):
        _warn_if_audio_short(target)
        if out_stats is not None:
            out_stats["from_cache"] = True
            out_stats["extract_elapsed_s"] = 0.0
        if on_progress is not None:
            on_progress(1.0)
        return target

    ffmpeg = find_media_tool("ffmpeg", paths)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f".{target.stem}.partial{target.suffix}")
    partial.unlink(missing_ok=True)
    min_free = compute_foreground_audio_min_free_bytes(
        raw_pcm=raw_pcm,
        duration_s=duration_s,
        audio_duration_s=audio_duration_s,
    )
    if min_free is not None:
        safe_free = _check_audio_extract_disk_space(target.parent, min_free, raw_pcm=raw_pcm)
        if raw_pcm and safe_free is not None:
            fs_limit = min(fs_limit, safe_free)

    filters: list[str] = ["aresample=async=1:first_pts=0"]
    if dynaudnorm:
        filters.append("dynaudnorm=f=150:g=15")
    elif loudnorm:
        filters.append("loudnorm=I=-16:TP=-1.5:LRA=11")

    dur_us = float(duration_s) * 1_000_000.0 if duration_s is not None and duration_s > 0 else 0.0
    progress_lock = threading.Lock()
    state = {
        "max_out_time_us": 0,
        "attempt_out_time_us": 0,
        "last_advance_t": time.monotonic(),
        "last_reported_pct": 0.0,
        "last_reported_t": time.monotonic(),
        "stall_warned": False,
    }

    def _on_stdout_line(raw_line: str) -> None:
        line = raw_line.strip()
        if not line.startswith("out_time_us="):
            return
        val_s = line.split("=", 1)[1].strip()
        if val_s.lstrip("-").isdigit():
            us = max(0, int(val_s))
            with progress_lock:
                if us > state["attempt_out_time_us"]:
                    state["attempt_out_time_us"] = us
                    state["last_advance_t"] = time.monotonic()
                if us > state["max_out_time_us"]:
                    state["max_out_time_us"] = us

    def _on_poll() -> None:
        now = time.monotonic()
        with progress_lock:
            cur_us = int(state["max_out_time_us"])
            adv_t = float(state["last_advance_t"])
            last_pct = float(state["last_reported_pct"])
            last_t = float(state["last_reported_t"])
            already_warned = bool(state["stall_warned"])

        if on_progress is not None and dur_us > 0.0:
            pct = min(0.99, cur_us / dur_us)
            if pct > last_pct and (pct - last_pct >= 0.05 or now - last_t >= 2.0):
                with progress_lock:
                    state["last_reported_pct"] = pct
                    state["last_reported_t"] = now
                on_progress(pct)

        if stall_warn_s > 0.0 and not already_warned and (now - adv_t) >= stall_warn_s:
            with progress_lock:
                state["stall_warned"] = True
            _emit_warn(
                f"音频提取已连续 {int(now - adv_t)} 秒未检测到进度推进，仍在等待读取完成（大文件或慢速存储可能需要较长时间）。"
            )

    def _run_attempt(use_sequential: bool) -> subprocess.CompletedProcess[str]:
        partial.unlink(missing_ok=True)
        with progress_lock:
            state["attempt_out_time_us"] = 0
            state["last_advance_t"] = time.monotonic()
            state["stall_warned"] = False
        cmd = _build_extract_audio_cmd(
            ffmpeg,
            video_path,
            partial,
            filters=filters,
            audio_stream_ordinal=audio_stream_ordinal,
            sequential_video_read=use_sequential,
            raw_pcm=raw_pcm,
            fs_limit=fs_limit,
        )
        return run_cancellable_command(
            cmd,
            cancel_event=cancel_event,
            on_stdout_line=_on_stdout_line,
            on_poll=_on_poll,
        )

    extract_started_t = time.monotonic()
    try:
        res = _run_attempt(sequential_video_read)
        if res.returncode != 0 and sequential_video_read and _is_video_stream_fallback_error(res.stderr):
            _emit_warn("顺序读取视频轨时遇到流兼容异常，自动回退常规音频提取模式重试。")
            res = _run_attempt(False)

        if res.returncode != 0:
            detail = res.stderr.strip()[-280:]
            raise AppError("AUDIO_EXTRACT_FAILED", f"FFmpeg 提取音轨失败：{detail}")

        partial_size = partial.stat().st_size if partial.is_file() else 0
        expected_pcm = _effective_pcm_estimate_bytes(duration_s, audio_duration_s)
        if partial_size >= fs_limit:
            stderr_tail = res.stderr.strip()[-800:] or "(empty)"
            dur_desc = f"{duration_s:.2f}s" if duration_s is not None else "unknown"
            exp_desc = f"{expected_pcm} bytes" if expected_pcm is not None else "unknown"
            limit_label = "安全体积" if raw_pcm else "4 GiB WAV "
            _emit_warn(
                f"提取音频超过 {limit_label}上限：source_duration={dur_desc}, "
                f"actual_wav={partial_size} bytes, theoretical_pcm={exp_desc}, "
                f"fs_limit={fs_limit} bytes, ffmpeg_stderr={stderr_tail}"
            )
            if raw_pcm:
                raise AppError(
                    "AUDIO_EXTRACT_FAILED",
                    f"提取出的原始音频超过安全体积上限（实际 {partial_size / (1024**3):.2f} GiB / "
                    f"上限 {fs_limit / (1024**3):.2f} GiB），可能由源视频时间戳异常或超长时长导致。",
                )
            raise AppError(
                "AUDIO_EXTRACT_FAILED",
                f"提取出的音频超过 4 GiB 标准 WAV 上限（实际 {partial_size / (1024**3):.2f} GiB），"
                "可能由源视频超长时长或起始时间戳/PTS 异常导致。",
            )

        if not is_valid_16k_wav(partial, max_bytes=fs_limit):
            stderr_tail = res.stderr.strip()[-400:] or "(empty)"
            logger.warning(
                "Extracted audio failed integrity validation: size=%d bytes, source_duration=%r, stderr=%s",
                partial_size,
                duration_s,
                stderr_tail,
            )
            raise AppError("AUDIO_EXTRACT_FAILED", "提取出的音频为空、不完整或该视频不包含有效音轨。")

        replace_atomically(partial, target)
        extract_elapsed = max(0.0, time.monotonic() - extract_started_t)
        if out_stats is not None:
            out_stats["from_cache"] = False
            out_stats["extract_elapsed_s"] = extract_elapsed
        _warn_if_audio_short(target, res.stderr)
        if on_progress is not None:
            on_progress(1.0)
        return target
    except BaseException:
        partial.unlink(missing_ok=True)
        raise


def load_wav_16k_float32(
    wav_path: Path | str,
    *,
    start_frame: int | None = None,
    end_frame: int | None = None,
) -> np.ndarray:
    """Load a PCM WAV or headerless 16 kHz `.pcm` file (or frame slice) into a 1-D 16 kHz float32 array in [-1, 1]."""
    with open_pcm16_audio(wav_path) as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        rate = wf.getframerate()
        nframes = wf.getnframes()
        if start_frame is not None or end_frame is not None:
            s = max(0, min(nframes, int(start_frame or 0)))
            e = nframes if end_frame is None else max(s, min(nframes, int(end_frame)))
            wf.setpos(s)
            raw = wf.readframes(e - s) if e > s else b""
        else:
            raw = wf.readframes(nframes)

    if not raw or channels <= 0 or rate <= 0:
        return np.zeros(0, dtype=np.float32)

    if sampwidth > 1 and (len(raw) % sampwidth) != 0:
        raise AppError(
            "AUDIO_CORRUPT",
            f"音频数据字节长度异常（{len(raw)} 字节，非 {sampwidth} 字节采样对齐）。",
        )

    if sampwidth == 2:
        arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sampwidth == 1:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 4:
        arr = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    elif sampwidth == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        padded = np.zeros((b.shape[0], 4), dtype=np.uint8)
        padded[:, 1:4] = b
        arr = padded.view("<i4").reshape(-1).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth}")

    if channels > 1:
        frame_count = arr.size // channels
        arr = arr[: frame_count * channels].reshape(frame_count, channels).mean(axis=1, dtype=np.float32)

    if rate != 16000 and arr.size > 1:
        n_out = max(1, int(round(arr.size * 16000.0 / float(rate))))
        x_old = np.arange(arr.size, dtype=np.float64)
        x_new = np.linspace(0.0, float(arr.size - 1), n_out, dtype=np.float64)
        arr = np.interp(x_new, x_old, arr).astype(np.float32)

    return np.ascontiguousarray(arr, dtype=np.float32)
