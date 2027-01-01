"""ASR chunk orchestration helpers: cache hydration, GPU binding, seam repair, and degraded-range accounting."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable

from asr.cache import AsrChunkCache
from asr.chunking import AudioChunkSpec, plan_seam_window_spec, slice_seam_window_wav
from asr.quality import contains_kana
from asr.recovery import (
    ChunkResult,
    has_boundary_speech,
    reconcile_seam_segments,
)
from core.errors import AppError
from core.gpu import GpuTarget
from core.settings import ConfigSnapshot

logger = logging.getLogger(__name__)

SEAM_HALF_WINDOW_S = 8.0
_DEGRADED_EMPTY_MAX_RATIO = 0.05
_DEGRADED_EMPTY_MAX_SECONDS = 300.0
_DEGRADED_TOLERANCE_LIMITS: dict[str, tuple[float, float]] = {
    "strict": (0.0, 0.0),
    "auto": (_DEGRADED_EMPTY_MAX_RATIO, _DEGRADED_EMPTY_MAX_SECONDS),
    "relaxed": (0.20, 360.0),
}


def resolve_degraded_tolerance(snapshot: ConfigSnapshot) -> tuple[str, float, float]:
    raw = getattr(snapshot, "asr_degraded_tolerance", None)
    if not isinstance(raw, str):
        raw = str(snapshot.get("ASR_DEGRADED_TOLERANCE", "auto") or "auto").strip().lower()
    mode = raw if raw in _DEGRADED_TOLERANCE_LIMITS else "auto"
    ratio, max_s = _DEGRADED_TOLERANCE_LIMITS[mode]
    return (mode, ratio, max_s)


def format_hms(seconds: float) -> str:
    total = max(0, int(round(float(seconds))))
    hours, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    return f"{hours:02d}:{mins:02d}:{secs:02d}"


def hydrate_cached_chunks(
    chunks: list[AudioChunkSpec],
    cache: AsrChunkCache,
    sig: str,
    *,
    source_lang: str,
    has_custom_prompt: bool,
) -> tuple[dict[int, list[dict[str, Any]]], list[AudioChunkSpec]]:
    """Split chunks into cache hits and uncached misses using language-aware cache validation."""
    by_index: dict[int, list[dict[str, Any]]] = {}
    uncached: list[AudioChunkSpec] = []
    if not sig:
        return (by_index, list(chunks))
    for ch in chunks:
        cached = cache.get(
            sig,
            ch.pcm_sha256,
            source_lang=source_lang,
            has_custom_prompt=has_custom_prompt,
        )
        if cached is not None:
            by_index[ch.index] = cached
        else:
            uncached.append(ch)
    return (by_index, uncached)


def chunks_to_global_map(
    chunks: list[AudioChunkSpec],
    by_index: dict[int, list[dict[str, Any]]],
) -> dict[int, list[dict[str, Any]]]:
    """Convert chunk-local segment timestamps to clamped global audio coordinates."""
    out_map: dict[int, list[dict[str, Any]]] = {}
    for ch in chunks:
        offset = ch.start_s
        items: list[dict[str, Any]] = []
        for seg in by_index.get(ch.index, ()):
            text = str(seg.get("text") or "").strip()
            if not text:
                continue
            s = round(max(ch.start_s, min(ch.end_s, offset + float(seg.get("start", 0.0)))), 4)
            e = round(max(s, min(ch.end_s, offset + float(seg.get("end", 0.0)))), 4)
            items.append(
                {
                    "start": s,
                    "end": e,
                    "speaker": str(seg.get("speaker") or ""),
                    "text": text,
                }
            )
        items.sort(key=lambda item: (item["start"], item["end"]))
        out_map[ch.index] = items
    return out_map


def prepare_suspect_seams(
    chunks: list[AudioChunkSpec],
    global_map: dict[int, list[dict[str, Any]]],
    cache: AsrChunkCache,
    sig: str,
    *,
    source_lang: str,
    has_custom_prompt: bool,
) -> list[dict[str, Any]]:
    """Identify valley/hard chunk boundaries with speech near the cut and load any cached seam decodes."""
    prepared: list[dict[str, Any]] = []
    for pos in range(len(chunks) - 1):
        left = chunks[pos]
        right = chunks[pos + 1]
        if left.cut_kind not in ("valley", "hard"):
            continue
        if abs(right.start_s - left.end_s) > 0.05:
            continue
        cut_s = left.end_s
        if not has_boundary_speech(
            global_map.get(left.index, ()),
            global_map.get(right.index, ()),
            cut_s=cut_s,
        ):
            continue
        seam_wav = left.wav_path.parent / f"seam_{left.index:04d}.wav"
        seam_spec = plan_seam_window_spec(
            left,
            right,
            seam_wav,
            left_tail_s=SEAM_HALF_WINDOW_S,
            right_head_s=SEAM_HALF_WINDOW_S,
            slice_fn=slice_seam_window_wav,
        )
        if seam_spec is None:
            continue
        actual_l = float(seam_spec["actual_left_s"])
        actual_r = float(seam_spec["actual_right_s"])
        seam_sha = str(seam_spec["pcm_sha256"])
        win_start = round(cut_s - actual_l, 4)
        win_end = round(cut_s + actual_r, 4)
        prepared.append(
            {
                "left": left,
                "right": right,
                "cut_s": cut_s,
                "wav_path": seam_spec["wav_path"],
                "start_frame": seam_spec["start_frame"],
                "end_frame": seam_spec["end_frame"],
                "ephemeral_wav": bool(seam_spec["ephemeral_wav"]),
                "duration_s": actual_l + actual_r,
                "win_start": win_start,
                "win_end": win_end,
                "pcm_sha256": seam_sha,
                "cached_segs": cache.get(
                    sig,
                    seam_sha,
                    source_lang=source_lang,
                    has_custom_prompt=has_custom_prompt,
                ),
            }
        )
    return prepared


def apply_seam_repairs(
    global_map: dict[int, list[dict[str, Any]]],
    seams: list[dict[str, Any]],
) -> None:
    """Reconcile any cached/freshly-decoded seam bridges back into adjacent chunk segment lists."""
    for item in seams:
        raw_seam = item.get("cached_segs")
        if not raw_seam:
            continue
        win_start = float(item["win_start"])
        win_end = float(item["win_end"])
        seam_global: list[dict[str, Any]] = []
        for seg in raw_seam:
            text = str(seg.get("text") or "").strip()
            if not text:
                continue
            s = round(max(win_start, min(win_end, win_start + float(seg.get("start", 0.0)))), 4)
            e = round(max(s, min(win_end, win_start + float(seg.get("end", 0.0)))), 4)
            seam_global.append(
                {
                    "start": s,
                    "end": e,
                    "speaker": str(seg.get("speaker") or ""),
                    "text": text,
                }
            )
        left_idx = item["left"].index
        right_idx = item["right"].index
        new_l, new_r, replaced = reconcile_seam_segments(
            global_map.get(left_idx, []),
            global_map.get(right_idx, []),
            seam_global,
            cut_s=float(item["cut_s"]),
            window_start_s=win_start,
            window_end_s=win_end,
        )
        if replaced:
            global_map[left_idx] = new_l
            global_map[right_idx] = new_r
            logger.info(
                "Repaired sliced utterance across seam %s->%s at %.2fs",
                left_idx,
                right_idx,
                float(item["cut_s"]),
            )


def cleanup_seam_wavs(seams: list[dict[str, Any]]) -> None:
    for item in seams:
        if not item.get("ephemeral_wav", True):
            continue
        try:
            Path(item["wav_path"]).unlink(missing_ok=True)
        except OSError:
            pass


def resolve_gpu_binding(
    dev: Any,
    *,
    gpu_index: int,
    gpu_target: GpuTarget | None,
) -> tuple[str, int, str, str, int]:
    """Compute `(backend, device_index, runtime_name, expected_vk_name, expected_vk_vram)` for worker spawn."""
    b_name = str(getattr(dev, "backend", "") or "").strip().lower()
    idx_val = (
        int(dev.index)
        if dev is not None
        else (int(gpu_target.device_index) if gpu_target is not None else int(gpu_index))
    )
    shifted = (
        dev is not None
        and gpu_target is not None
        and int(dev.index) != int(gpu_target.device_index)
    )
    if b_name == "cuda":
        rt_name = str(getattr(dev, "runtime_name", "") or "").strip() or f"CUDA{idx_val}"
    else:
        rt_name = str(getattr(dev, "runtime_name", "") or "").strip() or (
            ""
            if shifted
            else (str(gpu_target.runtime_name).strip() if gpu_target is not None else "")
        )
    vk_name = (
        (str(gpu_target.name).strip() if gpu_target is not None else "")
        or str(getattr(dev, "name", "") or "").strip()
        if b_name == "vulkan"
        else ""
    )
    vk_vram = (
        (int(gpu_target.total_mb) if gpu_target is not None else 0)
        or int(getattr(dev, "total_mb", 0) or 0)
        if b_name == "vulkan"
        else 0
    )
    return (b_name, idx_val, rt_name, vk_name, vk_vram)


def flatten_global_segments(
    chunks: list[AudioChunkSpec],
    global_by_index: dict[int, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    for ch in chunks:
        for seg in global_by_index.get(ch.index, ()):
            text = str(seg.get("text") or "").strip()
            if not text:
                continue
            merged.append(
                {
                    "start": round(float(seg["start"]), 4),
                    "end": round(float(seg["end"]), 4),
                    "speaker": str(seg.get("speaker") or ""),
                    "text": text,
                }
            )
    merged.sort(key=lambda item: (item["start"], item["end"]))
    return merged


class ChunkDegradedTracker:
    """Tracks chunk completion, degraded-empty tolerance budgets, user status/warnings, and cache writes."""

    def __init__(
        self,
        *,
        chunks: list[AudioChunkSpec],
        by_index: dict[int, list[dict[str, Any]]],
        cache: AsrChunkCache,
        sig: str,
        snapshot: ConfigSnapshot,
        source_lang: str,
        has_custom_prompt: bool,
        get_diag_context: Callable[[], tuple[str, int, int]],
        on_stage: Callable[[str, int, int], None] | None = None,
        on_status: Callable[[str], None] | None = None,
        on_warning: Callable[[str], None] | None = None,
    ) -> None:
        self.total = len(chunks)
        self.done_count = len(by_index)
        self.by_index = by_index
        self.cache = cache
        self.sig = sig
        self.source_lang = source_lang
        self.has_custom_prompt = has_custom_prompt
        self._get_diag_context = get_diag_context
        self._on_stage = on_stage
        self._on_status = on_status
        self._on_warning = on_warning

        total_audio_duration_s = sum(max(0.0, float(c.duration_s)) for c in chunks)
        self.tol_mode, tol_ratio, tol_max_s = resolve_degraded_tolerance(snapshot)
        self.max_allowed_empty_s = min(tol_max_s, total_audio_duration_s * tol_ratio)
        self.global_degraded_ranges: list[dict[str, Any]] = []
        self.degraded_empty_duration_s = 0.0

    def _emit_warning(self, msg: str) -> None:
        logger.warning("%s", msg)
        if self._on_warning is not None:
            self._on_warning(msg)

    def handle_result(self, ch: AudioChunkSpec, result: ChunkResult) -> None:
        segs = result.segments
        loop_flag = result.loop_detected
        chunk_degraded_global: list[dict[str, Any]] = []
        for rng in result.degraded_ranges:
            if not isinstance(rng, dict):
                continue
            rs = round(
                max(ch.start_s, min(ch.end_s, ch.start_s + float(rng.get("start", 0.0)))),
                4,
            )
            re_ = round(
                max(rs, min(ch.end_s, ch.start_s + float(rng.get("end", ch.duration_s)))),
                4,
            )
            if re_ <= rs:
                continue
            reason = str(rng.get("reason") or ("loop_detected" if loop_flag else "truncated_at_cap"))
            if reason not in ("loop_detected", "truncated_at_cap"):
                reason = "loop_detected" if loop_flag else "truncated_at_cap"
            chunk_degraded_global.append(
                {
                    "start": rs,
                    "end": re_,
                    "reason": reason,
                    "empty": bool(rng.get("empty", len(segs) == 0)),
                }
            )

        chunk_empty_ranges = [r for r in chunk_degraded_global if r["empty"]]
        chunk_empty_dur = sum(max(0.0, float(r["end"]) - float(r["start"])) for r in chunk_empty_ranges)
        self.degraded_empty_duration_s += chunk_empty_dur
        self.global_degraded_ranges.extend(chunk_degraded_global)

        if chunk_empty_ranges and self.degraded_empty_duration_s > self.max_allowed_empty_s + 1e-6:
            span_desc = "、".join(f"{format_hms(r['start'])}–{format_hms(r['end'])}" for r in chunk_empty_ranges)
            relaxed_hint = (
                "若确认该区间主要为非对白内容，可将 ASR_DEGRADED_TOLERANCE 设为 relaxed 后重试。"
                if self.tol_mode != "relaxed"
                else "请检查音频或重试。"
            )
            raise AppError(
                "ASR_CHUNK_FAILED",
                f"语音识别在 {span_desc} 持续截断或重复循环且未产出有效字幕，"
                f"累计异常空段 {self.degraded_empty_duration_s:.1f}s 已超过当前容错上限"
                f"（{self.max_allowed_empty_s:.0f}s，模式：{self.tol_mode}）。该异常分块未写入缓存，{relaxed_hint}",
            )

        worker_backend, loaded_parallel, loaded_ctx = self._get_diag_context()
        init_tok = result.initial_generated_tokens
        gen_tok = result.generated_tokens
        tok_note = f"{init_tok}->{gen_tok}" if init_tok is not None else f"{gen_tok}"
        diag_tail = f"{worker_backend or 'auto'} / {loaded_parallel}路 / ctx={loaded_ctx} / tokens={tok_note}"

        if (
            result.serial_drift_rechecked
            and segs
            and not chunk_degraded_global
            and not result.allow_cache
            and not contains_kana(segs)
        ):
            self._emit_warning(
                f"语音识别分块 #{ch.index + 1} 跨语言复核结果仍需确认，已保留字幕但未写入缓存（{diag_tail}）。"
            )
        elif result.serial_drift_rechecked and not result.bisected and segs and not chunk_degraded_global:
            logger.warning(
                "ASR chunk %s (%.1fs) hit cross-script drift and was recovered via single-slot recheck "
                "(backend=%s, parallel=%d, n_ctx=%d, initial_tokens=%s, gen_tokens=%s, segments=%d).",
                ch.index,
                ch.duration_s,
                worker_backend or "auto",
                loaded_parallel,
                loaded_ctx,
                init_tok,
                gen_tok,
                len(segs),
            )
            if self._on_status is not None:
                self._on_status(
                    f"语音识别分块 #{ch.index + 1}（{ch.duration_s:.1f}s）检测到跨语言漂移，已单路复核恢复 {len(segs)} 段（{diag_tail}）"
                )
        elif result.serial_empty_rechecked and segs and not chunk_degraded_global:
            logger.warning(
                "ASR chunk %s (%.1fs) returned empty in concurrent batch and was recovered via serial recheck "
                "(backend=%s, parallel=%d, n_ctx=%d, initial_tokens=%s, gen_tokens=%s, segments=%d).",
                ch.index,
                ch.duration_s,
                worker_backend or "auto",
                loaded_parallel,
                loaded_ctx,
                init_tok,
                gen_tok,
                len(segs),
            )
            if self._on_status is not None:
                self._on_status(
                    f"语音识别分块 #{ch.index + 1}（{ch.duration_s:.1f}s）并发空输出已单路复核救回 {len(segs)} 段（{diag_tail}）"
                )
        elif result.bisected and segs and not chunk_degraded_global:
            logger.warning(
                "ASR chunk %s (%.1fs) hit loop/cap and was recovered via automatic sub-chunk bisection "
                "(backend=%s, parallel=%d, n_ctx=%d, initial_tokens=%s, gen_tokens=%s, segments=%d).",
                ch.index,
                ch.duration_s,
                worker_backend or "auto",
                loaded_parallel,
                loaded_ctx,
                init_tok,
                gen_tok,
                len(segs),
            )
            if self._on_status is not None:
                self._on_status(
                    f"语音识别分块 #{ch.index + 1}（{ch.duration_s:.1f}s）已通过自动二分恢复 {len(segs)} 段（{diag_tail}）"
                )

        if chunk_empty_ranges:
            span_desc = "、".join(f"{format_hms(r['start'])}–{format_hms(r['end'])}" for r in chunk_empty_ranges)
            self._emit_warning(
                f"语音识别存在未恢复区间：{span_desc} 经细分与重试后仍未能正常解码，"
                f"已跳过该区间并继续处理（未写入缓存，{diag_tail}），其余字幕正常保留，建议检查对应时间段。"
            )
        elif chunk_degraded_global:
            span_desc = "、".join(
                f"{format_hms(r['start'])}–{format_hms(r['end'])}" for r in chunk_degraded_global
            )
            self._emit_warning(
                f"语音识别区间 {span_desc} 存在局部截断或循环，已保留有效片段（未写入缓存，{diag_tail}），建议复核该段字幕。"
            )

        self.by_index[ch.index] = segs
        if not result.allow_cache:
            logger.warning(
                "ASR chunk %s (%.1fs) not eligible for reuse; skipping cache write "
                "(backend=%s, parallel=%d, n_ctx=%d, gen_tokens=%s, segments=%d).",
                ch.index,
                ch.duration_s,
                worker_backend or "auto",
                loaded_parallel,
                loaded_ctx,
                gen_tok,
                len(segs),
            )
        else:
            self.cache.put(
                self.sig,
                ch.pcm_sha256,
                segs,
                source_lang=self.source_lang,
                has_custom_prompt=self.has_custom_prompt,
            )

        self.done_count += 1
        if self._on_stage is not None:
            self._on_stage("asr_transcribing", self.done_count, self.total)
