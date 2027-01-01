"""ASR chunk recovery: cross-script single-slot re-check, low-energy bisection, leaf retry, and seam reconciliation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from asr.moss_spec import (
    DEFAULT_MOSS_DECODE_TOKENS_PER_SECOND,
    compute_moss_max_new_tokens,
    has_moss_structural_markers,
    normalize_japanese_text,
    parse_moss_transcript,
)
from asr.quality import (
    AsrIssue,
    contains_kana,
    inspect_decode_quality,
    is_high_confidence_non_speech_loop,
    strip_leaf_hallucination,
)

_SEAM_PROXIMITY_S = 1.0
_SEAM_OUTER_MARGIN_S = 0.6

_BISECT_MIN_DURATION_S = 20.0
_BISECT_MAX_DEPTH = 3
_BISECT_SAMPLE_RATE = 16000
_LEAF_RETRY_MIN_REPETITION_PENALTY = 1.25
_LEAF_RETRY_MIN_RECENT_REPEAT_PENALTY = 1.00


def has_boundary_speech(
    left_global_segs: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    right_global_segs: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    *,
    cut_s: float,
    proximity_s: float = _SEAM_PROXIMITY_S,
) -> bool:
    """Return True if either side has speech within `proximity_s` of `cut_s`."""
    if any(float(seg.get("end", 0.0)) >= cut_s - proximity_s for seg in left_global_segs):
        return True
    if any(float(seg.get("start", 0.0)) <= cut_s + proximity_s for seg in right_global_segs):
        return True
    return False


def reconcile_seam_segments(
    left_segs: list[dict[str, Any]],
    right_segs: list[dict[str, Any]],
    seam_segs: list[dict[str, Any]],
    *,
    cut_s: float,
    window_start_s: float,
    window_end_s: float,
    margin_s: float = _SEAM_OUTER_MARGIN_S,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], bool]:
    """Conservatively replace a sliced boundary utterance with a cross-seam short-window decode."""
    straddling = [
        seg
        for seg in seam_segs
        if str(seg.get("text") or "").strip()
        and float(seg["start"]) < cut_s - 0.05
        and float(seg["end"]) > cut_s + 0.05
        and float(seg["start"]) >= window_start_s + margin_s
        and float(seg["end"]) <= window_end_s - margin_s
    ]
    if len(straddling) != 1:
        return (left_segs, right_segs, False)

    bridge = {
        "start": round(float(straddling[0]["start"]), 4),
        "end": round(float(straddling[0]["end"]), 4),
        "speaker": str(straddling[0].get("speaker") or ""),
        "text": str(straddling[0]["text"]).strip(),
    }
    b_start = bridge["start"]
    b_end = bridge["end"]

    def _overlaps_bridge(seg: dict[str, Any], side: str) -> bool:
        s = float(seg["start"])
        e = float(seg["end"])
        dur = max(0.05, e - s)
        ov = min(e, b_end + 0.25) - max(s, b_start - 0.25)
        if ov <= 0.0:
            return False
        if (ov / dur) >= 0.5:
            return True
        if side == "left" and e >= cut_s - 0.35 and s >= b_start - 0.5:
            return True
        if side == "right" and s <= cut_s + 0.35 and e <= b_end + 0.5:
            return True
        return False

    rep_left = [idx for idx, seg in enumerate(left_segs) if _overlaps_bridge(seg, "left")]
    rep_right = [idx for idx, seg in enumerate(right_segs) if _overlaps_bridge(seg, "right")]

    if (len(rep_left) + len(rep_right)) == 0 or len(rep_left) > 1 or len(rep_right) > 1:
        return (left_segs, right_segs, False)
    if rep_left and rep_left[0] != len(left_segs) - 1:
        return (left_segs, right_segs, False)
    if rep_right and rep_right[0] != 0:
        return (left_segs, right_segs, False)
    for idx in rep_left:
        if float(left_segs[idx]["start"]) < b_start - 1.0:
            return (left_segs, right_segs, False)
    for idx in rep_right:
        if float(right_segs[idx]["end"]) > b_end + 1.0:
            return (left_segs, right_segs, False)

    hugs_cut = any(float(left_segs[idx]["end"]) >= cut_s - 0.50 for idx in rep_left) or any(
        float(right_segs[idx]["start"]) <= cut_s + 0.50 for idx in rep_right
    )
    if not hugs_cut:
        return (left_segs, right_segs, False)

    new_left = [dict(seg) for idx, seg in enumerate(left_segs) if idx not in rep_left]
    new_right = [dict(seg) for idx, seg in enumerate(right_segs) if idx not in rep_right]
    new_left.append(bridge)
    new_left.sort(key=lambda item: (item["start"], item["end"]))
    return (new_left, new_right, True)


def pick_low_energy_split_index(audio: Any, *, sr: int = _BISECT_SAMPLE_RATE) -> int:
    """Pick the quietest 200 ms window center inside the middle [35%, 65%] span."""
    import numpy as np

    arr = np.asarray(audio, dtype=np.float32)
    n = int(arr.shape[0])
    lo = int(n * 0.35)
    hi = int(n * 0.65)
    win = max(1, int(sr * 0.2))
    if hi - lo <= win:
        return n // 2
    sub = arr[lo:hi]
    sq = np.empty(sub.shape[0] + 1, dtype=np.float64)
    sq[0] = 0.0
    np.cumsum(sub.astype(np.float64) ** 2, out=sq[1:])
    energies = sq[win:] - sq[:-win]
    best_rel = int(np.argmin(energies))
    return lo + best_rel + (win // 2)


@dataclass(frozen=True, kw_only=True)
class ChunkResult:
    """One completed decode. Issue history survives successful recovery, final flags do not."""

    raw_text: str
    segments: list[dict[str, Any]]
    generated_tokens: int
    loop_detected: bool = False
    truncated_at_cap: bool = False
    degraded_ranges: list[dict[str, Any]] = field(default_factory=list)
    issue_kinds: tuple[str, ...] = ()
    bisected: bool = False
    used_enhanced_retry: bool = False
    serial_drift_rechecked: bool = False
    serial_empty_rechecked: bool = False
    initial_generated_tokens: int | None = None
    cache_blocked: bool = False  # Explicit veto inherited from a child or the worker.

    @property
    def allow_cache(self) -> bool:
        if (
            self.cache_blocked
            or self.loop_detected
            or self.truncated_at_cap
            or self.degraded_ranges
            or self.used_enhanced_retry
        ):
            return False
        if self.bisected and not self.segments:
            return False
        # After drift, a pure-Han result is ambiguous. Keep it for this job only.
        if self.serial_drift_rechecked or "script_drift" in self.issue_kinds:
            return contains_kana(self.segments)
        return True

    def to_payload(self) -> dict[str, Any]:
        """Shared JSON body for single responses and batch chunk_done events."""
        body: dict[str, Any] = {
            "raw_text": self.raw_text,
            "segments": self.segments,
            "generated_tokens": self.generated_tokens,
            "loop_detected": self.loop_detected,
            "truncated_at_cap": self.truncated_at_cap,
            "degraded_ranges": self.degraded_ranges,
            "bisected": self.bisected,
            "used_enhanced_retry": self.used_enhanced_retry,
            "allow_cache": self.allow_cache,
        }
        if self.issue_kinds:
            body["issue_kinds"] = list(self.issue_kinds)
        if self.serial_drift_rechecked:
            body["serial_drift_rechecked"] = True
        if self.serial_empty_rechecked:
            body["serial_empty_rechecked"] = True
        if self.initial_generated_tokens is not None:
            body["initial_generated_tokens"] = self.initial_generated_tokens
        return body

    @classmethod
    def from_payload(cls, body: dict[str, Any], duration_s: float) -> ChunkResult:
        segments = list(body.get("segments") or [])
        loop = bool(body.get("loop_detected"))
        truncated = bool(body.get("truncated_at_cap"))
        ranges = body.get("degraded_ranges")
        # Minimal mocked worker dicts may omit `degraded_ranges`; an explicit [] means exempt non-speech.
        if not isinstance(ranges, list):
            ranges = []
            if loop or truncated:
                ranges.append({
                    "start": 0.0, "end": duration_s, "empty": not segments,
                    "reason": "loop_detected" if loop else "truncated_at_cap",
                })
        return cls(
            raw_text=str(body.get("raw_text") or ""),
            segments=segments,
            generated_tokens=int(body.get("generated_tokens") or 0),
            loop_detected=loop,
            truncated_at_cap=truncated,
            degraded_ranges=ranges,
            issue_kinds=tuple(body.get("issue_kinds") or ()),
            bisected=bool(body.get("bisected")),
            used_enhanced_retry=bool(body.get("used_enhanced_retry")),
            serial_drift_rechecked=bool(body.get("serial_drift_rechecked")),
            serial_empty_rechecked=bool(body.get("serial_empty_rechecked")),
            initial_generated_tokens=body.get("initial_generated_tokens"),
            cache_blocked=(body.get("allow_cache") is False),
        )


def evaluate_decode(
    out: Any,
    duration_s: float,
    *,
    source_lang: str,
    has_custom_prompt: bool,
) -> tuple[list[dict[str, Any]], list[AsrIssue]]:
    """Parse and inspect the same segments for both batch and serial recovery."""
    segments = parse_moss_transcript(out.text, duration_s=duration_s)
    issues = inspect_decode_quality(
        out.text,
        segments,
        token_loop=bool(getattr(out, "loop_detected", False)),
        truncated_at_cap=bool(out.truncated_at_cap),
        source_lang=source_lang,
        has_custom_prompt=has_custom_prompt,
    )
    if not segments and not issues and not has_moss_structural_markers(out.text):
        cleaned = normalize_japanese_text(out.text)
        if cleaned:
            segments = [{
                "start": 0.0, "end": round(max(0.1, duration_s), 4),
                "speaker": "", "text": cleaned,
            }]
    return segments, issues


def _merge_timed_rows(
    left: list[dict[str, Any]],
    right: list[dict[str, Any]],
    offset: float,
    duration_s: float,
) -> list[dict[str, Any]]:
    """Shift both speech and degradation intervals back into the parent time base."""
    merged = [dict(row) for row in left]
    for row in right:
        start = round(max(0.0, min(duration_s, offset + float(row["start"]))), 4)
        end = round(max(start, min(duration_s, offset + float(row["end"]))), 4)
        merged.append({**row, "start": start, "end": end})
    merged.sort(key=lambda row: (row["start"], row["end"]))
    return merged


def transcribe_audio_with_bisect(
    engine: Any,
    audio: Any,
    *,
    duration_s: float,
    prompt: str,
    max_new_tokens: int,
    tokens_per_second: float = DEFAULT_MOSS_DECODE_TOKENS_PER_SECOND,
    repetition_penalty: float = 1.10,
    recent_repeat_window: int = 160,
    recent_repeat_min_count: int = 5,
    recent_repeat_penalty: float = 0.60,
    sample_rate: int = _BISECT_SAMPLE_RATE,
    min_split_duration_s: float = _BISECT_MIN_DURATION_S,
    max_depth: int = _BISECT_MAX_DEPTH,
    source_lang: str = "",
    has_custom_prompt: bool = False,
    allow_drift_recheck: bool = True,
    _depth: int = 0,
    initial_out: Any | None = None,
) -> ChunkResult:
    """Transcribe an audio array with drift single-slot re-check, automatic bisection, and leaf retry."""
    def _decode(rep: float = repetition_penalty, recent: float = recent_repeat_penalty) -> Any:
        return engine.transcribe(
            audio,
            prompt,
            max_new_tokens=int(max_new_tokens),
            repetition_penalty=float(rep),
            recent_repeat_window=int(recent_repeat_window),
            recent_repeat_min_count=int(recent_repeat_min_count),
            recent_repeat_penalty=float(recent),
        )

    out = initial_out if initial_out is not None else _decode()
    segments, issues = evaluate_decode(
        out,
        duration_s,
        source_lang=source_lang,
        has_custom_prompt=has_custom_prompt,
    )

    # Cross-script drift (e.g. Hangul in default Japanese mode): when first pass came from a
    # concurrent batch (`initial_out` provided), prefer a single-slot re-check first before
    # paying the cost of recursive bisection (often recovers cleanly in one fresh decode).
    history = {issue.kind for issue in issues}
    drift_only = bool(issues) and all(iss.kind == "script_drift" for iss in issues)
    serial_drift_rechecked = False
    extra_tokens = 0
    if drift_only and _depth == 0 and allow_drift_recheck and initial_out is not None:
        serial_drift_rechecked = True
        recheck_out = _decode()
        recheck_segments, recheck_issues = evaluate_decode(
            recheck_out,
            duration_s,
            source_lang=source_lang,
            has_custom_prompt=has_custom_prompt,
        )
        history.update(issue.kind for issue in recheck_issues)
        # Empty EOG or events cannot disprove the original speech. Keep the drift
        # evidence so bisection (or enhanced retry on a leaf) still runs.
        if recheck_segments:
            extra_tokens = int(out.generated_tokens)
            out, segments, issues = recheck_out, recheck_segments, recheck_issues
        else:
            extra_tokens = int(recheck_out.generated_tokens)

    loop_hit = any(issue.is_loop_like for issue in issues)
    trunc_hit = bool(out.truncated_at_cap)
    degraded = trunc_hit or loop_hit

    if degraded and _depth < max_depth and duration_s > min_split_duration_s and len(audio) >= sample_rate * 4:
        initial_exempt_non_speech = bool(loop_hit) and is_high_confidence_non_speech_loop(out.text)
        split_idx = pick_low_energy_split_index(audio, sr=sample_rate)

        def _recover_half(samples: Any) -> ChunkResult:
            sub_dur = len(samples) / float(sample_rate)
            scaled = max(256, int(round(max_new_tokens * (sub_dur / max(1.0, duration_s)))))
            derived = compute_moss_max_new_tokens(sub_dur, tokens_per_second=tokens_per_second)
            return transcribe_audio_with_bisect(
                engine,
                samples,
                duration_s=sub_dur,
                prompt=prompt,
                max_new_tokens=min(scaled, derived),
                tokens_per_second=tokens_per_second,
                repetition_penalty=repetition_penalty,
                recent_repeat_window=recent_repeat_window,
                recent_repeat_min_count=recent_repeat_min_count,
                recent_repeat_penalty=recent_repeat_penalty,
                sample_rate=sample_rate,
                min_split_duration_s=min_split_duration_s,
                max_depth=max_depth,
                source_lang=source_lang,
                has_custom_prompt=has_custom_prompt,
                allow_drift_recheck=False,
                _depth=_depth + 1,
            )

        left_res = _recover_half(audio[:split_idx])
        right_res = _recover_half(audio[split_idx:])
        offset = split_idx / float(sample_rate)
        merged = _merge_timed_rows(left_res.segments, right_res.segments, offset, duration_s)
        merged_degraded = _merge_timed_rows(left_res.degraded_ranges, right_res.degraded_ranges, offset, duration_s)
        unrecovered_speech_loss = not merged and not merged_degraded and not initial_exempt_non_speech
        if unrecovered_speech_loss:
            merged_degraded.append(
                {
                    "start": 0.0,
                    "end": round(max(0.0, float(duration_s)), 4),
                    "reason": "loop_detected" if loop_hit else "truncated_at_cap",
                    "empty": True,
                }
            )
        history.update(left_res.issue_kinds)
        history.update(right_res.issue_kinds)
        return ChunkResult(
            raw_text="\n".join(p for p in (left_res.raw_text, right_res.raw_text) if p),
            segments=merged,
            truncated_at_cap=(
                left_res.truncated_at_cap or right_res.truncated_at_cap
                or (unrecovered_speech_loss and trunc_hit and not loop_hit)
            ),
            loop_detected=(
                left_res.loop_detected or right_res.loop_detected or (unrecovered_speech_loss and loop_hit)
            ),
            generated_tokens=extra_tokens + left_res.generated_tokens + right_res.generated_tokens,
            bisected=True,
            degraded_ranges=merged_degraded,
            used_enhanced_retry=left_res.used_enhanced_retry or right_res.used_enhanced_retry,
            serial_drift_rechecked=serial_drift_rechecked,
            issue_kinds=tuple(sorted(history)),
            cache_blocked=not (left_res.allow_cache and right_res.allow_cache),
        )

    segments = strip_leaf_hallucination(segments, issues)
    initial_loop_hit = bool(loop_hit)
    initial_trunc_hit = bool(trunc_hit)
    initial_exempt_non_speech = (
        initial_loop_hit
        and not initial_trunc_hit
        and is_high_confidence_non_speech_loop(out.text)
    )
    raw_text = out.text
    gen_tokens = extra_tokens + int(out.generated_tokens)
    used_enhanced_retry = False

    # Retry empty looping/drifted leaves with tightened penalties (skip if caller already >= enhanced values).
    if loop_hit and not segments:
        enh_rep = max(float(repetition_penalty), _LEAF_RETRY_MIN_REPETITION_PENALTY)
        enh_rec = max(float(recent_repeat_penalty), _LEAF_RETRY_MIN_RECENT_REPEAT_PENALTY)
        if enh_rep > float(repetition_penalty) or enh_rec > float(recent_repeat_penalty):
            used_enhanced_retry = True
            retry_out = _decode(enh_rep, enh_rec)
            retry_segs, retry_issues = evaluate_decode(
                retry_out,
                duration_s,
                source_lang=source_lang,
                has_custom_prompt=has_custom_prompt,
            )
            history.update(issue.kind for issue in retry_issues)
            retry_segs = strip_leaf_hallucination(retry_segs, retry_issues)
            gen_tokens += int(retry_out.generated_tokens)
            raw_text = retry_out.text
            segments = retry_segs
            loop_hit = any(issue.is_loop_like for issue in retry_issues)
            trunc_hit = bool(retry_out.truncated_at_cap)

    # If enhanced retry recovered 0 cues, never let retry output (e.g. empty EOG or music loop)
    # erase non-exempt speech/collapse evidence from the initial pass.
    preserved_initial_loss = used_enhanced_retry and len(segments) == 0 and not initial_exempt_non_speech
    if preserved_initial_loss:
        loop_hit = loop_hit or initial_loop_hit
        trunc_hit = trunc_hit or (initial_trunc_hit and not loop_hit)
        exempt_non_speech_leaf = False
    else:
        exempt_non_speech_leaf = (
            bool(loop_hit)
            and not bool(trunc_hit)
            and len(segments) == 0
            and is_high_confidence_non_speech_loop(raw_text)
        )
    degraded_ranges: list[dict[str, Any]] = []
    if (loop_hit or trunc_hit) and not exempt_non_speech_leaf:
        degraded_ranges.append(
            {
                "start": 0.0,
                "end": round(max(0.0, float(duration_s)), 4),
                "reason": "loop_detected" if loop_hit else "truncated_at_cap",
                "empty": len(segments) == 0,
            }
        )

    return ChunkResult(
        raw_text=raw_text,
        segments=segments,
        truncated_at_cap=trunc_hit,
        loop_detected=loop_hit,
        generated_tokens=gen_tokens,
        degraded_ranges=degraded_ranges,
        used_enhanced_retry=used_enhanced_retry,
        serial_drift_rechecked=serial_drift_rechecked,
        issue_kinds=tuple(sorted(history)),
    )
