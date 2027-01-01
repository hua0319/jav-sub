"""ASR transcript quality detectors (spaced long repeats, multi-turn cycles, cross-script drift, non-speech loops)."""

from __future__ import annotations

import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from asr.moss_spec import (
    detect_moss_repetition_loop,
    inspect_moss_raw_structure,
    is_allowlisted_non_speech_event,
)
from core.settings import is_default_japanese_source
from subtitles.vocalisation import RUN_ELIGIBLE_CLASSES, classify_vocalisation_tokens

SPACED_REPEAT_MIN_CHARS = 12
SPACED_REPEAT_MIN_RUN = 4
SPACED_REPEAT_MAX_GAP_S = 15.0

CYCLE_MIN_PERIOD = 2
CYCLE_MAX_PERIOD = 4
CYCLE_MIN_REPEATS = 4
CYCLE_MIN_COMBINED_CHARS = 12
CYCLE_MAX_GAP_S = 15.0

SCRIPT_DRIFT_MIN_SEGS = 2
SCRIPT_DRIFT_MIN_CHARS = 12
SCRIPT_DRIFT_MIN_RATIO = 0.80


@dataclass(frozen=True)
class AsrIssue:
    """Typed internal ASR quality issue (maps to backward-compatible archive `reason` enum)."""

    kind: str  # "loop_detected" | "truncated_at_cap" | "spaced_repeat" | "cycle_repeat" | "script_drift"
    detail: str = ""
    run_start: int | None = None
    run_end: int | None = None  # Inclusive segment index.

    @property
    def archive_reason(self) -> str:
        return "truncated_at_cap" if self.kind == "truncated_at_cap" else "loop_detected"

    @property
    def is_loop_like(self) -> bool:
        return self.kind in ("loop_detected", "spaced_repeat", "cycle_repeat", "script_drift")


def is_default_japanese_asr(*, source_lang: str = "", has_custom_prompt: bool = False) -> bool:
    """Return True only for default Japanese ASR mode (no custom prompt, language empty or Japanese)."""
    if has_custom_prompt:
        return False
    return is_default_japanese_source(source_lang)


def normalize_repeat_text(text: str) -> str:
    """Strip whitespace and Unicode punctuation/symbols for verbatim repetition comparison."""
    out: list[str] = []
    for ch in str(text or ""):
        if ch.isspace():
            continue
        cat = unicodedata.category(ch)
        if cat and cat[0] in ("P", "S"):
            continue
        out.append(ch)
    return "".join(out)


def _is_short_vocalisation_or_interjection(raw_text: str, norm_text: str) -> bool:
    """Return True when a turn is a short interjection or pure vocalisation/backchannel."""
    if not norm_text:
        return True
    if len(norm_text) < 4:
        return True
    token_classes, has_q = classify_vocalisation_tokens(raw_text)
    if has_q or not token_classes:
        return False
    return all(cls in RUN_ELIGIBLE_CLASSES for cls in token_classes)


def find_tight_repeat_run(segments: list[dict[str, Any]], *, min_run: int = 10) -> tuple[int, int] | None:
    """Locate a back-to-back tight identical repeat run (`gap <= 0.15s`, `>= min_run` turns)."""
    n = len(segments)
    if n < min_run:
        return None
    run_start = 0
    for idx in range(1, n):
        prev = segments[idx - 1]
        curr = segments[idx]
        if (
            curr.get("text") == prev.get("text")
            and str(curr.get("text") or "").strip()
            and abs(float(curr["start"]) - float(prev["end"])) <= 0.15
        ):
            if (idx - run_start + 1) >= min_run:
                end = idx
                while end + 1 < n:
                    nxt = segments[end + 1]
                    if (
                        nxt.get("text") == curr.get("text")
                        and abs(float(nxt["start"]) - float(segments[end]["end"])) <= 0.15
                    ):
                        end += 1
                    else:
                        break
                return (run_start, end)
        else:
            run_start = idx
    return None


def find_spaced_long_repeat_run(
    segments: list[dict[str, Any]],
    *,
    min_chars: int = SPACED_REPEAT_MIN_CHARS,
    min_run: int = SPACED_REPEAT_MIN_RUN,
    max_gap_s: float = SPACED_REPEAT_MAX_GAP_S,
) -> tuple[int, int] | None:
    """Detect Issue #49 spaced verbatim repeat of a long sentence (`>=12` chars, `>=4` turns, gap `<=15s`)."""
    n = len(segments)
    if n < min_run:
        return None
    norms = [normalize_repeat_text(str(seg.get("text") or "")) for seg in segments]
    run_start = 0
    for idx in range(1, n):
        gap = float(segments[idx]["start"]) - float(segments[idx - 1]["end"])
        if norms[idx] and norms[idx] == norms[run_start] and len(norms[idx]) >= min_chars and gap <= max_gap_s:
            if (idx - run_start + 1) >= min_run:
                end = idx
                while end + 1 < n:
                    nxt_gap = float(segments[end + 1]["start"]) - float(segments[end]["end"])
                    if norms[end + 1] == norms[run_start] and nxt_gap <= max_gap_s:
                        end += 1
                    else:
                        break
                return (run_start, end)
        else:
            run_start = idx
    return None


def find_multi_turn_cycle_run(
    segments: list[dict[str, Any]],
    *,
    min_period: int = CYCLE_MIN_PERIOD,
    max_period: int = CYCLE_MAX_PERIOD,
    min_repeats: int = CYCLE_MIN_REPEATS,
    min_combined_chars: int = CYCLE_MIN_COMBINED_CHARS,
    max_gap_s: float = CYCLE_MAX_GAP_S,
) -> tuple[int, int, int] | None:
    """Detect multi-turn periodic hallucination (`period 2..4`, `>=2` distinct texts, `>=12` chars/cycle, `>=4` cycles)."""
    n = len(segments)
    if n < min_period * min_repeats:
        return None
    raw_texts = [str(seg.get("text") or "") for seg in segments]
    norms = [normalize_repeat_text(txt) for txt in raw_texts]

    for period in range(max(2, min_period), max_period + 1):
        need_len = period * min_repeats
        if n < need_len:
            continue
        start = 0
        while start + need_len <= n:
            unit = norms[start : start + period]
            if not all(unit):
                start += 1
                continue
            # Minimal period guard: require >=2 distinct normalized texts so a single short phrase
            # (e.g. `そうですね` x 12) cannot bypass the short-phrase exemption via period=3.
            distinct = set(unit)
            if len(distinct) < 2:
                start += 1
                continue
            # Reject cycles that collapse to a smaller repeating divisor (e.g. [A, B, A, B] for p=4).
            if period == 4 and unit[:2] == unit[2:]:
                start += 1
                continue
            if sum(len(u) for u in unit) < min_combined_chars:
                start += 1
                continue
            if all(
                _is_short_vocalisation_or_interjection(raw_texts[start + offset], unit[offset])
                for offset in range(period)
            ):
                start += 1
                continue

            matched_end = start + period - 1
            valid_unit_gaps = True
            for j in range(start + 1, start + period):
                if float(segments[j]["start"]) - float(segments[j - 1]["end"]) > max_gap_s:
                    valid_unit_gaps = False
                    break
            if not valid_unit_gaps:
                start += 1
                continue

            pos = start + period
            while pos < n:
                if norms[pos] != unit[(pos - start) % period]:
                    break
                if float(segments[pos]["start"]) - float(segments[pos - 1]["end"]) > max_gap_s:
                    break
                matched_end = pos
                pos += 1

            total_matched = matched_end - start + 1
            if total_matched >= need_len:
                return (start, matched_end, period)
            start += 1
    return None


def _is_hangul(cp: int) -> bool:
    return (0xAC00 <= cp <= 0xD7A3) or (0x1100 <= cp <= 0x11FF) or (0x3130 <= cp <= 0x318F)


def _is_cyrillic(cp: int) -> bool:
    return 0x0400 <= cp <= 0x04FF


def _is_kana(cp: int) -> bool:
    return (0x3040 <= cp <= 0x309F) or (0x30A0 <= cp <= 0x30FF) or (0xFF66 <= cp <= 0xFF9F)


def contains_kana(segments: list[dict[str, Any]]) -> bool:
    return any(_is_kana(ord(ch)) for seg in segments for ch in str(seg.get("text") or ""))


def _is_cjk_ideograph(cp: int) -> bool:
    return (0x4E00 <= cp <= 0x9FFF) or (0x3400 <= cp <= 0x4DBF)


def detect_cross_script_drift(
    segments: list[dict[str, Any]],
    *,
    source_lang: str = "",
    has_custom_prompt: bool = False,
) -> AsrIssue | None:
    """Detect dominant Hangul/Cyrillic output in default Japanese ASR mode."""
    if not segments or not is_default_japanese_asr(
        source_lang=source_lang, has_custom_prompt=has_custom_prompt
    ):
        return None

    hangul_chars = 0
    hangul_segs = 0
    cyrillic_chars = 0
    cyrillic_segs = 0
    kana_chars = 0
    total_script_chars = 0

    for seg in segments:
        txt = str(seg.get("text") or "")
        seg_h = 0
        seg_c = 0
        for ch in txt:
            cp = ord(ch)
            if _is_hangul(cp):
                seg_h += 1
                total_script_chars += 1
            elif _is_cyrillic(cp):
                seg_c += 1
                total_script_chars += 1
            elif _is_kana(cp):
                kana_chars += 1
                total_script_chars += 1
            elif _is_cjk_ideograph(cp) or ("A" <= ch <= "Z") or ("a" <= ch <= "z"):
                total_script_chars += 1
        if seg_h > 0:
            hangul_chars += seg_h
            hangul_segs += 1
        if seg_c > 0:
            cyrillic_chars += seg_c
            cyrillic_segs += 1

    if total_script_chars <= 0:
        return None

    for script_name, seg_cnt, char_cnt in (
        ("hangul", hangul_segs, hangul_chars),
        ("cyrillic", cyrillic_segs, cyrillic_chars),
    ):
        if seg_cnt >= SCRIPT_DRIFT_MIN_SEGS and char_cnt >= SCRIPT_DRIFT_MIN_CHARS:
            ratio = char_cnt / float(total_script_chars)
            if ratio >= SCRIPT_DRIFT_MIN_RATIO:
                return AsrIssue(
                    kind="script_drift",
                    detail=f"{script_name} ({seg_cnt} segs, {char_cnt} chars, kana={kana_chars})",
                    run_start=0,
                )
    return None


def _repeat_issues(
    segments: list[dict[str, Any]],
    kind: str,
    find_run: Callable[[list[dict[str, Any]]], tuple[int, int] | tuple[int, int, int] | None],
) -> list[AsrIssue]:
    """Keep separate runs separate, including any real dialogue between them."""
    issues = []
    offset = 0
    while offset < len(segments):
        span = find_run(segments[offset:] if offset else segments)
        if span is None:
            break
        start, end = offset + span[0], offset + span[1]
        period = f"period={span[2]} " if len(span) == 3 else ""
        issues.append(AsrIssue(kind, f"{period}segments {start}..{end}", run_start=start, run_end=end))
        offset = end + 1
    return issues


def detect_segment_anomalies(
    segments: list[dict[str, Any]],
    *,
    source_lang: str = "",
    has_custom_prompt: bool = False,
) -> list[AsrIssue]:
    """Run all segment-level Issue #49 anomaly detectors (shared by live inference & cache validation)."""
    issues = _repeat_issues(segments, "spaced_repeat", find_spaced_long_repeat_run)
    issues.extend(_repeat_issues(segments, "cycle_repeat", find_multi_turn_cycle_run))
    drift = detect_cross_script_drift(
        segments,
        source_lang=source_lang,
        has_custom_prompt=has_custom_prompt,
    )
    if drift is not None:
        issues.append(drift)

    return issues


def inspect_decode_quality(
    raw_text: str,
    segments: list[dict[str, Any]],
    *,
    token_loop: bool = False,
    truncated_at_cap: bool = False,
    source_lang: str = "",
    has_custom_prompt: bool = False,
) -> list[AsrIssue]:
    """Inspect a raw decode + parsed segments and return all detected quality issues."""
    issues: list[AsrIssue] = []
    if bool(token_loop) or detect_moss_repetition_loop(raw_text):
        tight = _repeat_issues(segments, "loop_detected", find_tight_repeat_run)
        issues.extend(tight or [AsrIssue(kind="loop_detected")])
    if bool(truncated_at_cap):
        issues.append(AsrIssue(kind="truncated_at_cap"))
    issues.extend(
        detect_segment_anomalies(
            segments,
            source_lang=source_lang,
            has_custom_prompt=has_custom_prompt,
        )
    )
    return issues


def strip_leaf_hallucination(
    segments: list[dict[str, Any]],
    issues: list[AsrIssue],
) -> list[dict[str, Any]]:
    """Remove only confirmed spans. A token cap alone says nothing about earlier dialogue."""
    if any(issue.kind == "script_drift" for issue in issues):
        return []
    removed: set[int] = set()
    for issue in issues:
        if issue.run_start is not None and issue.run_end is not None:
            removed.update(range(issue.run_start, issue.run_end + 1))
    return [seg for i, seg in enumerate(segments) if i not in removed] if removed else segments


def _all_chunks_explicit_moans(plain_chunks: list[str]) -> bool:
    explicit_moan_tokens = 0
    for chunk in plain_chunks:
        token_classes, has_question = classify_vocalisation_tokens(chunk)
        if has_question:
            return False
        if not token_classes:
            continue
        for cls in token_classes:
            if cls not in ("moan_core", "moan_o"):
                return False
            explicit_moan_tokens += 1
    return explicit_moan_tokens >= 3


def is_high_confidence_vocalisation_loop(raw_text: str) -> bool:
    """Return True iff ALL raw non-structural text consists strictly of >=3 explicit moan tokens."""
    plain_chunks, _event_tags, has_empty_brackets = inspect_moss_raw_structure(raw_text)
    if has_empty_brackets or not plain_chunks:
        return False
    return _all_chunks_explicit_moans(plain_chunks)


def is_high_confidence_non_speech_loop(raw_text: str) -> bool:
    """Unified parent+leaf check: True iff raw loop output is exclusively allowlisted non-speech."""
    plain_chunks, event_tags, has_empty_brackets = inspect_moss_raw_structure(raw_text)
    if has_empty_brackets:
        return False
    if any(not is_allowlisted_non_speech_event(tag) for tag in event_tags):
        return False
    if plain_chunks:
        return _all_chunks_explicit_moans(plain_chunks)
    return bool(event_tags)
