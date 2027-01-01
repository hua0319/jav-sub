"""Unit tests for Issue #49 ASR quality detection, recovery, and language-aware cache validation."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest

from asr.cache import ASR_CACHE_SCHEMA_VER, AsrChunkCache
from asr.quality import (
    AsrIssue,
    detect_cross_script_drift,
    detect_segment_anomalies,
    find_multi_turn_cycle_run,
    find_spaced_long_repeat_run,
    is_default_japanese_asr,
    strip_leaf_hallucination,
)
from asr.recovery import ChunkResult, transcribe_audio_with_bisect
from asr.service import ChunkDegradedTracker


def _seg(start: float, end: float, text: str, speaker: str = "S01") -> dict[str, Any]:
    return {"start": start, "end": end, "speaker": speaker, "text": text}


def _moss_line(start: float, text: str, speaker: str = "S01") -> str:
    return f"[{start:05.2f}][{speaker}]{text}"


def _decode(*lines: str, truncated: bool = False) -> SimpleNamespace:
    return SimpleNamespace(
        text="".join(f"{_moss_line(i, line)}[{i + 0.95:.2f}]" for i, line in enumerate(lines)),
        generated_tokens=len(lines) * 10,
        truncated_at_cap=truncated,
        loop_detected=False,
    )


def _recover(initial: SimpleNamespace, *outputs: SimpleNamespace, duration: int = 60) -> ChunkResult:
    engine = Mock()
    engine.transcribe.side_effect = outputs
    result = transcribe_audio_with_bisect(
        engine, np.zeros(duration * 16000, dtype=np.float32),
        duration_s=duration, prompt="test", max_new_tokens=1000, initial_out=initial,
    )
    assert engine.transcribe.call_count == len(outputs)
    assert isinstance(result, ChunkResult)
    return result


def test_empty_drift_recheck_preserves_evidence_and_recovers_or_degrades() -> None:
    drift = _decode("안녕하세요 여러분", "다음에 또 만나요")
    recovered = _recover(drift, _decode(), _decode("おはよう"), _decode("こんにちは"))
    assert recovered.serial_drift_rechecked and recovered.bisected
    assert recovered.issue_kinds == ("script_drift",)
    assert recovered.allow_cache and not recovered.degraded_ranges
    assert [s["text"] for s in recovered.segments] == ["おはよう", "こんにちは"]
    assert recovered.segments[1]["start"] > 20

    for duration, retries in [(60, 3), (15, 2)]:
        lost = _recover(drift, *[_decode() for _ in range(retries)], duration=duration)
        assert lost.serial_drift_rechecked and not lost.allow_cache
        assert lost.used_enhanced_retry == (duration == 15)
        assert lost.loop_detected and lost.segments == []
        assert lost.degraded_ranges == [
            {"start": 0.0, "end": duration, "reason": "loop_detected", "empty": True}
        ]


def test_drift_ambiguity_retains_text_without_poisoning_cache() -> None:
    drift = _decode("안녕하세요 여러분", "다음에 또 만나요")
    ambiguous = _recover(drift, _decode("東京都", "中央区"))
    assert len(ambiguous.segments) == 2 and not ambiguous.allow_cache
    assert _recover(_decode("東京都", "中央区")).allow_cache
    assert detect_cross_script_drift([
        _seg(0, 1, "안녕하세요 여러분"),
        _seg(1, 2, "다음에 또 만나요"),
        _seg(2, 3, "東京都中央区日本橋駅南口"),
    ]) is None


def test_child_cache_veto_survives_merge_and_worker_json() -> None:
    # A bisected non-speech child may legitimately have no warnings but must not be cached.
    music = _decode()
    music.text = "".join(f"[{i}.00][音楽]" for i in range(8))
    result = _recover(_decode(truncated=True), music, _decode(), _decode(), _decode("こんにちは"), duration=90)
    assert result.bisected and len(result.segments) == 1
    assert not result.loop_detected and not result.truncated_at_cap and not result.degraded_ranges
    assert not result.allow_cache
    for envelope in ({"ok": True}, {"ok": True, "event": "chunk_done", "item_id": 0}):
        body = json.loads(json.dumps({**envelope, **result.to_payload()}))
        received = ChunkResult.from_payload(body, 90)
        assert received.issue_kinds == result.issue_kinds
        assert not received.allow_cache
        cache = Mock()
        ch = SimpleNamespace(index=0, duration_s=90, start_s=0, end_s=90, pcm_sha256="sample-a")
        tracker = ChunkDegradedTracker(
            chunks=[ch], by_index={}, cache=cache, sig="test", snapshot=Mock(get=lambda k, d: d),
            source_lang="", has_custom_prompt=False, get_diag_context=lambda: ("cuda", 4, 24576),
        )
        tracker.handle_result(ch, received)
        cache.put.assert_not_called()
        assert tracker.by_index[0] == result.segments

    assert ChunkResult.from_payload({"segments": []}, 90).allow_cache
    assert not ChunkResult.from_payload({"segments": [], "loop_detected": True, "allow_cache": True}, 90).allow_cache

    # Clean Japanese bisection recovery with a child cache veto must NOT emit the ambiguous pure-Han drift warning.
    warnings_ja: list[str] = []
    statuses_ja: list[str] = []
    ch0 = SimpleNamespace(index=0, duration_s=90, start_s=0, end_s=90, pcm_sha256="sample-a")
    tracker_ja = ChunkDegradedTracker(
        chunks=[ch0], by_index={}, cache=Mock(), sig="test", snapshot=Mock(get=lambda k, d: d),
        source_lang="", has_custom_prompt=False, get_diag_context=lambda: ("cuda", 4, 24576),
        on_status=statuses_ja.append, on_warning=warnings_ja.append,
    )
    tracker_ja.handle_result(
        ch0,
        ChunkResult(
            raw_text="[0.10][S01]こんにちは[1.00]",
            segments=[_seg(0.1, 1.0, "こんにちは")],
            generated_tokens=15,
            bisected=True,
            serial_drift_rechecked=True,
            issue_kinds=("script_drift",),
            cache_blocked=True,
        ),
    )
    assert warnings_ja == []
    assert any("自动二分恢复" in s for s in statuses_ja)

    # Pure-Han ambiguous drift-recheck result (no kana) DOES emit the warning and skips cache.
    warnings_han: list[str] = []
    cache_han = Mock()
    tracker_han = ChunkDegradedTracker(
        chunks=[ch0], by_index={}, cache=cache_han, sig="test", snapshot=Mock(get=lambda k, d: d),
        source_lang="", has_custom_prompt=False, get_diag_context=lambda: ("cuda", 4, 24576),
        on_warning=warnings_han.append,
    )
    tracker_han.handle_result(
        ch0,
        ChunkResult(
            raw_text="[0.10][S01]東京都[1.00]",
            segments=[_seg(0.1, 1.0, "東京都")],
            generated_tokens=10,
            serial_drift_rechecked=True,
            issue_kinds=("script_drift",),
        ),
    )
    assert len(warnings_han) == 1 and "跨语言复核结果仍需确认" in warnings_han[0]
    cache_han.put.assert_not_called()


def test_leaf_trims_only_actual_runs_and_preserves_dialogue_after_them() -> None:
    long_line = "これから本当に大切な話をするからよく聞いてね"
    lines = ["始めよう", *(["はい"] * 4), "明日の天気はどうですか", "晴れです"]
    capped = _recover(_decode(*lines, truncated=True), duration=15)
    assert capped.truncated_at_cap and not capped.allow_cache
    assert [s["text"] for s in capped.segments] == lines
    two_runs = _recover(_decode(*([long_line] * 4), "晴れです", *([long_line] * 4)), duration=15)
    assert [s["text"] for s in two_runs.segments] == ["晴れです"]
    for repeats in ([long_line] * 4, ["今日はありがとう", "また会いましょう"] * 4, ["はい"] * 10):
        leaf = _recover(_decode("始めよう", *repeats, "晴れです"), duration=15)
        assert leaf.loop_detected and not leaf.allow_cache
        assert [s["text"] for s in leaf.segments] == ["始めよう", "晴れです"]


def test_is_default_japanese_asr_respects_source_lang_and_custom_prompt() -> None:
    for lang in ("", "ja", "JA", "jp", "jpn", "japanese", "ja-JP", "日语", "日本語"):
        assert is_default_japanese_asr(source_lang=lang, has_custom_prompt=False) is True
        assert is_default_japanese_asr(source_lang=lang, has_custom_prompt=True) is False
    for lang in ("ko", "ru", "en", "zh", "auto"):
        assert is_default_japanese_asr(source_lang=lang, has_custom_prompt=False) is False


def test_spaced_long_repeat_detection_and_false_positive_guards() -> None:
    long_line = "これから本当に大切な話をするからよく聞いてね"
    # Spaced 4x with varied punctuation & 4s gaps -> MUST detect
    segs = [
        _seg(0.0, 2.0, "おはよう"),
        _seg(5.0, 8.0, f"{long_line}。"),
        _seg(12.0, 15.0, f"{long_line}！"),
        _seg(20.0, 23.0, f"{long_line}、"),
        _seg(28.0, 31.0, long_line),
    ]
    assert find_spaced_long_repeat_run(segs) == (1, 4)

    # Short sentence (<12 stripped chars) repeated 10x -> MUST NOT trigger
    short_segs = [_seg(i * 3.0, i * 3.0 + 1.5, "気持ちいいですよ") for i in range(10)]
    assert find_spaced_long_repeat_run(short_segs) is None

    # Wide gap (>15s) -> MUST NOT trigger
    wide_segs = [_seg(i * 25.0, i * 25.0 + 2.0, long_line) for i in range(5)]
    assert find_spaced_long_repeat_run(wide_segs) is None

    # Fewer than 4 occurrences -> MUST NOT trigger
    three_segs = [_seg(i * 4.0, i * 4.0 + 2.0, long_line) for i in range(3)]
    assert find_spaced_long_repeat_run(three_segs) is None


def test_multi_turn_cycle_detection_and_astra_counterexamples() -> None:
    # Astra counterexample #1: `そうですね` x 12 (only 1 distinct phrase) MUST NOT trigger via period=3
    soudesune = [_seg(i * 2.0, i * 2.0 + 1.0, "そうですね") for i in range(12)]
    assert find_multi_turn_cycle_run(soudesune) is None
    assert detect_segment_anomalies(soudesune) == []

    # Astra counterexample #2: pure short moans/fillers alternating MUST NOT trigger
    moans = [
        _seg(i * 1.5, i * 1.5 + 0.8, ("あぁ", "んっ", "はぁ")[i % 3])
        for i in range(18)
    ]
    assert find_multi_turn_cycle_run(moans) is None

    # Genuine period-2 dialogue cycle (>=2 distinct texts, >=12 combined chars, >=4 cycles) -> MUST detect
    cycle2 = [
        _seg(0.0, 1.5, "通常のセリフです"),
        *[
            _seg(
                3.0 + i * 2.5,
                4.5 + i * 2.5,
                "本当にやめてください" if i % 2 == 0 else "もう無理ですってば",
            )
            for i in range(8)
        ],
    ]
    assert find_multi_turn_cycle_run(cycle2) == (1, 8, 2)

    # Genuine period-3 cycle -> MUST detect
    phrases3 = ("今日はありがとう", "また会いましょう", "約束だからね")
    cycle3 = [_seg(i * 2.5, i * 2.5 + 1.5, phrases3[i % 3]) for i in range(12)]
    assert find_multi_turn_cycle_run(cycle3) == (0, 11, 3)

    # Wide gap (>15s) breaks cycle -> MUST NOT detect
    gapped = [
        _seg(i * 20.0, i * 20.0 + 1.5, "本当にやめてください" if i % 2 == 0 else "もう無理ですってば")
        for i in range(8)
    ]
    assert find_multi_turn_cycle_run(gapped) is None


def test_cross_script_drift_detection_and_language_context_guards() -> None:
    # Hangul drift (2 segs, >=12 Hangul chars, 0 kana) -> MUST detect in default Japanese
    hangul_2 = [
        _seg(1.0, 3.0, "안녕하세요 정말요"),
        _seg(4.0, 6.0, "너무 좋아요"),
    ]
    issue = detect_cross_script_drift(hangul_2, source_lang="", has_custom_prompt=False)
    assert issue is not None
    assert issue.kind == "script_drift"
    assert issue.archive_reason == "loop_detected"

    # Cyrillic drift -> MUST detect in default Japanese
    cyrillic_2 = [
        _seg(1.0, 3.0, "Привет мир как"),
        _seg(4.0, 6.0, "дела сегодня"),
    ]
    c_issue = detect_cross_script_drift(cyrillic_2, source_lang="ja", has_custom_prompt=False)
    assert c_issue is not None and c_issue.kind == "script_drift"

    # Non-Japanese modes or custom prompt -> MUST NOT trigger
    for kwargs in (
        {"source_lang": "ko", "has_custom_prompt": False},
        {"source_lang": "ru", "has_custom_prompt": False},
        {"source_lang": "auto", "has_custom_prompt": False},
        {"source_lang": "", "has_custom_prompt": True},
    ):
        assert detect_cross_script_drift(hangul_2, **kwargs) is None
        assert detect_cross_script_drift(cyrillic_2, **kwargs) is None

    # Mixed real Japanese dialogue with a small Hangul insert (<80% and kana > 0) -> MUST NOT trigger
    mixed = [
        _seg(1.0, 3.0, "こんにちは、今日はとてもいい天気ですね"),
        _seg(4.0, 6.0, "안녕하세요"),
        _seg(7.0, 9.0, "また今度遊びに行きましょうね"),
        _seg(10.0, 12.0, "감사합니다"),
    ]
    assert detect_cross_script_drift(mixed, source_lang="", has_custom_prompt=False) is None

    # Single short Hangul cue -> below 2-seg threshold -> MUST NOT trigger
    assert detect_cross_script_drift([_seg(1.0, 3.0, "안녕하세요 반갑습니다 정말로")], source_lang="") is None


def test_cross_script_drift_prefers_single_slot_recheck_before_bisection() -> None:
    audio_60 = np.full(16000 * 60, 0.05, dtype=np.float32)
    hangul_raw = (
        _moss_line(1.0, "안녕하세요 정말 반갑습니다")
        + _moss_line(4.0, "너무 좋아요 계속해요")
        + "[07.00]"
    )
    clean_ja_raw = (
        _moss_line(1.0, "こんにちは、本当に嬉しいです")
        + _moss_line(4.0, "すごく気持ちいいです")
        + "[07.00]"
    )

    # Case 1: concurrent batch output drifts -> single-slot re-check recovers in ONE call (no bisect)
    calls: list[int] = []

    class _RecoverOnSingleEngine:
        def transcribe(self, arr: np.ndarray, _prompt: str, **_kw: object) -> SimpleNamespace:
            calls.append(len(arr))
            return SimpleNamespace(
                text=clean_ja_raw,
                truncated_at_cap=False,
                loop_detected=False,
                generated_tokens=20,
            )

    res = transcribe_audio_with_bisect(
        _RecoverOnSingleEngine(),
        audio_60,
        duration_s=60.0,
        prompt="test",
        max_new_tokens=1000,
        source_lang="",
        has_custom_prompt=False,
        allow_drift_recheck=True,
        initial_out=SimpleNamespace(
            text=hangul_raw,
            truncated_at_cap=False,
            loop_detected=False,
            generated_tokens=25,
        ),
    )
    assert len(calls) == 1
    assert calls[0] == len(audio_60)
    assert res.serial_drift_rechecked is True
    assert res.bisected is False
    assert res.degraded_ranges == []
    assert len(res.segments) == 2
    assert "こんにちは" in res.segments[0]["text"]

    # Case 2: single-slot re-check STILL drifts -> falls back to bisection and recovers
    calls2: list[int] = []

    class _RecoverOnBisectEngine:
        def transcribe(self, arr: np.ndarray, _prompt: str, **_kw: object) -> SimpleNamespace:
            calls2.append(len(arr))
            if len(arr) == len(audio_60):
                return SimpleNamespace(
                    text=hangul_raw,
                    truncated_at_cap=False,
                    loop_detected=False,
                    generated_tokens=25,
                )
            return SimpleNamespace(
                text=_moss_line(1.0, "ちゃんと日本語で話しています") + "[04.00]",
                truncated_at_cap=False,
                loop_detected=False,
                generated_tokens=15,
            )

    res2 = transcribe_audio_with_bisect(
        _RecoverOnBisectEngine(),
        audio_60,
        duration_s=60.0,
        prompt="test",
        max_new_tokens=1000,
        source_lang="",
        has_custom_prompt=False,
        allow_drift_recheck=True,
        initial_out=SimpleNamespace(
            text=hangul_raw,
            truncated_at_cap=False,
            loop_detected=False,
            generated_tokens=25,
        ),
    )
    assert len(calls2) == 3  # 1 full single-slot re-check + 2 bisected halves
    assert res2.serial_drift_rechecked is True
    assert res2.bisected is True
    assert res2.degraded_ranges == []
    assert len(res2.segments) == 2


def test_leaf_hallucination_strip_triggers_enhanced_retry_and_protects_clean_prefix() -> None:
    long_line = "これから本当に大切な話をするからよく聞いてね"

    # Full-leaf repeat (run_start == 0) -> strip returns [] so enhanced retry actually runs!
    full_repeat_raw = "".join(_moss_line(i * 3.0, long_line) for i in range(5)) + "[16.00]"
    audio_18 = np.full(16000 * 18, 0.05, dtype=np.float32)  # <= 20s leaf (cannot bisect further)
    penalties_seen: list[float] = []

    class _LeafRetryRecoverEngine:
        def transcribe(self, _arr: np.ndarray, _prompt: str, **kw: object) -> SimpleNamespace:
            penalties_seen.append(float(kw["repetition_penalty"]))
            if len(penalties_seen) == 1:
                return SimpleNamespace(
                    text=full_repeat_raw,
                    truncated_at_cap=False,
                    loop_detected=False,
                    generated_tokens=50,
                )
            return SimpleNamespace(
                text=_moss_line(1.0, "やっと正常な日本語が出ました") + "[05.00]",
                truncated_at_cap=False,
                loop_detected=False,
                generated_tokens=18,
            )

    res = transcribe_audio_with_bisect(
        _LeafRetryRecoverEngine(),
        audio_18,
        duration_s=18.0,
        prompt="test",
        max_new_tokens=400,
    )
    assert len(penalties_seen) == 2
    assert penalties_seen[1] >= 1.25
    assert res.used_enhanced_retry is True
    assert res.degraded_ranges == []
    assert len(res.segments) == 1
    assert "正常な日本語" in res.segments[0]["text"]

    # Clean prefix + trailing repeat (run_start > 0) -> clean prefix preserved, NOT wiped
    prefix_segs = [
        _seg(0.5, 2.0, "最初の正しいセリフです"),
        _seg(2.5, 4.0, "二番目の正しいセリフです"),
        *[_seg(5.0 + i * 2.5, 7.0 + i * 2.5, long_line) for i in range(4)],
    ]
    trimmed = strip_leaf_hallucination(
        prefix_segs,
        [AsrIssue(kind="spaced_repeat", run_start=2, run_end=5)],
    )
    assert [s["text"] for s in trimmed] == ["最初の正しいセリフです", "二番目の正しいセリフです"]

    # Unrecovered full-leaf repeat even after enhanced retry -> marks degraded with archive reason `loop_detected`
    class _AlwaysRepeatEngine:
        def transcribe(self, _arr: np.ndarray, _prompt: str, **_kw: object) -> SimpleNamespace:
            return SimpleNamespace(
                text=full_repeat_raw,
                truncated_at_cap=False,
                loop_detected=False,
                generated_tokens=50,
            )

    res_fail = transcribe_audio_with_bisect(
        _AlwaysRepeatEngine(),
        audio_18,
        duration_s=18.0,
        prompt="test",
        max_new_tokens=400,
    )
    assert res_fail.used_enhanced_retry is True
    assert res_fail.segments == []
    assert len(res_fail.degraded_ranges) == 1
    assert res_fail.degraded_ranges[0]["reason"] == "loop_detected"
    assert res_fail.degraded_ranges[0]["empty"] is True


def test_asr_cache_language_aware_validation_auto_heals_poisoned_entries(tmp_path: Path) -> None:
    cache = AsrChunkCache(tmp_path / "asr_cache", enabled=True)
    sig = "sig_test_issue49"
    long_line = "これから本当に大切な話をするからよく聞いてね"
    poisoned_repeat = [_seg(i * 4.0, i * 4.0 + 2.0, long_line) for i in range(5)]
    hangul_segs = [
        _seg(1.0, 3.0, "안녕하세요 정말 반갑습니다"),
        _seg(4.0, 6.0, "너무 좋아요 계속해요"),
    ]

    # Put rejects spaced repeat and Hangul under default Japanese
    assert cache.put(sig, "sha_repeat", poisoned_repeat, source_lang="") is False
    assert cache.put(sig, "sha_hangul_ja", hangul_segs, source_lang="") is False

    # Put + get SUCCEEDS for legitimate Korean or custom prompt caches
    assert cache.put(sig, "sha_hangul_ko", hangul_segs, source_lang="ko") is True
    assert cache.get(sig, "sha_hangul_ko", source_lang="ko") == hangul_segs
    assert cache.get(sig, "sha_hangul_ko", source_lang="", has_custom_prompt=True) == hangul_segs

    # Simulate legacy pre-v1.2.0 poisoned DB rows directly in SQLite and verify get() rejects under `ja`
    now = int(time.time())
    conn = sqlite3.connect(str(cache.db_path))
    try:
        for sha, payload in (("legacy_repeat", poisoned_repeat), ("legacy_hangul", hangul_segs)):
            blob = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            conn.execute(
                "INSERT INTO asr_chunks VALUES (?, ?, ?, ?, ?, ?, ?)",
                (sig, sha, ASR_CACHE_SCHEMA_VER, sqlite3.Binary(blob), len(blob), now, now),
            )
        conn.commit()
    finally:
        conn.close()

    assert cache.get(sig, "legacy_repeat", source_lang="") is None
    assert cache.get(sig, "legacy_hangul", source_lang="") is None
    # Same Hangul row is still valid if requested with explicit Korean mode
    assert cache.get(sig, "legacy_hangul", source_lang="ko") == hangul_segs
    cache.close()


@pytest.mark.parametrize("period", [2, 3, 4])
def test_spaced_and_cycle_bisection_recovers_long_chunk(period: int) -> None:
    audio_60 = np.full(16000 * 60, 0.05, dtype=np.float32)
    phrases = [
        "本当にもうやめてください",
        "こんなの初めてなんです",
        "恥ずかしいから見ないで",
        "大丈夫だから落ち着いて",
    ][:period]
    cycle_raw = "".join(
        _moss_line(1.0 + i * 2.0, phrases[i % period]) for i in range(period * 4)
    ) + "[55.00]"

    class _BisectRecoverEngine:
        def transcribe(self, arr: np.ndarray, _prompt: str, **_kw: object) -> SimpleNamespace:
            if len(arr) == len(audio_60):
                return SimpleNamespace(
                    text=cycle_raw,
                    truncated_at_cap=False,
                    loop_detected=False,
                    generated_tokens=80,
                )
            return SimpleNamespace(
                text=_moss_line(1.0, "二分後に正常に認識されました") + "[05.00]",
                truncated_at_cap=False,
                loop_detected=False,
                generated_tokens=16,
            )

    res = transcribe_audio_with_bisect(
        _BisectRecoverEngine(),
        audio_60,
        duration_s=60.0,
        prompt="test",
        max_new_tokens=1000,
    )
    assert res.bisected is True
    assert res.degraded_ranges == []
    assert len(res.segments) == 2
