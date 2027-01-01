"""Focused unit & concurrency tests for audio preparation and bounded background prefetch."""

from __future__ import annotations

import shutil
import threading
import time
import wave
from pathlib import Path
from typing import Any

import pytest

from core.errors import AppError, JobCancelledError
from core.events import EventBus
from core.media import MediaProbeInfo, check_prefetch_disk_space, estimate_audio_extract_bytes
from core.paths import WorkspacePaths
from core.settings import SettingsManager, evaluate_settings
from core.storage import StorageProtection, clean_storage, scan_storage
from pipeline.audio import PreparedAudio, prepare_job_audio, validate_prepared_audio
from pipeline.prefetch import (
    AudioPhase,
    AudioScheduler,
    PrefetchCandidate,
    source_scope_key,
)


def _write_valid_wav(path: Path, *, duration_s: float = 1.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    nframes = max(160, int(round(duration_s * 16000)))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * nframes)
    return path


def _make_dummy_video(path: Path, payload: bytes = b"dummy-video-bytes") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return path


def test_audio_prefetch_concurrency_setting_and_auto_or_int_zero_boundary() -> None:
    def _eval(raw: str, key: str = "AUDIO_PREFETCH_CONCURRENCY") -> tuple[Any, list[str]]:
        resolved, issues = evaluate_settings({key: raw})
        msgs = [i.message for i in issues if i.key == key]
        return (resolved[key], msgs)

    assert _eval("auto") == ("auto", [])
    assert _eval("") == ("auto", [])
    assert _eval("0") == (0, [])
    assert _eval("1") == (1, [])
    assert _eval("2") == (2, [])
    assert _eval("3") == (3, [])

    # Negative clamps to 0 (NOT "auto"), >3 clamps to 3.
    val_neg, iss_neg = _eval("-1")
    assert val_neg == 0 and iss_neg and "低于最小值 0" in iss_neg[0]

    val_hi, iss_hi = _eval("4")
    assert val_hi == 3 and iss_hi and "高于最大值 3" in iss_hi[0]

    # Non-integer falls back to "auto" with consistent message (NOT "默认值 0").
    val_bad, iss_bad = _eval("abc")
    assert val_bad == "auto" and iss_bad
    assert "auto" in iss_bad[0] and "默认值 0" not in iss_bad[0]

    # Existing auto_or_int settings stay backward-compatible.
    assert _eval("0", "ASR_PARALLEL")[0] == 1
    assert _eval("99", "ASR_PARALLEL")[0] == 8
    assert _eval("auto", "ASR_PARALLEL") == ("auto", [])
    assert _eval("17", "LOCAL_TRANSLATION_PARALLEL")[0] == 16
    assert _eval("bogus", "LOCAL_TRANSLATION_PARALLEL")[0] == "auto"


def test_prefetch_auto_network_vs_local_manual_bounds_and_70_queue_cap(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import pipeline.prefetch as pf_mod

    ws = WorkspacePaths(tmp_path / "pf_cap_ws")
    ws.ensure_runtime_dirs()
    sm = SettingsManager(ws)
    snap_auto = sm.current()
    snap_3 = snap_auto.with_overrides(AUDIO_PREFETCH_CONCURRENCY=3)

    vids = [_make_dummy_video(tmp_path / "media" / f"sample-{i:02d}.mp4", f"v{i}".encode()) for i in range(70)]

    # 1. Local path under `auto` does NOT launch prefetch.
    monkeypatch.setattr(pf_mod, "is_network_media_path", lambda _p: False)
    mgr_local = AudioScheduler(
        ws,
        probe_fn=lambda *_a, **_kw: MediaProbeInfo(duration_s=10.0),
        extract_fn=lambda _v, out, **_kw: _write_valid_wav(out, duration_s=1.0),
        wav_duration_fn=lambda _p: 10.0,
    )
    try:
        cands_auto = [PrefetchCandidate(key=f"job-{i}", video_path=vids[i], snapshot=snap_auto) for i in range(5)]
        assert mgr_local.update_queue(cands_auto) == 0
        assert mgr_local.stats()["extracting"] == 0 and mgr_local.stats()["ready"] == 0
    finally:
        mgr_local.shutdown()

    # 2. Network path under `auto` launches at most 1; ready audio occupies slot until adopted.
    monkeypatch.setattr(pf_mod, "is_network_media_path", lambda _p: True)
    bus = EventBus()
    extracted_order: list[str] = []

    def _fast_extract(v: Path, out: Path, **_kw: Any) -> Path:
        extracted_order.append(v.name)
        return _write_valid_wav(out, duration_s=1.0)

    mgr_net = AudioScheduler(
        ws,
        event_bus=bus,
        probe_fn=lambda *_a, **_kw: MediaProbeInfo(duration_s=10.0),
        extract_fn=_fast_extract,
        wav_duration_fn=lambda _p: 10.0,
        disk_reserve_margin_bytes=0,
    )
    try:
        cands_net = [PrefetchCandidate(key=f"job-{i}", video_path=vids[i], snapshot=snap_auto) for i in range(10)]
        mgr_net.set_candidate_provider(lambda: cands_net)
        assert mgr_net.update_queue() == 1
        deadline = time.monotonic() + 5.0
        while mgr_net.stats()["ready"] < 1 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert mgr_net.stats()["ready"] == 1
        assert mgr_net.stats()["extracting"] == 0
        # Calling schedule() again must NOT exceed B + R <= 1.
        assert mgr_net.update_queue() == 0
        assert len(extracted_order) == 1
    finally:
        mgr_net.shutdown()

    # 3. 70 candidates with manual N=3 NEVER exceed extracting + ready <= 3.
    monkeypatch.setattr(pf_mod, "is_network_media_path", lambda _p: False)
    peak_active = 0
    cur_active = 0
    active_lock = threading.Lock()
    gate = threading.Event()

    def _gated_extract(v: Path, out: Path, **kw: Any) -> Path:
        nonlocal peak_active, cur_active
        with active_lock:
            cur_active += 1
            peak_active = max(peak_active, cur_active)
        try:
            cancel_ev = kw.get("cancel_event")
            for _ in range(100):
                if cancel_ev is not None and cancel_ev.is_set():
                    raise JobCancelledError("cancelled")
                if gate.wait(timeout=0.02):
                    break
            return _write_valid_wav(out, duration_s=1.0)
        finally:
            with active_lock:
                cur_active -= 1

    cands_70 = [
        PrefetchCandidate(key=f"job-{i:02d}", video_path=vids[i], snapshot=snap_3) for i in range(70)
    ]
    # Add non-video / export-recovery items at head to verify they are skipped.
    cands_mixed = [
        PrefetchCandidate(key="srt-0", video_path=vids[0], snapshot=snap_3, job_kind="srt"),
        PrefetchCandidate(key="rt-0", video_path=vids[1], snapshot=snap_3, job_kind="retranslate"),
        PrefetchCandidate(key="gen-0", video_path=vids[2], snapshot=snap_3, has_generation=True),
        *cands_70,
    ]
    mgr_70 = AudioScheduler(
        ws,
        probe_fn=lambda *_a, **_kw: MediaProbeInfo(duration_s=10.0),
        extract_fn=_gated_extract,
        wav_duration_fn=lambda _p: 10.0,
        disk_reserve_margin_bytes=0,
    )
    try:
        mgr_70.set_candidate_provider(lambda: cands_mixed)
        assert mgr_70.update_queue() == 3
        time.sleep(0.08)
        st = mgr_70.stats()
        assert st["extracting"] + st["ready"] <= 3
        assert peak_active <= 3
        gate.set()
        deadline = time.monotonic() + 5.0
        while mgr_70.stats()["ready"] < 3 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert mgr_70.stats()["ready"] == 3
        assert mgr_70.stats()["extracting"] == 0
        assert mgr_70.update_queue() == 0
        assert mgr_70.ready_keys() == {"job-00", "job-01", "job-02"}
    finally:
        mgr_70.shutdown()
    assert not mgr_70.session_dir.exists()


def test_prefetch_inflight_adoption_foreground_priority_and_cancel(tmp_path: Path) -> None:
    ws = WorkspacePaths(tmp_path / "pf_adopt_ws")
    ws.ensure_runtime_dirs()
    snap_2 = SettingsManager(ws).current().with_overrides(AUDIO_PREFETCH_CONCURRENCY=2)

    v0 = _make_dummy_video(tmp_path / "v0.mp4", b"video-0")
    v1 = _make_dummy_video(tmp_path / "v1.mp4", b"video-1")
    v2 = _make_dummy_video(tmp_path / "v2.mp4", b"video-2")

    started_events = {v.name: threading.Event() for v in (v0, v1, v2)}
    release_events = {v.name: threading.Event() for v in (v0, v1, v2)}
    cancelled_names: list[str] = []
    extract_counts: dict[str, int] = {}

    def _controlled_extract(v: Path, out: Path, **kw: Any) -> Path:
        extract_counts[v.name] = extract_counts.get(v.name, 0) + 1
        started_events[v.name].set()
        cancel_ev = kw.get("cancel_event")
        while not release_events[v.name].is_set():
            if cancel_ev is not None and cancel_ev.is_set():
                cancelled_names.append(v.name)
                raise JobCancelledError("cancelled")
            time.sleep(0.01)
        return _write_valid_wav(out, duration_s=1.0)

    cands = [
        PrefetchCandidate(key="j0", video_path=v0, snapshot=snap_2),
        PrefetchCandidate(key="j1", video_path=v1, snapshot=snap_2),
    ]
    mgr = AudioScheduler(
        ws,
        probe_fn=lambda *_a, **_kw: MediaProbeInfo(duration_s=10.0),
        extract_fn=_controlled_extract,
        wav_duration_fn=lambda _p: 10.0,
        disk_reserve_margin_bytes=0,
    )
    try:
        mgr.set_candidate_provider(lambda: cands)
        assert mgr.update_queue() == 2
        assert started_events["v0.mp4"].wait(timeout=3.0)
        assert started_events["v1.mp4"].wait(timeout=3.0)

        # 1. Foreground needs v2 (moved-next) while both N=2 slots are occupied -> lowest-priority (v1) is cancelled.
        release_events["v2.mp4"].set()
        prepared_v2 = mgr.acquire_audio("j2", v2, ws.jobs_tmp_dir / "j2" / "audio", snap_2)
        assert prepared_v2.wav_path.is_file()
        assert "v1.mp4" in cancelled_names
        assert extract_counts["v0.mp4"] == 1  # Higher-priority v0 kept running!

        # 2. Foreground adopts still-in-flight v0 WITHOUT spawning a second FFmpeg!
        cands.pop(0)  # j0 is now claimed by foreground
        wait_cb_called: list[bool] = []

        def _release_v0_soon() -> None:
            time.sleep(0.05)
            release_events["v0.mp4"].set()

        t_rel = threading.Thread(target=_release_v0_soon)
        t_rel.start()
        statuses: list[str] = []
        prepared_v0 = mgr.acquire_audio(
            "j0",
            v0,
            ws.jobs_tmp_dir / "j0" / "audio",
            snap_2,
            on_status=statuses.append,
            on_wait_prefetch=lambda: wait_cb_called.append(True),
        )
        t_rel.join(timeout=3.0)
        assert prepared_v0.wav_path.is_file()
        assert prepared_v0.wav_path.parent == ws.jobs_tmp_dir / "j0" / "audio"
        assert extract_counts["v0.mp4"] == 1  # No duplicate FFmpeg!
        assert wait_cb_called == [True]
        assert any("已复用后台准备的音频" in s for s in statuses)
    finally:
        for ev in release_events.values():
            ev.set()
        mgr.shutdown()


def test_prefetch_disk_reservation_across_concurrent_workers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ws = WorkspacePaths(tmp_path / "pf_disk_ws")
    ws.ensure_runtime_dirs()
    snap_3 = SettingsManager(ws).current().with_overrides(AUDIO_PREFETCH_CONCURRENCY=3)

    # Each 1000s audio ~= 32 MB. Give disk free = 2 GiB + 70 MB -> fits 2 workers, 3rd must skip!
    margin = 2 * 1024 * 1024 * 1024
    fake_free = margin + (70 * 1024 * 1024)
    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda _p: shutil._ntuple_diskusage(total=fake_free * 2, used=fake_free, free=fake_free),
    )
    est = estimate_audio_extract_bytes(1000.0)
    assert est is not None and 31_000_000 < est < 33_000_000
    assert check_prefetch_disk_space(ws.tmp_dir, est, reserved_bytes=0)[0] is True
    assert check_prefetch_disk_space(ws.tmp_dir, est, reserved_bytes=est * 2)[0] is False

    vids = [_make_dummy_video(tmp_path / f"d{i}.mp4", f"d{i}".encode()) for i in range(3)]
    gate = threading.Event()
    entered_extract: list[str] = []
    entered_lock = threading.Lock()
    bus = EventBus()

    def _hold_extract(v: Path, out: Path, **kw: Any) -> Path:
        with entered_lock:
            entered_extract.append(v.name)
        cancel_ev = kw.get("cancel_event")
        for _ in range(100):
            if cancel_ev is not None and cancel_ev.is_set():
                raise JobCancelledError("cancelled")
            if gate.wait(timeout=0.02):
                break
        return _write_valid_wav(out, duration_s=1.0)

    cands = [PrefetchCandidate(key=f"d{i}", video_path=vids[i], snapshot=snap_3) for i in range(3)]
    mgr = AudioScheduler(
        ws,
        event_bus=bus,
        probe_fn=lambda *_a, **_kw: MediaProbeInfo(duration_s=1000.0),
        extract_fn=_hold_extract,
        wav_duration_fn=lambda _p: 1000.0,
    )
    try:
        assert mgr.update_queue(cands) == 3
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            logs = [item["message"] for item in bus.recent_logs()]
            if any("临时磁盘空间不足" in m for m in logs):
                break
            time.sleep(0.02)
        with entered_lock:
            assert len(entered_extract) == 2
        assert any("临时磁盘空间不足" in item["message"] for item in bus.recent_logs())
    finally:
        gate.set()
        mgr.shutdown()


def test_prefetch_adaptive_slow_source_scope_wait_hint_invalidation_and_lock(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import pipeline.prefetch as pf_mod

    monkeypatch.setattr(pf_mod, "is_network_media_path", lambda _p: False)
    ws = WorkspacePaths(tmp_path / "pf_adapt_ws")
    ws.ensure_runtime_dirs()
    snap_auto = SettingsManager(ws).current()

    cloud_dir_a = tmp_path / "cloud_mount" / "subA"
    cloud_dir_b = tmp_path / "cloud_mount" / "subB"
    local_dir = tmp_path / "local_ssd"
    va = _make_dummy_video(cloud_dir_a / "a.mp4", b"aaa")
    vb = _make_dummy_video(cloud_dir_b / "b.mp4", b"bbb")
    vc = _make_dummy_video(local_dir / "c.mp4", b"ccc")

    # Separate directories have distinct top scopes when under different root folders,
    # or test scope isolation explicitly via monkeypatched source_scope_key.
    monkeypatch.setattr(
        pf_mod,
        "source_scope_key",
        lambda p: "scope:cloud" if "cloud_mount" in str(p) else "scope:local",
    )
    assert source_scope_key(Path(r"\\nas\media\a\1.mp4")) == "unc://nas/media"

    bus = EventBus()
    mgr = AudioScheduler(
        ws,
        event_bus=bus,
        wait_hint_min_s=0.05,
        probe_fn=lambda *_a, **_kw: MediaProbeInfo(duration_s=500.0),
        extract_fn=lambda _v, out, **_kw: (time.sleep(0.08), _write_valid_wav(out, duration_s=1.0))[1],
        wav_duration_fn=lambda _p: 500.0,
        disk_reserve_margin_bytes=0,
    )
    try:
        assert mgr.effective_concurrency_for(va, snap_auto) == (0, True)

        # Cache hit does NOT activate adaptive slow mode.
        cached_sample = PreparedAudio(
            video_path=va.resolve(),
            wav_path=tmp_path / "x.wav",
            wav_name="x.wav",
            media_fp="fp",
            media_info=MediaProbeInfo(duration_s=500.0),
            selected_ordinal=None,
            wav_dur=500.0,
            use_raw_pcm=False,
            seq_video_read=False,
            skipped_seq_for_network=False,
            config_sig=prepare_job_audio(
                va,
                tmp_path / "probe_tmp",
                snap_auto,
                probe_fn=lambda *_a, **_kw: MediaProbeInfo(duration_s=500.0),
                extract_fn=lambda _v, out, **_kw: _write_valid_wav(out, duration_s=1.0),
                wav_duration_fn=lambda _p: 500.0,
            ).config_sig,
            source_size=va.stat().st_size,
            source_mtime_ns=va.stat().st_mtime_ns,
            from_cache=True,
            extract_elapsed_s=20.0,
            estimated_bytes=1024,
        )
        mgr.record_extraction_sample(cached_sample)
        assert mgr.effective_concurrency_for(vb, snap_auto) == (0, True)

        # Real slow sample (20s for 500s audio -> 25x < 50x) activates `scope:cloud` ONLY.
        slow_sample = PreparedAudio(**{**cached_sample.__dict__, "from_cache": False, "extract_elapsed_s": 20.0})
        mgr.record_extraction_sample(slow_sample)
        assert mgr.effective_concurrency_for(vb, snap_auto) == (1, True)
        assert mgr.effective_concurrency_for(vc, snap_auto) == (0, True)

        # Start prefetch for vb and wait until extraction is in-flight; foreground waits >= 0.05s -> wait hint!
        cand_b = PrefetchCandidate(key="jb", video_path=vb, snapshot=snap_auto)
        assert mgr.update_queue([cand_b]) == 1
        deadline = time.monotonic() + 3.0
        while mgr.stats()["extracting"] < 1 and time.monotonic() < deadline:
            time.sleep(0.005)
        assert mgr.stats()["extracting"] == 1

        # Second workspace manager sees prefetch.lock busy and skips background scheduling cleanly!
        mgr_peer = AudioScheduler(
            ws,
            probe_fn=lambda *_a, **_kw: MediaProbeInfo(duration_s=500.0),
            extract_fn=lambda _v, out, **_kw: _write_valid_wav(out, duration_s=1.0),
            wav_duration_fn=lambda _p: 500.0,
            disk_reserve_margin_bytes=0,
        )
        try:
            assert mgr_peer.update_queue([PrefetchCandidate(key="peer-j", video_path=vc, snapshot=snap_auto.with_overrides(AUDIO_PREFETCH_CONCURRENCY=1))]) == 0
        finally:
            mgr_peer.shutdown()

        adopted_b = mgr.acquire_audio("jb", vb, ws.jobs_tmp_dir / "jb" / "audio", snap_auto)
        assert adopted_b.wav_path.is_file()
        # Wait hint emitted once for auto mode.
        hint_logs = [m["message"] for m in bus.recent_logs() if "AUDIO_PREFETCH_CONCURRENCY" in m["message"]]
        assert len(hint_logs) == 1

        # Validation fails when audio config or source file changes!
        assert validate_prepared_audio(adopted_b, vb, snap_auto) is True
        assert validate_prepared_audio(adopted_b, vb, snap_auto.with_overrides(AUDIO_DYNAUDNORM="0")) is False
        vb.write_bytes(b"bbb-modified-content")
        assert validate_prepared_audio(adopted_b, vb, snap_auto) is False
    finally:
        mgr.shutdown()


def test_prefetch_pause_storage_protection_failure_isolation_and_no_overwrite(tmp_path: Path) -> None:
    ws = WorkspacePaths(tmp_path / "pf_life_ws")
    ws.ensure_runtime_dirs()
    snap_2 = SettingsManager(ws).current().with_overrides(AUDIO_PREFETCH_CONCURRENCY=2)

    v_ok = _make_dummy_video(tmp_path / "ok.mp4", b"ok-video")
    v_fail = _make_dummy_video(tmp_path / "fail.mp4", b"fail-video")

    fail_calls = 0

    def _flaky_extract(v: Path, out: Path, **_kw: Any) -> Path:
        nonlocal fail_calls
        if v.name == "fail.mp4":
            fail_calls += 1
            if fail_calls == 1:
                raise AppError("AUDIO_EXTRACT_FAILED", "transient network error")
        return _write_valid_wav(out, duration_s=1.0)

    mgr = AudioScheduler(
        ws,
        probe_fn=lambda *_a, **_kw: MediaProbeInfo(duration_s=10.0),
        extract_fn=_flaky_extract,
        wav_duration_fn=lambda _p: 10.0,
        disk_reserve_margin_bytes=0,
    )
    try:
        cands = [
            PrefetchCandidate(key="paused_job", video_path=v_ok, snapshot=snap_2),
            PrefetchCandidate(key="fail_job", video_path=v_fail, snapshot=snap_2),
        ]
        assert mgr.update_queue(cands) == 2
        deadline = time.monotonic() + 5.0
        while (mgr.stats()["extracting"] > 0 or mgr.stats()["ready"] < 1) and time.monotonic() < deadline:
            time.sleep(0.02)

        # Failed prefetch does NOT retry infinitely on next schedule(), and foreground still succeeds!
        assert mgr.update_queue(cands) == 0
        assert fail_calls == 1
        fg_fail = mgr.acquire_audio("fail_job", v_fail, ws.jobs_tmp_dir / "fail_job" / "audio", snap_2)
        assert fg_fail.wav_path.is_file() and fail_calls == 2

        # Pause releases prefetch.lock and keeps ready audio; storage clean protects paused_job and cleans orphans!
        mgr.pause()
        orphan = ws.prefetch_tmp_dir / "stale-session" / "orphan_job" / "stale.wav"
        orphan.parent.mkdir(parents=True, exist_ok=True)
        orphan.write_bytes(b"stale")
        prot = StorageProtection(protected_tmp_ids=frozenset({"paused_job"}))
        scan = scan_storage(ws, snap_2, prot)
        assert scan["recommended_bytes"] >= len(b"stale")
        clean_storage(ws, snap_2, prot, categories=["temp_and_uv"])
        assert not orphan.exists()
        # Paused job's prefetched audio survived storage clean!
        paused_result = mgr.task_result("paused_job")
        assert paused_result is not None and paused_result.wav_path.is_file()

        # Pre-existing valid foreground audio is NEVER overwritten on adoption!
        fg_dir = ws.jobs_tmp_dir / "paused_job" / "audio"
        pre_existing = _write_valid_wav(fg_dir / paused_result.wav_name, duration_s=2.0)
        pre_size = pre_existing.stat().st_size
        mgr.resume()
        adopted = mgr.acquire_audio("paused_job", v_ok, fg_dir, snap_2)
        assert adopted.wav_path == pre_existing
        assert pre_existing.stat().st_size == pre_size
    finally:
        mgr.shutdown()


def test_web_runtime_prefetch_lifecycle_move_next_pause_multi_window_and_cleanup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import pipeline.prefetch as pf_mod
    import pipeline.runner as runner_mod
    from core.store import JobStore, NewJobRequest
    from web.runtime import WebRuntime

    ws = WorkspacePaths(tmp_path / "web_pf_ws")
    ws.ensure_runtime_dirs()
    sm = SettingsManager(ws)
    sm.save({"AUDIO_PREFETCH_CONCURRENCY": "2"})

    v1 = _make_dummy_video(tmp_path / "w1.mp4", b"web-video-1")
    v2 = _make_dummy_video(tmp_path / "w2.mp4", b"web-video-2")
    v3 = _make_dummy_video(tmp_path / "w3.mp4", b"web-video-3")
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    extract_calls: list[str] = []
    extract_lock = threading.Lock()
    asr_gate = threading.Event()
    asr_entered_v1 = threading.Event()

    def _fake_probe(*_a: Any, **_kw: Any) -> MediaProbeInfo:
        return MediaProbeInfo(duration_s=2.0)

    def _fake_extract(v: Path, out: Path, **_kw: Any) -> Path:
        with extract_lock:
            extract_calls.append(v.name)
        return _write_valid_wav(out, duration_s=2.0)

    monkeypatch.setattr(runner_mod, "probe_media_info", _fake_probe)
    monkeypatch.setattr(runner_mod, "extract_audio_16k_wav", _fake_extract)
    monkeypatch.setattr(pf_mod, "probe_media_info", _fake_probe)
    monkeypatch.setattr(pf_mod, "extract_audio_16k_wav", _fake_extract)

    rt = WebRuntime(paths=ws, settings=sm, start_worker=True)
    rt.prefetch._budget.reserve_margin_bytes = 0
    rt.prefetch._probe_fn = _fake_probe
    rt.prefetch._extract_fn = _fake_extract

    def _fake_asr(chunk_specs: Any, _snap: Any, **_kw: Any) -> list[dict[str, Any]]:
        if any("w1" in str(cs.wav_path) for cs in chunk_specs) or not asr_entered_v1.is_set():
            asr_entered_v1.set()
            asr_gate.wait(timeout=5.0)
        return [{"start": 0.1, "end": 1.0, "text": "テスト", "speaker": "S01"}]

    monkeypatch.setattr(rt.runner.asr_worker, "transcribe_chunks", _fake_asr)

    try:
        ids, _ = rt.submit_jobs(
            [
                NewJobRequest(video_path=v, output_dir=str(out_dir), mode="ja_only", target_lang="简体中文", backend="llamacpp")
                for v in (v1, v2, v3)
            ]
        )
        assert asr_entered_v1.wait(timeout=5.0)
        # While v1 is held in ASR, v2 & v3 must be prefetched in background (N=2).
        deadline = time.monotonic() + 5.0
        while rt.prefetch.stats()["ready"] < 2 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert rt.prefetch.stats()["ready"] == 2

        # Job statuses in SQLite stay standard (no custom `prefetching` status).
        jobs_now, _, _ = rt.store.list_jobs()
        statuses = {j["job_id"]: j["status"] for j in jobs_now}
        assert statuses[ids[0]] == "running"
        assert statuses[ids[1]] == "queued" and statuses[ids[2]] == "queued"

        # Simulate another window claiming ids[2] -> reschedule drops stale prefetch safely!
        peer_store = JobStore(ws.web_db_path, recover_interrupted=False, advance_epoch=False)
        try:
            with peer_store._tx():
                peer_store._conn.execute("UPDATE jobs SET status = 'running' WHERE job_id = ?", (ids[2],))
            rt.prefetch.update_queue()
            assert rt.prefetch.task_phase(ids[2]) is None
            assert rt.prefetch.task_phase(ids[1]) == AudioPhase.READY
            # Restore ids[2] back to queued so the batch completes cleanly.
            with peer_store._tx():
                peer_store._conn.execute("UPDATE jobs SET status = 'queued' WHERE job_id = ?", (ids[2],))
        finally:
            peer_store.close()

        # Move ids[2] next and release ASR gate -> all 3 finish cleanly, v2 reused without duplicate FFmpeg!
        rt.move_job_next(ids[2])
        asr_gate.set()
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            jobs_list, _, _ = rt.store.list_jobs()
            if all(j["status"] == "done" for j in jobs_list):
                break
            time.sleep(0.05)
        jobs_final, _, _ = rt.store.list_jobs()
        assert [j["status"] for j in jobs_final] == ["done", "done", "done"]
        assert extract_calls.count("w2.mp4") == 1
        assert any("已复用后台准备的音频" in item["message"] for item in rt.event_bus.recent_logs())
    finally:
        asr_gate.set()
        rt.shutdown()
    assert not rt.prefetch.session_dir.exists()


def test_cli_batch_prefetch_dry_run_and_ctrl_c_cancel(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    import json

    import cli.session as cli_sess_mod
    import pipeline.prefetch as pf_mod
    import pipeline.runner as runner_mod
    from cli import run_cli

    ws = WorkspacePaths(tmp_path / "cli_pf_ws")
    ws.ensure_runtime_dirs()
    v1 = _make_dummy_video(tmp_path / "c1.mp4", b"cli-vid-1")
    v2 = _make_dummy_video(tmp_path / "c2.mp4", b"cli-vid-2")
    v3 = _make_dummy_video(tmp_path / "c3.mp4", b"cli-vid-3")
    out_dir = tmp_path / "cli_out"
    out_dir.mkdir()

    # 1. `--dry-run` MUST NOT instantiate or trigger prefetch.
    def _boom_prefetch(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("dry-run must never create AudioScheduler")

    orig_pf_cls = cli_sess_mod.AudioScheduler
    monkeypatch.setattr(cli_sess_mod, "AudioScheduler", _boom_prefetch)
    assert (
        run_cli(
            [
                "run",
                str(v1),
                str(v2),
                "--mode",
                "ja_only",
                "--output-dir",
                str(out_dir),
                "--set",
                "AUDIO_PREFETCH_CONCURRENCY=2",
                "--dry-run",
                "--json",
            ],
            paths=ws,
        )
        == 0
    )
    dry_payload = json.loads(capsys.readouterr().out)
    assert dry_payload["ok"] is True and dry_payload["dry_run"] is True
    assert not ws.prefetch_tmp_dir.exists()
    monkeypatch.setattr(cli_sess_mod, "AudioScheduler", orig_pf_cls)

    # 2. Real CLI batch prefetches upcoming videos and emits compatible JSONL stream.
    extract_counts: dict[str, int] = {}
    extract_lock = threading.Lock()

    def _fake_probe(*_a: Any, **_kw: Any) -> MediaProbeInfo:
        return MediaProbeInfo(duration_s=2.0)

    def _fake_extract(v: Path, out: Path, **_kw: Any) -> Path:
        with extract_lock:
            extract_counts[v.name] = extract_counts.get(v.name, 0) + 1
        return _write_valid_wav(out, duration_s=2.0)

    monkeypatch.setattr(runner_mod, "probe_media_info", _fake_probe)
    monkeypatch.setattr(runner_mod, "extract_audio_16k_wav", _fake_extract)
    monkeypatch.setattr(pf_mod, "probe_media_info", _fake_probe)
    monkeypatch.setattr(pf_mod, "extract_audio_16k_wav", _fake_extract)
    import pipeline.audio_budget as budget_mod
    monkeypatch.setattr(budget_mod, "PREFETCH_DISK_RESERVE_BYTES", 0)
    monkeypatch.setattr(
        runner_mod.AsrWorkerManager,
        "transcribe_chunks",
        lambda _self, _specs, _snap, **_kw: (
            time.sleep(0.08),
            [{"start": 0.1, "end": 1.0, "text": "テスト", "speaker": "S01"}],
        )[1],
    )

    rc = run_cli(
        [
            "run",
            str(v1),
            str(v2),
            str(v3),
            "--mode",
            "ja_only",
            "--output-dir",
            str(out_dir),
            "--set",
            "AUDIO_PREFETCH_CONCURRENCY=2",
            "--json",
        ],
        paths=ws,
    )
    assert rc == 0
    events = [json.loads(ln) for ln in capsys.readouterr().out.splitlines() if ln.strip()]
    summary = events[-1]
    assert summary["kind"] == "summary" and summary["ok"] is True and len(summary["results"]) == 3
    assert extract_counts == {"c1.mp4": 1, "c2.mp4": 1, "c3.mp4": 1}
    assert any("已复用后台准备的音频" in str(ev.get("message") or "") for ev in events if ev.get("kind") == "log")
    # Session prefetch dir cleaned on CLI exit.
    assert not ws.prefetch_tmp_dir.exists() or not any(ws.prefetch_tmp_dir.iterdir())

    # 3. Ctrl+C (SIGINT) cancels both foreground and background prefetch and exits 130.
    bg_cancelled = threading.Event()
    bg_started = threading.Event()
    sigint_handlers: list[Any] = []
    orig_signal = cli_sess_mod.signal.signal

    def _capture_signal(sig: Any, handler: Any) -> Any:
        if sig == cli_sess_mod.signal.SIGINT and callable(handler):
            sigint_handlers.append(handler)
        return orig_signal(sig, handler)

    def _blocking_extract(v: Path, out: Path, **kw: Any) -> Path:
        cancel_ev = kw.get("cancel_event")
        if v.name != "c1.mp4":
            bg_started.set()
            while True:
                if cancel_ev is not None and cancel_ev.is_set():
                    bg_cancelled.set()
                    raise JobCancelledError("cancelled")
                time.sleep(0.01)
        return _write_valid_wav(out, duration_s=2.0)

    def _trigger_sigint_in_asr(_self: Any, _specs: Any, _snap: Any, **kw: Any) -> list[dict[str, Any]]:
        bg_started.wait(timeout=3.0)
        assert sigint_handlers
        sigint_handlers[-1](cli_sess_mod.signal.SIGINT, None)
        if kw.get("cancel_event") is not None and kw["cancel_event"].is_set():
            raise JobCancelledError("cancelled")
        return []

    monkeypatch.setattr(cli_sess_mod.signal, "signal", _capture_signal)
    monkeypatch.setattr(runner_mod, "extract_audio_16k_wav", _blocking_extract)
    monkeypatch.setattr(pf_mod, "extract_audio_16k_wav", _blocking_extract)
    monkeypatch.setattr(runner_mod.AsrWorkerManager, "transcribe_chunks", _trigger_sigint_in_asr)

    out_dir_cancel = tmp_path / "cli_out_cancel"
    out_dir_cancel.mkdir()
    rc_cancel = run_cli(
        [
            "run",
            str(v1),
            str(v2),
            "--mode",
            "ja_only",
            "--output-dir",
            str(out_dir_cancel),
            "--set",
            "AUDIO_PREFETCH_CONCURRENCY=2",
            "--json",
        ],
        paths=ws,
    )
    assert rc_cancel == 130
    assert bg_cancelled.wait(timeout=3.0)
    assert not ws.prefetch_tmp_dir.exists() or not any(ws.prefetch_tmp_dir.iterdir())


def test_audit_p1_delayed_cancel_slot_isolation_and_attempt_dir_safety(tmp_path: Path) -> None:
    """P1 #1A & #1B: unwinding workers keep slots/reservations/lock and cannot delete a rescheduled attempt."""
    ws = WorkspacePaths(tmp_path / "pf_p1_cancel_ws")
    ws.ensure_runtime_dirs()
    snap_1 = SettingsManager(ws).current().with_overrides(AUDIO_PREFETCH_CONCURRENCY=1)
    snap_2 = SettingsManager(ws).current().with_overrides(AUDIO_PREFETCH_CONCURRENCY=2)

    va = _make_dummy_video(tmp_path / "a.mp4", b"video-a")
    vb = _make_dummy_video(tmp_path / "b.mp4", b"video-b")

    # 1A: Under N=1, cancelling A while A delays exit MUST block B and keep lock/slot/reservation intact.
    a_entered = threading.Event()
    a_allow_exit = threading.Event()
    b_started = threading.Event()

    def _delayed_extract(v: Path, out: Path, **_kw: Any) -> Path:
        if v.name == "a.mp4":
            a_entered.set()
            a_allow_exit.wait(timeout=5.0)
            raise JobCancelledError("delayed cancel exit")
        b_started.set()
        return _write_valid_wav(out, duration_s=1.0)

    cand_a = PrefetchCandidate(key="ja", video_path=va, snapshot=snap_1)
    cand_b = PrefetchCandidate(key="jb", video_path=vb, snapshot=snap_1)
    mgr1 = AudioScheduler(
        ws,
        probe_fn=lambda *_a, **_kw: MediaProbeInfo(duration_s=100.0),
        extract_fn=_delayed_extract,
        wav_duration_fn=lambda _p: 100.0,
        disk_reserve_margin_bytes=0,
    )
    try:
        assert mgr1.update_queue([cand_a]) == 1
        assert a_entered.wait(timeout=3.0)
        mgr1.cancel("ja", wait_timeout_s=0.05)
        # Worker A has NOT exited yet -> slot, reservation, active flag, and lock MUST remain held!
        assert mgr1.has_active_workers() is True
        st = mgr1.stats()
        assert st["extracting"] == 1
        assert st["reserved_bytes"] > 0
        assert mgr1.is_workspace_lock_held() is True
        assert mgr1.update_queue([cand_b]) == 0
        assert not b_started.is_set()

        # Once A finishes unwinding, slot & lock release and B can start cleanly.
        mgr1.set_candidate_provider(lambda: [cand_b])
        a_allow_exit.set()
        assert b_started.wait(timeout=3.0)
        deadline = time.monotonic() + 3.0
        while mgr1.stats()["ready"] < 1 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert mgr1.stats()["ready"] == 1
        assert mgr1.stats()["extracting"] == 0
    finally:
        a_allow_exit.set()
        mgr1.shutdown()

    # 1B: Under N=2, cancelling A (delayed exit) and immediately rescheduling A creates distinct attempt dirs;
    #     when old A finally exits and cleans up, new A's ready WAV remains intact!
    attempt_num = 0
    attempt_lock = threading.Lock()
    old_entered = threading.Event()
    old_allow_exit = threading.Event()

    def _reentrant_a_extract(_v: Path, out: Path, **_kw: Any) -> Path:
        nonlocal attempt_num
        with attempt_lock:
            attempt_num += 1
            cur = attempt_num
        if cur == 1:
            old_entered.set()
            old_allow_exit.wait(timeout=5.0)
            raise JobCancelledError("old attempt unwinding")
        return _write_valid_wav(out, duration_s=1.0)

    cand_a2 = PrefetchCandidate(key="ja", video_path=va, snapshot=snap_2)
    mgr2 = AudioScheduler(
        ws,
        probe_fn=lambda *_a, **_kw: MediaProbeInfo(duration_s=10.0),
        extract_fn=_reentrant_a_extract,
        wav_duration_fn=lambda _p: 10.0,
        disk_reserve_margin_bytes=0,
    )
    try:
        assert mgr2.update_queue([cand_a2]) == 1
        assert old_entered.wait(timeout=3.0)
        mgr2.cancel("ja", wait_timeout_s=0.05)
        # Reschedule same key while old attempt is still unwinding (N=2 allows 2nd attempt).
        assert mgr2.update_queue([cand_a2]) == 1
        deadline = time.monotonic() + 3.0
        while mgr2.stats()["ready"] < 1 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert mgr2.stats()["ready"] == 1
        new_result = mgr2.task_result("ja")
        assert new_result is not None and new_result.wav_path.is_file()

        # Now let old attempt unwind and run its cleanup -> new attempt's WAV MUST survive!
        old_allow_exit.set()
        deadline = time.monotonic() + 3.0
        while mgr2.has_active_workers() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert mgr2.stats()["ready"] == 1
        assert new_result.wav_path.is_file()
    finally:
        old_allow_exit.set()
        mgr2.shutdown()


def test_audit_p1_storage_cleanup_restores_prefetch_state(tmp_path: Path) -> None:
    """P1 #2: storage cleanup resumes prefetch when idle, but preserves explicit user pause."""
    from core.store import NewJobRequest
    from web.runtime import WebRuntime

    ws = WorkspacePaths(tmp_path / "pf_p1_clean_ws")
    ws.ensure_runtime_dirs()
    sm = SettingsManager(ws)
    sm.save({"AUDIO_PREFETCH_CONCURRENCY": "2"})
    rt = WebRuntime(paths=ws, settings=sm, start_worker=False)
    try:
        # Case A: idle cleanup (prefetch was NOT paused) -> resumes prefetch after cleanup!
        assert rt.prefetch.is_paused() is False
        rt.start_storage_cleanup(["temp_and_uv"])
        deadline = time.monotonic() + 5.0
        while rt.storage_status()["cleaning"] and time.monotonic() < deadline:
            time.sleep(0.02)
        assert rt.storage_status()["cleaning"] is False
        assert rt.prefetch.is_paused() is False

        # Case B: user explicitly paused queue before cleanup -> stays paused after cleanup!
        v = _make_dummy_video(tmp_path / "paused.mp4", b"v")
        rt.submit_jobs(
            [NewJobRequest(video_path=v, output_dir=str(tmp_path), mode="ja_only", target_lang="简体中文", backend="llamacpp")]
        )
        rt.pause_all_jobs()
        assert rt.prefetch.is_paused() is True
        rt.start_storage_cleanup(["temp_and_uv"])
        deadline = time.monotonic() + 5.0
        while rt.storage_status()["cleaning"] and time.monotonic() < deadline:
            time.sleep(0.02)
        assert rt.prefetch.is_paused() is True
    finally:
        rt.shutdown()


def test_audit_p1_foreground_disk_reservation_and_adopt_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """P1 #3 & #4: foreground reserves disk before N>=2 prefetch; PermissionError on adopt falls back cleanly."""
    import pipeline.prefetch as pf_mod

    ws = WorkspacePaths(tmp_path / "pf_p1_disk_adopt_ws")
    ws.ensure_runtime_dirs()
    snap_2 = SettingsManager(ws).current().with_overrides(AUDIO_PREFETCH_CONCURRENCY=2)

    v_fg = _make_dummy_video(tmp_path / "fg.mp4", b"fg-video")
    v_bg = _make_dummy_video(tmp_path / "bg.mp4", b"bg-video")

    # P1 #3: 28800s ~= 0.86 GiB per file; free = 2.86 GiB -> fits fg + 2 GiB reserve, NOT fg + bg + 2 GiB!
    gib = 1024 * 1024 * 1024
    est_one = estimate_audio_extract_bytes(28800.0) or int(0.86 * gib)
    disk_free = [int(2.86 * gib)]
    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda _p: shutil._ntuple_diskusage(total=20 * gib, used=20 * gib - disk_free[0], free=disk_free[0]),
    )

    bus = EventBus()
    bg_extracted = threading.Event()
    fg_reserved_seen: list[int] = []

    def _track_extract(v: Path, out: Path, **_kw: Any) -> Path:
        if v.name == "bg.mp4":
            bg_extracted.set()
        else:
            fg_reserved_seen.append(mgr.stats()["reserved_bytes"])
            time.sleep(0.15)  # Keep foreground reservation alive while background probes & checks space!
            disk_free[0] -= est_one  # Simulate written 0.86 GiB audio now occupying real disk space.
        return _write_valid_wav(out, duration_s=1.0)

    cand_bg = PrefetchCandidate(key="j_bg", video_path=v_bg, snapshot=snap_2)
    mgr = AudioScheduler(
        ws,
        event_bus=bus,
        candidate_provider=lambda: [cand_bg],
        probe_fn=lambda *_a, **_kw: MediaProbeInfo(duration_s=28800.0),
        extract_fn=_track_extract,
        wav_duration_fn=lambda _p: 28800.0,
    )
    try:
        res_fg = mgr.acquire_audio("j_fg", v_fg, ws.jobs_tmp_dir / "j_fg" / "audio", snap_2)
        assert res_fg.wav_path.is_file()
        assert fg_reserved_seen and fg_reserved_seen[0] >= est_one
        deadline = time.monotonic() + 3.0
        while mgr.has_active_workers() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert not bg_extracted.is_set()
        assert any("临时磁盘空间不足" in item["message"] for item in bus.recent_logs())
    finally:
        mgr.shutdown()

    # P1 #4: PermissionError during adoption falls back to foreground extraction instead of failing job!
    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda _p: shutil._ntuple_diskusage(total=20 * gib, used=0, free=20 * gib),
    )
    extract_calls = 0

    def _counting_extract(_v: Path, out: Path, **_kw: Any) -> Path:
        nonlocal extract_calls
        extract_calls += 1
        return _write_valid_wav(out, duration_s=1.0)

    mgr_adopt = AudioScheduler(
        ws,
        probe_fn=lambda *_a, **_kw: MediaProbeInfo(duration_s=10.0),
        extract_fn=_counting_extract,
        wav_duration_fn=lambda _p: 10.0,
        disk_reserve_margin_bytes=0,
    )
    try:
        assert mgr_adopt.update_queue([PrefetchCandidate(key="j_perm", video_path=v_fg, snapshot=snap_2)]) == 1
        deadline = time.monotonic() + 3.0
        while mgr_adopt.stats()["ready"] < 1 and time.monotonic() < deadline:
            time.sleep(0.02)
        attempt_dir = mgr_adopt.task_work_dir("j_perm")
        assert attempt_dir is not None and attempt_dir.is_dir()

        monkeypatch.setattr(
            pf_mod,
            "replace_atomically",
            lambda *_a, **_kw: (_ for _ in ()).throw(PermissionError("AV handle lock")),
        )
        warns: list[str] = []
        res_fallback = mgr_adopt.acquire_audio(
            "j_perm",
            v_fg,
            ws.jobs_tmp_dir / "j_perm" / "audio",
            snap_2,
            on_warning=warns.append,
        )
        assert res_fallback.wav_path.is_file()
        assert extract_calls == 2  # 1 background + 1 fallback foreground!
        assert not attempt_dir.exists()
        assert any("回退常规提取" in w for w in warns)
    finally:
        mgr_adopt.shutdown()


def test_audit_p2_large_file_fingerprint_event_loop_and_cli_bounds(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """P2 #5, #6, #7: >8 MiB same-size/mtime tamper detected; pause-all non-blocking; CLI N=0 & window cap."""
    import asyncio
    import os

    import httpx

    import cli.session as cli_sess_mod
    from cli import run_cli
    from core.store import NewJobRequest
    from pipeline.runner import JobRunResult, PipelineRunner
    from web.app import create_app

    ws = WorkspacePaths(tmp_path / "pf_p2_ws")
    ws.ensure_runtime_dirs()
    snap = SettingsManager(ws).current()

    # P2 #5: >8 MiB file modified at byte 0 with identical size and preserved mtime_ns MUST fail validation!
    big_vid = tmp_path / "big_9mb.mp4"
    big_vid.write_bytes(b"A" + (b"\x00" * (9 * 1024 * 1024)))
    orig_stat = big_vid.stat()
    prepared_big = prepare_job_audio(
        big_vid,
        tmp_path / "big_audio",
        snap,
        probe_fn=lambda *_a, **_kw: MediaProbeInfo(duration_s=10.0),
        extract_fn=lambda _v, out, **_kw: _write_valid_wav(out, duration_s=1.0),
        wav_duration_fn=lambda _p: 10.0,
    )
    assert validate_prepared_audio(prepared_big, big_vid, snap) is True

    with big_vid.open("r+b") as fh:
        fh.seek(0)
        fh.write(b"B")
    os.utime(big_vid, ns=(orig_stat.st_atime_ns, orig_stat.st_mtime_ns))
    assert big_vid.stat().st_size == orig_stat.st_size
    assert big_vid.stat().st_mtime_ns == orig_stat.st_mtime_ns
    assert validate_prepared_audio(prepared_big, big_vid, snap) is False

    # P2 #6: POST /api/jobs/pause-all runs in worker thread and does NOT block asyncio event loop.
    sm = SettingsManager(ws)
    sm.save({"AUDIO_PREFETCH_CONCURRENCY": "1"})
    app = create_app(paths=ws, settings=sm, start_background_probes=False, start_worker=False)
    rt = app.state.runtime
    delayed_started = threading.Event()

    def _slow_exit_extract(_v: Path, out: Path, **_kw: Any) -> Path:
        delayed_started.set()
        time.sleep(0.25)
        raise JobCancelledError("delayed stop")

    rt.prefetch._probe_fn = lambda *_a, **_kw: MediaProbeInfo(duration_s=10.0)
    rt.prefetch._extract_fn = _slow_exit_extract
    rt.prefetch._budget.reserve_margin_bytes = 0
    v_loop = _make_dummy_video(tmp_path / "loop.mp4", b"loop")
    rt.submit_jobs(
        [NewJobRequest(video_path=v_loop, output_dir=str(tmp_path), mode="ja_only", target_lang="简体中文", backend="llamacpp")]
    )
    assert rt.prefetch.update_queue([PrefetchCandidate(key="loop_k", video_path=v_loop, snapshot=sm.current())]) == 1
    assert delayed_started.wait(timeout=3.0)

    timer_elapsed: list[float] = []

    async def _check_non_blocking() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://127.0.0.1:2233",
            headers={"Origin": "http://127.0.0.1:2233"},
        ) as client:
            async def _ping_loop() -> None:
                t0 = time.perf_counter()
                await asyncio.sleep(0.02)
                timer_elapsed.append(time.perf_counter() - t0)

            res, _ = await asyncio.gather(client.post("/api/jobs/pause-all"), _ping_loop())
            assert res.status_code == 200

    try:
        asyncio.run(_check_non_blocking())
    finally:
        rt.shutdown()
    assert timer_elapsed and timer_elapsed[0] < 0.12

    # P2 #7: CLI skips AudioScheduler when AUDIO_PREFETCH_CONCURRENCY=0, and caps candidate window to 16.
    ws_cli = WorkspacePaths(tmp_path / "pf_p2_cli_ws")
    ws_cli.ensure_runtime_dirs()
    vids_25 = [_make_dummy_video(tmp_path / "batch25" / f"s{i:02d}.mp4", f"b{i}".encode()) for i in range(25)]
    out_dir = tmp_path / "batch25_out"
    out_dir.mkdir()

    def _done_exec(self: PipelineRunner, job_id: str, **kw: Any) -> JobRunResult:
        claimed = kw["claimed_job"]
        self.store.finish_run(job_id, str(claimed["run_id"]), status="done", subtitle_cue_count=1, duration_s=0.01)
        return JobRunResult(job_id=job_id, run_id=str(claimed["run_id"]), status="done", srt_path="", cue_count=1, duration_s=0.01)

    monkeypatch.setattr(PipelineRunner, "execute_job", _done_exec)

    orig_pf_cls = cli_sess_mod.AudioScheduler
    monkeypatch.setattr(
        cli_sess_mod,
        "AudioScheduler",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("N=0 must not construct AudioScheduler")),
    )
    rc0 = run_cli(
        [
            "run",
            str(vids_25[0]),
            str(vids_25[1]),
            "--mode",
            "ja_only",
            "--output-dir",
            str(out_dir),
            "--set",
            "AUDIO_PREFETCH_CONCURRENCY=0",
            "--json",
        ],
        paths=ws_cli,
    )
    assert rc0 == 0
    _ = capsys.readouterr()

    seen_window_sizes: list[int] = []
    seen_unique_snaps: list[int] = []

    class _SpyPrefetch(orig_pf_cls):
        def __init__(self, *a: Any, **kw: Any) -> None:
            super().__init__(*a, **kw)
            prov = kw.get("candidate_provider")
            if prov is not None:
                cands = prov()
                seen_window_sizes.append(len(cands))
                seen_unique_snaps.append(len({id(c.snapshot) for c in cands}))

    monkeypatch.setattr(cli_sess_mod, "AudioScheduler", _SpyPrefetch)
    out_dir2 = tmp_path / "batch25_out2"
    out_dir2.mkdir()
    rc25 = run_cli(
        [
            "run",
            *[str(v) for v in vids_25],
            "--mode",
            "ja_only",
            "--output-dir",
            str(out_dir2),
            "--set",
            "AUDIO_PREFETCH_CONCURRENCY=2",
            "--json",
        ],
        paths=ws_cli,
    )
    assert rc25 == 0
    _ = capsys.readouterr()
    assert seen_window_sizes == [16]
    assert seen_unique_snaps == [1]


def test_audit_round2_strict_slot_wait_probe_gate_cancel_last_paused_and_claim_protection(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Round-2 audit: P1-1 strict slot wait, P1-2 probe gate, P2-1 last-paused cancel, P2-2 claim protection."""
    import pipeline.prefetch as pf_mod
    from core.store import NewJobRequest
    from web.runtime import WebRuntime

    ws = WorkspacePaths(tmp_path / "pf_r2_ws")
    ws.ensure_runtime_dirs()

    # --- P1-1 (a): N=1 with already-cancelled unwinding worker -> foreground MUST wait; peak simultaneous == 1 ---
    snap_1 = SettingsManager(ws).current().with_overrides(AUDIO_PREFETCH_CONCURRENCY=1)
    v_bg = _make_dummy_video(tmp_path / "r2_bg.mp4", b"bg")
    v_fg = _make_dummy_video(tmp_path / "r2_fg.mp4", b"fg")

    cur_active = 0
    peak_active = 0
    act_lock = threading.Lock()
    bg_entered = threading.Event()
    bg_release = threading.Event()

    def _tracked_extract(v: Path, out: Path, **_kw: Any) -> Path:
        nonlocal cur_active, peak_active
        with act_lock:
            cur_active += 1
            peak_active = max(peak_active, cur_active)
        try:
            if v.name == "r2_bg.mp4":
                bg_entered.set()
                bg_release.wait(timeout=5.0)
                raise JobCancelledError("bg unwinding")
            return _write_valid_wav(out, duration_s=1.0)
        finally:
            with act_lock:
                cur_active -= 1

    mgr = AudioScheduler(
        ws,
        probe_fn=lambda *_a, **_kw: MediaProbeInfo(duration_s=10.0),
        extract_fn=_tracked_extract,
        wav_duration_fn=lambda _p: 10.0,
        disk_reserve_margin_bytes=0,
    )
    try:
        assert mgr.update_queue([PrefetchCandidate(key="bg1", video_path=v_bg, snapshot=snap_1)]) == 1
        assert bg_entered.wait(timeout=3.0)
        # Cancel bg1 without waiting for exit (bg1 stays in _inflight_workers).
        mgr.cancel("bg1", wait_timeout_s=0.02)
        assert mgr.has_active_workers() is True

        def _release_soon() -> None:
            time.sleep(0.15)
            bg_release.set()

        t_rel = threading.Thread(target=_release_soon)
        t_rel.start()
        t0 = time.perf_counter()
        res_fg = mgr.acquire_audio("fg1", v_fg, ws.jobs_tmp_dir / "fg1" / "audio", snap_1)
        waited = time.perf_counter() - t0
        t_rel.join(timeout=3.0)
        assert res_fg.wav_path.is_file()
        assert waited >= 0.10
        assert peak_active == 1
    finally:
        bg_release.set()
        mgr.shutdown()

    # --- P1-1 (c): `auto` mode network bg running, local fg (eff_n=0) inserted -> evicts & waits; peak == 1 ---
    snap_auto = SettingsManager(ws).current()
    monkeypatch.setattr(pf_mod, "is_network_media_path", lambda p: "r2_bg" in str(p))
    cur_active = 0
    peak_active = 0
    bg_entered.clear()
    bg_release.clear()

    def _auto_extract(v: Path, out: Path, **kw: Any) -> Path:
        nonlocal cur_active, peak_active
        with act_lock:
            cur_active += 1
            peak_active = max(peak_active, cur_active)
        try:
            if v.name == "r2_bg.mp4":
                bg_entered.set()
                cancel_ev = kw.get("cancel_event")
                while cancel_ev is not None and not cancel_ev.is_set():
                    time.sleep(0.01)
                time.sleep(0.10)  # Delayed unwind after cancel
                raise JobCancelledError("net bg cancelled")
            return _write_valid_wav(out, duration_s=1.0)
        finally:
            with act_lock:
                cur_active -= 1

    mgr_auto = AudioScheduler(
        ws,
        probe_fn=lambda *_a, **_kw: MediaProbeInfo(duration_s=10.0),
        extract_fn=_auto_extract,
        wav_duration_fn=lambda _p: 10.0,
        disk_reserve_margin_bytes=0,
    )
    try:
        assert mgr_auto.update_queue([PrefetchCandidate(key="net_bg", video_path=v_bg, snapshot=snap_auto)]) == 1
        assert bg_entered.wait(timeout=3.0)
        res_local = mgr_auto.acquire_audio("loc_fg", v_fg, ws.jobs_tmp_dir / "loc_fg" / "audio", snap_auto)
        assert res_local.wav_path.is_file()
        assert peak_active == 1
    finally:
        mgr_auto.shutdown()
    monkeypatch.setattr(pf_mod, "is_network_media_path", lambda _p: False)

    # --- P1-2: external schedule() during foreground ffprobe is gated until foreground registers disk budget ---
    snap_2 = SettingsManager(ws).current().with_overrides(AUDIO_PREFETCH_CONCURRENCY=2)
    gib = 1024 * 1024 * 1024
    est_one = estimate_audio_extract_bytes(28800.0) or int(0.86 * gib)
    disk_free = [int(2.86 * gib)]
    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda _p: shutil._ntuple_diskusage(total=20 * gib, used=20 * gib - disk_free[0], free=disk_free[0]),
    )
    probe_entered = threading.Event()
    probe_release = threading.Event()
    ext_bg_started = threading.Event()

    def _gated_probe(v: Path, **_kw: Any) -> MediaProbeInfo:
        if v.name == "r2_fg.mp4":
            probe_entered.set()
            probe_release.wait(timeout=5.0)
        return MediaProbeInfo(duration_s=28800.0)

    def _budget_extract(v: Path, out: Path, **_kw: Any) -> Path:
        if v.name == "r2_bg.mp4":
            ext_bg_started.set()
        else:
            time.sleep(0.10)
            disk_free[0] -= est_one
        return _write_valid_wav(out, duration_s=1.0)

    cand_ext_bg = PrefetchCandidate(key="ext_bg", video_path=v_bg, snapshot=snap_2)
    mgr_probe = AudioScheduler(
        ws,
        candidate_provider=lambda: [cand_ext_bg],
        probe_fn=_gated_probe,
        extract_fn=_budget_extract,
        wav_duration_fn=lambda _p: 28800.0,
    )
    try:
        fg_err: list[BaseException] = []

        def _run_fg() -> None:
            try:
                mgr_probe.acquire_audio("ext_fg", v_fg, ws.jobs_tmp_dir / "ext_fg" / "audio", snap_2)
            except BaseException as exc:
                fg_err.append(exc)

        t_fg = threading.Thread(target=_run_fg)
        t_fg.start()
        assert probe_entered.wait(timeout=3.0)
        # External submit/schedule while foreground is in ffprobe MUST be blocked (returns 0)!
        assert mgr_probe.update_queue([cand_ext_bg]) == 0
        probe_release.set()
        t_fg.join(timeout=5.0)
        assert not fg_err
        deadline = time.monotonic() + 3.0
        while mgr_probe.has_active_workers() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert not ext_bg_started.is_set()
    finally:
        probe_release.set()
        mgr_probe.shutdown()

    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda _p: shutil._ntuple_diskusage(total=20 * gib, used=0, free=20 * gib),
    )

    # --- P2-1: cancelling the last paused job automatically unpauses prefetch for new queues ---
    ws_p21 = WorkspacePaths(tmp_path / "pf_p21_ws")
    ws_p21.ensure_runtime_dirs()
    sm_p21 = SettingsManager(ws_p21)
    sm_p21.save({"AUDIO_PREFETCH_CONCURRENCY": "2"})
    rt_p21 = WebRuntime(paths=ws_p21, settings=sm_p21, start_worker=False)
    try:
        ids_p, _ = rt_p21.submit_jobs(
            [NewJobRequest(video_path=v_fg, output_dir=str(tmp_path), mode="ja_only", target_lang="简体中文", backend="llamacpp")]
        )
        rt_p21.pause_all_jobs()
        assert rt_p21.store.has_paused_jobs() is True
        assert rt_p21.prefetch.is_paused() is True

        rt_p21.cancel_or_delete_job(ids_p[0])
        assert rt_p21.store.has_paused_jobs() is False
        assert rt_p21.prefetch.is_paused() is False
    finally:
        rt_p21.shutdown()

    # --- P2-2: claiming a job protects its ready prefetch from concurrent submit_jobs() -> schedule() ---
    ws_p22 = WorkspacePaths(tmp_path / "pf_p22_ws")
    ws_p22.ensure_runtime_dirs()
    sm_p22 = SettingsManager(ws_p22)
    sm_p22.save({"AUDIO_PREFETCH_CONCURRENCY": "2"})
    rt_p22 = WebRuntime(paths=ws_p22, settings=sm_p22, start_worker=False)
    rt_p22.prefetch._probe_fn = lambda *_a, **_kw: MediaProbeInfo(duration_s=10.0)
    rt_p22.prefetch._extract_fn = lambda _v, out, **_kw: _write_valid_wav(out, duration_s=1.0)
    rt_p22.prefetch._wav_duration_fn = lambda _p: 10.0
    rt_p22.prefetch._budget.reserve_margin_bytes = 0
    rt_p22.prefetch.set_candidate_provider(
        lambda: [
            PrefetchCandidate(
                key=str(j["job_id"]),
                video_path=Path(str(j["video_path"])),
                snapshot=sm_p22.current(),
            )
            for j in rt_p22.store.list_queued_jobs(limit=16)
        ]
    )
    try:
        v_c = _make_dummy_video(tmp_path / "r2_c.mp4", b"vc")
        ids_q, _ = rt_p22.submit_jobs(
            [NewJobRequest(video_path=v_bg, output_dir=str(tmp_path), mode="ja_only", target_lang="简体中文", backend="llamacpp")]
        )
        jid_b = ids_q[0]
        assert rt_p22.prefetch.update_queue(
            [PrefetchCandidate(key=jid_b, video_path=v_bg, snapshot=sm_p22.current())]
        ) == 1
        deadline = time.monotonic() + 3.0
        while rt_p22.prefetch.stats()["ready"] < 1 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert rt_p22.prefetch.task_phase(jid_b) == AudioPhase.READY

        # Claim jid_b (disappears from queued) and claim foreground, then submit new job C + run schedule().
        claimed_b = rt_p22.store.claim_next_queued_job()
        assert claimed_b is not None and claimed_b["job_id"] == jid_b
        rt_p22.prefetch.claim_foreground(jid_b, needs_audio=True)
        try:
            ids_c, _ = rt_p22.submit_jobs(
                [NewJobRequest(video_path=v_c, output_dir=str(tmp_path), mode="ja_only", target_lang="简体中文", backend="llamacpp")]
            )
            rt_p22.prefetch.update_queue(
                [PrefetchCandidate(key=ids_c[0], video_path=v_c, snapshot=sm_p22.current())]
            )
            # jid_b's prefetched entry & WAV MUST remain intact!
            assert rt_p22.prefetch.task_phase(jid_b) == AudioPhase.READY
            res_b_ready = rt_p22.prefetch.task_result(jid_b)
            assert res_b_ready is not None
            assert res_b_ready.wav_path.is_file()

            # Adopting jid_b reuses background WAV without re-extracting!
            fg_called: list[bool] = []
            adopted = rt_p22.prefetch.acquire_audio(
                jid_b,
                v_bg,
                ws_p22.jobs_tmp_dir / jid_b / "audio",
                sm_p22.current(),
                extract_fn=lambda *_a, **_kw: (fg_called.append(True), tmp_path / "nope.wav")[1],
            )
            assert adopted.wav_path.is_file()
            assert fg_called == []
        finally:
            rt_p22.prefetch.release_foreground(jid_b)
    finally:
        rt_p22.shutdown()


def test_audit_round3_foreground_disk_priority_claim_gate_hol_brake_and_ready_reclaim(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Round-3 audit: P1-A claim-to-probe gate + Tier-1 cancel; P1-B HOL brake + Tier-2 ready reclaim + hard error."""
    from core.store import NewJobRequest
    from web.runtime import WebRuntime

    mib = 1024 * 1024
    gib = 1024 * mib

    ws = WorkspacePaths(tmp_path / "pf_r3_ws")
    ws.ensure_runtime_dirs()
    sm = SettingsManager(ws)
    sm.save({"AUDIO_PREFETCH_CONCURRENCY": "2"})
    snap_2 = sm.current()

    va = _make_dummy_video(tmp_path / "a_1h.mp4", b"va")
    vb = _make_dummy_video(tmp_path / "b_28h.mp4", b"vb")
    vc = _make_dummy_video(tmp_path / "c_26h.mp4", b"vc")

    dur_map = {
        "a_1h.mp4": 3600.0,       # ~110 MiB
        "b_28h.mp4": 28 * 3600.0,  # ~3,076 MiB
        "c_26h.mp4": 26 * 3600.0,  # ~2,856 MiB
    }
    est_b = estimate_audio_extract_bytes(dur_map["b_28h.mp4"])
    est_c = estimate_audio_extract_bytes(dur_map["c_26h.mp4"])
    assert est_b is not None and est_c is not None

    # --- P1-A: after claim with `needs_probe=True`, external submit/schedule MUST NOT launch before probe ---
    rt_a = WebRuntime(paths=ws, settings=sm, start_worker=False)
    rt_a.prefetch._probe_fn = lambda v, **_kw: MediaProbeInfo(duration_s=dur_map.get(v.name, 3600.0))
    rt_a.prefetch._extract_fn = lambda _v, out, **_kw: _write_valid_wav(out, duration_s=1.0)
    rt_a.prefetch._wav_duration_fn = lambda _p: 3600.0
    try:
        ids_a, _ = rt_a.submit_jobs(
            [NewJobRequest(video_path=va, output_dir=str(tmp_path), mode="ja_only", target_lang="简体中文", backend="llamacpp")]
        )
        claimed_a = rt_a.store.claim_next_queued_job()
        assert claimed_a is not None
        rt_a.prefetch.claim_foreground(ids_a[0], needs_audio=True)
        try:
            ids_b, _ = rt_a.submit_jobs(
                [NewJobRequest(video_path=vb, output_dir=str(tmp_path), mode="ja_only", target_lang="简体中文", backend="llamacpp")]
            )
            assert (
                rt_a.prefetch.update_queue([PrefetchCandidate(key=ids_b[0], video_path=vb, snapshot=snap_2)])
                == 0
            )
        finally:
            rt_a.prefetch.release_foreground(ids_a[0])
    finally:
        rt_a.shutdown()

    # --- P1-B (1): Head-of-line low-disk brake prevents C(26h) from leapfrogging B(28h) ---
    # Disk free = 5,000 MiB: B needs 3,076 + 2,048 = 5,124 MiB (fails), C needs 2,856 + 2,048 = 4,904 MiB (would fit!).
    disk_free = [5000 * mib]
    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda _p: shutil._ntuple_diskusage(total=20 * gib, used=20 * gib - disk_free[0], free=disk_free[0]),
    )
    c_extracted = threading.Event()
    mgr_hol = AudioScheduler(
        ws,
        probe_fn=lambda v, **_kw: MediaProbeInfo(duration_s=dur_map[v.name]),
        extract_fn=lambda v, out, **_kw: (c_extracted.set() if v.name == "c_26h.mp4" else None, _write_valid_wav(out, duration_s=1.0))[1],
        wav_duration_fn=lambda _p: 3600.0,
    )
    try:
        cand_b = PrefetchCandidate(key="jb", video_path=vb, snapshot=snap_2)
        cand_c = PrefetchCandidate(key="jc", video_path=vc, snapshot=snap_2)
        # First schedule under N=1-equivalent (only B runs first, hits low_disk_space).
        assert mgr_hol.update_queue([cand_b]) == 1
        deadline = time.monotonic() + 3.0
        while mgr_hol.has_active_workers() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert mgr_hol.task_phase("jb") == AudioPhase.PLANNED
        # Subsequent schedule with [B, C] MUST stop at B and NOT leapfrog to prefetch C!
        mgr_hol.update_queue([cand_b, cand_c])
        deadline = time.monotonic() + 3.0
        while mgr_hol.has_active_workers() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert not c_extracted.is_set()
        assert mgr_hol.stats()["ready"] == 0
    finally:
        mgr_hol.shutdown()

    # --- P1-B (2): Tier-2 reclaims already-ready C(26h) so foreground B(28h) succeeds ---
    # Start with 5,133 MiB free -> C prefetches (uses ~2,856 MiB -> 2,277 MiB left).
    # Then foreground B needs 3,076 MiB (> 2,277 MiB) -> reclaims C (frees 2,856 MiB -> 5,133 MiB) -> B succeeds!
    disk_free[0] = 5133 * mib
    c_work_dir_holder: list[Path] = []

    def _reclaim_extract(v: Path, out: Path, **_kw: Any) -> Path:
        if v.name == "c_26h.mp4":
            disk_free[0] -= est_c
        return _write_valid_wav(out, duration_s=1.0)

    orig_cleanup = __import__("pipeline.prefetch", fromlist=["_cleanup_attempt_dir"])._cleanup_attempt_dir

    def _spy_cleanup(attempt_dir: Path, *, stop_at: Path) -> None:
        if c_work_dir_holder and attempt_dir == c_work_dir_holder[0] and attempt_dir.exists():
            disk_free[0] += est_c  # Simulate OS reclaiming C's 2,856 MiB WAV upon deletion!
        orig_cleanup(attempt_dir, stop_at=stop_at)

    import pipeline.prefetch as pf_mod

    monkeypatch.setattr(pf_mod, "_cleanup_attempt_dir", _spy_cleanup)
    mgr_rec = AudioScheduler(
        ws,
        probe_fn=lambda v, **_kw: MediaProbeInfo(duration_s=dur_map[v.name]),
        extract_fn=_reclaim_extract,
        wav_duration_fn=lambda _p: dur_map["b_28h.mp4"],
    )
    try:
        cand_c2 = PrefetchCandidate(key="jc_ready", video_path=vc, snapshot=snap_2)
        assert mgr_rec.update_queue([cand_c2]) == 1
        deadline = time.monotonic() + 3.0
        while mgr_rec.stats()["ready"] < 1 and time.monotonic() < deadline:
            time.sleep(0.02)
        c_dir = mgr_rec.task_work_dir("jc_ready")
        assert c_dir is not None
        c_work_dir_holder.append(c_dir)
        assert disk_free[0] < est_b  # ~2,277 MiB < 3,076 MiB!

        # Foreground B reclaims C's ready WAV and completes extraction cleanly!
        res_b = mgr_rec.acquire_audio("jb_fg", vb, ws.jobs_tmp_dir / "jb_fg" / "audio", snap_2)
        assert res_b.wav_path.is_file()
        assert mgr_rec.stats()["ready"] == 0
        assert not c_work_dir_holder[0].exists()
    finally:
        mgr_rec.shutdown()

    # --- P1-B (3): When disk STILL cannot fit foreground even with zero prefetch -> INSUFFICIENT_DISK_SPACE ---
    disk_free[0] = 2277 * mib
    mgr_full = AudioScheduler(
        ws,
        probe_fn=lambda v, **_kw: MediaProbeInfo(duration_s=dur_map[v.name]),
        extract_fn=lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("ffmpeg must not run on insufficient disk")),
        wav_duration_fn=lambda _p: dur_map["b_28h.mp4"],
    )
    try:
        with pytest.raises(AppError) as disk_exc:
            mgr_full.acquire_audio("jb_full", vb, ws.jobs_tmp_dir / "jb_full" / "audio", snap_2)
        assert disk_exc.value.code == "INSUFFICIENT_DISK_SPACE"
    finally:
        mgr_full.shutdown()


def test_audit_round4_cli_single_wav_disk_guard_pcm_budget_parity_and_same_batch_hol(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Round-4 audit: CLI N=0/single-file WAV disk check, 36h PCM 16 MiB parity, same-batch [B, C] HOL check."""
    import json

    import core.media as media_mod
    import pipeline.prefetch as pf_mod
    import pipeline.runner as runner_mod
    from cli import run_cli

    mib = 1024 * 1024
    gib = 1024 * mib
    ws = WorkspacePaths(tmp_path / "pf_r4_ws")
    ws.ensure_runtime_dirs()

    # 1. CLI single-file (`N=1`) & two-file (`N=0`) MUST fail with INSUFFICIENT_DISK_SPACE without running FFmpeg!
    v8a = _make_dummy_video(tmp_path / "v8a.mp4", b"v8a")
    v8b = _make_dummy_video(tmp_path / "v8b.mp4", b"v8b")
    out_dir = tmp_path / "cli_disk_out"
    out_dir.mkdir()
    monkeypatch.setattr(media_mod, "find_media_tool", lambda name, _p=None: tmp_path / f"{name}.exe")
    monkeypatch.setattr(runner_mod, "probe_media_info", lambda *_a, **_kw: MediaProbeInfo(duration_s=8 * 3600.0))
    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda _p: shutil._ntuple_diskusage(total=10 * gib, used=10 * gib - 128 * mib, free=128 * mib),
    )
    monkeypatch.setattr(
        media_mod,
        "run_cancellable_command",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("ffmpeg must not launch when disk < WAV budget")),
    )

    rc_single = run_cli(
        ["run", str(v8a), "--mode", "ja_only", "--output-dir", str(out_dir), "--set", "AUDIO_PREFETCH_CONCURRENCY=1", "--json"],
        paths=ws,
    )
    assert rc_single == 4
    single_sum = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert single_sum["results"][0]["error_code"] == "INSUFFICIENT_DISK_SPACE"

    rc_n0 = run_cli(
        [
            "run",
            str(v8a),
            str(v8b),
            "--mode",
            "ja_only",
            "--output-dir",
            str(out_dir),
            "--set",
            "AUDIO_PREFETCH_CONCURRENCY=0",
            "--json",
        ],
        paths=ws,
    )
    assert rc_n0 == 4
    n0_sum = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert n0_sum["results"][0]["error_code"] == "INSUFFICIENT_DISK_SPACE"

    # 2. 36h ultra-long PCM with `free = est + 264 MiB` (inside old 16 MiB gap!) reclaims 220 MiB ready prefetch
    #    using the exact same `compute_foreground_audio_min_free_bytes` formula as `core.media`.
    dur_36h = 36 * 3600.0
    est_36h = estimate_audio_extract_bytes(dur_36h)
    assert est_36h is not None
    min_free_36h = media_mod.compute_foreground_audio_min_free_bytes(
        raw_pcm=True, duration_s=dur_36h, audio_duration_s=dur_36h, est_bytes=est_36h
    )
    assert min_free_36h == est_36h + (16 * mib) + media_mod.RAW_PCM_DISK_MARGIN_BYTES

    snap_2 = SettingsManager(ws).current().with_overrides(AUDIO_PREFETCH_CONCURRENCY=2)
    v36 = _make_dummy_video(tmp_path / "v36.mp4", b"v36")
    v_ready = _make_dummy_video(tmp_path / "v_ready.mp4", b"v_ready")
    reclaim_bytes = 220 * mib
    disk_free = [10 * gib]
    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda _p: shutil._ntuple_diskusage(total=20 * gib, used=20 * gib - disk_free[0], free=disk_free[0]),
    )
    ready_dir_holder: list[Path] = []
    orig_cleanup = pf_mod._cleanup_attempt_dir

    def _reclaim_spy(attempt_dir: Path, *, stop_at: Path) -> None:
        if ready_dir_holder and attempt_dir == ready_dir_holder[0] and attempt_dir.exists():
            disk_free[0] += reclaim_bytes
        orig_cleanup(attempt_dir, stop_at=stop_at)

    monkeypatch.setattr(pf_mod, "_cleanup_attempt_dir", _reclaim_spy)
    mgr_pcm = AudioScheduler(
        ws,
        probe_fn=lambda v, **_kw: MediaProbeInfo(duration_s=dur_36h if v.name == "v36.mp4" else 3600.0),
        extract_fn=lambda _v, out, **_kw: (
            out.parent.mkdir(parents=True, exist_ok=True),
            out.write_bytes(b"\x00\x00" * 16000) if out.suffix == ".pcm" else _write_valid_wav(out, duration_s=1.0),
            out,
        )[2],
        wav_duration_fn=lambda _p: dur_36h,
    )
    try:
        assert mgr_pcm.update_queue([PrefetchCandidate(key="r_cand", video_path=v_ready, snapshot=snap_2)]) == 1
        deadline = time.monotonic() + 3.0
        while mgr_pcm.stats()["ready"] < 1 and time.monotonic() < deadline:
            time.sleep(0.02)
        r_dir = mgr_pcm.task_work_dir("r_cand")
        assert r_dir is not None
        ready_dir_holder.append(r_dir)
        # Set free = est_36h + 264 MiB (between old 256 MiB and unified 272 MiB!)
        disk_free[0] = est_36h + (264 * mib)
        res_36 = mgr_pcm.acquire_audio("fg_36", v36, ws.jobs_tmp_dir / "fg_36" / "audio", snap_2)
        assert res_36.wav_path.is_file()
        assert mgr_pcm.stats()["ready"] == 0
        assert not ready_dir_holder[0].exists()
        assert disk_free[0] >= min_free_36h
    finally:
        mgr_pcm.shutdown()

    # 3. Same-batch concurrent probing [B, C] under N=2: B hits low disk -> C skips in `_before_extract`!
    vb = _make_dummy_video(tmp_path / "r4_b.mp4", b"r4b")
    vc = _make_dummy_video(tmp_path / "r4_c.mp4", b"r4c")
    disk_free[0] = 5000 * mib  # B (28h=3076 MiB + 2 GiB) fails; C (26h=2856 MiB + 2 GiB) would fit!
    b_probe_done = threading.Event()
    c_extracted = threading.Event()

    def _ordered_probe(v: Path, **_kw: Any) -> MediaProbeInfo:
        if v.name == "r4_c.mp4":
            b_probe_done.wait(timeout=3.0)
            time.sleep(0.05)  # Ensure B already recorded `_low_disk_blocked_ranks["jb"] = 0`
            return MediaProbeInfo(duration_s=26 * 3600.0)
        return MediaProbeInfo(duration_s=28 * 3600.0)

    def _watch_extract(v: Path, out: Path, **_kw: Any) -> Path:
        if v.name == "r4_c.mp4":
            c_extracted.set()
        return _write_valid_wav(out, duration_s=1.0)

    mgr_batch = AudioScheduler(
        ws,
        probe_fn=_ordered_probe,
        extract_fn=_watch_extract,
        wav_duration_fn=lambda _p: 3600.0,
    )
    import pipeline.audio_budget as budget_mod

    orig_check = budget_mod.check_prefetch_disk_space

    def _signal_after_b_check(*a: Any, **kw: Any) -> tuple[bool, int, int]:
        res = orig_check(*a, **kw)
        if not res[0]:
            b_probe_done.set()
        return res

    monkeypatch.setattr(budget_mod, "check_prefetch_disk_space", _signal_after_b_check)
    try:
        cand_b = PrefetchCandidate(key="jb", video_path=vb, snapshot=snap_2)
        cand_c = PrefetchCandidate(key="jc", video_path=vc, snapshot=snap_2)
        assert mgr_batch.update_queue([cand_b, cand_c]) == 2
        deadline = time.monotonic() + 3.0
        while mgr_batch.has_active_workers() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert mgr_batch.task_phase("jb") == AudioPhase.PLANNED
        assert not c_extracted.is_set()
        assert mgr_batch.stats()["ready"] == 0
    finally:
        b_probe_done.set()
        mgr_batch.shutdown()


def test_scheduler_probe_order_invariance_and_probe_handoff_reuse(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Refactored architecture invariants: probe completion order NEVER changes admission; fg reuses active probe."""
    mib = 1024 * 1024
    gib = 1024 * mib
    ws = WorkspacePaths(tmp_path / "pf_r5_inv_ws")
    ws.ensure_runtime_dirs()
    snap_2 = SettingsManager(ws).current().with_overrides(AUDIO_PREFETCH_CONCURRENCY=2)

    va = _make_dummy_video(tmp_path / "inv_a_28h.mp4", b"inv-a")
    vb = _make_dummy_video(tmp_path / "inv_b_26h.mp4", b"inv-b")

    # 5,200 MiB free + 2 GiB reserve -> fits EITHER A (3,076 MiB) OR B (2,856 MiB), NEVER both!
    # Regardless of whether A finishes probing first OR B finishes probing first, A MUST ALWAYS win admission!
    def _run_order_case(b_finishes_first: bool) -> None:
        disk_free = [5200 * mib]
        monkeypatch.setattr(
            shutil,
            "disk_usage",
            lambda _p: shutil._ntuple_diskusage(total=20 * gib, used=20 * gib - disk_free[0], free=disk_free[0]),
        )
        extracted: list[str] = []
        b_probed = threading.Event()
        a_probed = threading.Event()
        est_a = estimate_audio_extract_bytes(28 * 3600.0) or 0
        est_b = estimate_audio_extract_bytes(26 * 3600.0) or 0

        def _ordered_probe(v: Path, **_kw: Any) -> MediaProbeInfo:
            if b_finishes_first:
                if v.name == "inv_a_28h.mp4":
                    b_probed.wait(timeout=3.0)
                    time.sleep(0.08)  # B is already PLANNED for 80ms while A is still PROBING!
                    return MediaProbeInfo(duration_s=28 * 3600.0)
                b_probed.set()
                return MediaProbeInfo(duration_s=26 * 3600.0)
            if v.name == "inv_b_26h.mp4":
                a_probed.wait(timeout=3.0)
                time.sleep(0.08)
                return MediaProbeInfo(duration_s=26 * 3600.0)
            a_probed.set()
            return MediaProbeInfo(duration_s=28 * 3600.0)

        def _record_extract(v: Path, out: Path, **_kw: Any) -> Path:
            extracted.append(v.name)
            disk_free[0] -= est_a if v.name == "inv_a_28h.mp4" else est_b
            return _write_valid_wav(out, duration_s=1.0)

        sched = AudioScheduler(
            ws,
            probe_fn=_ordered_probe,
            extract_fn=_record_extract,
            wav_duration_fn=lambda _p: 3600.0,
        )
        try:
            cands = [
                PrefetchCandidate(key="ja", video_path=va, snapshot=snap_2),
                PrefetchCandidate(key="jb", video_path=vb, snapshot=snap_2),
            ]
            sched.update_queue(cands)
            deadline = time.monotonic() + 5.0
            while (sched.has_active_workers() or sched.stats()["ready"] < 1) and time.monotonic() < deadline:
                time.sleep(0.02)
            assert extracted == ["inv_a_28h.mp4"], f"b_finishes_first={b_finishes_first} got {extracted}"
            assert sched.task_phase("ja") == AudioPhase.READY
            assert sched.task_phase("jb") == AudioPhase.PLANNED
        finally:
            b_probed.set()
            a_probed.set()
            sched.shutdown()

    _run_order_case(False)
    _run_order_case(True)

    # Foreground claiming a task that is currently PROBING waits and reuses the SAME AudioPlan (1 probe total!).
    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda _p: shutil._ntuple_diskusage(total=20 * gib, used=0, free=20 * gib),
    )
    probe_calls = 0
    probe_entered = threading.Event()
    probe_release = threading.Event()

    def _single_probe(_v: Path, **_kw: Any) -> MediaProbeInfo:
        nonlocal probe_calls
        probe_calls += 1
        probe_entered.set()
        probe_release.wait(timeout=3.0)
        return MediaProbeInfo(duration_s=10.0)

    sched_reuse = AudioScheduler(
        ws,
        probe_fn=_single_probe,
        extract_fn=lambda _v, out, **_kw: _write_valid_wav(out, duration_s=1.0),
        wav_duration_fn=lambda _p: 10.0,
        disk_reserve_margin_bytes=0,
    )
    try:
        cand_a = PrefetchCandidate(key="ja_probe", video_path=va, snapshot=snap_2)
        sched_reuse.update_queue([cand_a])
        assert probe_entered.wait(timeout=3.0)
        sched_reuse.claim_foreground("ja_probe", needs_audio=True)

        def _release_probe_soon() -> None:
            time.sleep(0.06)
            probe_release.set()

        t_rel = threading.Thread(target=_release_probe_soon)
        t_rel.start()
        res_reused = sched_reuse.acquire_audio("ja_probe", va, ws.jobs_tmp_dir / "ja_probe" / "audio", snap_2)
        t_rel.join(timeout=3.0)
        assert res_reused.wav_path.is_file()
        assert probe_calls == 1  # Foreground reused the in-flight probe plan without duplicate FFprobe!
    finally:
        probe_release.set()
        sched_reuse.shutdown()


def test_single_writer_stale_snapshot_failed_key_persistence_and_no_state_locks(
    tmp_path: Path,
) -> None:
    """Single-Writer invariants: stale snapshots ignored, failed keys persist across churn, zero RLock/Condition."""
    prefetch_src = Path(__file__).resolve().parents[1] / "src" / "pipeline" / "prefetch.py"
    src_text = prefetch_src.read_text(encoding="utf-8")
    assert "threading.RLock" not in src_text
    assert "threading.Lock" not in src_text
    assert "threading.Condition" not in src_text

    ws = WorkspacePaths(tmp_path / "pf_sw_ws")
    ws.ensure_runtime_dirs()
    snap_2 = SettingsManager(ws).current().with_overrides(AUDIO_PREFETCH_CONCURRENCY=2)

    va = _make_dummy_video(tmp_path / "sw_a.mp4", b"sw-a")
    vb = _make_dummy_video(tmp_path / "sw_b.mp4", b"sw-b")
    v_bad = _make_dummy_video(tmp_path / "sw_bad.mp4", b"sw-bad")

    # 1. Explicit stale `snapshot_seq` MUST NOT overwrite newer queue or delete newly prefetched task.
    sched = AudioScheduler(
        ws,
        probe_fn=lambda *_a, **_kw: MediaProbeInfo(duration_s=10.0),
        extract_fn=lambda _v, out, **_kw: _write_valid_wav(out, duration_s=1.0),
        wav_duration_fn=lambda _p: 10.0,
        disk_reserve_margin_bytes=0,
    )
    try:
        cand_a = PrefetchCandidate(key="ja", video_path=va, snapshot=snap_2)
        cand_b = PrefetchCandidate(key="jb", video_path=vb, snapshot=snap_2)
        sched.update_queue([cand_a, cand_b], snapshot_seq=10)
        deadline = time.monotonic() + 3.0
        while sched.stats()["ready"] < 2 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert sched.ready_keys() == {"ja", "jb"}

        # Stale snapshot (seq=5 < 10) missing `jb` MUST be ignored; `jb` stays READY with intact WAV!
        sched.update_queue([cand_a], snapshot_seq=5)
        assert sched.ready_keys() == {"ja", "jb"}
        res_b = sched.task_result("jb")
        assert res_b is not None and res_b.wav_path.is_file()
    finally:
        sched.shutdown()

    # 2. Provider-mode concurrent `update_queue()` runs strictly on the single scheduler thread (no out-of-order overwrite).
    provider_threads: set[int] = set()
    queue_state: list[PrefetchCandidate] = [PrefetchCandidate(key="ja", video_path=va, snapshot=snap_2)]

    def _provider() -> list[PrefetchCandidate]:
        provider_threads.add(threading.get_ident())
        return list(queue_state)

    sched_prov = AudioScheduler(
        ws,
        candidate_provider=_provider,
        probe_fn=lambda *_a, **_kw: MediaProbeInfo(duration_s=10.0),
        extract_fn=lambda _v, out, **_kw: _write_valid_wav(out, duration_s=1.0),
        wav_duration_fn=lambda _p: 10.0,
        disk_reserve_margin_bytes=0,
    )
    try:
        threads = [threading.Thread(target=sched_prov.update_queue) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=3.0)
        assert len(provider_threads) == 1
        assert threading.get_ident() not in provider_threads
    finally:
        sched_prov.shutdown()

    # 3. Failed task is NOT re-prefetched after transient absence and reappearance in queue snapshots,
    #    while foreground `acquire_audio()` clears the failure and succeeds normally.
    bad_attempts = 0

    def _fail_first_extract(v: Path, out: Path, **_kw: Any) -> Path:
        nonlocal bad_attempts
        if v.name == "sw_bad.mp4":
            bad_attempts += 1
            if bad_attempts == 1:
                raise AppError("AUDIO_EXTRACT_FAILED", "simulated failure")
        return _write_valid_wav(out, duration_s=1.0)

    sched_fail = AudioScheduler(
        ws,
        probe_fn=lambda *_a, **_kw: MediaProbeInfo(duration_s=10.0),
        extract_fn=_fail_first_extract,
        wav_duration_fn=lambda _p: 10.0,
        disk_reserve_margin_bytes=0,
    )
    try:
        cand_bad = PrefetchCandidate(key="j_bad", video_path=v_bad, snapshot=snap_2)
        sched_fail.update_queue([cand_bad])
        deadline = time.monotonic() + 3.0
        while (sched_fail.has_active_workers() or bad_attempts < 1) and time.monotonic() < deadline:
            time.sleep(0.02)
        assert bad_attempts == 1
        assert sched_fail.task_phase("j_bad") == AudioPhase.FAILED

        # Transiently disappears from queue snapshot, then reappears -> MUST NOT retry in background!
        sched_fail.update_queue([])
        assert sched_fail.task_phase("j_bad") is None
        assert sched_fail.update_queue([cand_bad]) == 0
        time.sleep(0.05)
        assert bad_attempts == 1

        # Foreground acquire clears `_failed_keys` and extracts normally!
        fg_res = sched_fail.acquire_audio("j_bad", v_bad, ws.jobs_tmp_dir / "j_bad" / "audio", snap_2)
        assert fg_res.wav_path.is_file()
        assert bad_attempts == 2
    finally:
        sched_fail.shutdown()


def test_single_writer_audit_pool_submit_rollback_probe_fail_and_cancel_handoff(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Final Single-Writer audit: pool submit rollback & waiter fail-fast, FFprobe fail no re-prefetch, BEGIN_ACQUIRE cancel."""
    import pipeline.runner as runner_mod
    from core.store import NewJobRequest
    from web.runtime import WebRuntime

    # Static check: worker threads never mutate cancel tracking (`_live_cancel_events` removed in favor of scheduler-owned snapshot).
    prefetch_src = (Path(__file__).resolve().parents[1] / "src" / "pipeline" / "prefetch.py").read_text(encoding="utf-8")
    assert "_live_cancel_events" not in prefetch_src

    ws = WorkspacePaths(tmp_path / "pf_sw_audit_ws")
    ws.ensure_runtime_dirs()
    snap_2 = SettingsManager(ws).current().with_overrides(AUDIO_PREFETCH_CONCURRENCY=2)
    va = _make_dummy_video(tmp_path / "aud_a.mp4", b"aud-a")
    vb = _make_dummy_video(tmp_path / "aud_b.mp4", b"aud-b")

    # --- P1-1a: `_probe_pool.submit()` failure rolls back cleanly, never hangs caller or shutdown ---
    sched_pfail = AudioScheduler(
        ws,
        probe_fn=lambda *_a, **_kw: MediaProbeInfo(duration_s=10.0),
        extract_fn=lambda _v, out, **_kw: _write_valid_wav(out, duration_s=1.0),
        wav_duration_fn=lambda _p: 10.0,
        disk_reserve_margin_bytes=0,
    )
    try:
        monkeypatch.setattr(
            sched_pfail._probe_pool,
            "submit",
            lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("can't start new thread")),
        )
        assert sched_pfail.update_queue([PrefetchCandidate(key="jp", video_path=va, snapshot=snap_2)]) == 0
        assert sched_pfail.stats()["probing"] == 0
        assert sched_pfail.has_active_workers() is False
        assert sched_pfail.is_workspace_lock_held() is False
        assert sched_pfail.task_phase("jp") == AudioPhase.FAILED
        # Foreground still executes cleanly despite background pool exhaustion!
        res_fg = sched_pfail.acquire_audio("jp", va, ws.jobs_tmp_dir / "jp" / "audio", snap_2)
        assert res_fg.wav_path.is_file()
    finally:
        sched_pfail.shutdown(wait_timeout_s=2.0)
    assert not sched_pfail._thread.is_alive()

    # --- P1-1b: `_extract_pool.submit()` failure rolls back reservation, slot, lock, and work_dir ---
    sched_efail = AudioScheduler(
        ws,
        probe_fn=lambda *_a, **_kw: MediaProbeInfo(duration_s=10.0),
        extract_fn=lambda _v, out, **_kw: _write_valid_wav(out, duration_s=1.0),
        wav_duration_fn=lambda _p: 10.0,
        disk_reserve_margin_bytes=0,
    )
    try:
        monkeypatch.setattr(
            sched_efail._extract_pool,
            "submit",
            lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("can't start new thread")),
        )
        assert sched_efail.update_queue([PrefetchCandidate(key="je", video_path=va, snapshot=snap_2)]) == 1
        deadline = time.monotonic() + 3.0
        while sched_efail.task_phase("je") != AudioPhase.FAILED and time.monotonic() < deadline:
            time.sleep(0.02)
        assert sched_efail.task_phase("je") == AudioPhase.FAILED
        st_e = sched_efail.stats()
        assert st_e["extracting"] == 0 and st_e["reserved_bytes"] == 0
        assert sched_efail.has_active_workers() is False
        assert sched_efail.is_workspace_lock_held() is False
    finally:
        sched_efail.shutdown(wait_timeout_s=2.0)
    assert not sched_efail._thread.is_alive()

    # --- P1-1c: Unexpected exception inside `_handle_event` fails caller Future immediately (no hang) ---
    sched_boom = AudioScheduler(
        ws,
        probe_fn=lambda *_a, **_kw: MediaProbeInfo(duration_s=10.0),
        extract_fn=lambda _v, out, **_kw: _write_valid_wav(out, duration_s=1.0),
        wav_duration_fn=lambda _p: 10.0,
        disk_reserve_margin_bytes=0,
    )
    try:
        orig_reconcile = sched_boom._reconcile
        boom_once = [True]

        def _flaky_reconcile() -> int:
            if boom_once[0]:
                boom_once[0] = False
                raise RuntimeError("injected scheduler fault")
            return orig_reconcile()

        monkeypatch.setattr(sched_boom, "_reconcile", _flaky_reconcile)
        with pytest.raises(RuntimeError, match="injected scheduler fault"):
            sched_boom.update_queue([PrefetchCandidate(key="jb", video_path=va, snapshot=snap_2)])
        # Scheduler thread survives and remains usable; TimeoutError also propagates immediately without spinning!
        assert sched_boom._thread.is_alive()
        timeout_once = [True]

        def _timeout_reconcile() -> int:
            if timeout_once[0]:
                timeout_once[0] = False
                raise TimeoutError("injected handler timeout")
            return orig_reconcile()

        monkeypatch.setattr(sched_boom, "_reconcile", _timeout_reconcile)
        timeout_exc: list[BaseException] = []

        def _invoke_timeout() -> None:
            try:
                sched_boom.update_queue([PrefetchCandidate(key="jt", video_path=va, snapshot=snap_2)])
            except BaseException as exc:
                timeout_exc.append(exc)

        t_to = threading.Thread(target=_invoke_timeout, daemon=True)
        t_to.start()
        t_to.join(timeout=2.0)
        assert not t_to.is_alive(), "TimeoutError in event handler must not hang caller"
        assert len(timeout_exc) == 1 and isinstance(timeout_exc[0], TimeoutError)
        assert "injected handler timeout" in str(timeout_exc[0])
        assert sched_boom._thread.is_alive()
        assert sched_boom.stats()["probing"] == 0
    finally:
        sched_boom.shutdown(wait_timeout_s=2.0)
    assert not sched_boom._thread.is_alive()

    # --- P2: Real ThreadPoolExecutor `_adjust_thread_count()` failure after work queued MUST NOT run rolled-back A ---
    def _run_adjust_fail_case(fail_stage: str) -> None:
        executed_names: list[str] = []
        probed_names: list[str] = []

        def _rec_probe(v: Path, **_kw: Any) -> MediaProbeInfo:
            probed_names.append(v.name)
            return MediaProbeInfo(duration_s=10.0)

        def _rec_extract(v: Path, out: Path, **_kw: Any) -> Path:
            executed_names.append(v.name)
            return _write_valid_wav(out, duration_s=1.0)

        sched_adj = AudioScheduler(
            ws,
            probe_fn=_rec_probe,
            extract_fn=_rec_extract,
            wav_duration_fn=lambda _p: 10.0,
            disk_reserve_margin_bytes=0,
        )
        try:
            pool = sched_adj._probe_pool if fail_stage == "probe" else sched_adj._extract_pool
            orig_adjust = pool._adjust_thread_count
            fail_once = [True]

            def _fail_first_thread(*a: Any, **kw: Any) -> Any:
                if fail_once[0]:
                    fail_once[0] = False
                    raise RuntimeError("can't start new thread")
                return orig_adjust(*a, **kw)

            monkeypatch.setattr(pool, "_adjust_thread_count", _fail_first_thread)
            cand_a = PrefetchCandidate(key="ja_adj", video_path=va, snapshot=snap_2)
            cand_b = PrefetchCandidate(key="jb_adj", video_path=vb, snapshot=snap_2)
            sched_adj.update_queue([cand_a])
            deadline = time.monotonic() + 3.0
            while sched_adj.task_phase("ja_adj") != AudioPhase.FAILED and time.monotonic() < deadline:
                time.sleep(0.02)
            assert sched_adj.task_phase("ja_adj") == AudioPhase.FAILED

            # Keep A in queue while scheduling B -> pool creates a worker that also drains queued A;
            # only `cancel_ev.set()` in submit rollback prevents rolled-back A from running!
            sched_adj.update_queue([cand_a, cand_b])
            deadline = time.monotonic() + 3.0
            while sched_adj.stats()["ready"] < 1 and time.monotonic() < deadline:
                time.sleep(0.02)
            assert sched_adj.ready_keys() == {"jb_adj"}
            if fail_stage == "probe":
                assert "aud_a.mp4" not in probed_names
                assert executed_names == ["aud_b.mp4"]
            else:
                assert executed_names == ["aud_b.mp4"]
        finally:
            sched_adj.shutdown(wait_timeout_s=2.0)
        assert not sched_adj._thread.is_alive()

    _run_adjust_fail_case("probe")
    _run_adjust_fail_case("extract")

    # --- P1-2: FFprobe failure in WebRuntime MUST NOT re-trigger background probe on RELEASE_FG ---
    ws_pf = WorkspacePaths(tmp_path / "pf_sw_p12_ws")
    ws_pf.ensure_runtime_dirs()
    sm_pf = SettingsManager(ws_pf)
    sm_pf.save({"AUDIO_PREFETCH_CONCURRENCY": "1"})
    probe_calls = 0

    def _failing_probe(*_a: Any, **_kw: Any) -> MediaProbeInfo:
        nonlocal probe_calls
        probe_calls += 1
        raise AppError("MEDIA_PROBE_FAILED", "corrupted media header")

    monkeypatch.setattr(runner_mod, "probe_media_info", _failing_probe)
    rt_pf = WebRuntime(paths=ws_pf, settings=sm_pf, start_worker=False)
    rt_pf.prefetch._probe_fn = _failing_probe
    try:
        ids_pf, _ = rt_pf.submit_jobs(
            [NewJobRequest(video_path=va, output_dir=str(tmp_path), mode="ja_only", target_lang="简体中文", backend="llamacpp")]
        )
        jid = ids_pf[0]
        # 1. Background probe fails once.
        rt_pf.prefetch.update_queue([PrefetchCandidate(key=jid, video_path=va, snapshot=sm_pf.current())])
        deadline = time.monotonic() + 3.0
        while (rt_pf.prefetch.has_active_workers() or probe_calls < 1) and time.monotonic() < deadline:
            time.sleep(0.02)
        assert probe_calls == 1
        assert rt_pf.prefetch.task_phase(jid) == AudioPhase.FAILED

        # 2. Foreground claims job, FFprobe fails -> DB status becomes failed, RELEASE_FG does NOT re-probe!
        claimed = rt_pf.store.claim_next_queued_job()
        assert claimed is not None and claimed["job_id"] == jid
        rt_pf.prefetch.claim_foreground(jid, needs_audio=True)
        try:
            res = rt_pf.runner.execute_job(jid, claimed_job=claimed)
            assert res is not None and res.status == "failed"
        finally:
            rt_pf.prefetch.release_foreground(jid)
        time.sleep(0.1)
        assert probe_calls == 2  # Exactly 1 bg + 1 fg (NO 3rd bg probe!)
        assert rt_pf.store.list_queued_jobs() == []
        assert rt_pf.prefetch.has_active_workers() is False
    finally:
        rt_pf.shutdown()

    # --- P2-1: Cancellation during BEGIN_ACQUIRE cleans up READY WAV and releases standalone fg ownership ---
    for explicit_claim in (False, True):
        sched_c = AudioScheduler(
            ws,
            probe_fn=lambda *_a, **_kw: MediaProbeInfo(duration_s=10.0),
            extract_fn=lambda _v, out, **_kw: _write_valid_wav(out, duration_s=1.0),
            wav_duration_fn=lambda _p: 10.0,
            disk_reserve_margin_bytes=0,
        )
        try:
            assert sched_c.update_queue([PrefetchCandidate(key="jc", video_path=va, snapshot=snap_2)]) == 1
            deadline = time.monotonic() + 3.0
            while sched_c.stats()["ready"] < 1 and time.monotonic() < deadline:
                time.sleep(0.02)
            ready_dir = sched_c.task_work_dir("jc")
            assert ready_dir is not None and ready_dir.is_dir()

            cancel_ev = threading.Event()
            orig_begin = sched_c._on_begin_acquire

            def _cancel_on_deliver(k: str, reply: Any, *, _orig: Any = orig_begin, _ev: threading.Event = cancel_ev) -> None:
                _orig(k, reply)
                _ev.set()  # Cancel fires right after BEGIN_ACQUIRE delivers READY ownership!

            monkeypatch.setattr(sched_c, "_on_begin_acquire", _cancel_on_deliver)

            if explicit_claim:
                sched_c.claim_foreground("jc", needs_audio=True)
            try:
                with pytest.raises(JobCancelledError):
                    sched_c.acquire_audio(
                        "jc",
                        va,
                        ws.jobs_tmp_dir / f"jc_{int(explicit_claim)}" / "audio",
                        snap_2,
                        cancel_event=cancel_ev,
                    )
            finally:
                if explicit_claim:
                    sched_c.release_foreground("jc")

            # READY WAV MUST be cleaned up, workspace lock released, and new tasks still prefetchable!
            assert not ready_dir.exists()
            assert sched_c.stats()["ready"] == 0
            assert sched_c.is_workspace_lock_held() is False

            assert sched_c.update_queue([PrefetchCandidate(key="j_next", video_path=vb, snapshot=snap_2)]) == 1
            deadline = time.monotonic() + 3.0
            while sched_c.stats()["ready"] < 1 and time.monotonic() < deadline:
                time.sleep(0.02)
            assert sched_c.ready_keys() == {"j_next"}
        finally:
            sched_c.shutdown()
