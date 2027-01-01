"""Regression tests for task-level multi-GPU FIFO parallelism, GpuPoolCoordinator, and download locking."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from core.gpu import (
    GpuDeviceInfo,
    GpuPoolCoordinator,
    build_gpu_inventory,
    resolve_gpu_worker_limit,
)
from core.paths import WorkspacePaths
from core.settings import SettingsManager


def test_discover_eligible_gpus_and_worker_limit(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from core.gpu import discovery as gpu_mod

    ws = WorkspacePaths(tmp_path / "elig_ws")
    ws.ensure_runtime_dirs()
    snap = SettingsManager(ws).current()

    # 2x 16 GB Vulkan A770 + 1x 4 GB auxiliary card -> only the 2x 16 GB cards are eligible.
    fake_vk = [
        GpuDeviceInfo(index=0, name="Intel Arc A770", total_mb=16384, free_mb=15000, used_mb=1384, backend="vulkan", vendor="intel"),
        GpuDeviceInfo(index=1, name="Intel Arc A770", total_mb=16384, free_mb=15000, used_mb=1384, backend="vulkan", vendor="intel"),
        GpuDeviceInfo(index=2, name="Small Display GPU", total_mb=4096, free_mb=3800, used_mb=296, backend="vulkan", vendor="amd"),
    ]
    monkeypatch.setattr(gpu_mod, "probe_gpus", lambda _s=None: list(fake_vk))

    inv = build_gpu_inventory(snap)
    eligible = [(t.probe_index, inv.detected[t.probe_index]) for t in inv.eligible]
    assert [(pos, g.name) for pos, g in eligible] == [(0, "Intel Arc A770"), (1, "Intel Arc A770")]
    assert resolve_gpu_worker_limit(len(eligible), snap) == 2
    assert resolve_gpu_worker_limit(len(eligible), snap.with_overrides(GPU_MAX_WORKERS=1)) == 1
    assert resolve_gpu_worker_limit(len(eligible), snap.with_overrides(GPU_MAX_WORKERS=4)) == 2


def test_gpu_pool_coordinator_isolation_and_global_lease() -> None:
    events: list[dict[str, Any]] = []
    pool = GpuPoolCoordinator(slot_count=2, on_change=events.append)

    evicted_slots: list[str] = []
    pool.slot(0).register_evict_hook("asr", lambda: (evicted_slots.append("slot0-asr") or True))
    pool.slot(1).register_evict_hook("asr", lambda: (evicted_slots.append("slot1-asr") or True))

    # Slot 0 and Slot 1 can hold leases simultaneously without evicting each other.
    barrier = threading.Barrier(2, timeout=3.0)
    both_active = [False]

    def _hold_slot(idx: int, kind: str) -> None:
        with pool.slot(idx).lease(kind, timeout_s=5.0):
            barrier.wait()
            snap = pool.status_snapshot()
            if snap["active_leases"] == 2 and snap["gpu_count"] == 2:
                both_active[0] = True
            barrier.wait()

    t0 = threading.Thread(target=_hold_slot, args=(0, "asr"))
    t1 = threading.Thread(target=_hold_slot, args=(1, "llm"))
    t0.start()
    t1.start()
    t0.join(timeout=5.0)
    t1.join(timeout=5.0)
    assert both_active[0] is True
    # Only slot 1's ASR hook was evicted when slot 1 took LLM; slot 0's ASR hook was NEVER touched by slot 1.
    assert evicted_slots == ["slot1-asr"]

    # Pool-level `lease("llm")` acquires ALL slots (blocking until slot 1 releases) and evicts slot 0 ASR too.
    holder_entered = threading.Event()
    release_holder = threading.Event()

    def _hold_s1() -> None:
        with pool.slot(1).lease("asr", timeout_s=5.0):
            holder_entered.set()
            release_holder.wait(timeout=3.0)

    th = threading.Thread(target=_hold_s1)
    th.start()
    assert holder_entered.wait(timeout=2.0)

    pool_acquired = threading.Event()

    def _global_lease() -> None:
        with pool.lease("llm", timeout_s=5.0):
            pool_acquired.set()

    tg = threading.Thread(target=_global_lease)
    tg.start()
    time.sleep(0.15)
    assert not pool_acquired.is_set()
    release_holder.set()
    th.join(timeout=3.0)
    tg.join(timeout=3.0)
    assert pool_acquired.is_set()
    assert "slot0-asr" in evicted_slots

    # Stuck process on slot 1 is aggregated in pool status and cleared by pool.retry_cleanup().
    class _FakeProc:
        pid = 42424
        _done = False

        def poll(self) -> int | None:
            return 0 if self._done else None

    fp = _FakeProc()

    def _stop_fp() -> bool:
        fp._done = True
        return True

    pool.slot(1).record_stuck_process("llm", fp, stop_fn=_stop_fp)  # type: ignore[arg-type]
    st = pool.status_snapshot()
    assert st["stuck"] is True and st["stuck_processes"][0]["gpu_slot"] == 1
    st2 = pool.retry_cleanup()
    assert st2["stuck"] is False


def test_per_gpu_device_binding_vulkan_and_cuda(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import llm.local_server as ls_mod
    from asr import worker as worker_mod
    from core.gpu import discovery as gpu_mod
    from llm import vram as vram_mod

    ws = WorkspacePaths(tmp_path / "bind_ws")
    ws.ensure_runtime_dirs()
    snap = SettingsManager(ws).current()

    # 1. `plan_llama_vram(..., gpu_index=1)` binds to GPU #1's exact hardware index.
    fake_cuda = [
        GpuDeviceInfo(index=0, name="RTX 4090", total_mb=24576, free_mb=22000, used_mb=2576, backend="cuda", compute_cap="8.9"),
        GpuDeviceInfo(index=2, name="RTX 4070", total_mb=12288, free_mb=11000, used_mb=1288, backend="cuda", compute_cap="8.9"),
    ]
    monkeypatch.setattr(vram_mod, "probe_gpus", lambda _s=None: list(fake_cuda))
    fake_gguf = ws.models_dir / "hymt3.gguf"
    fake_gguf.write_bytes(b"GGUF")
    plan1 = vram_mod.plan_llama_vram(fake_gguf, snap, gpu_index=1)
    assert plan1.gpu_index == 2

    # 2. Vulkan `LlamaServerManager(gpu_index=1)` selects `Vulkan1` and writes `llamacpp_server_gpu1.log`.
    rt_dir = ws.runtime_llama_dir
    rt_dir.mkdir(parents=True, exist_ok=True)
    for name in ("llama-server.exe", "llama-server", "ggml.dll", "ggml-base.dll", "ggml-vulkan.dll", "llama.dll"):
        (rt_dir / name).write_bytes(b"vk")
    (rt_dir / "install-meta.json").write_text(
        json.dumps({"version": "v1.1.1", "tag": "b12977", "backend": "vulkan"}), encoding="utf-8"
    )
    monkeypatch.setattr(ls_mod, "ensure_llama_runtime", lambda *_a, **_kw: rt_dir)
    monkeypatch.setattr(ls_mod, "resolve_gguf_files", lambda *_a, **_kw: [fake_gguf])
    monkeypatch.setattr(
        ls_mod,
        "probe_ggml_discrete_gpus",
        lambda *_a, **_kw: (
            [
                {"name": "Vulkan0", "description": "Intel Arc A770", "backend": "vulkan", "total_mb": 16384, "free_mb": 15000},
                {"name": "Vulkan1", "description": "Intel Arc A770", "backend": "vulkan", "total_mb": 16384, "free_mb": 15000},
            ],
            "Vulkan0",
        ),
    )
    monkeypatch.setattr(ls_mod, "allow_all_vulkan_discrete_devices", lambda _s=None: True)

    spawned_cmds: list[list[str]] = []

    class _FakeSrvProc:
        pid = 55551

        def poll(self) -> int | None:
            return None

    monkeypatch.setattr(ls_mod.subprocess, "Popen", lambda cmd, **_kw: (spawned_cmds.append(list(cmd)) or _FakeSrvProc()))

    class _OkHealth:
        def __init__(self, **_kw: Any) -> None:
            pass

        def __enter__(self) -> _OkHealth:
            return self

        def __exit__(self, *_a: Any) -> bool:
            return False

        def get(self, _u: str) -> Any:
            return SimpleNamespace(status_code=200)

    monkeypatch.setattr(ls_mod.httpx, "Client", _OkHealth)
    monkeypatch.setattr(ls_mod, "terminate_process_tree", lambda *_a, **_kw: True)

    pool = GpuPoolCoordinator(slot_count=2)
    srv1 = ls_mod.LlamaServerManager(ws, pool.slot(1), gpu_index=1)
    try:
        srv1.ensure_running(snap)
        assert spawned_cmds and "-dev" in spawned_cmds[0]
        assert spawned_cmds[0][spawned_cmds[0].index("-dev") + 1] == "Vulkan1"
        assert (ws.logs_dir / "llamacpp_server_gpu1.log").is_file()
    finally:
        srv1.shutdown()

    # 3. `AsrWorkerManager(gpu_index=1)` passes `gpu_index=1` even on Vulkan backend.
    fake_vk = [
        GpuDeviceInfo(index=0, name="Intel Arc A770", total_mb=16384, free_mb=15000, used_mb=1384, backend="vulkan", vendor="intel"),
        GpuDeviceInfo(index=1, name="Intel Arc A770", total_mb=16384, free_mb=15000, used_mb=1384, backend="vulkan", vendor="intel"),
    ]
    monkeypatch.setattr(gpu_mod, "probe_nvidia_gpus", lambda: [])
    monkeypatch.setattr(gpu_mod, "probe_gpus", lambda _s=None: list(fake_vk))
    seen_asr_load_idx: list[int] = []
    fake_pair = SimpleNamespace(model_path=fake_gguf, mmproj_path=fake_gguf, model_sha256="a" * 64, mmproj_sha256="b" * 64)
    monkeypatch.setattr(worker_mod, "inspect_local_asr_pair", lambda *_a, **_kw: fake_pair)
    monkeypatch.setattr(worker_mod, "ensure_llama_runtime", lambda *_a, **_kw: rt_dir)
    asr1 = worker_mod.AsrWorkerManager(ws, pool.slot(1), gpu_index=1)
    monkeypatch.setattr(
        asr1,
        "_ensure_worker_loaded",
        lambda *_a, **kw: (seen_asr_load_idx.append(int(kw["gpu_index"])) or SimpleNamespace(poll=lambda: None)),
    )
    monkeypatch.setattr(
        asr1,
        "_send_command",
        lambda *_a, **_kw: {"ok": True, "segments": [{"start": 0.1, "end": 1.0, "speaker": "S01", "text": "はい"}]},
    )
    monkeypatch.setattr(asr1, "_schedule_idle_shutdown", lambda *_a, **_kw: None)

    from asr.chunking import AudioChunkSpec

    chunks = [AudioChunkSpec(index=0, start_s=0.0, end_s=5.0, wav_path=fake_gguf, pcm_sha256="vk1-h0", duration_s=5.0)]
    segs = asr1.transcribe_chunks(chunks, snap.with_overrides(ASR_RESULT_CACHE_ENABLED=0))
    assert len(segs) == 1 and seen_asr_load_idx == [1]


def test_concurrent_model_download_serialization(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from core import hub as hub_mod
    from core import model_updater as mu_mod

    ws = WorkspacePaths(tmp_path / "dl_lock_ws")
    ws.ensure_runtime_dirs()
    snap = SettingsManager(ws).current().with_overrides(CN_MIRROR_ENABLED=0)

    # 1. `resolve_gguf_files` serializes concurrent threads for the same GGUF (downloads exactly once).
    dl_calls = [0]
    target_dir = ws.models_dir / "hub" / "models--org--repo" / "snapshots" / "rev1"
    target_file = target_dir / "model.gguf"

    def _fake_hf_download(**_kw: Any) -> str:
        dl_calls[0] += 1
        time.sleep(0.15)
        target_dir.mkdir(parents=True, exist_ok=True)
        target_file.write_bytes(b"GGUF-DATA")
        refs_main = ws.models_dir / "hub" / "models--org--repo" / "refs" / "main"
        refs_main.parent.mkdir(parents=True, exist_ok=True)
        refs_main.write_text("rev1", encoding="utf-8")
        return str(target_file)

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _fake_hf_download)
    results_gguf: list[list[Path]] = []
    errors: list[BaseException] = []

    def _call_resolve() -> None:
        try:
            results_gguf.append(hub_mod.resolve_gguf_files(ws, snap, "org/repo", ("model.gguf",)))
        except BaseException as exc:
            errors.append(exc)

    ta = threading.Thread(target=_call_resolve)
    tb = threading.Thread(target=_call_resolve)
    ta.start()
    tb.start()
    ta.join(timeout=5.0)
    tb.join(timeout=5.0)
    assert not errors
    assert dl_calls[0] == 1
    assert len(results_gguf) == 2 and results_gguf[0][0] == results_gguf[1][0]

    # 2. `ensure_asr_model_pair` serializes concurrent threads without raising `MODEL_UPDATE_IN_PROGRESS`.
    asr_dl_calls = [0]
    installed_pair: list[Any] = []
    bundled = mu_mod.get_bundled_asr_spec()
    m_file = ws.models_dir / "asr-managed" / "m.gguf"
    p_file = ws.models_dir / "asr-managed" / "p.gguf"

    monkeypatch.setattr(
        mu_mod,
        "inspect_local_asr_pair",
        lambda *_a, **_kw: installed_pair[0] if installed_pair else None,
    )

    def _fake_stage(*_a: Any, **_kw: Any) -> tuple[Path, Path]:
        asr_dl_calls[0] += 1
        time.sleep(0.15)
        m_file.parent.mkdir(parents=True, exist_ok=True)
        m_file.write_bytes(b"m")
        p_file.write_bytes(b"p")
        return (m_file, p_file)

    def _fake_write_manifest(*_a: Any, **_kw: Any) -> None:
        installed_pair.append(
            mu_mod.AsrModelPairInfo(
                bundled.repo,
                bundled.model_file,
                bundled.mmproj_file,
                m_file,
                p_file,
                bundled.model_sha256,
                bundled.mmproj_sha256,
            )
        )

    monkeypatch.setattr(mu_mod, "_download_and_stage_pair", _fake_stage)
    monkeypatch.setattr(mu_mod, "write_active_asr_manifest", _fake_write_manifest)
    asr_results: list[Any] = []

    def _call_asr() -> None:
        try:
            asr_results.append(mu_mod.ensure_asr_model_pair(ws, snap))
        except BaseException as exc:
            errors.append(exc)

    tc = threading.Thread(target=_call_asr)
    td = threading.Thread(target=_call_asr)
    tc.start()
    td.start()
    tc.join(timeout=5.0)
    td.join(timeout=5.0)
    assert not errors
    assert asr_dl_calls[0] == 1
    assert len(asr_results) == 2


def test_audio_scheduler_multi_foreground_parallel_acquire(tmp_path: Path) -> None:
    import wave

    from core.media import AudioStreamInfo, MediaProbeInfo
    from pipeline.prefetch import AudioScheduler

    ws = WorkspacePaths(tmp_path / "pf_multi_fg")
    ws.ensure_runtime_dirs()
    snap = SettingsManager(ws).current().with_overrides(AUDIO_PREFETCH_CONCURRENCY=2)

    v1 = tmp_path / "sample-a.mp4"
    v2 = tmp_path / "sample-b.mp4"
    v1.write_bytes(b"a")
    v2.write_bytes(b"b")
    aud = AudioStreamInfo(stream_index=1, audio_ordinal=0, language="jpn", duration_s=10.0)

    def _fake_probe(*_a: Any, **_kw: Any) -> MediaProbeInfo:
        return MediaProbeInfo(
            duration_s=10.0,
            audio_streams=(aud,),
            selected_audio=aud,
            format_name="mp4",
            has_video_stream=True,
        )

    barrier = threading.Barrier(2, timeout=4.0)
    peak_fg = [0]

    sched = AudioScheduler(ws, probe_fn=_fake_probe, fingerprint_fn=lambda p: f"fp:{p.name}", wav_duration_fn=lambda _p: 10.0)

    def _fake_extract(_v: Path, out_wav: Path, **_kw: Any) -> Path:
        barrier.wait()
        peak_fg[0] = max(peak_fg[0], sched.stats()["foreground_extracting"])
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(out_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(b"\x00\x00" * 16000)
        barrier.wait()
        return out_wav

    try:
        sched.claim_foreground("j1", needs_audio=True)
        sched.claim_foreground("j2", needs_audio=True)
        outs: list[Path] = []
        errs: list[BaseException] = []

        def _run(k: str, vp: Path) -> None:
            try:
                prep = sched.acquire_audio(k, vp, tmp_path / f"aud_{k}", snap, extract_fn=_fake_extract)
                outs.append(prep.wav_path)
            except BaseException as exc:
                errs.append(exc)
            finally:
                sched.release_foreground(k)

        t1 = threading.Thread(target=_run, args=("j1", v1))
        t2 = threading.Thread(target=_run, args=("j2", v2))
        t1.start()
        t2.start()
        t1.join(timeout=6.0)
        t2.join(timeout=6.0)
        assert not errs
        assert len(outs) == 2 and peak_fg[0] == 2
        assert sched.stats()["foreground_extracting"] == 0
    finally:
        sched.shutdown()


def test_web_runtime_and_cli_dual_gpu_fifo_parallelism(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import cli as cli_mod
    from core.gpu import discovery as gpu_mod
    from core.store import NewJobRequest
    from pipeline.runner import JobRunResult, PipelineRunner
    from web.runtime import WebRuntime

    fake_dual = [
        GpuDeviceInfo(index=0, name="Intel Arc A770", total_mb=16384, free_mb=15000, used_mb=1384, backend="vulkan", vendor="intel"),
        GpuDeviceInfo(index=1, name="Intel Arc A770", total_mb=16384, free_mb=15000, used_mb=1384, backend="vulkan", vendor="intel"),
    ]
    monkeypatch.setattr(gpu_mod, "probe_gpus", lambda _s=None: list(fake_dual))

    # 1. WebRuntime spawns 2 independent GPU workers claiming from the single FIFO queue in parallel.
    ws = WorkspacePaths(tmp_path / "web_dual_ws")
    ws.ensure_runtime_dirs()
    vids = []
    for i in range(4):
        vp = tmp_path / f"sample-{i}.mp4"
        vp.write_bytes(f"v{i}".encode())
        vids.append(vp)

    rt = WebRuntime(paths=ws, start_worker=False)
    try:
        assert len(rt._runners) == 2
        assert [r.gpu_index for r in rt._runners] == [0, 1]
        assert rt.gpu.slot_count == 2

        first_wave_barrier = threading.Barrier(2, timeout=4.0)
        claim_lock = threading.Lock()
        seen_runs: list[tuple[int, str]] = []
        active_now = [0]
        max_concurrent = [0]

        def _make_stub(runner_obj: PipelineRunner):
            def _stub_exec(
                job_id: str,
                *,
                cancel_event: threading.Event | None = None,
                claimed_job: dict[str, Any] | None = None,
                is_pause_requested: Any = None,
                **_kw: Any,
            ) -> JobRunResult:
                assert claimed_job is not None
                with claim_lock:
                    seen_runs.append((runner_obj.gpu_index, str(claimed_job["video_name"])))
                    active_now[0] += 1
                    max_concurrent[0] = max(max_concurrent[0], active_now[0])
                    run_ordinal = len(seen_runs)
                if run_ordinal <= 2:
                    first_wave_barrier.wait()
                time.sleep(0.05)
                with claim_lock:
                    active_now[0] -= 1
                rec = rt.store.finish_run(
                    job_id,
                    str(claimed_job["run_id"]),
                    status="done",
                    subtitle_cue_count=10,
                    duration_s=0.1,
                )
                runner_obj._emit_terminal(rec)
                return JobRunResult(
                    job_id=job_id,
                    run_id=str(claimed_job["run_id"]),
                    status="done",
                    srt_path=str(claimed_job["output_path"]),
                    cue_count=10,
                    duration_s=0.1,
                )

            return _stub_exec

        for r_obj in rt._runners:
            monkeypatch.setattr(r_obj, "execute_job", _make_stub(r_obj))

        # Start dispatcher after stubbing `execute_job`.
        rt.start_dispatcher()

        ids, _ = rt.submit_jobs(
            [NewJobRequest(video_path=v, output_dir="", mode="zh", target_lang="简体中文", backend="llamacpp") for v in vids]
        )
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            jobs, _, _ = rt.store.list_jobs()
            if all(j["status"] == "done" for j in jobs) and len(jobs) == 4:
                break
            time.sleep(0.05)

        assert max_concurrent[0] == 2
        assert {gpu_idx for gpu_idx, _ in seen_runs} == {0, 1}
        # First two claimed jobs are strictly FIFO head items (`sample-0.mp4`, `sample-1.mp4`).
        assert {name for _, name in seen_runs[:2]} == {"sample-0.mp4", "sample-1.mp4"}
        assert {name for _, name in seen_runs[2:]} == {"sample-2.mp4", "sample-3.mp4"}
        assert len(ids) == 4

        # Single-job cancel on GPU 0 does NOT interrupt GPU 1, and `pause_all_jobs()` pauses BOTH active GPUs.
        gate_a = threading.Event()
        gate_b = threading.Event()
        started_both = threading.Barrier(2, timeout=4.0)

        def _make_pause_stub(runner_obj: PipelineRunner):
            def _stub_pause(
                job_id: str,
                *,
                cancel_event: threading.Event | None = None,
                claimed_job: dict[str, Any] | None = None,
                is_pause_requested: Any = None,
                **_kw: Any,
            ) -> JobRunResult:
                assert claimed_job is not None and cancel_event is not None
                started_both.wait()
                while not cancel_event.is_set():
                    time.sleep(0.02)
                paused = bool(is_pause_requested and is_pause_requested())
                status = "paused" if paused else "cancelled"
                rec = rt.store.finish_run(job_id, str(claimed_job["run_id"]), status=status)
                runner_obj._emit_terminal(rec)
                if runner_obj.gpu_index == 0:
                    gate_a.set()
                else:
                    gate_b.set()
                return JobRunResult(
                    job_id=job_id,
                    run_id=str(claimed_job["run_id"]),
                    status=status,
                    srt_path="",
                    cue_count=0,
                    duration_s=0.1,
                )

            return _stub_pause

        for r_obj in rt._runners:
            monkeypatch.setattr(r_obj, "execute_job", _make_pause_stub(r_obj))

        p_vids = [tmp_path / "pause-0.mp4", tmp_path / "pause-1.mp4", tmp_path / "pause-2.mp4"]
        for pv in p_vids:
            pv.write_bytes(b"p")
        p_ids, _ = rt.submit_jobs(
            [NewJobRequest(video_path=v, output_dir="", mode="zh", target_lang="简体中文", backend="llamacpp") for v in p_vids]
        )
        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline and len(rt._active_job_ids) < 2:
            time.sleep(0.02)
        assert len(rt._active_job_ids) == 2

        pause_res = rt.pause_all_jobs()
        assert pause_res["pausing"] is True and pause_res["paused_queued"] == 1
        assert gate_a.wait(timeout=4.0) and gate_b.wait(timeout=4.0)
        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline and rt.is_pausing():
            time.sleep(0.02)
        assert rt.is_pausing() is False
        for pid in p_ids:
            j, _, _, _ = rt.store.get_job(pid)
            assert j is not None and j["status"] == "paused"
    finally:
        rt.shutdown()

    # 2. CLI `run` with 2 GPUs runs 2 videos in parallel across `gpu_index=0` and `gpu_index=1`,
    #    and `doctor` reports `parallel_gpu_workers=2`.
    cli_ws = WorkspacePaths(tmp_path / "cli_dual_ws")
    cli_ws.ensure_runtime_dirs()
    cli_barrier = threading.Barrier(2, timeout=4.0)
    cli_gpus_used: list[int] = []
    cli_lock = threading.Lock()

    def _fake_cli_exec(self: PipelineRunner, job_id: str, *, claimed_job: dict[str, Any] | None = None, **_kw: Any) -> JobRunResult:
        assert claimed_job is not None
        with cli_lock:
            cli_gpus_used.append(self.gpu_index)
        cli_barrier.wait()
        self.store.finish_run(job_id, str(claimed_job["run_id"]), status="done", subtitle_cue_count=5, duration_s=0.1)
        return JobRunResult(
            job_id=job_id,
            run_id=str(claimed_job["run_id"]),
            status="done",
            srt_path=str(claimed_job["output_path"]),
            cue_count=5,
            duration_s=0.1,
        )

    monkeypatch.setattr(PipelineRunner, "execute_job", _fake_cli_exec)
    rc = cli_mod.run_cli(["run", str(vids[0]), str(vids[1]), "--json"], paths=cli_ws)
    assert rc == 0
    lines = [json.loads(ln) for ln in capsys.readouterr().out.splitlines() if ln.strip()]
    summary = [ev for ev in lines if ev.get("kind") == "summary"][-1]
    assert summary["ok"] is True and len(summary["results"]) == 2
    assert set(cli_gpus_used) == {0, 1}

    # Respects `--set GPU_MAX_WORKERS=1` override.
    cli_gpus_used.clear()

    def _fake_cli_exec_single(
        self: PipelineRunner, job_id: str, *, claimed_job: dict[str, Any] | None = None, **_kw: Any
    ) -> JobRunResult:
        assert claimed_job is not None
        cli_gpus_used.append(self.gpu_index)
        self.store.finish_run(job_id, str(claimed_job["run_id"]), status="done", subtitle_cue_count=5, duration_s=0.1)
        return JobRunResult(
            job_id=job_id,
            run_id=str(claimed_job["run_id"]),
            status="done",
            srt_path="",
            cue_count=5,
            duration_s=0.1,
        )

    monkeypatch.setattr(PipelineRunner, "execute_job", _fake_cli_exec_single)
    rc1 = cli_mod.run_cli(["run", str(vids[2]), str(vids[3]), "--set", "GPU_MAX_WORKERS=1", "--json"], paths=cli_ws)
    assert rc1 == 0 and cli_gpus_used == [0, 0]
    capsys.readouterr()

    # Doctor reports both GPUs and `parallel_gpu_workers=2`.
    import app.diagnostics as diag_mod

    monkeypatch.setattr(diag_mod, "select_runtime_spec", lambda *_a, **_kw: (SimpleNamespace(backend="vulkan", display_name="Vulkan"), list(fake_dual)))
    monkeypatch.setattr(diag_mod, "find_media_tool", lambda name, _p=None: Path(f"C:/bin/{name}.exe"))
    rc_doc = cli_mod.run_cli(["doctor", "--json"], paths=cli_ws)
    assert rc_doc == 0
    doc_payload = json.loads(capsys.readouterr().out)
    assert doc_payload["cuda"]["eligible_count"] == 2
    assert doc_payload["cuda"]["parallel_gpu_workers"] == 2


def test_heterogenous_4gb_plus_16gb_inventory_and_fail_closed_binding(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Acceptance 1: 4GB + 16GB heterogenous host selects the 16GB card everywhere and fails closed."""
    import cli as cli_mod
    from asr import moss_ggml_engine as engine_mod
    from core.gpu import discovery as gpu_mod
    from core import llama_runtime as rt_mod
    from core import model_updater as mu_mod
    from core.gpu import build_gpu_inventory, require_cuda_gpu
    from web.runtime import WebRuntime

    het_gpus = [
        GpuDeviceInfo(
            index=0,
            name="NVIDIA GeForce GTX 1650",
            total_mb=4096,
            free_mb=3800,
            used_mb=296,
            backend="cuda",
            vendor="nvidia",
            compute_cap="7.5",
            device_id="pci:0000:01:00.0",
        ),
        GpuDeviceInfo(
            index=2,
            name="NVIDIA GeForce RTX 4080",
            total_mb=16384,
            free_mb=15200,
            used_mb=1184,
            backend="cuda",
            vendor="nvidia",
            compute_cap="8.9",
            device_id="pci:0000:05:00.0",
        ),
    ]
    monkeypatch.setattr(gpu_mod, "probe_gpus", lambda _s=None: list(het_gpus))
    monkeypatch.setattr(rt_mod, "probe_gpus", lambda _s=None: list(het_gpus))

    ws = WorkspacePaths(tmp_path / "het_ws")
    ws.ensure_runtime_dirs()
    snap = SettingsManager(ws).current()

    inv = build_gpu_inventory(snap)
    assert len(inv.detected) == 2
    assert len(inv.eligible) == 1
    assert inv.primary is not None
    assert inv.primary.probe_index == 1
    assert inv.primary.device_index == 2
    assert inv.primary.runtime_name == "CUDA2"
    assert inv.primary.name == "NVIDIA GeForce RTX 4080"

    # `require_cuda_gpu(gpu_target=inv.primary)` resolves the 16GB card by physical ID even if probe order shifts.
    monkeypatch.setattr(gpu_mod, "probe_gpus", lambda _s=None: [het_gpus[1]])
    live_dev = require_cuda_gpu(gpu_target=inv.primary, snapshot=snap)
    assert live_dev.name == "NVIDIA GeForce RTX 4080" and live_dev.index == 2
    monkeypatch.setattr(gpu_mod, "probe_gpus", lambda _s=None: list(het_gpus))

    # Trial-load target resolves the eligible 16GB card (`device_index=2`), NOT the 4GB card at index 0.
    dev_idx, backend_name, force_mmproj_cpu, primary_target = mu_mod._resolve_trial_load_target(ws, snap)
    assert (dev_idx, backend_name, force_mmproj_cpu) == (2, "cuda", False)
    assert primary_target is not None and primary_target.device_index == 2

    # WebRuntime binds its single slot to the 16GB card and reports `model_readiness` OK.
    rt = WebRuntime(paths=ws, start_worker=False)
    try:
        assert len(rt._runners) == 1
        assert rt.runner.gpu_target is not None
        assert rt.runner.gpu_target.runtime_name == "CUDA2"
        readiness = rt.model_readiness(include_cuda_probe=True)
        assert readiness["cuda"]["ok"] is True
        assert readiness["cuda"]["device"] == "NVIDIA GeForce RTX 4080"
        assert readiness["cuda"]["eligible_count"] == 1
        assert readiness["cuda"]["parallel_gpu_workers"] == 1
    finally:
        rt.shutdown()

    # CLI `doctor` also consumes `GpuInventory` and reports OK with `eligible_count=1`.
    import app.diagnostics as diag_mod

    monkeypatch.setattr(diag_mod, "find_media_tool", lambda name, _p=None: Path(f"C:/bin/{name}.exe"))
    rc = cli_mod.run_cli(["doctor", "--json"], paths=ws)
    assert rc == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["cuda"]["ok"] is True
    assert doc["cuda"]["eligible_count"] == 1
    assert doc["cuda"]["parallel_gpu_workers"] == 1

    # `MossAudioEncoderGgml` fails closed when requested `CUDA2` is absent (never silently falls back to `CUDA0`).
    monkeypatch.setattr(
        engine_mod,
        "_collect_ggml_gpu_devices",
        lambda _libs: [
            (
                {
                    "name": "CUDA0",
                    "description": "GTX 1650",
                    "type": 1,
                    "backend": "cuda",
                    "total_mb": 4096,
                    "free_mb": 3800,
                },
                object(),
            )
        ],
    )
    fake_libs = SimpleNamespace(ggml_base=SimpleNamespace())
    with pytest.raises(RuntimeError, match="已禁用设备回退"):
        engine_mod.MossAudioEncoderGgml(
            fake_libs,  # type: ignore[arg-type]
            tmp_path / "mmproj.gguf",
            gpu_device_index=2,
            gpu_device_name="CUDA2",
            backend="cuda",
        )


def test_dispatcher_primary_preference_slot_isolation_and_dynamic_limit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Acceptance 2, 4 & 8: Primary GPU preference, fatal slot isolation, dynamic 2->1 limit, single-job cancel & resume."""
    from core.gpu import discovery as gpu_mod
    from core.errors import FatalCudaError
    from core.store import NewJobRequest
    from pipeline.runner import JobRunResult, PipelineRunner
    from web.runtime import WebRuntime

    dual_cuda = [
        GpuDeviceInfo(
            index=0, name="RTX 4090", total_mb=24576, free_mb=22000, used_mb=2576,
            backend="cuda", vendor="nvidia", compute_cap="8.9", device_id="pci:0000:01:00.0",
        ),
        GpuDeviceInfo(
            index=1, name="RTX 4070", total_mb=12288, free_mb=11000, used_mb=1288,
            backend="cuda", vendor="nvidia", compute_cap="8.9", device_id="pci:0000:02:00.0",
        ),
    ]
    monkeypatch.setattr(gpu_mod, "probe_gpus", lambda _s=None: list(dual_cuda))

    ws = WorkspacePaths(tmp_path / "disp_ws")
    ws.ensure_runtime_dirs()
    rt = WebRuntime(paths=ws, start_worker=False)
    try:
        # A. Single job ALWAYS deterministically picks primary Slot 0 (`RTX 4090`).
        picked_slots: list[int] = []

        def _make_done_stub(slot_i: int, runner_obj: PipelineRunner):
            def _stub(job_id: str, *, claimed_job: dict[str, Any] | None = None, **_kw: Any) -> JobRunResult:
                assert claimed_job is not None
                picked_slots.append(slot_i)
                rec = rt.store.finish_run(job_id, str(claimed_job["run_id"]), status="done", subtitle_cue_count=3, duration_s=0.05)
                runner_obj._emit_terminal(rec)
                return JobRunResult(job_id=job_id, run_id=str(claimed_job["run_id"]), status="done", srt_path="", cue_count=3, duration_s=0.05)

            return _stub

        for idx, r_obj in enumerate(rt._runners):
            monkeypatch.setattr(r_obj, "execute_job", _make_done_stub(idx, r_obj))

        rt.start_dispatcher()
        v_single = tmp_path / "single.mp4"
        v_single.write_bytes(b"s")
        s_ids, _ = rt.submit_jobs([NewJobRequest(video_path=v_single, output_dir="", mode="zh", target_lang="简体中文", backend="llamacpp")])
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            j, _, _, _ = rt.store.get_job(s_ids[0])
            if j and j["status"] == "done":
                break
            time.sleep(0.02)
        assert picked_slots == [0]

        # B. Dynamic `GPU_MAX_WORKERS` 2 -> 1 while running: in-flight pair finishes, remaining run serially on Slot 0.
        wave1_started = threading.Barrier(2, timeout=4.0)
        wave1_release = threading.Event()
        wave2_slots: list[int] = []
        wave2_active = [0]
        wave2_max = [0]
        mu = threading.Lock()
        vids_dyn = []
        for i in range(4):
            vp = tmp_path / f"dyn-{i}.mp4"
            vp.write_bytes(f"d{i}".encode())
            vids_dyn.append(vp)

        def _make_dyn_stub(slot_i: int, runner_obj: PipelineRunner):
            def _stub(job_id: str, *, claimed_job: dict[str, Any] | None = None, **_kw: Any) -> JobRunResult:
                assert claimed_job is not None
                name = str(claimed_job["video_name"])
                if name in ("dyn-0.mp4", "dyn-1.mp4"):
                    wave1_started.wait()
                    wave1_release.wait(timeout=4.0)
                else:
                    with mu:
                        wave2_slots.append(slot_i)
                        wave2_active[0] += 1
                        wave2_max[0] = max(wave2_max[0], wave2_active[0])
                    time.sleep(0.08)
                    with mu:
                        wave2_active[0] -= 1
                rec = rt.store.finish_run(job_id, str(claimed_job["run_id"]), status="done", subtitle_cue_count=2, duration_s=0.05)
                runner_obj._emit_terminal(rec)
                return JobRunResult(job_id=job_id, run_id=str(claimed_job["run_id"]), status="done", srt_path="", cue_count=2, duration_s=0.05)

            return _stub

        for idx, r_obj in enumerate(rt._runners):
            monkeypatch.setattr(r_obj, "execute_job", _make_dyn_stub(idx, r_obj))

        dyn_ids, _ = rt.submit_jobs([NewJobRequest(video_path=v, output_dir="", mode="zh", target_lang="简体中文", backend="llamacpp") for v in vids_dyn])
        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline and len(rt._active_job_ids) < 2:
            time.sleep(0.02)
        rt.save_settings_guarded({"GPU_MAX_WORKERS": 1})
        wave1_release.set()
        deadline = time.monotonic() + 6.0
        while time.monotonic() < deadline:
            statuses = [rt.store.get_job(jid)[0]["status"] for jid in dyn_ids]  # type: ignore[index]
            if all(st == "done" for st in statuses):
                break
            time.sleep(0.02)
        assert wave2_max[0] == 1
        assert wave2_slots == [0, 0]

        # Restore `GPU_MAX_WORKERS=auto` for isolation & cancel tests.
        rt.save_settings_guarded({"GPU_MAX_WORKERS": "auto"})

        # C. Single-job cancel on Slot 0 does NOT interrupt Slot 1, and pause -> resume finishes queued job.
        c_started = threading.Barrier(2, timeout=4.0)
        slot0_cancelled = threading.Event()
        slot1_release = threading.Event()
        slot_by_job: dict[str, int] = {}

        def _make_cancel_stub(slot_i: int, runner_obj: PipelineRunner):
            def _stub(
                job_id: str,
                *,
                cancel_event: threading.Event | None = None,
                claimed_job: dict[str, Any] | None = None,
                is_pause_requested: Any = None,
                **_kw: Any,
            ) -> JobRunResult:
                assert claimed_job is not None and cancel_event is not None
                slot_by_job[job_id] = slot_i
                name = str(claimed_job["video_name"])
                if name in ("can-0.mp4", "can-1.mp4"):
                    c_started.wait()
                    if slot_i == 0:
                        while not cancel_event.is_set():
                            time.sleep(0.01)
                        slot0_cancelled.set()
                        rec = rt.store.finish_run(job_id, str(claimed_job["run_id"]), status="cancelled")
                        runner_obj._emit_terminal(rec)
                        return JobRunResult(job_id=job_id, run_id=str(claimed_job["run_id"]), status="cancelled", srt_path="", cue_count=0, duration_s=0.05)
                    slot1_release.wait(timeout=4.0)
                    assert not cancel_event.is_set()
                rec = rt.store.finish_run(job_id, str(claimed_job["run_id"]), status="done", subtitle_cue_count=4, duration_s=0.05)
                runner_obj._emit_terminal(rec)
                return JobRunResult(job_id=job_id, run_id=str(claimed_job["run_id"]), status="done", srt_path="", cue_count=4, duration_s=0.05)

            return _stub

        for idx, r_obj in enumerate(rt._runners):
            monkeypatch.setattr(r_obj, "execute_job", _make_cancel_stub(idx, r_obj))

        can_vids = [tmp_path / f"can-{i}.mp4" for i in range(2)]
        for cv in can_vids:
            cv.write_bytes(b"c")
        can_ids, _ = rt.submit_jobs([NewJobRequest(video_path=v, output_dir="", mode="zh", target_lang="简体中文", backend="llamacpp") for v in can_vids])
        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline and len(slot_by_job) < 2:
            time.sleep(0.02)
        job_on_slot0 = next(jid for jid, s in slot_by_job.items() if s == 0)
        job_on_slot1 = next(jid for jid, s in slot_by_job.items() if s == 1)
        rt.cancel_or_delete_job(job_on_slot0)
        assert slot0_cancelled.wait(timeout=4.0)
        slot1_release.set()
        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline:
            j0 = rt.store.get_job(job_on_slot0)[0]
            j1 = rt.store.get_job(job_on_slot1)[0]
            if j0 and j1 and j0["status"] == "cancelled" and j1["status"] == "done":
                break
            time.sleep(0.02)
        assert rt.store.get_job(job_on_slot0)[0]["status"] == "cancelled"  # type: ignore[index]
        assert rt.store.get_job(job_on_slot1)[0]["status"] == "done"  # type: ignore[index]

        # D. Fatal GPU init error on Slot 0 isolates Slot 0; remaining jobs finish on healthy Slot 1.
        iso_runs: list[tuple[int, str]] = []
        iso_logs: list[str] = []
        rt.event_bus.subscribe_sync(lambda ev: iso_logs.append(ev.message) if ev.kind == "log" else None)

        def _make_iso_stub(slot_i: int, runner_obj: PipelineRunner):
            def _stub(job_id: str, *, claimed_job: dict[str, Any] | None = None, **_kw: Any) -> JobRunResult:
                assert claimed_job is not None
                iso_runs.append((slot_i, str(claimed_job["video_name"])))
                if slot_i == 0:
                    rec = rt.store.finish_run(
                        job_id,
                        str(claimed_job["run_id"]),
                        status="failed",
                        error_code="CUDA_FATAL",
                        error_message="GPU #1 init failed",
                    )
                    runner_obj._emit_terminal(rec)
                    return JobRunResult(
                        job_id=job_id,
                        run_id=str(claimed_job["run_id"]),
                        status="failed",
                        srt_path="",
                        cue_count=0,
                        duration_s=0.05,
                        error_code="CUDA_FATAL",
                        error_message="GPU #1 init failed",
                    )
                time.sleep(0.04)
                rec = rt.store.finish_run(job_id, str(claimed_job["run_id"]), status="done", subtitle_cue_count=6, duration_s=0.05)
                runner_obj._emit_terminal(rec)
                return JobRunResult(job_id=job_id, run_id=str(claimed_job["run_id"]), status="done", srt_path="", cue_count=6, duration_s=0.05)

            return _stub

        for idx, r_obj in enumerate(rt._runners):
            monkeypatch.setattr(r_obj, "execute_job", _make_iso_stub(idx, r_obj))

        iso_vids = [tmp_path / f"iso-{i}.mp4" for i in range(4)]
        for iv in iso_vids:
            iv.write_bytes(b"i")
        iso_ids, _ = rt.submit_jobs([NewJobRequest(video_path=v, output_dir="", mode="zh", target_lang="简体中文", backend="llamacpp") for v in iso_vids])
        deadline = time.monotonic() + 6.0
        while time.monotonic() < deadline:
            sts = [rt.store.get_job(jid)[0]["status"] for jid in iso_ids]  # type: ignore[index]
            if all(st in ("done", "failed") for st in sts):
                break
            time.sleep(0.02)
        assert rt._dispatch_slots[0].isolated is True
        assert rt._dispatch_slots[1].isolated is False
        assert sum(1 for slot_i, _ in iso_runs if slot_i == 0) == 1
        assert sum(1 for slot_i, _ in iso_runs if slot_i == 1) == 3
        assert any("已暂时隔离" in m for m in iso_logs)

        # Saving unrelated settings MUST NOT clear isolated hardware-fault slots.
        rt.save_settings_guarded({"TARGET_LANG": "English"})
        assert rt._dispatch_slots[0].isolated is True
        # Sanity check FatalCudaError type check helper.
        assert isinstance(FatalCudaError("x"), FatalCudaError)
    finally:
        rt.shutdown()
        # All OS workspace GPU locks must be released upon shutdown.
        assert all(not g.is_held() for g in rt._slot_locks)


def test_cli_propagates_worker_and_sqlite_exceptions_nonzero(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Acceptance 3: CLI never silently returns exit code 0 when a worker thread or SQLite throws."""
    import sqlite3

    import cli as cli_mod
    from core.gpu import discovery as gpu_mod
    from core.store import JobStore
    from pipeline.runner import PipelineRunner

    dual_vk = [
        GpuDeviceInfo(index=0, name="Arc A770", total_mb=16384, free_mb=15000, used_mb=1384, backend="vulkan", vendor="intel", device_id="luid:0:101"),
        GpuDeviceInfo(index=1, name="Arc A770", total_mb=16384, free_mb=15000, used_mb=1384, backend="vulkan", vendor="intel", device_id="luid:0:102"),
    ]
    monkeypatch.setattr(gpu_mod, "probe_gpus", lambda _s=None: list(dual_vk))
    vids = [tmp_path / "err-0.mp4", tmp_path / "err-1.mp4"]
    for v in vids:
        v.write_bytes(b"e")

    # 1. Unhandled exception inside worker `execute_job` -> CLI returns non-zero with structured error.
    ws1 = WorkspacePaths(tmp_path / "cli_err1")
    ws1.ensure_runtime_dirs()

    def _boom_exec(self: PipelineRunner, *_a: Any, **_kw: Any) -> Any:
        raise RuntimeError("simulated worker crash")

    monkeypatch.setattr(PipelineRunner, "execute_job", _boom_exec)
    rc1 = cli_mod.run_cli(["run", str(vids[0]), str(vids[1]), "--json"], paths=ws1)
    assert rc1 != 0
    out1 = capsys.readouterr().out
    assert "CLI_EXECUTION_ERROR" in out1 and "simulated worker crash" in out1

    # 2. SQLite exception during concurrent `submit_and_start` -> CLI returns non-zero with structured error.
    ws2 = WorkspacePaths(tmp_path / "cli_err2")
    ws2.ensure_runtime_dirs()

    def _boom_sqlite(self: JobStore, *_a: Any, **_kw: Any) -> Any:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(JobStore, "submit_and_start", _boom_sqlite)
    rc2 = cli_mod.run_cli(["run", str(vids[0]), str(vids[1]), "--json"], paths=ws2)
    assert rc2 != 0
    out2 = capsys.readouterr().out
    assert "CLI_EXECUTION_ERROR" in out2 and "database is locked" in out2


def test_audio_scheduler_atomic_admission_low_disk_and_bg_cancel_handoff(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Acceptance 5 & 6: Dual-GPU low disk + prefetch=0 atomic admission, and foreground/background cancel handoff."""
    import cli as cli_mod
    from core.gpu import discovery as gpu_mod
    from core.media import AudioStreamInfo, MediaProbeInfo
    from pipeline.prefetch import AudioScheduler, PrefetchCandidate
    from pipeline.runner import JobRunResult, PipelineRunner

    ws = WorkspacePaths(tmp_path / "aud_atomic_ws")
    ws.ensure_runtime_dirs()
    snap_off = SettingsManager(ws).current().with_overrides(AUDIO_PREFETCH_CONCURRENCY=0)

    def _fake_probe(video_path: Path, **_kw: Any) -> MediaProbeInfo:
        st = AudioStreamInfo(stream_index=0, audio_ordinal=0, codec_name="aac", language="jpn", title="", channels=2)
        return MediaProbeInfo(duration_s=1000.0, audio_streams=(st,), selected_audio=st)

    def _write_wav(out_path: Path) -> Path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"RIFF" + b"\x00" * 64)
        return out_path

    # 1. Dual foregrounds under `AUDIO_PREFETCH_CONCURRENCY=0` with disk free enough for 1 video (~2.2 GiB free,
    #    each ~32 MB wav + 512 MB safety margin -> fits 1 easily; with huge fake 1.6 GiB plan, 2 concurrent
    #    premature reservations would falsely fail BOTH, whereas atomic admission serializes cleanly at cap=1!).
    est_plan_bytes = 1_600_000_000  # 1.6 GB
    free_disk_bytes = 2_400_000_000  # 2.4 GB -> fits ONE (1.6G + 512M = 2.13G), NOT TWO simultaneously!
    fg_active = [0]
    fg_max = [0]
    fg_mu = threading.Lock()
    fg1_entered = threading.Event()
    fg1_release = threading.Event()

    sched = AudioScheduler(ws)
    monkeypatch.setattr(sched._budget, "probe_free_bytes", lambda _p: free_disk_bytes)
    try:
        from pipeline import audio as audio_mod

        orig_probe_plan = audio_mod.probe_audio_plan
        monkeypatch.setattr(
            audio_mod,
            "is_valid_16k_wav",
            lambda p: Path(p).is_file() and Path(p).stat().st_size >= 44,
        )
        from pipeline import prefetch as pf_mod

        monkeypatch.setattr(pf_mod, "is_valid_16k_wav", lambda p: Path(p).is_file() and Path(p).stat().st_size >= 44)

        def _huge_plan(video_path: Path, snap: Any, **kw: Any) -> Any:
            p = orig_probe_plan(video_path, snap, **kw)
            return p.__class__(**{**p.__dict__, "estimated_bytes": est_plan_bytes})

        monkeypatch.setattr(pf_mod, "probe_audio_plan", _huge_plan)

        def _fg_extract(vpath: Path, out_wav: Path, **_kw: Any) -> Path:
            with fg_mu:
                fg_active[0] += 1
                fg_max[0] = max(fg_max[0], fg_active[0])
            if vpath.name == "fg0.mp4":
                fg1_entered.set()
                fg1_release.wait(timeout=4.0)
            else:
                time.sleep(0.05)
            _write_wav(out_wav)
            with fg_mu:
                fg_active[0] -= 1
            return out_wav

        v0, v1 = tmp_path / "fg0.mp4", tmp_path / "fg1.mp4"
        v0.write_bytes(b"0")
        v1.write_bytes(b"1")
        out_res: dict[str, Any] = {}
        out_err: dict[str, BaseException] = {}

        def _run_fg(key: str, vp: Path) -> None:
            try:
                out_res[key] = sched.acquire_audio(
                    key,
                    vp,
                    tmp_path / f"dir_{key}",
                    snap_off,
                    probe_fn=_fake_probe,
                    extract_fn=_fg_extract,
                    fingerprint_fn=lambda p: f"fp:{p.name}",
                    wav_duration_fn=lambda _p: 1000.0,
                )
            except BaseException as exc:
                out_err[key] = exc

        t0 = threading.Thread(target=_run_fg, args=("k0", v0))
        t1 = threading.Thread(target=_run_fg, args=("k1", v1))
        t0.start()
        assert fg1_entered.wait(timeout=3.0)
        t1.start()
        time.sleep(0.15)
        # Waiting fg1 MUST NOT have reserved a slot or disk while waiting behind fg0.
        st = sched.stats()
        assert st["foreground_extracting"] == 1
        assert st["reserved_bytes"] == est_plan_bytes
        fg1_release.set()
        t0.join(timeout=5.0)
        t1.join(timeout=5.0)
        assert not out_err, f"Unexpected low-disk atomic admission errors: {out_err}"
        assert set(out_res.keys()) == {"k0", "k1"}
        assert fg_max[0] == 1
    finally:
        sched.shutdown()

    # 2. Foreground clearance evicts pure background extract cleanly and hands off without overlap;
    #    a foreground claiming that evicted key does NOT wait on the cancelled background attempt.
    snap_bg = SettingsManager(ws).current().with_overrides(AUDIO_PREFETCH_CONCURRENCY=1)
    bg_started = threading.Event()
    bg_cancel_seen = threading.Event()
    bg_allow_exit = threading.Event()
    active_ext = [0]
    max_ext = [0]
    ext_mu = threading.Lock()

    def _handoff_extract(vpath: Path, out_wav: Path, *, cancel_event: threading.Event | None = None, **_kw: Any) -> Path:
        with ext_mu:
            active_ext[0] += 1
            max_ext[0] = max(max_ext[0], active_ext[0])
        try:
            if vpath.name == "bg_key.mp4" and cancel_event is not None and not bg_cancel_seen.is_set():
                bg_started.set()
                deadline = time.monotonic() + 4.0
                while time.monotonic() < deadline and not cancel_event.is_set():
                    time.sleep(0.01)
                if cancel_event.is_set():
                    bg_cancel_seen.set()
                    bg_allow_exit.wait(timeout=4.0)
                    from core.errors import JobCancelledError

                    raise JobCancelledError("bg evicted")
            return _write_wav(out_wav)
        finally:
            with ext_mu:
                active_ext[0] -= 1

    v_bg = tmp_path / "bg_key.mp4"
    v_fg = tmp_path / "fg_preempt.mp4"
    v_bg.write_bytes(b"bg")
    v_fg.write_bytes(b"fg")

    sched2 = AudioScheduler(
        ws,
        probe_fn=_fake_probe,
        extract_fn=_handoff_extract,
        fingerprint_fn=lambda p: f"fp:{p.name}",
        wav_duration_fn=lambda _p: 1000.0,
    )
    monkeypatch.setattr(sched2._budget, "probe_free_bytes", lambda _p: 20 * 1024**3)
    try:
        sched2.update_queue(
            [PrefetchCandidate(key="bg1", video_path=v_bg, snapshot=snap_bg, display_name="bg_key.mp4")]
        )
        assert bg_started.wait(timeout=4.0)

        fg_done = threading.Event()
        fg_err: list[BaseException] = []

        def _fg_preempt_run() -> None:
            try:
                sched2.acquire_audio(
                    "fg0",
                    v_fg,
                    tmp_path / "dir_fg_preempt",
                    snap_bg,
                    probe_fn=_fake_probe,
                    extract_fn=_handoff_extract,
                    fingerprint_fn=lambda p: f"fp:{p.name}",
                    wav_duration_fn=lambda _p: 1000.0,
                )
            except BaseException as exc:
                fg_err.append(exc)
            finally:
                fg_done.set()

        tf = threading.Thread(target=_fg_preempt_run)
        tf.start()
        assert bg_cancel_seen.wait(timeout=4.0)
        # Foreground MUST NOT start extracting until the cancelling background worker exits!
        time.sleep(0.1)
        assert not fg_done.is_set()
        assert max_ext[0] == 1
        bg_allow_exit.set()
        assert fg_done.wait(timeout=4.0)
        tf.join(timeout=2.0)
        assert not fg_err
        assert max_ext[0] == 1
    finally:
        sched2.shutdown()

    # 3. Multi-GPU CLI with `AUDIO_PREFETCH_CONCURRENCY=0` still attaches `AudioScheduler` (no bg prefetch).
    dual_vk = [
        GpuDeviceInfo(index=0, name="Arc A770", total_mb=16384, free_mb=15000, used_mb=1384, backend="vulkan", vendor="intel", device_id="luid:0:201"),
        GpuDeviceInfo(index=1, name="Arc A770", total_mb=16384, free_mb=15000, used_mb=1384, backend="vulkan", vendor="intel", device_id="luid:0:202"),
    ]
    monkeypatch.setattr(gpu_mod, "probe_gpus", lambda _s=None: list(dual_vk))
    cli_ws = WorkspacePaths(tmp_path / "cli_pf0_ws")
    cli_ws.ensure_runtime_dirs()
    seen_scheds: list[Any] = []

    def _check_pf_exec(self: PipelineRunner, job_id: str, *, claimed_job: dict[str, Any] | None = None, **_kw: Any) -> JobRunResult:
        assert claimed_job is not None
        seen_scheds.append(self.prefetch_manager)
        self.store.finish_run(job_id, str(claimed_job["run_id"]), status="done", subtitle_cue_count=1, duration_s=0.05)
        return JobRunResult(job_id=job_id, run_id=str(claimed_job["run_id"]), status="done", srt_path="", cue_count=1, duration_s=0.05)

    monkeypatch.setattr(PipelineRunner, "execute_job", _check_pf_exec)
    rc0 = cli_mod.run_cli(
        ["run", str(v0), str(v1), "--set", "AUDIO_PREFETCH_CONCURRENCY=0"],
        paths=cli_ws,
    )
    assert rc0 == 0 and len(seen_scheds) == 2
    assert all(s is not None and s._candidate_provider is None for s in seen_scheds)


def test_cross_process_gpu_lock_and_peer_idle_asr_eviction(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Acceptance 7: Cross-process GPU lock skips busy GPU, shares NVIDIA CUDA/Vulkan key, and evicts idle ASR on peer arrival."""
    from asr.worker import AsrWorkerManager
    from core.gpu import discovery as gpu_mod
    from core.gpu import (
        GpuCoordinator,
        SlotFileLockGuard,
        WorkspaceGpuLock,
        build_gpu_inventory,
    )
    from pipeline.dispatcher import DispatchSlot, JobDispatcher

    ws = WorkspacePaths(tmp_path / "xproc_ws")
    ws.ensure_runtime_dirs()
    snap = SettingsManager(ws).current()

    # 1. CUDA and forced-Vulkan targeting the same NVIDIA physical card resolve the EXACT same `lock_key`.
    nv_card = GpuDeviceInfo(
        index=0, name="NVIDIA GeForce RTX 4090", total_mb=24576, free_mb=22000, used_mb=2576,
        backend="cuda", vendor="nvidia", compute_cap="8.9", device_id="pci:0000:01:00.0",
    )
    vk_same_nv = GpuDeviceInfo(
        index=0, name="NVIDIA GeForce RTX 4090", total_mb=24576, free_mb=22000, used_mb=2576,
        backend="vulkan", vendor="nvidia", device_id="luid:0:99999",
    )
    monkeypatch.setattr(gpu_mod, "probe_nvidia_gpus", lambda: [nv_card])
    inv_cuda = build_gpu_inventory(snap.with_overrides(GPU_BACKEND="cuda"), gpus=[nv_card])
    inv_vk = build_gpu_inventory(snap.with_overrides(GPU_BACKEND="vulkan"), gpus=[vk_same_nv])
    assert inv_cuda.primary is not None and inv_vk.primary is not None
    assert inv_cuda.primary.lock_key == inv_vk.primary.lock_key

    # 2. When another process holds GPU 0's workspace lock, 2-GPU dispatcher skips GPU 0 and dispatches on GPU 1.
    dual = [
        GpuDeviceInfo(index=0, name="RTX 4090", total_mb=24576, free_mb=22000, used_mb=2576, backend="cuda", vendor="nvidia", compute_cap="8.9", device_id="pci:0000:01:00.0"),
        GpuDeviceInfo(index=1, name="RTX 4090", total_mb=24576, free_mb=22000, used_mb=2576, backend="cuda", vendor="nvidia", compute_cap="8.9", device_id="pci:0000:02:00.0"),
    ]
    inv2 = build_gpu_inventory(snap, gpus=dual)
    t0, t1 = inv2.eligible[0], inv2.eligible[1]
    ws_lock = WorkspaceGpuLock(ws)
    external_holder = ws_lock.try_acquire(t0)
    assert external_holder is not None
    try:
        guard0 = SlotFileLockGuard(ws_lock, t0, fallback_slot=0)
        guard1 = SlotFileLockGuard(ws_lock, t1, fallback_slot=1)
        dummy_asr = SimpleNamespace(shutdown=lambda: True)
        dummy_r0 = SimpleNamespace(gpu_label="GPU #1", asr_worker=dummy_asr)
        dummy_r1 = SimpleNamespace(gpu_label="GPU #2", asr_worker=dummy_asr)
        slots = [
            DispatchSlot(slot_index=0, runner=dummy_r0, target=t0, lock_guard=guard0),  # type: ignore[arg-type]
            DispatchSlot(slot_index=1, runner=dummy_r1, target=t1, lock_guard=guard1),  # type: ignore[arg-type]
        ]
        pending = ["job-A"]
        ran_on: list[int] = []

        disp = JobDispatcher(
            slots,
            get_worker_limit=lambda: 1,
            has_pending=lambda: bool(pending),
            claim_next=lambda _s: pending.pop(0) if pending else None,
            execute_item=lambda s, it: (ran_on.append(s.slot_index) or it),
            on_item_done=lambda *_a: None,
            stop_when_idle=True,
            lock_retry_s=0.05,
        )
        disp.run_blocking()
        assert ran_on == [1]
        assert not guard0.is_held() and not guard1.is_held()
    finally:
        WorkspaceGpuLock.release(external_holder)

    # 3. Idle ASR worker keeps GPU lock while alone (`peer=False`), then auto-evicts and releases lock when a peer arrives!
    peer_flag = [False]
    guard = SlotFileLockGuard(ws_lock, t0, fallback_slot=0)
    assert guard.try_acquire_for_job() is True

    mgr = AsrWorkerManager(
        ws,
        GpuCoordinator(),
        gpu_target=t0,
        slot_lock=guard,
        has_peers_fn=lambda: peer_flag[0],
        idle_poll_interval_s=0.05,
    )

    class _IdleFakeProc:
        pid = 77777
        _alive = True
        stdin = SimpleNamespace(closed=False, write=lambda _s: None, flush=lambda: None, close=lambda: None)
        stdout = SimpleNamespace(closed=False, close=lambda: None)

        def poll(self) -> int | None:
            return None if self._alive else 0

        def wait(self, timeout: float = 1.0) -> int:
            self._alive = False
            return 0

    fake_proc = _IdleFakeProc()
    mgr._proc = fake_proc  # type: ignore[assignment]
    guard.mark_asr_resident(True)
    mgr._schedule_idle_shutdown(300.0)
    # Job finishes while alone -> lock stays held for warm ASR residency (peer cannot grab GPU yet).
    guard.release_for_job(has_peers=False, shutdown_asr=mgr.shutdown)
    assert guard.is_held() is True
    assert ws_lock.try_acquire(t0) is None

    # Now a second jav-sub process opens (`peer_flag[0] = True`) -> idle watchdog shuts down ASR & frees lock!
    peer_flag[0] = True
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and guard.is_held():
        time.sleep(0.02)
    assert guard.is_held() is False
    assert fake_proc._alive is False
    peer_lock = ws_lock.try_acquire(t0)
    assert peer_lock is not None
    WorkspaceGpuLock.release(peer_lock)


def test_audit_p1_vulkan_identity_admission_lock_idle_timer_and_dispatcher_guards(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Fault-injection regressions for P1-1 (Vulkan identity), P1-2 (admission lock), P1-3 (idle timer), P1-4 (gate + SQLite terminal)."""
    from concurrent.futures import Future

    import llm.local_server as ls_mod
    from asr import moss_ggml_engine as engine_mod
    from asr.worker import AsrWorkerManager
    from core.gpu import discovery as gpu_mod
    from core.errors import FatalCudaError
    from core.gpu import (
        GpuCoordinator,
        GpuTarget,
        SlotFileLockGuard,
        WorkspaceGpuLock,
        validate_vulkan_device_identity,
    )
    from core.store import JobStore, NewJobRequest
    from pipeline.dispatcher import DispatchSlot, JobDispatcher
    from web.runtime import WebRuntime

    ws = WorkspacePaths(tmp_path / "p1_audit_ws")
    ws.ensure_runtime_dirs()
    snap = SettingsManager(ws).current()

    # --- P1-1: Vulkan device identity validation blocks silent positional fallback ---
    gpu_b_dict = {
        "name": "Vulkan0",
        "description": "AMD Radeon RX 6600",
        "type": 1,
        "backend": "vulkan",
        "total_mb": 8192,
        "free_mb": 7800,
    }
    # Expected 16 GB GPU-A missing, GPU-B 8 GB shifted to index 0 -> both LLM & ASR must fail closed.
    with pytest.raises(FatalCudaError, match="已禁用设备回退"):
        validate_vulkan_device_identity(
            gpu_b_dict, expected_name="Intel(R) Arc(TM) A770 Graphics", expected_total_mb=16384
        )
    # Matching normalized name & close driver-reported VRAM passes cleanly.
    validate_vulkan_device_identity(
        {"name": "Vulkan0", "description": "Intel Arc A770 Graphics", "total_mb": 15800},
        expected_name="Intel(R) Arc(TM) A770 Graphics",
        expected_total_mb=16384,
    )

    rt_dir = ws.runtime_llama_dir
    rt_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("llama-server.exe", "ggml.dll", "ggml-base.dll", "ggml-vulkan.dll", "llama.dll"):
        (rt_dir / fname).write_bytes(b"vk")
    monkeypatch.setattr(ls_mod, "probe_ggml_discrete_gpus", lambda *_a, **_kw: ([gpu_b_dict], "Vulkan0"))
    monkeypatch.setattr(ls_mod, "allow_all_vulkan_discrete_devices", lambda _s=None: True)
    target_gpu_a = GpuTarget(
        backend="vulkan",
        probe_index=0,
        device_index=0,
        runtime_name="",
        name="Intel(R) Arc(TM) A770 Graphics",
        total_mb=16384,
        vendor="intel",
        device_id="luid:0:101",
    )
    with pytest.raises(FatalCudaError, match="已禁用设备回退"):
        ls_mod._resolve_live_vulkan_gpu(rt_dir / "llama-server.exe", snap, gpu_index=0, gpu_target=target_gpu_a)

    monkeypatch.setattr(engine_mod, "_collect_ggml_gpu_devices", lambda _libs: [(gpu_b_dict, object())])
    with pytest.raises(FatalCudaError, match="已禁用设备回退"):
        engine_mod.MossAudioEncoderGgml(
            SimpleNamespace(ggml_base=SimpleNamespace()),  # type: ignore[arg-type]
            tmp_path / "mmproj.gguf",
            gpu_device_index=0,
            expected_gpu_name="Intel(R) Arc(TM) A770 Graphics",
            expected_gpu_total_mb=16384,
            backend="vulkan",
            allow_non_amd_vulkan=True,
        )

    # --- P1-2: `admission.lock` enforces strict mutual exclusion between per-device PCI lock & `gpu-shared` ---
    ws_lock = WorkspaceGpuLock(ws)
    cuda_t0 = GpuTarget(
        backend="cuda", probe_index=0, device_index=0, runtime_name="CUDA0",
        name="RTX 4090", total_mb=24576, vendor="nvidia", device_id="pci:0000:06:00.0",
        lock_id="gpu-cuda-pci:0000:06:00.0",
    )
    cuda_t1 = GpuTarget(
        backend="cuda", probe_index=1, device_index=1, runtime_name="CUDA1",
        name="RTX 4090", total_mb=24576, vendor="nvidia", device_id="pci:0000:07:00.0",
        lock_id="gpu-cuda-pci:0000:07:00.0",
    )
    shared_t = GpuTarget(
        backend="vulkan", probe_index=0, device_index=0, runtime_name="",
        name="RTX 4090", total_mb=24576, vendor="nvidia", device_id="", lock_id="gpu-shared",
    )

    # Order 1: CUDA acquired first -> `gpu-shared` blocked; releasing CUDA lets `gpu-shared` acquire.
    lk_cuda = ws_lock.try_acquire(cuda_t0)
    assert lk_cuda is not None
    assert ws_lock.try_acquire(shared_t) is None
    # Parallel second known GPU still acquires freely alongside `cuda_t0`.
    lk_cuda1 = ws_lock.try_acquire(cuda_t1)
    assert lk_cuda1 is not None
    WorkspaceGpuLock.release(lk_cuda)
    WorkspaceGpuLock.release(lk_cuda1)

    # Order 2: `gpu-shared` acquired first -> known CUDA lock blocked; releasing `gpu-shared` unblocks CUDA.
    lk_shared = ws_lock.try_acquire(shared_t)
    assert lk_shared is not None
    assert ws_lock.try_acquire(cuda_t0) is None
    WorkspaceGpuLock.release(lk_shared)
    lk_cuda_again = ws_lock.try_acquire(cuda_t0)
    assert lk_cuda_again is not None
    WorkspaceGpuLock.release(lk_cuda_again)

    # --- P1-3: Idle ASR timer survives active job phase (e.g. API translation) and still fires after release ---
    guard_idle = SlotFileLockGuard(ws_lock, cuda_t0, fallback_slot=0)
    assert guard_idle.try_acquire_for_job() is True
    mgr_idle = AsrWorkerManager(
        ws,
        GpuCoordinator(),
        gpu_target=cuda_t0,
        slot_lock=guard_idle,
        has_peers_fn=lambda: False,
        idle_poll_interval_s=0.05,
    )

    class _ApiTransFakeProc:
        pid = 88881
        _alive = True
        stdin = SimpleNamespace(closed=False, write=lambda _s: None, flush=lambda: None, close=lambda: None)
        stdout = SimpleNamespace(closed=False, close=lambda: None)

        def poll(self) -> int | None:
            return None if self._alive else 0

        def wait(self, timeout: float = 1.0) -> int:
            self._alive = False
            return 0

    proc_api = _ApiTransFakeProc()
    mgr_idle._proc = proc_api  # type: ignore[assignment]
    guard_idle.mark_asr_resident(True)
    # Schedule short idle deadline (0.12s) while job STILL holds GPU (simulating post-ASR API translation).
    mgr_idle._schedule_idle_shutdown(0.12)
    time.sleep(0.25)
    # Must NOT have killed ASR during active job, AND timer must STILL be armed!
    assert proc_api._alive is True
    timer_deadline = time.monotonic() + 0.5
    timer_armed = False
    while time.monotonic() < timer_deadline:
        with mgr_idle._lock:
            if mgr_idle._idle_timer is not None:
                timer_armed = True
                break
        time.sleep(0.01)
    assert timer_armed is True
    # Now job finishes API translation -> releases job hold; preserved expired deadline must evict ASR promptly!
    guard_idle.release_for_job(has_peers=False, shutdown_asr=mgr_idle.shutdown)
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and (proc_api._alive or guard_idle.is_held()):
        time.sleep(0.02)
    assert proc_api._alive is False
    assert guard_idle.is_held() is False

    # --- P1-4A: Dispatcher `accepted = Future()` blocks ghost execution even if worker dequeues before `submit()` raises ---
    executed_items: list[str] = []
    done_errors: list[tuple[str, BaseException | None]] = []
    ghost_thread_done = threading.Event()
    guard_gate = SlotFileLockGuard(ws_lock, cuda_t0, fallback_slot=0)
    dummy_slot = DispatchSlot(
        slot_index=0,
        runner=SimpleNamespace(gpu_label="GPU #1", asr_worker=SimpleNamespace(shutdown=lambda: True)),  # type: ignore[arg-type]
        target=cuda_t0,
        lock_guard=guard_gate,
    )
    items_q = ["ghost-A"]
    disp_gate = JobDispatcher(
        [dummy_slot],
        get_worker_limit=lambda: 1,
        has_pending=lambda: bool(items_q),
        claim_next=lambda _s: items_q.pop(0) if items_q else None,
        execute_item=lambda _s, it: (executed_items.append(it) or it),
        on_item_done=lambda _s, it, _res, err: done_errors.append((it, err)),
        stop_when_idle=True,
        lock_retry_s=0.05,
    )

    class _PreemptThenFailPool:
        def submit(self, fn: Any, *args: Any, **kwargs: Any) -> Future[Any]:
            # Simulate an already-running worker thread picking up `fn` BEFORE `submit()` fails to spawn a new thread!
            def _worker_grab() -> None:
                try:
                    fn(*args, **kwargs)
                finally:
                    ghost_thread_done.set()

            t = threading.Thread(target=_worker_grab, daemon=True)
            t.start()
            time.sleep(0.03)  # Give worker thread time to block on `accepted.result()` before `submit()` raises.
            raise RuntimeError("can't start new thread")

        def shutdown(self, **_kw: Any) -> None:
            return None

    disp_gate._pool.shutdown(wait=False)
    disp_gate._pool = _PreemptThenFailPool()  # type: ignore[assignment]
    disp_gate.run_blocking()
    assert ghost_thread_done.wait(timeout=2.0)
    assert executed_items == []
    assert len(done_errors) == 1 and isinstance(done_errors[0][1], RuntimeError)
    assert guard_gate.is_held() is False

    # --- P1-4B: SQLite `finish_run(..., only_if_active=True)` protects terminal states & WebRuntime never leaves zombie running ---
    store = JobStore(ws.web_db_path, recover_interrupted=False)
    try:
        v_done = tmp_path / "term_done.mp4"
        v_can = tmp_path / "term_can.mp4"
        v_done.write_bytes(b"1")
        v_can.write_bytes(b"2")
        c_done = store.submit_and_start(NewJobRequest(video_path=v_done, output_dir="", mode="zh", target_lang="简体中文", backend="llamacpp"))
        assert store.finish_run(str(c_done["job_id"]), str(c_done["run_id"]), status="done", subtitle_cue_count=5) is not None
        # Fallback crash finisher must NEVER overwrite an already-`done` job!
        assert store.finish_run(str(c_done["job_id"]), str(c_done["run_id"]), status="failed", error_code="ERR", only_if_active=True) is None
        j_done, _, _, _ = store.get_job(str(c_done["job_id"]))
        assert j_done is not None and j_done["status"] == "done"

        # Cancelling job preserves cancel priority when fallback crash finisher runs.
        c_can = store.submit_and_start(NewJobRequest(video_path=v_can, output_dir="", mode="zh", target_lang="简体中文", backend="llamacpp"))
        action, _ = store.request_cancel(str(c_can["job_id"]))
        assert action == "cancelling"
        rec_can = store.finish_run(str(c_can["job_id"]), str(c_can["run_id"]), status="failed", error_code="ERR", only_if_active=True)
        assert rec_can is not None and rec_can["status"] == "cancelled"
    finally:
        store.close()

    # End-to-end WebRuntime unhandled worker crash transitions SQLite row cleanly to `failed` (no zombie `running`).
    ws_crash = WorkspacePaths(tmp_path / "web_crash_ws")
    ws_crash.ensure_runtime_dirs()
    monkeypatch.setattr(gpu_mod, "probe_gpus", lambda _s=None: [
        GpuDeviceInfo(index=0, name="RTX 4090", total_mb=24576, free_mb=22000, used_mb=2576, backend="cuda", vendor="nvidia", compute_cap="8.9", device_id="pci:0000:08:00.0")
    ])
    rt_crash = WebRuntime(paths=ws_crash, start_worker=False)
    try:
        def _crash_exec(*_a: Any, **_kw: Any) -> Any:
            raise RuntimeError("unhandled runner crash")

        monkeypatch.setattr(rt_crash.runner, "execute_job", _crash_exec)
        rt_crash.start_dispatcher()
        v_crash = tmp_path / "crash.mp4"
        v_crash.write_bytes(b"x")
        c_ids, _ = rt_crash.submit_jobs([NewJobRequest(video_path=v_crash, output_dir="", mode="zh", target_lang="简体中文", backend="llamacpp")])
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            j_c, _, _, _ = rt_crash.store.get_job(c_ids[0])
            if j_c and j_c["status"] == "failed":
                break
            time.sleep(0.02)
        j_c, _, _, _ = rt_crash.store.get_job(c_ids[0])
        assert j_c is not None and j_c["status"] == "failed"
        assert "unhandled runner crash" in str(j_c["error"])
        assert len(rt_crash._active_job_ids) == 0
        assert rt_crash.store.has_inflight_jobs() is False and rt_crash.store.has_paused_jobs() is False

        # --- P1-2: Post-claim setup exception (`claim_foreground` throws) cleanly finalizes claimed job ---
        v_claim_boom = tmp_path / "claim_boom.mp4"
        v_claim_boom.write_bytes(b"y")
        cb_ids, _ = rt_crash.submit_jobs(
            [NewJobRequest(video_path=v_claim_boom, output_dir="", mode="zh", target_lang="简体中文", backend="llamacpp")]
        )
        # Wait for previous dispatcher cycle; inject failure directly in `_claim_next_for_slot` via `claim_foreground`.
        rt_crash._dispatcher.stop(wait=True, timeout_s=2.0)
        ws_claim_err = WorkspacePaths(tmp_path / "web_claim_err_ws")
        ws_claim_err.ensure_runtime_dirs()
        rt_ce = WebRuntime(paths=ws_claim_err, start_worker=False)
        try:
            v_ce = tmp_path / "ce.mp4"
            v_ce.write_bytes(b"z")
            ce_ids, _ = rt_ce.submit_jobs(
                [NewJobRequest(video_path=v_ce, output_dir="", mode="zh", target_lang="简体中文", backend="llamacpp")]
            )
            # Pre-claim `has_paused_jobs` error must leave job cleanly `queued` (never stranded `running`).
            orig_has_paused = rt_ce.store.has_paused_jobs
            monkeypatch.setattr(rt_ce.store, "has_paused_jobs", lambda: (_ for _ in ()).throw(RuntimeError("paused boom")))
            with pytest.raises(RuntimeError, match="paused boom"):
                rt_ce._claim_next_for_slot(rt_ce._dispatch_slots[0])
            j_ce0, _, _, _ = rt_ce.store.get_job(ce_ids[0])
            assert j_ce0 is not None and j_ce0["status"] == "queued"
            assert len(rt_ce._active_job_ids) == 0

            # Post-claim `claim_foreground` error must roll back memory and finalize SQLite row to `failed`.
            monkeypatch.setattr(rt_ce.store, "has_paused_jobs", orig_has_paused)
            monkeypatch.setattr(
                rt_ce.prefetch,
                "claim_foreground",
                lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("prefetch boom")),
            )
            with pytest.raises(RuntimeError, match="prefetch boom"):
                rt_ce._claim_next_for_slot(rt_ce._dispatch_slots[0])
            j_ce1, _, _, _ = rt_ce.store.get_job(ce_ids[0])
            assert j_ce1 is not None and j_ce1["status"] == "failed"
            assert "prefetch boom" in str(j_ce1["error"])
            assert len(rt_ce._active_job_ids) == 0
            assert rt_ce.store.has_inflight_jobs() is False and rt_ce.store.has_paused_jobs() is False
        finally:
            rt_ce.shutdown()
        assert cb_ids
    finally:
        rt_crash.shutdown()

    # --- P2-1: Vulkan model-suffix strictness (RX 6800 vs XT, RTX 3070 Ti vs 3070) & `runtime_name` branch check ---
    with pytest.raises(FatalCudaError, match="已禁用设备回退"):
        validate_vulkan_device_identity(
            {"name": "Vulkan0", "description": "AMD Radeon RX 6800 XT", "total_mb": 16384},
            expected_name="AMD Radeon RX 6800",
            expected_total_mb=16384,
        )
    with pytest.raises(FatalCudaError, match="已禁用设备回退"):
        validate_vulkan_device_identity(
            {"name": "Vulkan0", "description": "GeForce RTX 3070", "total_mb": 8192},
            expected_name="NVIDIA GeForce RTX 3070 Ti",
            expected_total_mb=8192,
        )
    # Explicit `runtime_name="Vulkan0"` branch must STILL run identity check in both LLM and ASR!
    rx6800xt = {
        "name": "Vulkan0",
        "description": "AMD Radeon RX 6800 XT",
        "type": 1,
        "backend": "vulkan",
        "total_mb": 16384,
        "free_mb": 15000,
    }
    monkeypatch.setattr(ls_mod, "probe_ggml_discrete_gpus", lambda *_a, **_kw: ([rx6800xt], "Vulkan0"))
    target_rx6800_named = GpuTarget(
        backend="vulkan",
        probe_index=0,
        device_index=0,
        runtime_name="Vulkan0",
        name="AMD Radeon RX 6800",
        total_mb=16384,
        vendor="amd",
        device_id="luid:0:301",
    )
    with pytest.raises(FatalCudaError, match="已禁用设备回退"):
        ls_mod._resolve_live_vulkan_gpu(rt_dir / "llama-server.exe", snap, gpu_index=0, gpu_target=target_rx6800_named)
    monkeypatch.setattr(engine_mod, "_collect_ggml_gpu_devices", lambda _libs: [(rx6800xt, object())])
    with pytest.raises(FatalCudaError, match="已禁用设备回退"):
        engine_mod.MossAudioEncoderGgml(
            SimpleNamespace(ggml_base=SimpleNamespace()),  # type: ignore[arg-type]
            tmp_path / "mmproj.gguf",
            gpu_device_index=0,
            gpu_device_name="Vulkan0",
            expected_gpu_name="AMD Radeon RX 6800",
            expected_gpu_total_mb=16384,
            backend="vulkan",
            allow_non_amd_vulkan=True,
        )

    # --- P2-2: Idle ASR subprocess exiting on its own releases `_asr_resident` and OS GPU lock ---
    guard_dead = SlotFileLockGuard(ws_lock, cuda_t0, fallback_slot=0)
    assert guard_dead.try_acquire_for_job() is True
    mgr_dead = AsrWorkerManager(
        ws,
        GpuCoordinator(),
        gpu_target=cuda_t0,
        slot_lock=guard_dead,
        has_peers_fn=lambda: False,
        idle_poll_interval_s=0.05,
    )
    proc_dead = _ApiTransFakeProc()
    mgr_dead._proc = proc_dead  # type: ignore[assignment]
    guard_dead.mark_asr_resident(True)
    mgr_dead._schedule_idle_shutdown(300.0)
    guard_dead.release_for_job(has_peers=False, shutdown_asr=mgr_dead.shutdown)
    assert guard_dead.is_held() is True
    # Simulate unexpected child crash/exit while idle.
    proc_dead._alive = False
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and guard_dead.is_held():
        time.sleep(0.02)
    assert guard_dead.is_held() is False
    assert mgr_dead._proc is None
    reacq = ws_lock.try_acquire(cuda_t0)
    assert reacq is not None
    WorkspaceGpuLock.release(reacq)

    # --- P2 (between-poll exit window): child dying between first and second `poll()` still releases GPU lock ---
    guard_mid = SlotFileLockGuard(ws_lock, cuda_t0, fallback_slot=0)
    assert guard_mid.try_acquire_for_job() is True
    mgr_mid = AsrWorkerManager(
        ws,
        GpuCoordinator(),
        gpu_target=cuda_t0,
        slot_lock=guard_mid,
        has_peers_fn=lambda: False,
        idle_poll_interval_s=0.05,
    )

    class _MidExitProc:
        pid = 88882
        _polls = 0
        stdin = SimpleNamespace(closed=False, write=lambda _s: None, flush=lambda: None, close=lambda: None)
        stdout = SimpleNamespace(closed=False, close=lambda: None)

        def poll(self) -> int | None:
            self._polls += 1
            return None if self._polls == 1 else 0

    mgr_mid._proc = _MidExitProc()  # type: ignore[assignment]
    guard_mid.mark_asr_resident(True)
    guard_mid.release_for_job(has_peers=False, shutdown_asr=mgr_mid.shutdown)
    assert guard_mid.is_held() is True
    mgr_mid._on_idle_tick(time.monotonic() + 300.0)
    assert mgr_mid._proc is None
    assert guard_mid.is_held() is False
    reacq_mid = ws_lock.try_acquire(cuda_t0)
    assert reacq_mid is not None
    WorkspaceGpuLock.release(reacq_mid)


def test_release_foreground_exception_never_breaks_cli_exit_code_or_web_cleanup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """P1: `release_foreground()` raising must not turn CLI failed runs into exit 0 or leak Web active jobs."""
    import cli as cli_mod
    from core.gpu import discovery as gpu_mod
    from core.store import NewJobRequest
    from pipeline.prefetch import AudioScheduler
    from pipeline.runner import JobRunResult, PipelineRunner
    from web.runtime import WebRuntime

    dual_vk = [
        GpuDeviceInfo(index=0, name="Arc A770", total_mb=16384, free_mb=15000, used_mb=1384, backend="vulkan", vendor="intel", device_id="luid:0:501"),
        GpuDeviceInfo(index=1, name="Arc A770", total_mb=16384, free_mb=15000, used_mb=1384, backend="vulkan", vendor="intel", device_id="luid:0:502"),
    ]
    monkeypatch.setattr(gpu_mod, "probe_gpus", lambda _s=None: list(dual_vk))
    monkeypatch.setattr(
        AudioScheduler,
        "release_foreground",
        lambda self, key: (_ for _ in ()).throw(RuntimeError(f"release boom for {key}")),
    )

    v0, v1 = tmp_path / "rel-0.mp4", tmp_path / "rel-1.mp4"
    v0.write_bytes(b"a")
    v1.write_bytes(b"b")

    # 1. CLI with 2 failed jobs and failing `release_foreground()` still returns exit code 4 with 2 results!
    cli_ws = WorkspacePaths(tmp_path / "cli_rel_err_ws")
    cli_ws.ensure_runtime_dirs()

    def _fail_exec(self: PipelineRunner, job_id: str, *, claimed_job: dict[str, Any] | None = None, **_kw: Any) -> JobRunResult:
        assert claimed_job is not None
        self.store.finish_run(
            job_id,
            str(claimed_job["run_id"]),
            status="failed",
            error_code="ASR_CHUNK_FAILED",
            error_message="boom",
        )
        return JobRunResult(
            job_id=job_id,
            run_id=str(claimed_job["run_id"]),
            status="failed",
            srt_path="",
            cue_count=0,
            duration_s=0.05,
            error_code="ASR_CHUNK_FAILED",
            error_message="boom",
        )

    monkeypatch.setattr(PipelineRunner, "execute_job", _fail_exec)
    rc = cli_mod.run_cli(["run", str(v0), str(v1), "--json"], paths=cli_ws)
    assert rc == 4
    events = [json.loads(ln) for ln in capsys.readouterr().out.splitlines() if ln.strip()]
    summary = [ev for ev in events if ev.get("kind") == "summary"][-1]
    assert summary["ok"] is False and len(summary["results"]) == 2

    # 2. WebRuntime with failing `release_foreground()` still clears `_active_job_ids` cleanly!
    web_ws = WorkspacePaths(tmp_path / "web_rel_err_ws")
    web_ws.ensure_runtime_dirs()
    rt = WebRuntime(paths=web_ws, start_worker=False)
    try:
        rt.start_dispatcher()
        ids, _ = rt.submit_jobs(
            [NewJobRequest(video_path=v0, output_dir="", mode="zh", target_lang="简体中文", backend="llamacpp")]
        )
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            j, _, _, _ = rt.store.get_job(ids[0])
            if j and j["status"] == "failed" and len(rt._active_job_ids) == 0:
                break
            time.sleep(0.02)
        j, _, _, _ = rt.store.get_job(ids[0])
        assert j is not None and j["status"] == "failed"
        assert len(rt._active_job_ids) == 0
    finally:
        rt.shutdown()


def test_gpu_strict_physical_identity_all_slots_isolation_and_oom_non_isolation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """P1: strict physical device_id matching (no sibling fallback), OOM non-isolation, and all-slots-isolated pause/stop."""
    import cli as cli_mod
    from core.gpu import discovery as gpu_mod
    from core.errors import FatalCudaError
    from core.gpu import GpuTarget, require_cuda_gpu
    from core.store import NewJobRequest
    from pipeline.runner import JobRunResult, PipelineRunner
    from web.runtime import WebRuntime

    # 1. Strict physical `device_id` binding: when GPU-A disappears and GPU-B shifts to index 0,
    #    both CUDA and Vulkan MUST fail fast instead of silently binding GPU-B!
    cuda_b_shifted = GpuDeviceInfo(
        index=0,
        name="NVIDIA GeForce RTX 4090",
        total_mb=24576,
        free_mb=22000,
        used_mb=2576,
        backend="cuda",
        vendor="nvidia",
        compute_cap="8.9",
        device_id="pci:0000:02:00.0",
    )
    target_cuda_a = GpuTarget(
        backend="cuda",
        probe_index=0,
        device_index=0,
        runtime_name="CUDA0",
        name="NVIDIA GeForce RTX 4090",
        total_mb=24576,
        vendor="nvidia",
        device_id="pci:0000:01:00.0",
    )
    monkeypatch.setattr(gpu_mod, "probe_gpus", lambda _s=None: [cuda_b_shifted])
    with pytest.raises(FatalCudaError, match="当前不可用"):
        require_cuda_gpu(gpu_target=target_cuda_a)

    vk_b_shifted = GpuDeviceInfo(
        index=0,
        name="Intel(R) Arc(TM) A770 Graphics",
        total_mb=16384,
        free_mb=15000,
        used_mb=1384,
        backend="vulkan",
        vendor="intel",
        device_id="luid:0:2002",
    )
    target_vk_a = GpuTarget(
        backend="vulkan",
        probe_index=0,
        device_index=0,
        runtime_name="Vulkan0",
        name="Intel(R) Arc(TM) A770 Graphics",
        total_mb=16384,
        vendor="intel",
        device_id="luid:0:1001",
    )
    monkeypatch.setattr(gpu_mod, "probe_gpus", lambda _s=None: [vk_b_shifted])
    with pytest.raises(FatalCudaError, match="当前不可用"):
        require_cuda_gpu(gpu_target=target_vk_a)

    # 2. Dual-GPU WebRuntime: OUT_OF_MEMORY must NOT isolate a GPU; CUDA_FATAL on BOTH GPUs isolates
    #    both slots and auto-pauses the remaining queued jobs without failing them!
    dual_vk = [
        GpuDeviceInfo(index=0, name="Arc A770", total_mb=16384, free_mb=15000, used_mb=1384, backend="vulkan", vendor="intel", device_id="luid:0:701"),
        GpuDeviceInfo(index=1, name="Arc A770", total_mb=16384, free_mb=15000, used_mb=1384, backend="vulkan", vendor="intel", device_id="luid:0:702"),
    ]
    monkeypatch.setattr(gpu_mod, "probe_gpus", lambda _s=None: list(dual_vk))

    web_ws = WorkspacePaths(tmp_path / "web_all_iso_ws")
    web_ws.ensure_runtime_dirs()
    rt = WebRuntime(paths=web_ws, start_worker=False)
    try:
        oom_slots: list[int] = []

        def _make_oom_then_ok(slot_i: int, r_obj: PipelineRunner) -> Any:
            first_seen = {"done": False}

            def _exec(job_id: str, *, claimed_job: dict[str, Any] | None = None, **_kw: Any) -> JobRunResult:
                assert claimed_job is not None
                oom_slots.append(slot_i)
                time.sleep(0.03)
                if slot_i == 0 and not first_seen["done"]:
                    first_seen["done"] = True
                    r_obj.store.finish_run(
                        job_id,
                        str(claimed_job["run_id"]),
                        status="failed",
                        error_code="OUT_OF_MEMORY",
                        error_message="当前显存不足",
                    )
                    return JobRunResult(
                        job_id=job_id,
                        run_id=str(claimed_job["run_id"]),
                        status="failed",
                        srt_path="",
                        cue_count=0,
                        duration_s=0.03,
                        error_code="OUT_OF_MEMORY",
                        error_message="当前显存不足",
                    )
                r_obj.store.finish_run(job_id, str(claimed_job["run_id"]), status="done", subtitle_cue_count=3)
                return JobRunResult(
                    job_id=job_id,
                    run_id=str(claimed_job["run_id"]),
                    status="done",
                    srt_path="",
                    cue_count=3,
                    duration_s=0.03,
                )

            return _exec

        for idx, r_obj in enumerate(rt._runners):
            monkeypatch.setattr(r_obj, "execute_job", _make_oom_then_ok(idx, r_obj))

        rt.start_dispatcher()
        oom_vids = [tmp_path / f"oom-{i}.mp4" for i in range(4)]
        for p in oom_vids:
            p.write_bytes(b"o")
        oom_ids, _ = rt.submit_jobs(
            [NewJobRequest(video_path=p, output_dir="", mode="ja_only", target_lang="简体中文", backend="llamacpp") for p in oom_vids]
        )
        deadline = time.monotonic() + 6.0
        while time.monotonic() < deadline:
            if all(rt.store.get_job(j)[0]["status"] in ("done", "failed") for j in oom_ids):  # type: ignore[index]
                break
            time.sleep(0.02)
        assert rt._dispatch_slots[0].isolated is False
        assert rt._dispatch_slots[1].isolated is False
        assert sum(1 for s in oom_slots if s == 0) >= 2

        # Now BOTH slots hit CUDA_FATAL -> both get isolated, remaining 3 jobs auto-paused!
        both_logs: list[str] = []
        rt.event_bus.subscribe_sync(lambda ev: both_logs.append(ev.message) if ev.kind == "log" else None)

        def _make_all_fatal(r_obj: PipelineRunner) -> Any:
            def _exec(job_id: str, *, claimed_job: dict[str, Any] | None = None, **_kw: Any) -> JobRunResult:
                assert claimed_job is not None
                time.sleep(0.04)
                r_obj.store.finish_run(
                    job_id,
                    str(claimed_job["run_id"]),
                    status="failed",
                    error_code="CUDA_FATAL",
                    error_message="目标显卡当前不可用",
                )
                return JobRunResult(
                    job_id=job_id,
                    run_id=str(claimed_job["run_id"]),
                    status="failed",
                    srt_path="",
                    cue_count=0,
                    duration_s=0.04,
                    error_code="CUDA_FATAL",
                    error_message="目标显卡当前不可用",
                )

            return _exec

        for r_obj in rt._runners:
            monkeypatch.setattr(r_obj, "execute_job", _make_all_fatal(r_obj))

        fat_vids = [tmp_path / f"allfat-{i}.mp4" for i in range(5)]
        for p in fat_vids:
            p.write_bytes(b"f")
        fat_ids, _ = rt.submit_jobs(
            [NewJobRequest(video_path=p, output_dir="", mode="ja_only", target_lang="简体中文", backend="llamacpp") for p in fat_vids]
        )
        deadline = time.monotonic() + 6.0
        while time.monotonic() < deadline:
            sts = [rt.store.get_job(j)[0]["status"] for j in fat_ids]  # type: ignore[index]
            if sts.count("failed") == 2 and sts.count("paused") == 3:
                break
            time.sleep(0.02)
        sts = [rt.store.get_job(j)[0]["status"] for j in fat_ids]  # type: ignore[index]
        assert rt._dispatch_slots[0].isolated is True
        assert rt._dispatch_slots[1].isolated is True
        assert sts.count("failed") == 2
        assert sts.count("paused") == 3
        assert any("所有可用显卡均发生硬件或驱动异常" in m for m in both_logs)

        # P1-01: Once all GPU slots are isolated, resume_all is rejected (CUDA_FATAL -> HTTP 409),
        # and new submissions / single retries / bulk retries MUST enter `paused` (never stranded `queued`)!
        from core.errors import AppError

        with pytest.raises(AppError, match="已被隔离") as exc_res:
            rt.resume_all_jobs()
        assert exc_res.value.code == "CUDA_FATAL"

        extra_vid = tmp_path / "allfat-extra.mp4"
        extra_vid.write_bytes(b"e")
        extra_ids, _ = rt.submit_jobs(
            [NewJobRequest(video_path=extra_vid, output_dir="", mode="ja_only", target_lang="简体中文", backend="llamacpp")]
        )
        assert rt.store.get_job(extra_ids[0])[0]["status"] == "paused"  # type: ignore[index]

        failed_ids = [j for j, s in zip(fat_ids, sts) if s == "failed"]
        retried_one = rt.retry_job(failed_ids[0])
        assert retried_one["status"] == "paused"

        bulk_res = rt.retry_failed_jobs()
        assert bulk_res["retried"] == 2 and failed_ids[1] in bulk_res["ids"]
        for rid in bulk_res["ids"]:
            assert rt.store.get_job(rid)[0]["status"] == "paused"  # type: ignore[index]
        assert rt.store.has_inflight_jobs() is False
    finally:
        rt.shutdown()

    # 3. Dual-GPU CLI: when BOTH slots hit CUDA_FATAL, CLI stops dispatching remaining jobs & returns exit code 4!
    cli_ws = WorkspacePaths(tmp_path / "cli_all_iso_ws")
    cli_ws.ensure_runtime_dirs()
    cli_ran: list[str] = []

    def _cli_all_fatal(
        self: PipelineRunner, job_id: str, *, claimed_job: dict[str, Any] | None = None, **_kw: Any
    ) -> JobRunResult:
        assert claimed_job is not None
        cli_ran.append(job_id)
        time.sleep(0.04)
        self.store.finish_run(
            job_id,
            str(claimed_job["run_id"]),
            status="failed",
            error_code="CUDA_FATAL",
            error_message="目标显卡当前不可用",
        )
        return JobRunResult(
            job_id=job_id,
            run_id=str(claimed_job["run_id"]),
            status="failed",
            srt_path="",
            cue_count=0,
            duration_s=0.04,
            error_code="CUDA_FATAL",
            error_message="目标显卡当前不可用",
        )

    monkeypatch.setattr(PipelineRunner, "execute_job", _cli_all_fatal)
    cli_vids = [tmp_path / f"clifat-{i}.mp4" for i in range(4)]
    for p in cli_vids:
        p.write_bytes(b"c")
    rc = cli_mod.run_cli(["run", *[str(p) for p in cli_vids], "--json"], paths=cli_ws)
    captured = capsys.readouterr()
    assert rc == 4
    assert len(cli_ran) == 2
    events = [json.loads(ln) for ln in captured.out.splitlines() if ln.strip()]
    assert any(
        ev.get("kind") == "log" and "所有可用显卡均发生硬件或驱动异常" in str(ev.get("message") or "")
        for ev in events
    )
    summary = [ev for ev in events if ev.get("kind") == "summary"][-1]
    assert summary["ok"] is False and len(summary["results"]) == 2

    # 4. P2-01: Dual-GPU CLI with GPU_MAX_WORKERS=1 keeps standby GPU #2 slot so it takes over when GPU #1 fails!
    cli_standby_ws = WorkspacePaths(tmp_path / "cli_standby_ws")
    cli_standby_ws.ensure_runtime_dirs()
    standby_runs: list[tuple[int, str]] = []

    def _cli_slot0_fails_slot1_ok(
        self: PipelineRunner, job_id: str, *, claimed_job: dict[str, Any] | None = None, **_kw: Any
    ) -> JobRunResult:
        assert claimed_job is not None
        slot_idx = int(self.gpu_target.device_index) if self.gpu_target is not None else 0
        standby_runs.append((slot_idx, job_id))
        if slot_idx == 0:
            self.store.finish_run(
                job_id,
                str(claimed_job["run_id"]),
                status="failed",
                error_code="CUDA_FATAL",
                error_message="GPU #1 lost",
            )
            return JobRunResult(
                job_id=job_id,
                run_id=str(claimed_job["run_id"]),
                status="failed",
                srt_path="",
                cue_count=0,
                duration_s=0.02,
                error_code="CUDA_FATAL",
                error_message="GPU #1 lost",
            )
        self.store.finish_run(job_id, str(claimed_job["run_id"]), status="done", subtitle_cue_count=5)
        return JobRunResult(
            job_id=job_id,
            run_id=str(claimed_job["run_id"]),
            status="done",
            srt_path="",
            cue_count=5,
            duration_s=0.02,
        )

    monkeypatch.setattr(PipelineRunner, "execute_job", _cli_slot0_fails_slot1_ok)
    sb_vids = [tmp_path / f"standby-{i}.mp4" for i in range(3)]
    for p in sb_vids:
        p.write_bytes(b"s")
    rc_sb = cli_mod.run_cli(
        ["run", *[str(p) for p in sb_vids], "--set", "GPU_MAX_WORKERS=1", "--json"],
        paths=cli_standby_ws,
    )
    capsys.readouterr()
    assert rc_sb == 4
    assert [slot_i for slot_i, _ in standby_runs] == [0, 1, 1]

    # 5. P1-02: Renumbered surviving GPU B (index 1 -> 0 after GPU A disappears) uses LIVE device ordinal
    #    in CUDA VRAM planner, CUDA ASR worker, AND Vulkan LlamaServerManager (while vanished GPU A is rejected)!
    import os

    from asr import worker as worker_mod
    from core.gpu import GpuCoordinator
    from core.settings import SettingsManager
    import llm.local_server as ls_mod
    import llm.vram as vram_mod

    p102_ws = WorkspacePaths(tmp_path / "p102_renum_ws")
    p102_ws.ensure_runtime_dirs()
    snap_p102 = SettingsManager(p102_ws).current()
    fake_gguf = p102_ws.models_dir / "fake-model.gguf"
    fake_gguf.write_bytes(b"GGUF")

    # 5a. CUDA: surviving GPU B (`pci:0000:02:00.0`, originally index 1 / CUDA1) shifted to live index 0 -> CUDA0!
    target_cuda_b = GpuTarget(
        backend="cuda",
        probe_index=1,
        device_index=1,
        runtime_name="CUDA1",
        name="NVIDIA GeForce RTX 4090",
        total_mb=24576,
        vendor="nvidia",
        device_id="pci:0000:02:00.0",
    )
    monkeypatch.setattr(gpu_mod, "probe_gpus", lambda _s=None: [cuda_b_shifted])
    monkeypatch.setattr(vram_mod, "probe_gpus", lambda _s=None: [cuda_b_shifted])
    plan_cuda_b = vram_mod.plan_llama_vram(fake_gguf, snap_p102, gpu_index=1, gpu_target=target_cuda_b)
    assert plan_cuda_b.gpu_index == 0
    assert plan_cuda_b.runtime_name == "CUDA0"

    # CUDA ASR worker also passes live `(0, "CUDA0")` into `base_key` (not stale `"CUDA1"`).
    asr_mgr = worker_mod.AsrWorkerManager(p102_ws, GpuCoordinator(), gpu_index=1, gpu_target=target_cuda_b)
    captured_asr_keys: list[tuple[Any, ...]] = []
    from core.gpu import policy as gpu_policy_mod

    monkeypatch.setattr(worker_mod, "require_cuda_gpu", gpu_policy_mod.require_cuda_gpu)
    monkeypatch.setattr(worker_mod, "ensure_llama_runtime", lambda *_a, **_kw: p102_ws.runtime_llama_dir)
    monkeypatch.setattr(
        worker_mod,
        "ensure_asr_model_pair",
        lambda *_a, **_kw: SimpleNamespace(
            model_path=fake_gguf, mmproj_path=fake_gguf, model_sha256="aa", mmproj_sha256="bb"
        ),
    )

    class _StopAfterKey(RuntimeError):
        pass

    def _capture_key(base_key: tuple[Any, ...], **_kw: Any) -> Any:
        captured_asr_keys.append(base_key)
        raise _StopAfterKey("captured")

    monkeypatch.setattr(asr_mgr, "_try_reuse_warm_worker", _capture_key)
    wav_dummy = tmp_path / "dummy.wav"
    wav_dummy.write_bytes(b"RIFF" + b"\x00" * 40)
    with pytest.raises(_StopAfterKey):
        asr_mgr.transcribe_chunks(
            [SimpleNamespace(index=0, wav_path=wav_dummy, start_s=0.0, end_s=10.0, duration_s=10.0)],  # type: ignore[list-item]
            snap_p102,
        )
    assert len(captured_asr_keys) == 1
    assert captured_asr_keys[0][5] == 0
    assert captured_asr_keys[0][6] == "CUDA0"

    # P2-04: If GPU B shifts from index 1 -> 0 BETWEEN initial probe and secondary auto-plan probe,
    # `_ensure_worker_loaded()` MUST receive the refreshed `(0, "CUDA0")` / Vulkan `0`!
    cuda_b_initial = GpuDeviceInfo(
        index=1,
        name="NVIDIA GeForce RTX 4090",
        total_mb=24576,
        free_mb=22000,
        used_mb=2576,
        backend="cuda",
        vendor="nvidia",
        compute_cap="8.9",
        device_id="pci:0000:02:00.0",
    )
    vk_b_initial = GpuDeviceInfo(
        index=1,
        name="Intel(R) Arc(TM) A770 Graphics",
        total_mb=16384,
        free_mb=15000,
        used_mb=1384,
        backend="vulkan",
        vendor="intel",
        device_id="luid:0:2002",
    )
    for pair_target, first_dev, second_dev, exp_name in (
        (target_cuda_b, cuda_b_initial, cuda_b_shifted, "CUDA0"),
        (
            GpuTarget(
                backend="vulkan",
                probe_index=1,
                device_index=1,
                runtime_name="Vulkan1",
                name="Intel(R) Arc(TM) A770 Graphics",
                total_mb=16384,
                vendor="intel",
                device_id="luid:0:2002",
            ),
            vk_b_initial,
            vk_b_shifted,
            "",
        ),
    ):
        probe_seq = iter([first_dev, second_dev])
        monkeypatch.setattr(worker_mod, "require_cuda_gpu", lambda *_a, _it=probe_seq, **_kw: next(_it))
        mgr_p204 = worker_mod.AsrWorkerManager(p102_ws, GpuCoordinator(), gpu_index=1, gpu_target=pair_target)
        loaded_args: list[tuple[int, str]] = []

        def _capture_loaded(*_a: Any, _out: list[tuple[int, str]] = loaded_args, **kw: Any) -> Any:
            _out.append((int(kw["gpu_index"]), str(kw["gpu_device_name"])))
            raise _StopAfterKey("loaded")

        monkeypatch.setattr(mgr_p204, "_ensure_worker_loaded", _capture_loaded)
        with pytest.raises(_StopAfterKey):
            mgr_p204.transcribe_chunks(
                [SimpleNamespace(index=0, wav_path=wav_dummy, start_s=0.0, end_s=10.0, duration_s=10.0)],  # type: ignore[list-item]
                snap_p102,
            )
        assert loaded_args == [(0, exp_name)]
    from core.gpu import policy as gpu_policy_mod

    monkeypatch.setattr(worker_mod, "require_cuda_gpu", gpu_policy_mod.require_cuda_gpu)

    # 5b. Vulkan: dual A770 where GPU A (`luid:0:1001`) vanishes & GPU B (`luid:0:2002`) shifts from 1 -> 0.
    vk_rt_dir = p102_ws.runtime_llama_dir
    vk_rt_dir.mkdir(parents=True, exist_ok=True)
    srv_name = "llama-server.exe" if os.name == "nt" else "llama-server"
    for fname in (srv_name, "ggml.dll", "ggml-base.dll", "ggml-vulkan.dll", "llama.dll"):
        (vk_rt_dir / fname).write_bytes(b"vk")
    monkeypatch.setattr(gpu_mod, "probe_gpus", lambda _s=None: [vk_b_shifted])
    monkeypatch.setattr(ls_mod, "ensure_llama_runtime", lambda *_a, **_kw: vk_rt_dir)
    monkeypatch.setattr(ls_mod, "resolve_gguf_files", lambda *_a, **_kw: (fake_gguf,))
    monkeypatch.setattr(ls_mod, "allow_all_vulkan_discrete_devices", lambda _s=None: True)
    monkeypatch.setattr(ls_mod, "terminate_process_tree", lambda *_a, **_kw: True)
    vk_b_ggml = {
        "name": "Vulkan0",
        "description": "Intel(R) Arc(TM) A770 Graphics",
        "type": 1,
        "backend": "vulkan",
        "total_mb": 16384,
        "free_mb": 15000,
    }
    monkeypatch.setattr(ls_mod, "probe_ggml_discrete_gpus", lambda *_a, **_kw: ([vk_b_ggml], "Vulkan0"))

    # Vanished GPU A MUST be rejected by physical LUID before touching GPU B!
    mgr_vk_a = ls_mod.LlamaServerManager(p102_ws, GpuCoordinator(), gpu_index=0, gpu_target=target_vk_a)
    with pytest.raises(FatalCudaError, match="当前不可用"):
        mgr_vk_a.ensure_running(snap_p102)

    # Surviving GPU B (stale device_index=1, runtime_name="Vulkan1") MUST smoothly rebind to live Vulkan0!
    target_vk_b = GpuTarget(
        backend="vulkan",
        probe_index=1,
        device_index=1,
        runtime_name="Vulkan1",
        name="Intel(R) Arc(TM) A770 Graphics",
        total_mb=16384,
        vendor="intel",
        device_id="luid:0:2002",
    )
    vk_cmds: list[list[str]] = []

    class _FakeVkProc:
        pid = 51515

        def poll(self) -> int | None:
            return None

    class _FakeVkHttp:
        def __init__(self, **_kw: Any) -> None:
            pass

        def __enter__(self) -> "_FakeVkHttp":
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

        def get(self, _url: str) -> Any:
            return SimpleNamespace(status_code=200)

    monkeypatch.setattr(ls_mod.subprocess, "Popen", lambda cmd, **_kw: (vk_cmds.append(list(cmd)) or _FakeVkProc()))
    monkeypatch.setattr(ls_mod.httpx, "Client", _FakeVkHttp)
    mgr_vk_b = ls_mod.LlamaServerManager(p102_ws, GpuCoordinator(), gpu_index=1, gpu_target=target_vk_b)
    try:
        ep_vk_b = mgr_vk_b.ensure_running(snap_p102)
        assert ep_vk_b.plan.runtime_name == "Vulkan0"
        assert vk_cmds and "-dev" in vk_cmds[-1]
        assert vk_cmds[-1][vk_cmds[-1].index("-dev") + 1] == "Vulkan0"
    finally:
        mgr_vk_b.shutdown()
