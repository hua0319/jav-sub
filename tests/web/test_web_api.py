"""In-memory ASGI tests for FastAPI routes, loopback security, and player launch commands."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from core.paths import WorkspacePaths
from web.app import create_app
from web.security import (
    build_player_launch_command,
    resolve_dropped_video_paths_with_status,
    scan_video_folder_with_status,
    validate_local_request,
)


def test_loopback_security_guard_rules() -> None:
    assert validate_local_request("GET", "/api/jobs", [(b"host", b"127.0.0.1:2233")]) is None
    assert validate_local_request("GET", "/api/jobs", [(b"host", b"evil.example.com")]) is not None
    assert validate_local_request("GET", "/api/jobs", [(b"host", b"evil.com@127.0.0.1:2233")]) is not None
    assert validate_local_request("GET", "/api/jobs", [(b"host", b"[invalid")]) is not None
    assert (
        validate_local_request(
            "POST",
            "/api/settings",
            [(b"host", b"127.0.0.1:2233"), (b"origin", b"http://[invalid")],
        )
        is not None
    )
    assert (
        validate_local_request(
            "POST",
            "/api/settings",
            [(b"host", b"127.0.0.1:2233"), (b"origin", b"null")],
        )
        is not None
    )
    assert (
        validate_local_request(
            "POST",
            "/api/settings",
            [(b"host", b"127.0.0.1:2233"), (b"origin", b"https://attacker.test")],
        )
        is not None
    )
    assert (
        validate_local_request(
            "POST",
            "/api/settings",
            [(b"host", b"127.0.0.1:2233"), (b"sec-fetch-site", b"cross-site")],
        )
        is not None
    )


@pytest.mark.parametrize(
    ("player", "expected_arg"),
    [
        (r"C:\Program Files\DAUM\PotPlayer\PotPlayerMini64.exe", r"/sub=D:\v\sample-a.srt"),
        (r"C:\Tools\mpv\mpv.exe", r"--sub-file=D:\v\sample-a.srt"),
        (r"C:\Program Files\VideoLAN\VLC\vlc.exe", r"--sub-file=D:\v\sample-a.srt"),
        (r"C:\Program Files\MPC-HC\mpc-hc64.exe", "/sub"),
        (r"C:\Program Files\MPC-BE\mpc-be64.exe", "/sub"),
        (r"C:\Program Files\SMPlayer\smplayer.exe", "-sub"),
    ],
)
def test_player_subtitle_launch_commands(player: str, expected_arg: str) -> None:
    cmd = build_player_launch_command(player, r"D:\v\sample-a.mp4", r"D:\v\sample-a.srt")
    assert cmd is not None
    assert expected_arg in cmd


def test_scan_video_folder_skips_bdmv_metadata_dirs(tmp_path: Path) -> None:
    (tmp_path / "sample-a.mp4").write_bytes(b"1")
    (tmp_path / "BACKUP").mkdir()
    (tmp_path / "BACKUP" / "ignored.m2ts").write_bytes(b"2")
    found, truncated = scan_video_folder_with_status(tmp_path)
    assert truncated is False
    assert len(found) == 1 and found[0].endswith("sample-a.mp4")


@pytest.mark.e2e
def test_web_api_settings_readiness_and_job_routes_over_asgi(tmp_path: Path) -> None:
    ws = WorkspacePaths(tmp_path / "web_ws")
    app = create_app(paths=ws, start_background_probes=False)

    # Prevent real background worker execution so we can test queue/cancel/410 deterministically.
    app.state.runtime._closed = True

    v1 = tmp_path / "sample-a.mp4"
    v1.write_bytes(b"video")

    async def _scenario() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:2233") as client:
            bad_origin = await client.post(
                "/api/settings",
                headers={"Origin": "https://evil.example"},
                json={"TARGET_LANG": "English"},
            )
            assert bad_origin.status_code == 403

            r_cfg = await client.get("/api/config")
            assert r_cfg.status_code == 200
            assert "version" in r_cfg.json()

            # Model readiness checks runtime + MOSS + Hy-MT3 when llamacpp is default.
            r_req = await client.get("/api/model-requirements?probe_cuda=false")
            assert r_req.status_code == 200
            req_ids = [it["id"] for it in r_req.json()["items"]]
            assert req_ids == ["llama_cpp_runtime", "moss_asr", "hymt3_llm"]

            # Switch to OpenAI backend and save settings.
            r_save = await client.post(
                "/api/settings",
                json={
                    "TRANSLATION_BACKEND": "openai",
                    "API_KEY": "sk-abcdefgh12345678",
                    "LLM_MODEL_NAME": "deepseek/deepseek-v4-flash",
                    "TARGET_LANG": "繁體中文",
                },
            )
            assert r_save.status_code == 200
            saved = r_save.json()
            assert saved["translation_backend"] == "openai"
            assert saved["has_api_key"] is True
            assert saved["api_key_preview"] == "sk-a...5678"
            assert saved["filter_vocalisations"] is False
            assert saved["translation_style"] == ""
            assert saved["term_male"] == "肉棒"
            assert saved["term_female"] == "小穴"
            assert saved["custom_glossary"] == ""
            assert "reasoning_effort" not in saved

            retired_effort = await client.post("/api/settings", json={"LLM_REASONING_EFFORT": "high"})
            assert retired_effort.status_code == 422

            # PROXY_PROTOCOL-only update persists instead of being silently dropped.
            r_proto = await client.post("/api/settings", json={"PROXY_PROTOCOL": "socks5"})
            assert r_proto.status_code == 200
            assert r_proto.json()["proxy_protocol"] == "socks5"

            # CN_MIRROR_ENABLED toggles cleanly and independently of proxy settings.
            assert r_proto.json()["cn_mirror_enabled"] is False
            r_mirror_on = await client.post("/api/settings", json={"CN_MIRROR_ENABLED": True})
            assert r_mirror_on.status_code == 200
            assert r_mirror_on.json()["cn_mirror_enabled"] is True
            assert r_mirror_on.json()["proxy_enabled"] is False
            r_mirror_off = await client.post("/api/settings", json={"CN_MIRROR_ENABLED": False})
            assert r_mirror_off.status_code == 200
            assert r_mirror_off.json()["cn_mirror_enabled"] is False

            # Failed proxy test must NOT persist or enable the broken proxy.
            r_bad_proxy = await client.post(
                "/api/proxy/test",
                json={"protocol": "http", "host": "127.0.0.1", "port": "1"},
            )
            assert r_bad_proxy.status_code == 200
            assert r_bad_proxy.json()["ok"] is False
            after_bad = (await client.get("/api/settings")).json()
            assert after_bad["proxy_enabled"] is False
            assert after_bad["proxy_host"] == ""

            # GPU coordinator state change emits a real-time `gpu` event on EventBus.
            seen_gpu: list[dict[str, Any]] = []
            unsub_gpu = app.state.runtime.event_bus.subscribe_sync(
                lambda ev: seen_gpu.append(ev.to_dict()) if ev.kind == "gpu" else None
            )
            try:
                app.state.runtime.gpu.slot(0).set_llm_draining(True)
                app.state.runtime.gpu.slot(0).set_llm_draining(False)
            finally:
                unsub_gpu()
            assert len(seen_gpu) == 2 and seen_gpu[0]["gpu"]["draining"] is True and seen_gpu[1]["gpu"]["draining"] is False

            # Inject a legacy key on disk: unknown-key payload is rejected (422) without clobbering disk,
            # empty payload is a no-op, and a valid save enforces bounds and prunes the obsolete key.
            disk_cfg = json.loads(ws.config_file.read_text(encoding="utf-8"))
            disk_cfg["TRANSLATION_GLOSSARY"] = "ちんぽ-肉棒"
            ws.config_file.write_text(json.dumps(disk_cfg), encoding="utf-8")

            legacy_req = await client.post("/api/settings", json={"TRANSLATION_GLOSSARY": "田中-Tanaka"})
            assert legacy_req.status_code == 422
            assert json.loads(ws.config_file.read_text(encoding="utf-8"))["TRANSLATION_GLOSSARY"] == "ちんぽ-肉棒"

            noop_req = await client.post("/api/settings", json={})
            assert noop_req.status_code == 200
            assert json.loads(ws.config_file.read_text(encoding="utf-8"))["TRANSLATION_GLOSSARY"] == "ちんぽ-肉棒"

            bad_style = await client.post("/api/settings", json={"TRANSLATION_STYLE": "x" * 401})
            assert bad_style.status_code == 400
            bad_term = await client.post("/api/settings", json={"TRANSLATION_TERM_MALE": "y" * 17})
            assert bad_term.status_code == 400

            r_style = await client.post(
                "/api/settings",
                json={
                    "TRANSLATION_STYLE": "自然口语",
                    "TRANSLATION_TERM_MALE": "",
                    "TRANSLATION_TERM_FEMALE": "蜜穴",
                    "TRANSLATION_CUSTOM_GLOSSARY": "田中/タナカ-Tanaka",
                },
            )
            assert r_style.status_code == 200
            st_data = r_style.json()
            assert st_data["translation_style"] == "自然口语"
            assert st_data["term_male"] == ""
            assert st_data["term_female"] == "蜜穴"
            assert st_data["custom_glossary"] == "田中/タナカ-Tanaka"
            assert "TRANSLATION_GLOSSARY" not in json.loads(ws.config_file.read_text(encoding="utf-8"))

            # Toggle vocalisation filter and punctuation stripping ON then OFF via /api/settings.
            r_voc_on = await client.post(
                "/api/settings",
                json={"SUBTITLE_FILTER_VOCALISATIONS": True},
            )
            assert r_voc_on.status_code == 200
            assert r_voc_on.json()["filter_vocalisations"] is True
            r_voc_off = await client.post(
                "/api/settings",
                json={"SUBTITLE_FILTER_VOCALISATIONS": False},
            )
            assert r_voc_off.status_code == 200
            assert r_voc_off.json()["filter_vocalisations"] is False

            assert r_voc_off.json()["strip_punctuation"] is False
            r_punct_on = await client.post(
                "/api/settings",
                json={"SUBTITLE_STRIP_PUNCTUATION": True},
            )
            assert r_punct_on.status_code == 200
            assert r_punct_on.json()["strip_punctuation"] is True
            r_punct_off = await client.post(
                "/api/settings",
                json={"SUBTITLE_STRIP_PUNCTUATION": False},
            )
            assert r_punct_off.status_code == 200
            assert r_punct_off.json()["strip_punctuation"] is False
            assert r_punct_off.json()["wrap_lines"] is True
            r_wrap_off = await client.post(
                "/api/settings",
                json={"SUBTITLE_WRAP_LINES": False},
            )
            assert r_wrap_off.status_code == 200
            assert r_wrap_off.json()["wrap_lines"] is False
            r_wrap_on = await client.post(
                "/api/settings",
                json={"SUBTITLE_WRAP_LINES": True},
            )
            assert r_wrap_on.status_code == 200
            assert r_wrap_on.json()["wrap_lines"] is True

            # In OpenAI mode, local Hy-MT3 model is no longer required.
            r_req2 = await client.get("/api/model-requirements?probe_cuda=false")
            assert [it["id"] for it in r_req2.json()["items"]] == ["llama_cpp_runtime", "moss_asr"]

            # Submit job, check headers, cancel queued job, then delete -> 410 Gone.
            app.state.runtime._closed = False
            r_post = await client.post(
                "/api/jobs",
                json={"video_paths": [str(v1)], "mode": "zh", "output_dir": "", "max_workers": 4},
            )
            assert r_post.status_code == 200
            assert "X-Jobs-Epoch" in r_post.headers
            assert "X-Jobs-Revision" in r_post.headers
            jid = r_post.json()["ids"][0]

            # Conflicting submission on same output path returns 409.
            r_conf = await client.post(
                "/api/jobs",
                json={"video_paths": [str(v1)], "mode": "bilingual", "output_dir": ""},
            )
            assert r_conf.status_code == 409

            r_cancel = await client.delete(f"/api/jobs/{jid}")
            assert r_cancel.status_code == 200

            # Force terminal if worker raced, then delete to verify 410 tombstone.
            job_now, _, _, _ = app.state.runtime.store.get_job(jid)
            if job_now and job_now["status"] == "cancelling":
                app.state.runtime.store.finish_run(jid, job_now["run_id"], status="cancelled")
            r_del = await client.delete(f"/api/jobs/{jid}")
            assert r_del.status_code == 200

            r_gone = await client.get(f"/api/jobs/{jid}")
            assert r_gone.status_code == 410

            r_missing = await client.get("/api/jobs/nonexistent_id_000")
            assert r_missing.status_code == 404

    try:
        asyncio.run(_scenario())
    finally:
        app.state.runtime.shutdown()



def test_web_api_pause_resume_move_next_and_update_block(tmp_path: Path, monkeypatch: Any) -> None:
    import threading
    import time

    from core.errors import JobCancelledError
    from pipeline.runner import JobRunResult

    ws = WorkspacePaths(tmp_path / "queue_ws")
    ws.ensure_runtime_dirs()
    videos = []
    for name in ("sample-a.mp4", "sample-b.mp4", "sample-c.mp4"):
        p = tmp_path / name
        p.write_bytes(b"fake")
        videos.append(p)

    app = create_app(paths=ws, start_background_probes=False)
    rt = app.state.runtime
    started_first = threading.Event()
    executed: list[str] = []

    def _stub_execute(
        job_id: str,
        *,
        cancel_event: threading.Event | None = None,
        claimed_job: dict[str, Any] | None = None,
        is_pause_requested: Any = None,
    ) -> JobRunResult | None:
        rec = claimed_job if claimed_job is not None else rt.store.start_run(job_id)
        assert rec is not None
        executed.append(job_id)
        if len(executed) == 1:
            audio = ws.jobs_tmp_dir / job_id / "audio" / "keep.wav"
            audio.parent.mkdir(parents=True, exist_ok=True)
            audio.write_bytes(b"RIFF")
            started_first.set()
            assert cancel_event is not None and cancel_event.wait(timeout=5.0)
            paused = bool(is_pause_requested and is_pause_requested())
            fin = rt.store.finish_run(job_id, rec["run_id"], status="paused" if paused else "cancelled")
            rt.runner._emit_terminal(fin)
            return JobRunResult(job_id=job_id, run_id=str(rec["run_id"]), status=str(fin["status"]) if fin else "paused", srt_path="", cue_count=0, duration_s=0.1)
        try:
            if cancel_event is not None and cancel_event.is_set():
                raise JobCancelledError("stop")
            fin = rt.store.finish_run(job_id, rec["run_id"], status="done", subtitle_cue_count=1)
            rt.runner._emit_terminal(fin)
            return JobRunResult(job_id=job_id, run_id=str(rec["run_id"]), status="done", srt_path="", cue_count=1, duration_s=0.1)
        except JobCancelledError:
            fin = rt.store.finish_run(job_id, rec["run_id"], status="cancelled")
            return JobRunResult(job_id=job_id, run_id=str(rec["run_id"]), status="cancelled", srt_path="", cue_count=0, duration_s=0.1)

    monkeypatch.setattr(rt.runner, "execute_job", _stub_execute)

    async def _scenario() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
            r_sub = await client.post(
                "/api/jobs",
                json={"video_paths": [str(videos[0]), str(videos[1]), str(videos[2])], "mode": "ja_only"},
            )
            assert r_sub.status_code == 200
            j1, j2, j3 = r_sub.json()["ids"]
            assert await asyncio.to_thread(started_first.wait, 5.0)

            # While a job is actively running / queued, updates remain blocked and suggest pausing first.
            ok_upd_run, reason_run = rt._can_start_update()
            assert ok_upd_run is False and "全部暂停" in reason_run

            r_pause = await client.post("/api/jobs/pause-all")
            assert r_pause.status_code == 200 and r_pause.json()["paused_queued"] == 2

            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                snap = (await client.get("/api/jobs")).json()
                statuses = {j["id"]: j["status"] for j in snap["jobs"]}
                if statuses == {j1: "paused", j2: "paused", j3: "paused"} and not snap["pausing"]:
                    break
                await asyncio.sleep(0.03)
            assert statuses == {j1: "paused", j2: "paused", j3: "paused"}
            assert (ws.jobs_tmp_dir / j1 / "audio" / "keep.wav").is_file()

            # Once all remaining jobs are paused, software & model updates are allowed without cancelling the queue.
            ok_upd, reason = rt._can_start_update()
            assert ok_upd is True and reason == ""

            # While an update is running, resume-all, dispatcher claiming, and cross-update starts are blocked.
            monkeypatch.setattr(rt.updater, "is_updating", lambda: True)
            assert rt._can_dispatch_next() is False
            r_res_blocked = await client.post("/api/jobs/resume-all")
            assert r_res_blocked.status_code == 409 and r_res_blocked.json()["code"] == "UPDATE_IN_PROGRESS"
            r_mu_blocked = await client.post("/api/model-update/start")
            assert r_mu_blocked.status_code == 409 and r_mu_blocked.json()["code"] == "UPDATE_IN_PROGRESS"
            monkeypatch.setattr(rt.updater, "is_updating", lambda: False)

            monkeypatch.setattr(rt.model_updater, "is_updating", lambda: True)
            assert rt._can_dispatch_next() is False
            r_sw_blocked = await client.post("/api/update/start")
            assert r_sw_blocked.status_code == 409 and r_sw_blocked.json()["code"] == "MODEL_UPDATE_IN_PROGRESS"
            monkeypatch.setattr(rt.model_updater, "is_updating", lambda: False)

            # Promote j3 ahead of j1 and j2, then resume all -> execution follows [j3, j1, j2].
            r_move = await client.post(f"/api/jobs/{j3}/move-next")
            assert r_move.status_code == 200
            snap_moved = (await client.get("/api/jobs")).json()
            assert [j["id"] for j in snap_moved["jobs"]] == [j3, j1, j2]

            r_res = await client.post("/api/jobs/resume-all")
            assert r_res.status_code == 200 and r_res.json()["resumed"] == 3
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                snap_end = (await client.get("/api/jobs")).json()
                if all(j["status"] == "done" for j in snap_end["jobs"]):
                    break
                await asyncio.sleep(0.03)
            assert all(j["status"] == "done" for j in snap_end["jobs"])
            assert executed == [j1, j3, j1, j2]

            # A running job owned by another instance reports remote_running with a user-facing hint instead of pausing silently.
            from core.store import NewJobRequest

            with rt._mutation_lock:
                rt._closed = True
            rt._dispatcher.stop(wait=True, timeout_s=2.0)
            rem_ids, _, _ = rt.store.submit_batch(
                [NewJobRequest(video_path=videos[0], output_dir="", mode="ja_only", target_lang="简体中文", backend="llamacpp")]
            )
            assert rt.store.start_run(rem_ids[0]) is not None
            r_remote = await client.post("/api/jobs/pause-all")
            assert r_remote.status_code == 200
            body_rem = r_remote.json()
            assert body_rem["pausing"] is False
            assert body_rem["remote_running"] is True
            assert "另一个窗口" in body_rem["message"]

    try:
        asyncio.run(_scenario())
    finally:
        rt.shutdown()


def test_runtime_shutdown_preserves_paused_ids_and_dispatcher_survives_lock_error(
    tmp_path: Path, monkeypatch: Any
) -> None:
    import sqlite3
    import threading
    import time

    from core.store import NewJobRequest
    from pipeline.runner import JobRunResult
    from web.runtime import WebRuntime

    ws = WorkspacePaths(tmp_path / "rt_guard_ws")
    ws.ensure_runtime_dirs()
    v1, v2 = tmp_path / "sample-a.mp4", tmp_path / "sample-b.mp4"
    v1.write_bytes(b"a")
    v2.write_bytes(b"b")

    rt = WebRuntime(paths=ws)
    orig_claim = rt.store.claim_next_queued_job
    claim_calls = {"n": 0}
    done_ev = threading.Event()

    def _flaky_claim() -> dict[str, Any] | None:
        claim_calls["n"] += 1
        if claim_calls["n"] == 1:
            raise sqlite3.OperationalError("database is locked")
        return orig_claim()

    def _done_exec(job_id: str, *, claimed_job: dict[str, Any] | None = None, **_kw: Any) -> JobRunResult:
        rec = claimed_job or rt.store.start_run(job_id)
        assert rec is not None
        rt.store.finish_run(job_id, str(rec["run_id"]), status="done", subtitle_cue_count=1)
        done_ev.set()
        return JobRunResult(job_id=job_id, run_id=str(rec["run_id"]), status="done", srt_path="", cue_count=1, duration_s=0.1)

    monkeypatch.setattr(rt.store, "claim_next_queued_job", _flaky_claim)
    monkeypatch.setattr(rt.runner, "execute_job", _done_exec)

    ids, _ = rt.submit_jobs(
        [NewJobRequest(video_path=v1, output_dir="", mode="ja_only", target_lang="简体中文", backend="llamacpp")]
    )
    assert done_ev.wait(timeout=5.0)
    assert claim_calls["n"] >= 2

    # Seed a paused job and verify shutdown snapshots its ID before closing SQLite.
    p_ids, _, _ = rt.store.submit_batch(
        [NewJobRequest(video_path=v2, output_dir="", mode="ja_only", target_lang="简体中文", backend="llamacpp")],
        paused=True,
    )
    rt.shutdown()
    assert rt.preserved_job_ids is not None and p_ids[0] in rt.preserved_job_ids
    deadline = time.monotonic() + 1.0
    assert rt._worker_thread.is_alive() is False or time.monotonic() >= deadline


def test_storage_api_cleanup_paused_protection_and_mutual_exclusion(tmp_path: Path) -> None:
    import asyncio
    import time

    from core.store import NewJobRequest

    ws = WorkspacePaths(tmp_path / "storage_api_ws")
    ws.ensure_runtime_dirs()
    v_paused = tmp_path / "sample-a.mp4"
    v_done = tmp_path / "sample-b.mp4"
    v_paused.write_bytes(b"a")
    v_done.write_bytes(b"b")

    app = create_app(paths=ws, start_background_probes=False)
    rt = app.state.runtime

    # Seed legacy ASR cache + uv cache + orphaned tmp/jobs + paused job with retry generation_dir.
    legacy = ws.asr_cache_dir / "4a4dcc17177d"
    legacy.mkdir(parents=True)
    (legacy / "signature.json").write_text('{"schema":"asr_result_cache_v1","stage":"text"}', encoding="utf-8")
    (legacy / ("f" * 64 + ".json")).write_text('{"schema":"asr_result_cache_v1"}', encoding="utf-8")
    (ws.uv_cache_dir / "archive-v0").mkdir(parents=True)
    (ws.uv_cache_dir / "archive-v0" / "wheel.whl").write_bytes(b"w" * 2048)

    p_ids, _, _ = rt.store.submit_batch(
        [NewJobRequest(video_path=v_paused, output_dir="", mode="ja_only", target_lang="简体中文", backend="llamacpp")],
        paused=True,
    )
    paused_id = p_ids[0]
    paused_tmp = ws.jobs_tmp_dir / paused_id
    paused_tmp.mkdir(parents=True)
    (paused_tmp / "audio.wav").write_bytes(b"p" * 1024)

    # Simulate an export_failed job retried while paused, preserving its generation_dir under outputs/.
    from pipeline.publisher import GENERATION_MANIFEST_SCHEMA

    paused_gen_dir = ws.outputs_dir / "export_retry_archive" / "generations" / "gen-1"
    paused_gen_dir.mkdir(parents=True)
    paused_manifest = {
        "schema": GENERATION_MANIFEST_SCHEMA,
        "job_id": paused_id,
        "run_id": "1",
        "files": {"sample-a.srt": "0" * 64},
    }
    (paused_gen_dir / "sample-a.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\na\n", encoding="utf-8")
    (paused_gen_dir / "manifest.json").write_text(json.dumps(paused_manifest), encoding="utf-8")
    (ws.outputs_dir / "export_retry_archive" / "latest.json").write_text(
        json.dumps({"generation": "gen-1", "manifest": paused_manifest}),
        encoding="utf-8",
    )
    with rt.store._tx():
        rt.store._conn.execute(
            "UPDATE jobs SET generation_dir = ? WHERE job_id = ?",
            (str(paused_gen_dir), paused_id),
        )

    # Also seed a completed job archive that CAN be cleaned.
    done_archive = ws.outputs_dir / "completed_old_job"
    done_gen = done_archive / "generations" / "gen-9"
    done_gen.mkdir(parents=True)
    done_manifest = {
        "schema": GENERATION_MANIFEST_SCHEMA,
        "job_id": "completed_old_job",
        "run_id": "9",
        "files": {"sample-b.srt": "1" * 64},
    }
    (done_gen / "sample-b.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\nb\n", encoding="utf-8")
    (done_gen / "manifest.json").write_text(json.dumps(done_manifest), encoding="utf-8")
    (done_archive / "latest.json").write_text(
        json.dumps({"generation": "gen-9", "manifest": done_manifest}),
        encoding="utf-8",
    )

    # Seed a retired flat model dir to verify config_error fail-closed via API.
    retired_flat = ws.models_dir / "jaykwok-Qwen3-ASR-1.7B-JA-Anime-Galgame-hf"
    retired_flat.mkdir(parents=True)
    (retired_flat / "w.bin").write_bytes(b"q" * 1024)

    async def _scenario() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as client:
            # Validation errors: unknown category (400), empty selection (400), extra field (422).
            assert (await client.post("/api/storage/clean", json={"categories": ["bogus"]})).status_code == 400
            assert (await client.post("/api/storage/clean", json={"categories": []})).status_code == 400
            assert (
                await client.post("/api/storage/clean", json={"categories": ["temp_and_uv"], "extra": 1})
            ).status_code == 422

            # Corrupt config file on disk disables unused model cleanup while keeping other categories usable.
            ws.config_file.write_text("{invalid json", encoding="utf-8")
            r_err_sum = await client.get("/api/storage/summary")
            assert r_err_sum.status_code == 200
            assert r_err_sum.json()["obsolete_models"] == []
            assert "配置文件" in r_err_sum.json()["model_cleanup_disabled_reason"]
            ws.config_file.unlink()

            # Summary allows cleanup while all remaining jobs are paused and reports has_paused_jobs=True.
            r_sum = await client.get("/api/storage/summary")
            assert r_sum.status_code == 200
            data = r_sum.json()
            assert data["can_clean"] is True
            assert data["has_paused_jobs"] is True
            assert len(data["obsolete_models"]) == 1
            cats = {c["id"]: c for c in data["categories"]}
            assert cats["legacy_asr_cache"]["files"] == 2
            assert cats["outputs"]["files"] == 3  # Only completed_old_job; export_retry_archive is protected!

            # Run real async cleanup across legacy + temp_and_uv + outputs while paused job exists.
            r_clean = await client.post(
                "/api/storage/clean",
                json={"categories": ["legacy_asr_cache", "temp_and_uv", "outputs"]},
            )
            assert r_clean.status_code == 200
            assert r_clean.json()["seq"] == 1
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                st = (await client.get("/api/storage/summary")).json()
                if not st["cleaning"] and st["last_result"]:
                    break
                await asyncio.sleep(0.05)
            final_sum = (await client.get("/api/storage/summary")).json()
            assert final_sum["cleaning"] is False
            assert final_sum["seq"] == 1
            assert final_sum["last_result"]["seq"] == 1
            assert final_sum["last_result"]["error"] == ""
            assert not legacy.exists()
            assert not (ws.uv_cache_dir / "archive-v0" / "wheel.whl").exists()
            assert not done_archive.exists()
            assert (paused_tmp / "audio.wav").is_file()
            assert (paused_gen_dir / "manifest.json").is_file()

            # Mutual exclusion while storage cleanup is active: block submit, resume, updates, and concurrent clean.
            with rt._mutation_lock:
                rt.storage_ctrl.is_cleaning = True
            try:
                assert (
                    await client.post("/api/jobs", json={"video_paths": [str(v_done)], "mode": "ja_only"})
                ).status_code == 409
                assert (await client.post("/api/jobs/resume-all")).status_code == 409
                assert (await client.post("/api/update/start")).status_code == 409
                assert (await client.post("/api/model-update/start")).status_code == 409
                assert (
                    await client.post("/api/storage/clean", json={"categories": ["temp_and_uv"]})
                ).status_code == 409
            finally:
                with rt._mutation_lock:
                    rt.storage_ctrl.is_cleaning = False
                    rt._notify_dispatcher()

            # Inflight (queued) job blocks cleanup with HTTP 409.
            with rt._mutation_lock:
                rt._closed = True
            rt._dispatcher.stop(wait=True, timeout_s=2.0)
            rt.store.submit_batch(
                [NewJobRequest(video_path=v_done, output_dir="", mode="ja_only", target_lang="简体中文", backend="llamacpp")],
                paused=False,
            )
            r_blocked = await client.post("/api/storage/clean", json={"categories": ["temp_and_uv"]})
            assert r_blocked.status_code == 409
            assert "暂停" in r_blocked.json()["detail"]

    try:
        asyncio.run(_scenario())
    finally:
        rt.shutdown()


@pytest.mark.e2e
def test_web_api_preflight_conflict_strategies_reexport_retranslate_and_srt_import(tmp_path: Path) -> None:
    from pipeline.publisher import publish_job_outputs

    ws = WorkspacePaths(tmp_path / "v117_api_ws")
    ws.ensure_runtime_dirs()
    app = create_app(paths=ws, start_background_probes=False, start_worker=False)
    rt = app.state.runtime

    v1 = tmp_path / "sample-a.mp4"
    v2 = tmp_path / "sample-b.mp4"
    s_in = tmp_path / "sample-c.srt"
    v1.write_bytes(b"v1")
    v2.write_bytes(b"v2")
    s_in.write_text("1\n00:00:00,500 --> 00:00:02,000\nおはよう。\n", encoding="utf-8")
    existing_srt = tmp_path / "sample-a.srt"
    existing_srt.write_text("1\n00:00:00,000 --> 00:00:01,000\n手工字幕\n", encoding="utf-8")

    # Dropping a folder ignores sidecar `.srt`, while directly dropping `.srt` includes it.
    assert str(s_in.resolve()) not in scan_video_folder_with_status(tmp_path)[0]
    assert str(s_in.resolve()) in resolve_dropped_video_paths_with_status([str(s_in)])[0]

    async def _scenario() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:2233") as client:
            # 1. Preflight detects existing `sample-a.srt` while `sample-b.mp4` is new.
            r_pre = await client.post(
                "/api/jobs/preflight",
                json={"video_paths": [str(v1), str(v2)], "mode": "zh", "output_dir": ""},
            )
            assert r_pre.status_code == 200
            pre = r_pre.json()
            assert pre["total"] == 2 and pre["existing_count"] == 1 and pre["new_count"] == 1
            assert pre["existing"][0]["input_name"] == "sample-a.mp4"

            # 2. Submit with `on_exists=skip` skips `sample-a.mp4` and only queues `sample-b.mp4`.
            r_skip = await client.post(
                "/api/jobs",
                json={"video_paths": [str(v1), str(v2)], "mode": "zh", "output_dir": "", "on_exists": "skip"},
            )
            assert r_skip.status_code == 200
            assert r_skip.json()["skipped_count"] == 1
            assert len(r_skip.json()["ids"]) == 1

            # 3. Submit `sample-a.mp4` with `on_exists=rename` creates `sample-a.1.srt`.
            r_ren = await client.post(
                "/api/jobs",
                json={"video_paths": [str(v1)], "mode": "zh", "output_dir": "", "on_exists": "rename"},
            )
            assert r_ren.status_code == 200
            ren_id = r_ren.json()["ids"][0]
            ren_job = (await client.get(f"/api/jobs/{ren_id}")).json()
            assert Path(ren_job["output_path"]).name == "sample-a.1.srt"

            # 4. Importing `.srt` rejects `ja_only` (400), accepts `zh`, and blocks `/api/open-video` (400).
            r_bad_srt = await client.post(
                "/api/jobs",
                json={"video_paths": [str(s_in)], "mode": "ja_only", "output_dir": ""},
            )
            assert r_bad_srt.status_code == 400
            r_srt = await client.post(
                "/api/jobs",
                json={"video_paths": [str(s_in)], "mode": "zh", "output_dir": ""},
            )
            assert r_srt.status_code == 200
            srt_jid = r_srt.json()["ids"][0]
            srt_job = (await client.get(f"/api/jobs/{srt_jid}")).json()
            assert srt_job["job_kind"] == "srt"
            assert Path(srt_job["output_path"]).name == "sample-c.zh.srt"
            assert (await client.post("/api/open-video", json={"job_id": srt_jid})).status_code == 400

            # 5. Seed a completed job with verified archive -> test re-export & retranslate + protection.
            done_vid = tmp_path / "sample-d.mp4"
            done_vid.write_bytes(b"v4")
            r_done = await client.post("/api/jobs", json={"video_paths": [str(done_vid)], "mode": "zh", "output_dir": ""})
            done_id = r_done.json()["ids"][0]
            claimed = rt.store.start_run(done_id)
            assert claimed is not None
            pub = publish_job_outputs(
                ws,
                job_id=done_id,
                run_id=str(claimed["run_id"]),
                video_path=done_vid,
                target_srt_path=tmp_path / "sample-d.srt",
                mode="zh",
                target_lang="简体中文",
                cues=[{"start": 0.5, "end": 2.0, "speaker": "S01", "text": "ありがとう。"}],
                translations=["谢谢。"],
                run_log_path=None,
            )
            rt.store.finish_run(done_id, str(claimed["run_id"]), status="done", subtitle_cue_count=1, generation_dir=str(pub.generation_dir))

            j_done = (await client.get(f"/api/jobs/{done_id}")).json()
            assert j_done["archive_available"] is True and j_done["archive_has_translation"] is True

            # Re-export as bilingual in-place & ja_only to custom dir.
            r_bi = await client.post(f"/api/jobs/{done_id}/reexport", json={"mode": "bilingual", "output_dir": ""})
            assert r_bi.status_code == 200
            assert "ありがとう\n谢谢" in (tmp_path / "sample-d.srt").read_text(encoding="utf-8")

            copy_dir = tmp_path / "saved_copy"
            r_ja = await client.post(f"/api/jobs/{done_id}/reexport", json={"mode": "ja_only", "output_dir": str(copy_dir)})
            assert r_ja.status_code == 200
            assert (copy_dir / "sample-d.ja.srt").is_file()

            # Retranslate creates queued job and protects original job's `outputs/<done_id>` from cleanup!
            r_rt = await client.post(f"/api/jobs/{done_id}/retranslate", json={"mode": "bilingual"})
            assert r_rt.status_code == 200
            rt_job = r_rt.json()["job"]
            assert rt_job["job_kind"] == "retranslate"
            assert done_id in rt.store.protected_output_dir_names(ws.outputs_dir)

            # 6. Audit P0-1: Batch `sample-x.ja.srt` + `sample-x.srt` never targets input `sample-x.srt`,
            # and two same-name videos from different dirs targeting one empty dir surface in preflight & work under rename.
            p_ja = tmp_path / "sample-x.ja.srt"
            p_raw = tmp_path / "sample-x.srt"
            p_ja.write_text("1\n00:00:00,500 --> 00:00:02,000\nA\n", encoding="utf-8")
            p_raw.write_text("1\n00:00:00,500 --> 00:00:02,000\nB\n", encoding="utf-8")
            r_pre_srt = await client.post(
                "/api/jobs/preflight",
                json={"video_paths": [str(p_ja), str(p_raw)], "mode": "zh", "output_dir": ""},
            )
            assert r_pre_srt.status_code == 200
            assert r_pre_srt.json()["existing_count"] == 1
            assert r_pre_srt.json()["existing"][0]["reason"] == "batch"
            # Even with overwrite, batch conflict returns 409 and never schedules writing to `sample-x.srt`.
            r_ov_srt = await client.post(
                "/api/jobs",
                json={"video_paths": [str(p_ja), str(p_raw)], "mode": "zh", "output_dir": "", "on_exists": "overwrite"},
            )
            assert r_ov_srt.status_code == 409
            r_ren_srt = await client.post(
                "/api/jobs",
                json={"video_paths": [str(p_ja), str(p_raw)], "mode": "zh", "output_dir": "", "on_exists": "rename"},
            )
            assert r_ren_srt.status_code == 200
            out_names = sorted(
                [
                    Path((await client.get(f"/api/jobs/{jid}")).json()["output_path"]).name
                    for jid in r_ren_srt.json()["ids"]
                ]
            )
            assert out_names == ["sample-x.zh.1.srt", "sample-x.zh.srt"]

            d1, d2, empty_out = tmp_path / "d1", tmp_path / "d2", tmp_path / "empty_out"
            d1.mkdir()
            d2.mkdir()
            empty_out.mkdir()
            mv1, mv2 = d1 / "dup.mp4", d2 / "dup.mp4"
            mv1.write_bytes(b"1")
            mv2.write_bytes(b"2")
            r_pre_dup = await client.post(
                "/api/jobs/preflight",
                json={"video_paths": [str(mv1), str(mv2)], "mode": "zh", "output_dir": str(empty_out)},
            )
            assert r_pre_dup.status_code == 200
            assert r_pre_dup.json()["existing_count"] == 1
            r_ren_dup = await client.post(
                "/api/jobs",
                json={"video_paths": [str(mv1), str(mv2)], "mode": "zh", "output_dir": str(empty_out), "on_exists": "rename"},
            )
            assert r_ren_dup.status_code == 200
            dup_outs = sorted(
                [
                    Path((await client.get(f"/api/jobs/{jid}")).json()["output_path"]).name
                    for jid in r_ren_dup.json()["ids"]
                ]
            )
            assert dup_outs == ["dup.1.srt", "dup.srt"]

            # 7. Audit P0-3: Renamed SRT job keeps `sample-y.zh.1.srt` on same-mode re-export & retranslate,
            # save-as avoids clobbering existing files, and active storage cleanup blocks reexport (409).
            y_in = tmp_path / "sample-y.srt"
            y_in.write_text("1\n00:00:00,500 --> 00:00:02,000\n元の原文\n", encoding="utf-8")
            y_existing = tmp_path / "sample-y.zh.srt"
            y_existing.write_text("必须保留的手工字幕\n", encoding="utf-8")
            r_y = await client.post(
                "/api/jobs",
                json={"video_paths": [str(y_in)], "mode": "zh", "output_dir": "", "on_exists": "rename"},
            )
            y_id = r_y.json()["ids"][0]
            y_claimed = rt.store.start_run(y_id)
            assert y_claimed is not None and Path(y_claimed["output_path"]).name == "sample-y.zh.1.srt"
            y_pub = publish_job_outputs(
                ws,
                job_id=y_id,
                run_id=str(y_claimed["run_id"]),
                video_path=y_in,
                target_srt_path=Path(y_claimed["output_path"]),
                mode="zh",
                target_lang="简体中文",
                cues=[{"start": 0.5, "end": 2.0, "speaker": "", "text": "元の原文"}],
                translations=["初版译文"],
                run_log_path=None,
                on_exists="rename",
            )
            rt.store.finish_run(y_id, str(y_claimed["run_id"]), status="done", subtitle_cue_count=1, generation_dir=str(y_pub.generation_dir))

            r_y_reexp = await client.post(f"/api/jobs/{y_id}/reexport", json={"mode": "zh", "output_dir": ""})
            assert r_y_reexp.status_code == 200
            assert r_y_reexp.json()["output_name"] == "sample-y.zh.1.srt"
            assert y_existing.read_text(encoding="utf-8") == "必须保留的手工字幕\n"

            # Save-as into a directory that already contains `sample-y.srt` auto-numbers without overwriting.
            save_conflict_dir = tmp_path / "save_conflict"
            save_conflict_dir.mkdir()
            (save_conflict_dir / "sample-y.srt").write_text("已有外部字幕\n", encoding="utf-8")
            r_y_saveas = await client.post(
                f"/api/jobs/{y_id}/reexport",
                json={"mode": "bilingual", "output_dir": str(save_conflict_dir)},
            )
            assert r_y_saveas.status_code == 200
            assert r_y_saveas.json()["output_name"] == "sample-y.1.srt"
            assert (save_conflict_dir / "sample-y.srt").read_text(encoding="utf-8") == "已有外部字幕\n"

            # Retranslate preserves `sample-y.zh.1.srt` and never targets `sample-y.zh.srt`.
            r_y_rt = await client.post(f"/api/jobs/{y_id}/retranslate", json={"mode": ""})
            assert r_y_rt.status_code == 200
            assert Path(r_y_rt.json()["job"]["output_path"]).name == "sample-y.zh.1.srt"

            # Storage cleanup mutual exclusion blocks reexport with 409.
            with rt._mutation_lock:
                rt.storage_ctrl.is_cleaning = True
            try:
                assert (
                    await client.post(f"/api/jobs/{y_id}/reexport", json={"mode": "zh", "output_dir": ""})
                ).status_code == 409
            finally:
                with rt._mutation_lock:
                    rt.storage_ctrl.is_cleaning = False

    try:
        asyncio.run(_scenario())
    finally:
        rt.shutdown()


@pytest.mark.e2e
def test_web_api_job_subtitles_and_generation_id_contract(tmp_path: Path) -> None:
    import shutil

    from pipeline.publisher import publish_job_outputs

    ws = WorkspacePaths(tmp_path / "subtitles_api_ws")
    ws.ensure_runtime_dirs()
    app = create_app(paths=ws, start_background_probes=False, start_worker=False)
    rt = app.state.runtime

    v1 = tmp_path / "sample-a.mp4"
    v2 = tmp_path / "sample-b.mp4"
    v1.write_bytes(b"v1")
    v2.write_bytes(b"v2")

    async def _scenario() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:2233") as client:
            # 1. Unknown job returns 404.
            r_404 = await client.get("/api/jobs/nonexistent_sub_job/subtitles")
            assert r_404.status_code == 404

            # 2. Queued job has empty generation_id and returns 409 JOB_NOT_DONE.
            r_sub = await client.post("/api/jobs", json={"video_paths": [str(v1)], "mode": "zh", "output_dir": ""})
            assert r_sub.status_code == 200
            jid = r_sub.json()["ids"][0]
            j_queued = (await client.get(f"/api/jobs/{jid}")).json()
            assert j_queued["generation_id"] == ""
            r_not_done = await client.get(f"/api/jobs/{jid}/subtitles")
            assert r_not_done.status_code == 409
            assert r_not_done.json()["code"] == "JOB_NOT_DONE"

            # 3. Completed job with mixed exported/unexported cues returns schema_version=1 payload.
            claimed = rt.store.start_run(jid)
            assert claimed is not None
            orig_run_id = str(claimed["run_id"])
            pub = publish_job_outputs(
                ws,
                job_id=jid,
                run_id=orig_run_id,
                video_path=v1,
                target_srt_path=tmp_path / "sample-a.srt",
                mode="zh",
                target_lang="简体中文",
                cues=[
                    {"start": 1.25, "end": 3.68, "speaker": "S01", "text": "傘を持っていってください。"},
                    {"start": 4.0, "end": 5.5, "speaker": "", "text": "んっ"},
                ],
                translations=["请带上雨伞。", ""],
                run_log_path=None,
            )
            orig_gen_id = pub.generation_dir.name
            rt.store.finish_run(
                jid,
                orig_run_id,
                status="export_failed",
                subtitle_cue_count=1,
                generation_dir=str(pub.generation_dir),
                error_code="EXPORT_FAILED",
                error_message="disk full",
            )

            # While export_failed, generation_id is already visible on job, but /subtitles still blocks (409).
            j_exp_fail = (await client.get(f"/api/jobs/{jid}")).json()
            assert j_exp_fail["generation_id"] == orig_gen_id
            assert j_exp_fail["archive_available"] is False
            r_exp_fail = await client.get(f"/api/jobs/{jid}/subtitles")
            assert r_exp_fail.status_code == 409
            assert r_exp_fail.json()["code"] == "JOB_NOT_DONE"

            # Simulate export retry: new run_id reuses the exact same generation_dir -> generation_id stays identical.
            retried = rt.store.prepare_retry(jid, backend="llamacpp", target_lang="简体中文", max_workers=4)
            assert retried is not None
            started_retry = rt.store.start_run(jid)
            assert started_retry is not None
            new_run_id = str(started_retry["run_id"])
            assert new_run_id != orig_run_id
            rt.store.finish_run(
                jid,
                new_run_id,
                status="done",
                subtitle_cue_count=1,
                generation_dir=str(pub.generation_dir),
            )

            j_done = (await client.get(f"/api/jobs/{jid}")).json()
            assert j_done["run_id"] == new_run_id
            assert j_done["generation_id"] == orig_gen_id
            assert j_done["archive_available"] is True

            list_jobs = (await client.get("/api/jobs")).json()["jobs"]
            assert any(item["job_id"] == jid and item["generation_id"] == orig_gen_id for item in list_jobs)

            r_ok = await client.get(f"/api/jobs/{jid}/subtitles")
            assert r_ok.status_code == 200
            assert "X-Jobs-Epoch" in r_ok.headers
            assert "X-Jobs-Revision" in r_ok.headers
            assert r_ok.headers.get("cache-control") == "no-store"
            body = r_ok.json()
            assert body["schema_version"] == 1
            assert body["job_id"] == jid
            assert body["run_id"] == new_run_id
            assert body["generation_id"] == orig_gen_id
            assert body["job_kind"] == "video"
            assert body["video_path"] == str(v1.resolve())
            assert body["output_path"] == str((tmp_path / "sample-a.srt").resolve())
            assert body["mode"] == "zh"
            assert body["target_lang"] == "简体中文"
            assert body["has_translation"] is True
            assert body["asr_degraded"] is False
            assert body["asr_degraded_ranges"] == []
            assert body["cue_count"] == 2
            assert body["exported_cue_count"] == 1
            assert body["cues"] == [
                {
                    "id": 0,
                    "start": 1.25,
                    "end": 3.68,
                    "speaker": "S01",
                    "ja": "傘を持っていってください。",
                    "translation": "请带上雨伞。",
                    "exported": True,
                },
                {
                    "id": 1,
                    "start": 4.0,
                    "end": 5.5,
                    "speaker": "",
                    "ja": "んっ",
                    "translation": "",
                    "exported": False,
                },
            ]

            # 4. SSE init snapshot exposes generation_id for reconciliation/dedup.
            init_chunks: list[bytes] = []
            got_init = asyncio.Event()

            async def _sse_receive() -> dict[str, Any]:
                await got_init.wait()
                return {"type": "http.disconnect"}

            async def _sse_send(message: dict[str, Any]) -> None:
                if message.get("type") == "http.response.body":
                    chunk = bytes(message.get("body") or b"")
                    if chunk:
                        init_chunks.append(chunk)
                        got_init.set()

            await app(
                {
                    "type": "http",
                    "asgi": {"version": "3.0"},
                    "http_version": "1.1",
                    "method": "GET",
                    "scheme": "http",
                    "path": "/api/events",
                    "raw_path": b"/api/events",
                    "query_string": b"",
                    "headers": [(b"host", b"127.0.0.1:2233")],
                    "client": ("127.0.0.1", 50000),
                    "server": ("127.0.0.1", 2233),
                },
                _sse_receive,
                _sse_send,
            )
            init_line = next(
                ln for ln in b"".join(init_chunks).decode("utf-8").splitlines() if ln.startswith("data:")
            )
            init_event = json.loads(init_line[5:].strip())
            assert init_event["kind"] == "init"
            assert any(item["job_id"] == jid and item["generation_id"] == orig_gen_id for item in init_event["jobs"])

            # 5. Storage cleanup mutual exclusion works in both directions.
            with rt._mutation_lock:
                rt.storage_ctrl.is_cleaning = True
            try:
                r_clean_busy = await client.get(f"/api/jobs/{jid}/subtitles")
                assert r_clean_busy.status_code == 409
                assert r_clean_busy.json()["code"] == "STORAGE_CLEANUP_IN_PROGRESS"
            finally:
                with rt._mutation_lock:
                    rt.storage_ctrl.is_cleaning = False

            with rt._mutation_lock:
                rt._archive_reads_inflight = 1
            try:
                can_clean, reason = rt._can_start_storage_cleanup_locked()
                assert can_clean is False and "归档" in reason
            finally:
                with rt._mutation_lock:
                    rt._archive_reads_inflight = 0

            # 6. Integrity & structural checks on tampered/malformed archives all return 409 CORRUPT_GENERATION.
            from core.paths import sha256_file as _sha256_file

            manifest_path = pub.generation_dir / "manifest.json"
            bi_file = next(pub.generation_dir.glob("*.bilingual.json"))
            orig_manifest_bytes = manifest_path.read_bytes()
            orig_bi_bytes = bi_file.read_bytes()

            def _rewrite_verified_bilingual(payload_obj: dict[str, Any]) -> None:
                bi_file.write_text(json.dumps(payload_obj, ensure_ascii=False), encoding="utf-8")
                man_obj = json.loads(orig_manifest_bytes.decode("utf-8"))
                man_obj["files"][bi_file.name] = _sha256_file(bi_file)
                manifest_path.write_text(json.dumps(man_obj, ensure_ascii=False), encoding="utf-8")

            # 6a. Manifest missing bilingual_filename hash entry -> 409 CORRUPT_GENERATION.
            man_no_bi = json.loads(orig_manifest_bytes.decode("utf-8"))
            man_no_bi["files"].pop(bi_file.name, None)
            manifest_path.write_text(json.dumps(man_no_bi, ensure_ascii=False), encoding="utf-8")
            r_no_bi_hash = await client.get(f"/api/jobs/{jid}/subtitles")
            assert r_no_bi_hash.status_code == 409 and r_no_bi_hash.json()["code"] == "CORRUPT_GENERATION"

            # 6b. Valid hash but cue has null timestamp -> 409 CORRUPT_GENERATION (never 500).
            _rewrite_verified_bilingual(
                {"schema": "bilingual_subtitles_v2", "metadata": {}, "cues": [{"id": 0, "start": None, "end": 1.0, "ja": "あ"}]}
            )
            r_null_ts = await client.get(f"/api/jobs/{jid}/subtitles")
            assert r_null_ts.status_code == 409 and r_null_ts.json()["code"] == "CORRUPT_GENERATION"

            # 6c. Valid hash but cues list contains null record, float id, or huge int -> 409 CORRUPT_GENERATION.
            _rewrite_verified_bilingual({"schema": "bilingual_subtitles_v2", "metadata": {}, "cues": [None]})
            r_null_rec = await client.get(f"/api/jobs/{jid}/subtitles")
            assert r_null_rec.status_code == 409 and r_null_rec.json()["code"] == "CORRUPT_GENERATION"

            _rewrite_verified_bilingual(
                {"schema": "bilingual_subtitles_v2", "metadata": {}, "cues": [{"id": 0.8, "start": 0.0, "end": 1.0, "ja": "あ"}]}
            )
            r_float_id = await client.get(f"/api/jobs/{jid}/subtitles")
            assert r_float_id.status_code == 409 and r_float_id.json()["code"] == "CORRUPT_GENERATION"

            _rewrite_verified_bilingual(
                {"schema": "bilingual_subtitles_v2", "metadata": {}, "cues": [{"id": 0, "start": 10**400, "end": 1.0, "ja": "あ"}]}
            )
            r_overflow_ts = await client.get(f"/api/jobs/{jid}/subtitles")
            assert r_overflow_ts.status_code == 409 and r_overflow_ts.json()["code"] == "CORRUPT_GENERATION"

            # Malformed asr_degraded_ranges metadata (string empty, inverted timestamps, unknown reason) -> 409.
            for bad_deg in (
                [{"start": 0.0, "end": 4.0, "reason": "loop_detected", "empty": "false"}],
                [{"start": 5.0, "end": 1.0, "reason": "loop_detected", "empty": True}],
                [{"start": 0.0, "end": 4.0, "reason": "other", "empty": True}],
            ):
                _rewrite_verified_bilingual(
                    {"schema": "bilingual_subtitles_v2", "metadata": {"asr_degraded_ranges": bad_deg}, "cues": []}
                )
                r_bad_deg = await client.get(f"/api/jobs/{jid}/subtitles")
                assert r_bad_deg.status_code == 409 and r_bad_deg.json()["code"] == "CORRUPT_GENERATION"

            # 6d. Content mismatch against manifest SHA-256 -> 409 CORRUPT_GENERATION.
            manifest_path.write_bytes(orig_manifest_bytes)
            bi_file.write_text('{"schema":"bilingual_subtitles_v2","cues":[]}', encoding="utf-8")
            r_tampered = await client.get(f"/api/jobs/{jid}/subtitles")
            assert r_tampered.status_code == 409
            assert r_tampered.json()["code"] == "CORRUPT_GENERATION"
            bi_file.write_bytes(orig_bi_bytes)

            # 7. ja_only job returns empty translations and has_translation=False, then deleting job returns 410.
            r_ja_sub = await client.post("/api/jobs", json={"video_paths": [str(v2)], "mode": "ja_only", "output_dir": ""})
            ja_jid = r_ja_sub.json()["ids"][0]
            ja_claimed = rt.store.start_run(ja_jid)
            assert ja_claimed is not None
            ja_pub = publish_job_outputs(
                ws,
                job_id=ja_jid,
                run_id=str(ja_claimed["run_id"]),
                video_path=v2,
                target_srt_path=tmp_path / "sample-b.ja.srt",
                mode="ja_only",
                target_lang="简体中文",
                cues=[{"start": 0.5, "end": 2.0, "speaker": "", "text": "おはよう。"}],
                translations=None,
                run_log_path=None,
                metadata={
                    "asr_degraded_ranges": [
                        {"start": 0.0, "end": 44.0, "reason": "loop_detected", "empty": True}
                    ]
                },
            )
            rt.store.finish_run(
                ja_jid,
                str(ja_claimed["run_id"]),
                status="done",
                subtitle_cue_count=1,
                generation_dir=str(ja_pub.generation_dir),
            )
            r_ja_ok = await client.get(f"/api/jobs/{ja_jid}/subtitles")
            assert r_ja_ok.status_code == 200
            ja_body = r_ja_ok.json()
            assert ja_body["has_translation"] is False
            assert ja_body["asr_degraded"] is True
            assert ja_body["asr_degraded_ranges"] == [
                {"start": 0.0, "end": 44.0, "reason": "loop_detected", "empty": True}
            ]
            assert ja_body["cues"][0]["translation"] == ""
            assert ja_body["cues"][0]["exported"] is True

            # Deleting job card returns 410 even while outputs/<ja_jid> remains on disk.
            assert (await client.delete(f"/api/jobs/{ja_jid}")).status_code == 200
            assert ja_pub.generation_dir.is_dir()
            r_gone = await client.get(f"/api/jobs/{ja_jid}/subtitles")
            assert r_gone.status_code == 410

            # Removed archive on surviving done job returns 409 CORRUPT_GENERATION.
            shutil.rmtree(pub.generation_dir)
            r_missing_arch = await client.get(f"/api/jobs/{jid}/subtitles")
            assert r_missing_arch.status_code == 409
            assert r_missing_arch.json()["code"] == "CORRUPT_GENERATION"

    try:
        asyncio.run(_scenario())
    finally:
        rt.shutdown()


def test_web_api_model_requirements_reports_amd_vulkan_backend(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from core import llama_runtime as rt_mod
    from core.gpu import GpuDeviceInfo

    ws = WorkspacePaths(tmp_path / "web_amd_ws")
    amd_8g = GpuDeviceInfo(
        index=0,
        name="AMD Radeon RX 7600",
        total_mb=7949,
        free_mb=6200,
        used_mb=1749,
        backend="vulkan",
        vendor="amd",
    )
    monkeypatch.setattr(rt_mod, "probe_gpus", lambda _s=None: [amd_8g])

    app = create_app(paths=ws, start_background_probes=False, start_worker=False)

    async def _scenario() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:2233") as client:
            resp = await client.get("/api/model-requirements?probe_cuda=true")
            assert resp.status_code == 200
            body = resp.json()
            assert body["cuda"]["ok"] is True
            assert body["cuda"]["backend"] == "vulkan"
            assert body["cuda"]["device"] == "AMD Radeon RX 7600"
            assert body["cuda"]["warning"] == ""
            rt_item = next(it for it in body["items"] if it["id"] == "llama_cpp_runtime")
            assert "Vulkan 推理运行库" in rt_item["label"]
            assert rt_item["size_hint"] == "~37 MB"

    try:
        asyncio.run(_scenario())
    finally:
        app.state.runtime.shutdown()



def test_reveal_in_folder_windows_shell_api_unc_normalization_and_parent_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import os

    from web import security as sec_mod

    # 1. UNC and extended-length prefix normalization.
    if os.name == "nt":
        assert (
            sec_mod._normalize_windows_shell_path(r"\\?\UNC\nas-box\media\my folder\sample-a.srt")
            == r"\\nas-box\media\my folder\sample-a.srt"
        )
        assert (
            sec_mod._normalize_windows_shell_path(r"\\?\D:\videos\sample-a.srt")
            == r"D:\videos\sample-a.srt"
        )
        assert (
            sec_mod._normalize_windows_shell_path(r"\\nas-box\share\a b\sample-a.srt")
            == r"\\nas-box\share\a b\sample-a.srt"
        )

        # 2. File reveal: uses native Win32 SHOpenFolderAndSelectItems first without calling startfile.
        srt = tmp_path / "dir with space, comma" / "sample-a.srt"
        srt.parent.mkdir(parents=True)
        srt.write_text("1\n00:00:00,000 --> 00:00:01,000\nhello\n", encoding="utf-8")

        selected_calls: list[str] = []
        started_dirs: list[str] = []
        monkeypatch.setattr(sec_mod, "_win_select_in_explorer", lambda p: selected_calls.append(p) or True)
        monkeypatch.setattr(os, "startfile", lambda p: started_dirs.append(str(p)))

        sec_mod.reveal_in_folder(srt)
        assert selected_calls == [str(srt)]
        assert started_dirs == []

        # 3. When Shell API returns False, falls back to os.startfile(parent) cleanly.
        selected_calls.clear()
        monkeypatch.setattr(sec_mod, "_win_select_in_explorer", lambda p: selected_calls.append(p) or False)
        sec_mod.reveal_in_folder(srt)
        assert selected_calls == [str(srt)]
        assert started_dirs == [str(srt.parent)]

        # 4. Directory reveal calls os.startfile directly.
        started_dirs.clear()
        sec_mod.reveal_in_folder(srt.parent)
        assert started_dirs == [str(srt.parent)]

        # 5. Inaccessible parent raises clear OSError and `/api/open-folder` surfaces HTTP 400 (not 500).
        def _fail_startfile(_p: str) -> None:
            raise OSError("network path not found")

        monkeypatch.setattr(os, "startfile", _fail_startfile)
        with pytest.raises(OSError, match="无法打开目标目录"):
            sec_mod.reveal_in_folder(srt)

    # Verify `/api/open-folder` executes `Path.exists()` off the event-loop thread and maps OSError to HTTP 400.
    import threading

    from core.store import NewJobRequest
    import web.app as app_mod

    ws = WorkspacePaths(tmp_path / "open_folder_ws")
    ws.ensure_runtime_dirs()
    app = create_app(paths=ws, start_background_probes=False, start_worker=False)
    vid = tmp_path / "sample-nas.mp4"
    vid.write_bytes(b"v")
    ids, _, _ = app.state.runtime.store.submit_batch(
        [NewJobRequest(video_path=vid, output_dir="", mode="zh", target_lang="简体中文", backend="llamacpp")]
    )
    exists_threads: list[int] = []
    orig_exists = Path.exists

    def _tracked_exists(self: Path) -> bool:
        if self.name == "sample-nas.srt":
            exists_threads.append(threading.get_ident())
        return orig_exists(self)

    monkeypatch.setattr(Path, "exists", _tracked_exists)
    monkeypatch.setattr(
        app_mod,
        "reveal_in_folder",
        lambda _p: (_ for _ in ()).throw(OSError("无法打开目标目录，请检查网络共享或目录权限")),
    )

    async def _scenario() -> None:
        loop_tid = threading.get_ident()
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:2233") as client:
            resp = await client.post("/api/open-folder", json={"job_id": ids[0]})
            assert resp.status_code == 400
            assert "无法打开目标目录" in resp.json()["detail"]
        assert exists_threads and all(tid != loop_tid for tid in exists_threads)

    try:
        asyncio.run(_scenario())
    finally:
        app.state.runtime.shutdown()



def test_large_batch_folder_scan_offloop_submit_and_coalesced_sse(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import threading
    import web.security as sec_mod

    assert sec_mod.MAX_BATCH_VIDEO_PATHS == 2000
    assert sec_mod.MAX_FOLDER_SCAN_DEPTH == 8

    # 1. Deep directory scanning reaches depth 8 and accurately reports truncation.
    deep_root = tmp_path / "deep_lib"
    cur = deep_root
    for level in range(1, 8):
        cur = cur / f"lv{level}"
    cur.mkdir(parents=True)
    deep_vid = cur / "deep-sample.mp4"
    deep_vid.write_bytes(b"v")
    too_deep = cur / "lv8" / "lv9"
    too_deep.mkdir(parents=True)
    (too_deep / "too-deep.mp4").write_bytes(b"v")

    found_deep, trunc_deep = sec_mod.scan_video_folder_with_status(deep_root)
    assert [Path(p).name for p in found_deep] == ["deep-sample.mp4"]
    assert trunc_deep is False

    # Overlapping dropped file + folder returns full `limit` unique items and sets `truncated=True`.
    flat_dir = tmp_path / "flat_lib"
    flat_dir.mkdir()
    flat_vids = []
    for i in range(6):
        vp = flat_dir / f"v{i:02d}.mp4"
        vp.write_bytes(b"v")
        flat_vids.append(vp)
    dropped, dropped_trunc = sec_mod.resolve_dropped_video_paths_with_status(
        [str(flat_vids[0]), str(flat_dir)],
        limit=4,
    )
    assert len(dropped) == 4
    assert dropped_trunc is True

    # 2. `/api/jobs/preflight` & `/api/jobs` accept > 500 paths, reject > 2000, run stat off-loop,
    #    and coalesce > 20 newly submitted jobs into a single `submitted_batch` SSE resync event.
    ws = WorkspacePaths(tmp_path / "batch_2k_ws")
    ws.ensure_runtime_dirs()
    app = create_app(paths=ws, start_background_probes=False, start_worker=False)

    batch_dir = tmp_path / "batch_505"
    batch_dir.mkdir()
    vids_505: list[str] = []
    for i in range(505):
        vp = batch_dir / f"sample-{i:04d}.mp4"
        vp.write_bytes(b"v")
        vids_505.append(str(vp))

    is_file_tids: list[int] = []
    orig_is_file = Path.is_file

    def _tracked_is_file(self: Path) -> bool:
        if self.name == "sample-0000.mp4":
            is_file_tids.append(threading.get_ident())
        return orig_is_file(self)

    monkeypatch.setattr(Path, "is_file", _tracked_is_file)

    async def _scenario() -> None:
        loop_tid = threading.get_ident()
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:2233") as client:
            # 2001 items rejected by Pydantic max_length=2000.
            r_over = await client.post(
                "/api/jobs/preflight",
                json={"video_paths": [vids_505[0]] * 2001, "mode": "zh"},
            )
            assert r_over.status_code == 422

            # 505 items accepted cleanly (old 500 cap lifted) and stat runs off event loop.
            r_pre = await client.post(
                "/api/jobs/preflight",
                json={"video_paths": vids_505, "mode": "zh"},
            )
            assert r_pre.status_code == 200
            assert r_pre.json()["total"] == 505

            seen_job_events: list[dict[str, Any]] = []
            unsub = app.state.runtime.event_bus.subscribe_sync(
                lambda ev: seen_job_events.append(ev.to_dict()) if ev.kind == "job" else None
            )
            try:
                r_sub = await client.post(
                    "/api/jobs",
                    json={"video_paths": vids_505[:25], "mode": "zh", "on_exists": "overwrite"},
                )
            finally:
                unsub()
            assert r_sub.status_code == 200
            assert len(r_sub.json()["ids"]) == 25
            assert len(seen_job_events) == 1
            assert seen_job_events[0]["stage"] == "submitted_batch"

            # `/api/resolve-dropped` returns `truncated` and `limit` metadata.
            r_drop = await client.post("/api/resolve-dropped", json={"paths": [str(flat_dir)]})
            assert r_drop.status_code == 200
            drop_data = r_drop.json()
            assert len(drop_data["paths"]) == 6
            assert drop_data["truncated"] is False
            assert drop_data["limit"] == 2000

            # Direct audio inputs (mp3/wav/flac/m4a/aac/ogg/wma) are accepted by folder scan, drop, preflight, and submit.
            audio_dir = tmp_path / "audio_drop"
            audio_dir.mkdir()
            audio_exts = [".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".wma"]
            audio_paths = []
            for ext in audio_exts:
                ap = audio_dir / f"sample-a{ext}"
                ap.write_bytes(b"audio")
                audio_paths.append(str(ap))
            (audio_dir / "sample-a.srt").write_text("1\n00:00:00,500 --> 00:00:01,500\nテスト\n", encoding="utf-8")

            scanned_audio, _ = sec_mod.scan_video_folder_with_status(audio_dir)
            assert {Path(p).suffix.lower() for p in scanned_audio} == set(audio_exts)

            r_drop_audio = await client.post("/api/resolve-dropped", json={"paths": [str(audio_dir)]})
            assert r_drop_audio.status_code == 200
            assert {Path(p).suffix.lower() for p in r_drop_audio.json()["paths"]} == set(audio_exts)

            r_drop_single_audio = await client.post("/api/resolve-dropped", json={"paths": [audio_paths[0]]})
            assert r_drop_single_audio.status_code == 200
            assert r_drop_single_audio.json()["paths"] == [str(Path(audio_paths[0]).resolve())]

            # Same-directory same-stem audio+video: folder scan prefers video, explicit drop preserves both.
            same_stem_dir = tmp_path / "same_stem_web"
            same_stem_dir.mkdir()
            ss_mp3 = same_stem_dir / "sample-a.mp3"
            ss_mp4 = same_stem_dir / "sample-a.mp4"
            ss_only_mp3 = same_stem_dir / "sample-b.mp3"
            ss_mp3.write_bytes(b"a")
            ss_mp4.write_bytes(b"v")
            ss_only_mp3.write_bytes(b"b")
            ss_scanned, _ = sec_mod.scan_video_folder_with_status(same_stem_dir)
            assert [Path(p).name for p in ss_scanned] == ["sample-a.mp4", "sample-b.mp3"]
            r_drop_explicit = await client.post(
                "/api/resolve-dropped",
                json={"paths": [str(ss_mp3), str(ss_mp4)]},
            )
            assert r_drop_explicit.status_code == 200
            assert [Path(p).name for p in r_drop_explicit.json()["paths"]] == ["sample-a.mp3", "sample-a.mp4"]

            r_pre_audio = await client.post(
                "/api/jobs/preflight",
                json={"video_paths": [audio_paths[0]], "mode": "ja_only"},
            )
            assert r_pre_audio.status_code == 200
            assert r_pre_audio.json()["total"] == 1
            assert r_pre_audio.json()["has_srt"] is False

            r_sub_audio = await client.post(
                "/api/jobs",
                json={"video_paths": [audio_paths[0]], "mode": "ja_only", "on_exists": "overwrite"},
            )
            assert r_sub_audio.status_code == 200
            assert len(r_sub_audio.json()["ids"]) == 1

            # Issue #32: Web API `/reexport` rescues an `export_failed` job to another folder and flips it to `done`.
            from core.store import NewJobRequest
            from pipeline import publisher as pub_mod

            rt = app.state.runtime
            rescue_src = tmp_path / "sample-rescue.mp4"
            rescue_src.write_bytes(b"fake")
            rescue_dir = tmp_path / "rescue_folder"
            rescue_dir.mkdir()
            r_jids, _, _ = rt.store.submit_batch(
                [NewJobRequest(video_path=rescue_src, output_dir="", mode="zh", target_lang="简体中文", backend="llamacpp")]
            )
            r_jid = r_jids[0]
            r_started = rt.store.start_run(r_jid)
            assert r_started is not None
            r_pub = pub_mod.publish_job_outputs(
                ws,
                job_id=r_jid,
                run_id=str(r_started["run_id"]),
                video_path=rescue_src,
                target_srt_path=tmp_path / "sample-rescue.srt",
                mode="zh",
                target_lang="简体中文",
                cues=[{"start": 0.5, "end": 1.5, "speaker": "S01", "text": "はい"}],
                translations=["好的"],
                run_log_path=None,
            )
            (tmp_path / "sample-rescue.srt").unlink(missing_ok=True)
            rt.store.finish_run(
                r_jid,
                str(r_started["run_id"]),
                status="export_failed",
                generation_dir=str(r_pub.generation_dir),
                error_code="EXPORT_FAILED",
                error_message="nas filename too long",
            )

            before_rescue = (await client.get(f"/api/jobs/{r_jid}")).json()
            assert before_rescue["status"] == "export_failed"
            assert before_rescue["generation_id"] == r_pub.generation_dir.name
            assert before_rescue["archive_available"] is False

            r_rescue = await client.post(
                f"/api/jobs/{r_jid}/reexport",
                json={"mode": "zh", "output_dir": str(rescue_dir)},
            )
            assert r_rescue.status_code == 200
            rescue_body = r_rescue.json()
            assert rescue_body["ok"] is True and rescue_body["recovered"] is True
            assert Path(rescue_body["output_path"]).parent == rescue_dir.resolve()
            assert Path(rescue_body["output_path"]).is_file()

            after_rescue = (await client.get(f"/api/jobs/{r_jid}")).json()
            assert after_rescue["status"] == "done" and after_rescue["archive_available"] is True
            assert Path(after_rescue["output_path"]) == Path(rescue_body["output_path"])
            assert (await client.get(f"/api/jobs/{r_jid}/subtitles")).status_code == 200

            # P1-01 (round 2): Web `/retry` must reject an already-recovered `done` job with HTTP 409 and preserve archive.
            r_late_retry = await client.post(f"/api/jobs/{r_jid}/retry")
            assert r_late_retry.status_code == 409
            after_late_retry = (await client.get(f"/api/jobs/{r_jid}")).json()
            assert after_late_retry["status"] == "done" and after_late_retry["archive_available"] is True

            # P1-01 Web: `export_failed` job created with `on_exists=skip` must NOT overwrite existing subtitle on `/reexport`.
            skip_src = tmp_path / "sample-web-skip.mp4"
            skip_src.write_bytes(b"fake")
            skip_existing = tmp_path / "sample-web-skip.srt"
            skip_existing.write_text("1\n00:00:00,500 --> 00:00:01,500\nWEB_KEEP\n", encoding="utf-8")
            sk_jids, _, _ = rt.store.submit_batch(
                [
                    NewJobRequest(
                        video_path=skip_src,
                        output_dir="",
                        mode="zh",
                        target_lang="简体中文",
                        backend="llamacpp",
                        on_exists="skip",
                    )
                ]
            )
            sk_jid = sk_jids[0]
            sk_started = rt.store.start_run(sk_jid)
            assert sk_started is not None
            sk_pub = pub_mod.publish_job_outputs(
                ws,
                job_id=sk_jid,
                run_id=str(sk_started["run_id"]),
                video_path=skip_src,
                target_srt_path=skip_existing,
                mode="zh",
                target_lang="简体中文",
                cues=[{"start": 0.5, "end": 1.5, "speaker": "S01", "text": "はい"}],
                translations=["不应覆盖"],
                run_log_path=None,
                on_exists="skip",
            )
            rt.store.finish_run(
                sk_jid,
                str(sk_started["run_id"]),
                status="export_failed",
                generation_dir=str(sk_pub.generation_dir),
                error_code="TARGET_EXISTS",
                error_message=sk_pub.export_error,
            )
            r_skip_re = await client.post(f"/api/jobs/{sk_jid}/reexport", json={"mode": "zh", "output_dir": ""})
            assert r_skip_re.status_code == 409
            assert r_skip_re.json()["code"] == "TARGET_EXISTS"
            assert "WEB_KEEP" in skip_existing.read_text(encoding="utf-8")

        assert is_file_tids and all(tid != loop_tid for tid in is_file_tids)

    try:
        asyncio.run(_scenario())
    finally:
        app.state.runtime.shutdown()


def test_web_api_rejects_outputs_dir_and_guards_settings_and_mux(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ws = WorkspacePaths(tmp_path / "web_audit_guards_ws")
    ws.ensure_runtime_dirs()
    app = create_app(paths=ws, start_background_probes=False, start_worker=False)
    rt = app.state.runtime
    vid = tmp_path / "sample-guard.mp4"
    vid.write_bytes(b"v")

    async def _scenario() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:2233") as client:
            # 1. `outputs/` internal archive dir is rejected upfront on both preflight and submit.
            r_pre = await client.post(
                "/api/jobs/preflight",
                json={"video_paths": [str(vid)], "mode": "zh", "output_dir": str(ws.outputs_dir / "nested")},
            )
            assert r_pre.status_code == 400 and r_pre.json()["code"] == "INVALID_OUTPUT_PATH"
            r_sub = await client.post(
                "/api/jobs",
                json={"video_paths": [str(vid)], "mode": "zh", "output_dir": str(ws.outputs_dir)},
            )
            assert r_sub.status_code == 400 and r_sub.json()["code"] == "INVALID_OUTPUT_PATH"

            # 2. Invalid `HF_ENDPOINT` is rejected cleanly with HTTP 400.
            r_bad_hf = await client.post("/api/settings", json={"HF_ENDPOINT": "ftp://invalid.example"})
            assert r_bad_hf.status_code == 400

            # 3. Settings writes are blocked with 409 while storage cleanup is active.
            rt.storage_ctrl.is_cleaning = True
            try:
                r_busy = await client.post("/api/settings", json={"TARGET_LANG": "English"})
                assert r_busy.status_code == 409 and r_busy.json()["code"] == "STORAGE_CLEANUP_IN_PROGRESS"
                r_auto = await client.post("/api/update/auto-check", json={"enabled": False})
                assert r_auto.status_code == 409 and r_auto.json()["code"] == "STORAGE_CLEANUP_IN_PROGRESS"
            finally:
                rt.storage_ctrl.is_cleaning = False

            # 4. MKV mux rejects while software or model update is running.
            monkeypatch.setattr(rt.updater, "is_updating", lambda: True)
            r_mux_u = await client.post("/api/jobs/any-id/mux", json={"mode": "zh"})
            assert r_mux_u.status_code == 409 and r_mux_u.json()["code"] == "UPDATE_IN_PROGRESS"
            monkeypatch.setattr(rt.updater, "is_updating", lambda: False)
            monkeypatch.setattr(rt.model_updater, "is_updating", lambda: True)
            r_mux_m = await client.post("/api/jobs/any-id/mux", json={"mode": "zh"})
            assert r_mux_m.status_code == 409 and r_mux_m.json()["code"] == "MODEL_UPDATE_IN_PROGRESS"

    try:
        asyncio.run(_scenario())
    finally:
        rt.shutdown()


def test_whats_new_version_state_lifecycle_and_api(tmp_path: Path) -> None:
    from core.paths import read_app_version, read_bundled_release_notes
    from core.updater import UpdateManager

    bundled_notes = read_bundled_release_notes()
    assert bundled_notes and "### " in bundled_notes and "\n- " in bundled_notes
    cur_ver = read_app_version()

    async def _fetch_status(app: Any) -> dict[str, Any]:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:2233") as client:
            resp = await client.get("/api/update/status")
            assert resp.status_code == 200
            return resp.json()

    async def _ack_notes(app: Any) -> dict[str, Any]:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:2233") as client:
            resp = await client.post("/api/update/acknowledge-notes")
            assert resp.status_code == 200
            return resp.json()

    # 1. Fresh install: no state.db and empty outputs -> do NOT pop What's New.
    ws_fresh = WorkspacePaths(tmp_path / "ws_fresh")
    app_fresh = create_app(paths=ws_fresh, start_background_probes=False, start_worker=False)
    try:
        st = asyncio.run(_fetch_status(app_fresh))
        assert st["current_release_notes"] == bundled_notes
        assert st["whats_new"]["show"] is False
        assert st["whats_new"]["version"] == cur_ver
        saved = json.loads(ws_fresh.version_state_path.read_text(encoding="utf-8"))
        assert saved["last_started_version"] == cur_ver
        assert saved["last_acknowledged_version"] == cur_ver
    finally:
        app_fresh.state.runtime.shutdown()

    # 2. First upgrade from <= v1.1.21: existing state.db, no version-state.json -> show without guessing old version.
    ws_legacy = WorkspacePaths(tmp_path / "ws_legacy")
    ws_legacy.ensure_runtime_dirs()
    ws_legacy.web_db_path.write_bytes(b"")
    app_legacy = create_app(paths=ws_legacy, start_background_probes=False, start_worker=False)
    try:
        st = asyncio.run(_fetch_status(app_legacy))
        assert st["whats_new"]["show"] is True
        assert st["whats_new"]["previous_version"] == ""
        assert st["whats_new"]["notes"] == bundled_notes
    finally:
        app_legacy.state.runtime.shutdown()

    # 3. Normal upgrade (1.1.21 -> cur_ver): persists across unacknowledged restart, acks via API, syncs sibling.
    ws_upg = WorkspacePaths(tmp_path / "ws_upgrade")
    ws_upg.ensure_runtime_dirs()
    ws_upg.version_state_path.write_text(
        json.dumps({"last_started_version": "1.1.21", "last_acknowledged_version": "1.1.21"}),
        encoding="utf-8",
    )
    app_upg_1 = create_app(paths=ws_upg, start_background_probes=False, start_worker=False)
    try:
        st1 = asyncio.run(_fetch_status(app_upg_1))
        assert st1["whats_new"]["show"] is True
        assert st1["whats_new"]["previous_version"] == "1.1.21"
    finally:
        app_upg_1.state.runtime.shutdown()

    app_upg_2 = create_app(paths=ws_upg, start_background_probes=False, start_worker=False)
    sibling = UpdateManager(paths=ws_upg)
    try:
        st2 = asyncio.run(_fetch_status(app_upg_2))
        assert st2["whats_new"]["show"] is True
        assert st2["whats_new"]["previous_version"] == "1.1.21"
        assert sibling.status()["whats_new"]["show"] is True

        acked = asyncio.run(_ack_notes(app_upg_2))
        assert acked["whats_new"]["show"] is False
        assert sibling.status()["whats_new"]["show"] is False
        saved = json.loads(ws_upg.version_state_path.read_text(encoding="utf-8"))
        assert saved["last_acknowledged_version"] == cur_ver
    finally:
        app_upg_2.state.runtime.shutdown()

    app_upg_3 = create_app(paths=ws_upg, start_background_probes=False, start_worker=False)
    try:
        st3 = asyncio.run(_fetch_status(app_upg_3))
        assert st3["whats_new"]["show"] is False
    finally:
        app_upg_3.state.runtime.shutdown()

    # 4. Downgrade: never pop What's New, reset to current version.
    ws_down = WorkspacePaths(tmp_path / "ws_downgrade")
    ws_down.ensure_runtime_dirs()
    ws_down.version_state_path.write_text(
        json.dumps({"last_started_version": "9.9.9", "last_acknowledged_version": "9.9.9"}),
        encoding="utf-8",
    )
    app_down = create_app(paths=ws_down, start_background_probes=False, start_worker=False)
    try:
        st = asyncio.run(_fetch_status(app_down))
        assert st["whats_new"]["show"] is False
        saved = json.loads(ws_down.version_state_path.read_text(encoding="utf-8"))
        assert saved["last_started_version"] == cur_ver
        assert saved["last_acknowledged_version"] == cur_ver
    finally:
        app_down.state.runtime.shutdown()

    # 5. Corrupt version-state.json on an existing workspace: heal cleanly, do NOT pop What's New.
    ws_corrupt = WorkspacePaths(tmp_path / "ws_corrupt")
    ws_corrupt.ensure_runtime_dirs()
    ws_corrupt.web_db_path.write_bytes(b"")
    ws_corrupt.version_state_path.write_text("{not-valid-json", encoding="utf-8")
    app_corrupt = create_app(paths=ws_corrupt, start_background_probes=False, start_worker=False)
    try:
        st = asyncio.run(_fetch_status(app_corrupt))
        assert st["whats_new"]["show"] is False
        saved = json.loads(ws_corrupt.version_state_path.read_text(encoding="utf-8"))
        assert saved["last_acknowledged_version"] == cur_ver
    finally:
        app_corrupt.state.runtime.shutdown()

    # 6. Corrupt non-UTF-8 release-notes.md must NEVER crash startup; skips What's New gracefully.
    ws_bad_md = WorkspacePaths(tmp_path / "ws_bad_md")
    ws_bad_md.ensure_runtime_dirs()
    bad_notes = ws_bad_md.root / "src" / "web" / "static" / "release-notes.md"
    bad_notes.parent.mkdir(parents=True, exist_ok=True)
    bad_notes.write_bytes(b"\xff\xfe\x80invalid-utf8")
    ws_bad_md.version_state_path.write_text(
        json.dumps({"last_started_version": "1.1.21", "last_acknowledged_version": "1.1.21"}),
        encoding="utf-8",
    )
    assert read_bundled_release_notes(ws_bad_md.root) == ""
    app_bad_md = create_app(paths=ws_bad_md, start_background_probes=False, start_worker=False)
    try:
        st = asyncio.run(_fetch_status(app_bad_md))
        assert st["current_release_notes"] == ""
        assert st["whats_new"]["show"] is False
    finally:
        app_bad_md.state.runtime.shutdown()


def test_acknowledge_version_state_logs_warning_on_persist_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging

    from core import updater as upd_mod

    ws = WorkspacePaths(tmp_path / "ws_ack_warn")
    ws.ensure_runtime_dirs()

    def _fail_write(*_a: Any, **_kw: Any) -> None:
        raise PermissionError("simulated readonly disk")

    monkeypatch.setattr(upd_mod, "write_json_atomic", _fail_write)
    with caplog.at_level(logging.WARNING, logger="core.updater"):
        ok = upd_mod.acknowledge_version_state(ws, "1.1.22")
    assert ok is False
    assert any("Failed persisting acknowledged version state" in rec.message for rec in caplog.records)


@pytest.mark.e2e
def test_job_list_and_sse_expose_degraded_counts(tmp_path: Path) -> None:
    from pipeline.publisher import publish_job_outputs

    ws = WorkspacePaths(tmp_path / "counts_ws")
    ws.ensure_runtime_dirs()
    app = create_app(paths=ws, start_background_probes=False, start_worker=False)
    rt = app.state.runtime
    video = tmp_path / "sample.mp4"
    video.write_bytes(b"v")

    async def _scenario() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:2233") as client:
            r = await client.post("/api/jobs", json={"video_paths": [str(video)], "mode": "zh", "output_dir": ""})
            jid = r.json()["ids"][0]

            # Queued job defaults to zero counts.
            j_queued = (await client.get(f"/api/jobs/{jid}")).json()
            assert j_queued["asr_degraded_count"] == 0
            assert j_queued["asr_degraded_empty_count"] == 0

            claimed = rt.store.start_run(jid)
            assert claimed is not None
            pub = publish_job_outputs(
                ws,
                job_id=jid,
                run_id=str(claimed["run_id"]),
                video_path=video,
                target_srt_path=tmp_path / "sample.srt",
                mode="zh",
                target_lang="简体中文",
                cues=[{"start": 0.5, "end": 2.0, "speaker": "", "text": "おはよう。"}],
                translations=["早安。"],
                run_log_path=None,
                metadata={
                    "asr_degraded_ranges": [
                        {"start": 5.0, "end": 35.0, "reason": "loop_detected", "empty": True},
                        {"start": 40.0, "end": 45.0, "reason": "truncated_at_cap", "empty": False},
                    ]
                },
            )
            rt.store.finish_run(
                jid,
                str(claimed["run_id"]),
                status="done",
                subtitle_cue_count=1,
                generation_dir=str(pub.generation_dir),
            )

            listed = (await client.get("/api/jobs")).json()["jobs"]
            item = next(j for j in listed if j["id"] == jid)
            assert item["asr_degraded_count"] == 2
            assert item["asr_degraded_empty_count"] == 1

            init_chunks: list[bytes] = []
            got_init = asyncio.Event()

            async def _sse_receive() -> dict[str, Any]:
                await got_init.wait()
                return {"type": "http.disconnect"}

            async def _sse_send(message: dict[str, Any]) -> None:
                if message.get("type") == "http.response.body":
                    chunk = bytes(message.get("body") or b"")
                    if chunk:
                        init_chunks.append(chunk)
                        got_init.set()

            await app(
                {
                    "type": "http",
                    "asgi": {"version": "3.0"},
                    "http_version": "1.1",
                    "method": "GET",
                    "scheme": "http",
                    "path": "/api/events",
                    "raw_path": b"/api/events",
                    "query_string": b"",
                    "headers": [(b"host", b"127.0.0.1:2233")],
                    "client": ("127.0.0.1", 50000),
                    "server": ("127.0.0.1", 2233),
                },
                _sse_receive,
                _sse_send,
            )
            init_line = next(
                ln for ln in b"".join(init_chunks).decode("utf-8").splitlines() if ln.startswith("data:")
            )
            init_event = json.loads(init_line[5:].strip())
            assert init_event["kind"] == "init"
            init_item = next(j for j in init_event["jobs"] if j["id"] == jid)
            assert init_item["asr_degraded_count"] == 2
            assert init_item["asr_degraded_empty_count"] == 1

    try:
        asyncio.run(_scenario())
    finally:
        rt.shutdown()


def test_retry_job_mode_override_and_validation(tmp_path: Path) -> None:
    from core.store import NewJobRequest

    ws = WorkspacePaths(tmp_path / "retry_mode_ws")
    ws.ensure_runtime_dirs()
    app = create_app(paths=ws, start_background_probes=False, start_worker=False)
    rt = app.state.runtime

    v1 = tmp_path / "sample-retry-a.mp4"
    v2 = tmp_path / "sample-retry-b.mp4"
    s1 = tmp_path / "sample-retry-c.srt"
    v1.write_bytes(b"v1")
    v2.write_bytes(b"v2")
    s1.write_text("1\n00:00:00,000 --> 00:00:01,000\nテスト\n", encoding="utf-8")

    # Seed: failed video (zh/api), failed srt (zh/api), export_failed video (zh), and active ja_only conflict video.
    ids, _, _ = rt.store.submit_batch(
        [
            NewJobRequest(video_path=v1, output_dir="", mode="zh", target_lang="简体中文", backend="api"),
            NewJobRequest(video_path=s1, output_dir="", mode="zh", target_lang="简体中文", backend="api", job_kind="srt"),
            NewJobRequest(video_path=v2, output_dir="", mode="zh", target_lang="简体中文", backend="api"),
        ]
    )
    jid_vid, jid_srt, jid_exp = ids
    for jid, st_name in ((jid_vid, "failed"), (jid_srt, "failed"), (jid_exp, "export_failed")):
        started = rt.store.start_run(jid)
        assert started is not None
        rt.store.finish_run(jid, str(started["run_id"]), status=st_name, error_code="API_ERROR", error_message="refused")

    async def _scenario() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:2233") as client:
            # 1. Invalid mode rejected with HTTP 400.
            r_bad = await client.post(f"/api/jobs/{jid_vid}/retry", json={"mode": "bogus"})
            assert r_bad.status_code == 400

            # 2. Failed SRT job cannot switch to ja_only (HTTP 400 INVALID_MODE), but can switch to bilingual.
            r_srt_ja = await client.post(f"/api/jobs/{jid_srt}/retry", json={"mode": "ja_only"})
            assert r_srt_ja.status_code == 400 and r_srt_ja.json()["code"] == "INVALID_MODE"
            r_srt_bi = await client.post(f"/api/jobs/{jid_srt}/retry", json={"mode": "bilingual"})
            assert r_srt_bi.status_code == 200 and r_srt_bi.json()["mode"] == "bilingual"

            # 3. export_failed job rejects mode switch (HTTP 400 INVALID_MODE), allows empty body same-mode retry.
            r_exp_ja = await client.post(f"/api/jobs/{jid_exp}/retry", json={"mode": "ja_only"})
            assert r_exp_ja.status_code == 400 and r_exp_ja.json()["code"] == "INVALID_MODE"
            r_exp_ok = await client.post(f"/api/jobs/{jid_exp}/retry")
            assert r_exp_ok.status_code == 200 and r_exp_ok.json()["mode"] == "zh"

            # 4. Active .ja.srt output conflict rejects zh -> ja_only switch with HTTP 409 OUTPUT_CONFLICT.
            c_ids, _, _ = rt.store.submit_batch(
                [NewJobRequest(video_path=v1, output_dir="", mode="ja_only", target_lang="简体中文", backend="llamacpp")],
                paused=True,
            )
            r_conf = await client.post(f"/api/jobs/{jid_vid}/retry", json={"mode": "ja_only"})
            assert r_conf.status_code == 409 and r_conf.json()["code"] == "OUTPUT_CONFLICT"
            # Remove conflicting job, then retry failed video as ja_only -> succeeds with `.ja.srt` target!
            rt.store.request_cancel(c_ids[0])
            r_ja = await client.post(f"/api/jobs/{jid_vid}/retry", json={"mode": "ja_only"})
            assert r_ja.status_code == 200
            body = r_ja.json()
            assert body["mode"] == "ja_only"
            assert body["status"] == "queued"
            assert str(body["output_path"]).lower().endswith("sample-retry-a.ja.srt")
            # Switching mode to a new target path upgrades overwrite -> rename to protect existing files.
            assert body["on_exists"] == "rename"

            # 5. P1/P2: Switching mode when `.ja.srt` already exists on disk NEVER overwrites it,
            #    auto-numbered `.1.srt` is cleared cleanly, and dry-run plan matches actual resolved path.
            v_disk = tmp_path / "sample-keep-ja.mp4"
            v_disk.write_bytes(b"vd")
            existing_ja = tmp_path / "sample-keep-ja.ja.srt"
            existing_ja.write_text("1\n00:00:00,000 --> 00:00:01,000\n人工字幕\n", encoding="utf-8")
            existing_zh = tmp_path / "sample-keep-ja.srt"
            existing_zh.write_text("1\n00:00:00,000 --> 00:00:01,000\n已有译文\n", encoding="utf-8")
            d_ids, _, _ = rt.store.submit_batch(
                [
                    NewJobRequest(
                        video_path=v_disk,
                        output_dir="",
                        mode="zh",
                        target_lang="简体中文",
                        backend="api",
                        explicit_output_srt=str(tmp_path / "sample-keep-ja.1.srt"),
                        on_exists="overwrite",
                    )
                ]
            )
            jid_disk = d_ids[0]
            d_started = rt.store.start_run(jid_disk)
            assert d_started is not None
            rt.store.finish_run(jid_disk, str(d_started["run_id"]), status="failed", error_code="API_ERROR")
            _, dry_plan = rt.store.plan_retry(
                jid_disk, backend="llamacpp", target_lang="简体中文", max_workers=4, mode="ja_only"
            )
            assert dry_plan is not None
            assert dry_plan["on_exists"] == "rename"
            assert str(dry_plan["output_path"]).lower().endswith("sample-keep-ja.1.ja.srt")
            r_disk = await client.post(f"/api/jobs/{jid_disk}/retry", json={"mode": "ja_only"})
            assert r_disk.status_code == 200
            assert str(r_disk.json()["output_path"]).lower() == str(dry_plan["output_path"]).lower()
            assert "人工字幕" in existing_ja.read_text(encoding="utf-8")

    try:
        asyncio.run(_scenario())
    finally:
        rt.shutdown()


def test_retry_preserves_queue_order_and_bulk_retry_failed_api(tmp_path: Path) -> None:
    from core.store import JobStore, NewJobRequest

    ws = WorkspacePaths(tmp_path / "retry_order_ws")
    ws.ensure_runtime_dirs()
    app = create_app(paths=ws, start_background_probes=False, start_worker=False)
    rt = app.state.runtime

    vids = []
    for i in range(1, 7):
        p = tmp_path / f"sample-ord-{i}.mp4"
        p.write_bytes(f"v{i}".encode("ascii"))
        vids.append(p)

    # Batch 1..6: 1=done, 2=failed, 3=running, 4=failed, 5=queued, 6=cancelled.
    ids, _, _ = rt.store.submit_batch(
        [NewJobRequest(video_path=p, output_dir="", mode="ja_only", target_lang="简体中文", backend="llamacpp") for p in vids]
    )
    j1, j2, j3, j4, j5, j6 = ids
    for jid, end_st in ((j1, "done"), (j2, "failed"), (j3, "running"), (j4, "failed")):
        st = rt.store.start_run(jid)
        assert st is not None
        if end_st != "running":
            rt.store.finish_run(jid, str(st["run_id"]), status=end_st)
    rt.store.request_cancel(j6)

    async def _scenario() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:2233") as client:
            r_bulk = await client.post("/api/jobs/retry-failed")
            assert r_bulk.status_code == 200
            payload = r_bulk.json()
            assert payload["retried"] == 2
            assert payload["ids"] == [j2, j4]
            assert payload["skipped_count"] == 0

            # Cancelled job j6 must stay cancelled; next claimed jobs follow original order: 2 -> 4 -> 5 (after running 3).
            j6_rec, _, _, _ = rt.store.get_job(j6)
            assert j6_rec is not None and j6_rec["status"] == "cancelled"
            claimed_seq: list[str] = []
            while True:
                nxt = rt.store.claim_next_queued_job()
                if nxt is None:
                    break
                claimed_seq.append(str(nxt["id"]))
            assert claimed_seq == [j2, j4, j5]

    try:
        asyncio.run(_scenario())
    finally:
        rt.shutdown()

    # P2: Legal queue_order <= 0 (produced by pause + move-next) must stay preserved on retry, not move to back.
    ws_zero = WorkspacePaths(tmp_path / "retry_zero_order_ws")
    ws_zero.ensure_runtime_dirs()
    st_z = JobStore(ws_zero.web_db_path)
    try:
        va, vb, vc = (tmp_path / "ord-a.mp4", tmp_path / "ord-b.mp4", tmp_path / "ord-c.mp4")
        for p in (va, vb, vc):
            p.write_bytes(b"v")
        z_ids, _, _ = st_z.submit_batch(
            [NewJobRequest(video_path=p, output_dir="", mode="ja_only", target_lang="简体中文", backend="llamacpp") for p in (va, vb, vc)]
        )
        ja, jb, jc = z_ids
        run_a = st_z.claim_next_queued_job()
        assert run_a is not None and run_a["id"] == ja
        st_z.move_job_next(jc)  # C -> queue_order=1, B -> queue_order=2
        st_z.pause_all()
        paused_a = st_z.finish_run(ja, str(run_a["run_id"]), status="paused")
        assert paused_a is not None and int(paused_a["queue_order"]) <= 0
        st_z.resume_all()
        run_a2 = st_z.claim_next_queued_job()
        assert run_a2 is not None and run_a2["id"] == ja
        st_z.finish_run(ja, str(run_a2["run_id"]), status="failed")
        retried_a = st_z.prepare_retry(ja, backend="llamacpp", target_lang="简体中文", max_workers=4)
        assert retried_a is not None and int(retried_a["queue_order"]) <= 0
        order_after = [str(st_z.claim_next_queued_job()["id"]) for _ in range(3)]  # type: ignore[index]
        assert order_after == [ja, jc, jb]
    finally:
        st_z.close()
