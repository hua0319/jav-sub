"""Real-FFmpeg integration, safety boundary, CLI, and Web API tests for MKV soft-subtitle muxing."""

from __future__ import annotations

import json
import subprocess
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from cli import run_cli
from core import mux as mux_mod
from core.errors import JobCancelledError
from core.media import find_media_tool
from core.mux import (
    acquire_mux_slot,
    compute_mux_output_mkv_path,
    prepare_mux_tracks_from_generation,
    probe_mux_streams,
    run_mkv_mux,
)
from core.paths import WorkspaceInstanceLock, WorkspacePaths
from core.settings import SettingsManager
from core.storage import build_storage_protection, scan_storage
from core.store import JobStore, NewJobRequest
from pipeline.publisher import publish_job_outputs


def _make_sample_mp4_with_mov_text(mp4_path: Path) -> None:
    ffmpeg = find_media_tool("ffmpeg")
    old_srt = mp4_path.with_name("seed_old.srt")
    old_srt.write_text("1\n00:00:00,000 --> 00:00:00,800\nExisting forced line\n", encoding="utf-8")
    try:
        subprocess.run(
            [
                str(ffmpeg),
                "-hide_banner",
                "-y",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=160x120:d=1",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:duration=1",
                "-i",
                str(old_srt),
                "-map",
                "0:v",
                "-map",
                "1:a",
                "-map",
                "2:0",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-c:s",
                "mov_text",
                "-disposition:s:0",
                "default+forced",
                str(mp4_path),
            ],
            check=True,
            capture_output=True,
        )
    finally:
        old_srt.unlink(missing_ok=True)


def _ffprobe_streams(media_path: Path) -> list[dict[str, Any]]:
    ffprobe = find_media_tool("ffprobe")
    raw = subprocess.check_output(
        [
            str(ffprobe),
            "-v",
            "error",
            "-show_entries",
            "stream=index,codec_type,codec_name:stream_tags=language,title:stream_disposition=default,forced",
            "-of",
            "json",
            str(media_path),
        ],
        text=True,
        encoding="utf-8",
    )
    return list(json.loads(raw).get("streams") or [])


def _seed_done_video_job(
    ws: WorkspacePaths,
    video_path: Path,
    *,
    mode: str = "zh",
    target_lang: str = "简体中文",
    source_lang: str = "ja",
    translations: list[str] | None = None,
) -> str:
    store = JobStore(ws.web_db_path, recover_interrupted=False)
    try:
        ids, _, _ = store.submit_batch(
            [
                NewJobRequest(
                    video_path=video_path,
                    output_dir=str(video_path.parent),
                    mode=mode,
                    target_lang=target_lang,
                    backend="llamacpp",
                )
            ]
        )
        jid = ids[0]
        st = store.start_run(jid)
        assert st is not None
        pub = publish_job_outputs(
            ws,
            job_id=jid,
            run_id=str(st["run_id"]),
            video_path=video_path,
            target_srt_path=video_path.with_suffix(".srt"),
            mode=mode,
            target_lang=target_lang,
            cues=[{"start": 0.1, "end": 0.9, "speaker": "S01", "text": "Hello world!" if source_lang == "en" else "こんにちは！"}],
            translations=translations,
            run_log_path=None,
            source_lang=source_lang,
        )
        store.finish_run(
            jid,
            str(st["run_id"]),
            status="done",
            subtitle_cue_count=1,
            duration_s=1.0,
            generation_dir=str(pub.generation_dir),
        )
        return jid
    finally:
        store.close()


def test_cli_mux_protects_staged_tracks_when_last_window_exits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ws = WorkspacePaths(tmp_path / "mux_exit_ws")
    ws.ensure_runtime_dirs()
    video = tmp_path / "sample-a.mp4"
    _make_sample_mp4_with_mov_text(video)
    jid = _seed_done_video_job(ws, video, translations=["测试译文"])
    args = ["jobs", "mux", jid, "--json"]

    with acquire_mux_slot(ws):
        assert run_cli([*args, "--dry-run"], paths=ws) == 0
        assert json.loads(capsys.readouterr().out)["dry_run"] is True
    assert not list(ws.mux_tmp_dir.glob("*"))

    window = WorkspaceInstanceLock(ws)
    window.acquire()
    original_gate = WorkspaceInstanceLock.gate_lock

    @contextmanager
    def gate_then_exit(lock: WorkspaceInstanceLock, *, timeout_s: float) -> Iterator[None]:
        with original_gate(lock, timeout_s=timeout_s):
            yield
        # Force the exit sweep exactly between staging and the FFmpeg call.
        tracks = list(ws.mux_tmp_dir.glob("*/*.srt"))
        assert tracks
        window.release()
        assert all(track.is_file() for track in tracks)

    monkeypatch.setattr(WorkspaceInstanceLock, "gate_lock", gate_then_exit)
    assert run_cli(args, paths=ws) == 0
    assert not window.slot_file.exists()
    assert Path(json.loads(capsys.readouterr().out)["output_path"]).is_file()
    assert not list(ws.mux_tmp_dir.glob("*"))


def test_real_ffmpeg_mkv_mux_dual_tracks_preserves_forced_flags_and_font_attachments(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ws = WorkspacePaths(tmp_path / "mux_real_ws")
    ws.ensure_runtime_dirs()

    media_dir = tmp_path / "media"
    media_dir.mkdir()
    src_mp4 = media_dir / "sample-a.mp4"
    _make_sample_mp4_with_mov_text(src_mp4)
    orig_bytes = src_mp4.read_bytes()

    jid_en = _seed_done_video_job(
        ws,
        src_mp4,
        mode="zh",
        target_lang="简体中文",
        source_lang="en",
        translations=["你好世界！"],
    )

    # 1. Dry-run validates and leaves zero leftover files or temp stage dirs.
    assert run_cli(["jobs", "mux", jid_en, "--mode", "dual", "--dry-run", "--json"], paths=ws) == 0
    dry = json.loads(capsys.readouterr().out)
    assert dry["ok"] is True and dry["dry_run"] is True
    assert Path(dry["output_path"]).name == "sample-a.sub.mkv"
    assert [t["language"] for t in dry["tracks"]] == ["chi", "eng"]
    assert [t["default"] for t in dry["tracks"]] == [True, False]
    assert not (media_dir / "sample-a.sub.mkv").exists()
    assert not list(ws.mux_tmp_dir.glob("*"))

    # 2. Real CLI `jobs mux --mode dual` muxes lossless video/audio + preserves forced flag on existing mov_text -> subrip.
    assert run_cli(["jobs", "mux", jid_en, "--mode", "dual", "--strip-punctuation", "--json"], paths=ws) == 0
    res = json.loads(capsys.readouterr().out)
    assert res["ok"] is True
    out_mkv = Path(res["output_path"])
    assert out_mkv.is_file() and out_mkv.name == "sample-a.sub.mkv"
    assert res["track_count"] == 2
    assert res["track_labels"] == ["简体中文", "English"]
    assert src_mp4.read_bytes() == orig_bytes
    assert not list(ws.mux_tmp_dir.glob("*"))

    streams = _ffprobe_streams(out_mkv)
    by_type: dict[str, list[dict[str, Any]]] = {}
    for s in streams:
        by_type.setdefault(str(s["codec_type"]), []).append(s)
    assert [s["codec_name"] for s in by_type["video"]] == ["h264"]
    assert [s["codec_name"] for s in by_type["audio"]] == ["aac"]
    subs = by_type["subtitle"]
    assert len(subs) == 3
    # Old mov_text converted to subrip, `default` cleared, `forced` preserved!
    assert subs[0]["codec_name"] == "subrip"
    assert subs[0]["disposition"]["default"] == 0 and subs[0]["disposition"]["forced"] == 1
    # New translated track (default) + new English original track (non-default)
    assert subs[1]["tags"]["language"] == "chi" and subs[1]["tags"]["title"] == "简体中文"
    assert subs[1]["disposition"]["default"] == 1
    assert subs[2]["tags"]["language"] == "eng" and subs[2]["tags"]["title"] == "English"
    assert subs[2]["disposition"]["default"] == 0

    # 3. Running default `rename` again must NOT overwrite `sample-a.sub.mkv`, auto-numbering to `sample-a.sub.1.mkv`.
    first_mkv_bytes = out_mkv.read_bytes()
    assert run_cli(["jobs", "mux", jid_en, "--mode", "bilingual", "--json"], paths=ws) == 0
    res2 = json.loads(capsys.readouterr().out)
    assert res2["ok"] is True
    out_mkv2 = Path(res2["output_path"])
    assert out_mkv2.name == "sample-a.sub.1.mkv"
    assert out_mkv.read_bytes() == first_mkv_bytes

    # 4. MKV with embedded TTF font attachment preserves the attachment stream across remux.
    ffmpeg = find_media_tool("ffmpeg")
    dummy_font = tmp_path / "sample-font.ttf"
    dummy_font.write_bytes(b"FAKEFONT" * 32)
    mkv_with_font = media_dir / "sample-b.mkv"
    subprocess.run(
        [
            str(ffmpeg),
            "-hide_banner",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(out_mkv),
            "-attach",
            str(dummy_font),
            "-metadata:s:t",
            "mimetype=application/x-truetype-font",
            "-map",
            "0",
            "-c",
            "copy",
            str(mkv_with_font),
        ],
        check=True,
        capture_output=True,
    )
    assert probe_mux_streams(mkv_with_font).attachment_indices == (5,)
    jid_font = _seed_done_video_job(
        ws,
        mkv_with_font,
        mode="ja_only",
        source_lang="ja",
        translations=None,
    )
    assert run_cli(["jobs", "mux", jid_font, "--mode", "ja_only", "--json"], paths=ws) == 0
    res_font = json.loads(capsys.readouterr().out)
    assert res_font["ok"] is True
    out_font_mkv = Path(res_font["output_path"])
    assert out_font_mkv.name == "sample-b.sub.mkv"
    font_streams = _ffprobe_streams(out_font_mkv)
    assert any(s["codec_type"] == "attachment" and s["codec_name"] == "ttf" for s in font_streams)


def test_mkv_mux_safety_boundaries_locking_cancel_and_web_api(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from fastapi.testclient import TestClient

    from web.app import create_app

    ws = WorkspacePaths(tmp_path / "mux_safety_ws")
    ws.ensure_runtime_dirs()

    media_dir = tmp_path / "media2"
    media_dir.mkdir()
    src_mp4 = media_dir / "sample-a.mp4"
    _make_sample_mp4_with_mov_text(src_mp4)
    jid = _seed_done_video_job(
        ws,
        src_mp4,
        mode="zh",
        target_lang="简体中文",
        source_lang="ja",
        translations=["测试译文"],
    )

    # 1. Hard path protections: non-.mkv, source video overwrite, internal outputs/, existing skip.
    assert run_cli(["jobs", "mux", jid, "--output", str(media_dir / "bad.mp4"), "--json"], paths=ws) == 2
    assert json.loads(capsys.readouterr().out)["code"] == "INVALID_OUTPUT_PATH"

    src_mkv = media_dir / "already.sub.mkv"
    src_mkv.write_bytes(src_mp4.read_bytes())
    assert compute_mux_output_mkv_path(src_mkv).name == "already.sub.mkv.sub.mkv" or compute_mux_output_mkv_path(src_mkv) != src_mkv

    assert run_cli(["jobs", "mux", jid, "--output", str(ws.outputs_dir / "illegal.mkv"), "--json"], paths=ws) == 2
    assert json.loads(capsys.readouterr().out)["code"] == "INVALID_OUTPUT_PATH"

    existing_mkv = media_dir / "taken.mkv"
    existing_mkv.write_bytes(b"existing")
    assert (
        run_cli(["jobs", "mux", jid, "--output", str(existing_mkv), "--on-exists", "skip", "--json"], paths=ws) == 2
    )
    assert json.loads(capsys.readouterr().out)["code"] == "TARGET_EXISTS"

    # 2. Insufficient disk space is rejected upfront.
    from types import SimpleNamespace

    monkeypatch.setattr(mux_mod.shutil, "disk_usage", lambda _p: SimpleNamespace(total=10**10, used=10**10 - 1024, free=1024))
    assert run_cli(["jobs", "mux", jid, "--json"], paths=ws) == 2
    assert json.loads(capsys.readouterr().out)["code"] == "INSUFFICIENT_DISK_SPACE"
    monkeypatch.undo()

    # 3. Atomic non-overwriting commit (P0): `rename` & `skip` never call `os.replace` and survive FileExistsError races.
    replace_called: list[bool] = []
    monkeypatch.setattr(mux_mod, "replace_atomically", lambda *_a, **_kw: replace_called.append(True))
    target_fb = media_dir / "fallback.sub.mkv"
    target_fb.write_bytes(b"KEEP-EXISTING")
    assert run_cli(["jobs", "mux", jid, "--output", str(target_fb), "--on-exists", "rename", "--json"], paths=ws) == 0
    fb_res = json.loads(capsys.readouterr().out)
    assert Path(fb_res["output_path"]).name == "fallback.sub.1.mkv"
    assert target_fb.read_bytes() == b"KEEP-EXISTING"
    assert not replace_called

    # Simulate a TOCTOU race where target appears right as `_move_no_overwrite` runs.
    race_tmp = media_dir / "race_src.tmp.mkv"
    race_tmp.write_bytes(b"NEW-DATA")
    race_dest = media_dir / "race_target.sub.mkv"
    orig_move = mux_mod._move_no_overwrite
    race_injected = [False]

    def _racy_move(src: Path, dst: Path) -> None:
        if not race_injected[0] and dst == race_dest:
            race_injected[0] = True
            dst.write_bytes(b"CONCURRENT-WINNER")
        orig_move(src, dst)

    monkeypatch.setattr(mux_mod, "_move_no_overwrite", _racy_move)
    committed_race = mux_mod._commit_mux_file(race_tmp, race_dest, source_video=src_mp4, on_exists="rename")
    assert committed_race.name == "race_target.sub.1.mkv"
    assert race_dest.read_bytes() == b"CONCURRENT-WINNER"
    assert committed_race.read_bytes() == b"NEW-DATA"
    assert not replace_called
    monkeypatch.setattr(mux_mod, "_move_no_overwrite", orig_move)
    monkeypatch.undo()

    # 3b. CLI OSError (e.g. permission denied) returns structured JSON `EXPORT_FAILED` (P2).
    import cli.jobs as cli_jobs_mod

    monkeypatch.setattr(cli_jobs_mod, "run_mkv_mux", lambda *_a, **_kw: (_ for _ in ()).throw(PermissionError("access denied")))
    assert run_cli(["jobs", "mux", jid, "--json"], paths=ws) == 4
    err_os = json.loads(capsys.readouterr().out)
    assert err_os["ok"] is False and err_os["code"] == "EXPORT_FAILED"
    monkeypatch.undo()

    # 4. Cross-process single-slot `mux.lock` blocks CLI & storage temp cleanup while held.
    stale_stage = ws.mux_tmp_dir / "active_stage"
    stale_stage.mkdir(parents=True, exist_ok=True)
    (stale_stage / "track.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\nx\n", encoding="utf-8")
    snap = SettingsManager(ws).current()
    with acquire_mux_slot(ws, timeout_s=0.2):
        assert run_cli(["jobs", "mux", jid, "--json"], paths=ws) == 2
        assert json.loads(capsys.readouterr().out)["code"] == "MUX_BUSY"

        prot = build_storage_protection(ws, snap)
        summary_busy = scan_storage(ws, snap, prot)
        temp_cat_busy = next(c for c in summary_busy["categories"] if c["id"] == "temp_and_uv")
        assert temp_cat_busy["files"] == 0

    summary_idle = scan_storage(ws, snap, build_storage_protection(ws, snap))
    temp_cat_idle = next(c for c in summary_idle["categories"] if c["id"] == "temp_and_uv")
    assert temp_cat_idle["files"] >= 1

    # 5. In-flight FFmpeg cancellation terminates real subprocess and cleans up temp MKV & stage dir.
    store = JobStore(ws.web_db_path, recover_interrupted=False)
    try:
        job_rec, _, _, _ = store.get_job(jid)
        assert job_rec is not None
        gen_dir = Path(str(job_rec["generation_dir"]))
    finally:
        store.close()
    prep_cancel = prepare_mux_tracks_from_generation(ws, gen_dir, mode="zh")
    ev = threading.Event()
    spawned_procs: list[subprocess.Popen[Any]] = []
    orig_popen = mux_mod.subprocess.Popen

    def _cancel_inflight_popen(*args: Any, **kwargs: Any) -> subprocess.Popen[Any]:
        p = orig_popen(*args, **kwargs)
        cmd0 = str(args[0][0]).lower() if args and isinstance(args[0], (list, tuple)) and args[0] else ""
        if "ffmpeg" in cmd0 and "ffprobe" not in cmd0:
            spawned_procs.append(p)
            ev.set()
        return p

    monkeypatch.setattr(mux_mod.subprocess, "Popen", _cancel_inflight_popen)
    try:
        with pytest.raises(JobCancelledError):
            run_mkv_mux(src_mp4, prep_cancel, media_dir / "cancelled.sub.mkv", paths=ws, cancel_event=ev)
    finally:
        monkeypatch.setattr(mux_mod.subprocess, "Popen", orig_popen)
    assert spawned_procs and spawned_procs[0].poll() is not None
    assert not prep_cancel.stage_dir.exists()
    assert not list(media_dir.glob("javsub_mux_*.tmp.mkv"))

    # 6. SRT-only job is rejected with MUX_UNSUPPORTED_SOURCE.
    srt_file = media_dir / "input.srt"
    srt_file.write_text("1\n00:00:00,000 --> 00:00:01,000\nこんにちは\n", encoding="utf-8")
    store_srt = JobStore(ws.web_db_path, recover_interrupted=False)
    try:
        sids, _, _ = store_srt.submit_batch(
            [NewJobRequest(video_path=srt_file, output_dir=str(media_dir), mode="zh", target_lang="简体中文", backend="llamacpp")]
        )
        srt_jid = sids[0]
        sst = store_srt.start_run(srt_jid)
        assert sst is not None
        spub = publish_job_outputs(
            ws,
            job_id=srt_jid,
            run_id=str(sst["run_id"]),
            video_path=srt_file,
            target_srt_path=media_dir / "input.zh.srt",
            mode="zh",
            target_lang="简体中文",
            cues=[{"start": 0.1, "end": 0.9, "speaker": "", "text": "こんにちは"}],
            translations=["你好"],
            run_log_path=None,
        )
        store_srt.finish_run(srt_jid, str(sst["run_id"]), status="done", subtitle_cue_count=1, duration_s=0.1, generation_dir=str(spub.generation_dir))
    finally:
        store_srt.close()
    assert run_cli(["jobs", "mux", srt_jid, "--json"], paths=ws) == 2
    assert json.loads(capsys.readouterr().out)["code"] == "MUX_UNSUPPORTED_SOURCE"

    # 7. Web API async mux (`POST /api/jobs/{id}/mux`, `GET /api/mux/status`, `MUX_BUSY`, SRT rejection).
    app = create_app(paths=ws, start_background_probes=False)
    with TestClient(app, base_url="http://127.0.0.1:2233") as client:
        r_srt = client.post(f"/api/jobs/{srt_jid}/mux", json={"mode": "zh", "output_dir": ""})
        assert r_srt.status_code == 400 and r_srt.json()["code"] == "MUX_UNSUPPORTED_SOURCE"

        with acquire_mux_slot(ws, timeout_s=0.2):
            r_busy = client.post(f"/api/jobs/{jid}/mux", json={"mode": "dual", "output_dir": ""})
            assert r_busy.status_code == 409 and r_busy.json()["code"] == "MUX_BUSY"

        r_start = client.post(f"/api/jobs/{jid}/mux", json={"mode": "dual", "output_dir": ""})
        assert r_start.status_code == 200
        assert r_start.json()["state"] in ("running", "done")

        deadline = time.monotonic() + 15.0
        final_st: dict[str, Any] = {}
        while time.monotonic() < deadline:
            final_st = client.get("/api/mux/status").json()
            if final_st.get("state") in ("done", "error", "cancelled"):
                break
            time.sleep(0.1)
        assert final_st.get("state") == "done", final_st
        assert Path(final_st["output_path"]).is_file()
        assert final_st["track_labels"] == ["简体中文", "日本語"]

        # 8. P1: Atomic slot reservation rejects concurrent dual start requests AND cancel checks job_id.
        rt_web = app.state.runtime
        entered = threading.Event()
        release_worker = threading.Event()
        orig_run = rt_web.mux_ctrl._run_worker

        def _slow_worker(*args: Any, **kwargs: Any) -> None:
            entered.set()
            release_worker.wait(timeout=5.0)
            orig_run(*args, **kwargs)

        monkeypatch.setattr(rt_web.mux_ctrl, "_run_worker", _slow_worker)
        try:
            r1 = client.post(f"/api/jobs/{jid}/mux", json={"mode": "zh", "output_dir": ""})
            assert r1.status_code == 200 and r1.json()["state"] == "running"
            # Even before worker finishes (or starts), a second concurrent request MUST fail with 409 MUX_BUSY.
            r2 = client.post(f"/api/jobs/{jid}/mux", json={"mode": "zh", "output_dir": ""})
            assert r2.status_code == 409 and r2.json()["code"] == "MUX_BUSY"

            # Cancel with a mismatched job_id MUST be rejected with 409 MUX_JOB_MISMATCH.
            r_bad_cancel = client.post("/api/mux/cancel", json={"job_id": "other-job-id"})
            assert r_bad_cancel.status_code == 409 and r_bad_cancel.json()["code"] == "MUX_JOB_MISMATCH"

            # Cancel with matching job_id succeeds and cleans up.
            r_ok_cancel = client.post("/api/mux/cancel", json={"job_id": jid})
            assert r_ok_cancel.status_code == 200
        finally:
            release_worker.set()
            monkeypatch.setattr(rt_web.mux_ctrl, "_run_worker", orig_run)
            deadline2 = time.monotonic() + 10.0
            while time.monotonic() < deadline2 and rt_web.is_mux_running():
                time.sleep(0.05)
