"""Unit tests for headless CLI commands (`run`, `doctor`, `config`, `jobs`, `models`, `storage`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from cli import run_cli
from core.paths import WorkspacePaths
from core.settings import SettingsManager
from core.store import JobStore, NewJobRequest
from llm.vram import plan_llama_vram
from pipeline.runner import PipelineRunner


def test_headless_cli_config_and_doctor_json(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    import io
    import sys

    from core.events import AppEvent
    from pipeline.runner import JobRunResult, PipelineRunner

    ws = WorkspacePaths(tmp_path / "cli_ws")
    rc_set = run_cli(["config", "set", "TARGET_LANG=繁體中文", "--json"], paths=ws)
    assert rc_set == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["settings"]["TARGET_LANG"] == "繁體中文"

    run_cli(["doctor", "--json"], paths=ws)
    doc = json.loads(capsys.readouterr().out)
    assert "ffmpeg" in doc and "cuda" in doc and "models" in doc

    # Verify `run --json` flushes stdout on every streamed JSONL event (no `write() or flush()` short-circuit).
    sample_vid = tmp_path / "sample-flush.mp4"
    sample_vid.write_bytes(b"fake")

    class _TrackingStdout(io.StringIO):
        def __init__(self) -> None:
            super().__init__()
            self.flush_count = 0

        def flush(self) -> None:
            self.flush_count += 1
            super().flush()

    def _fake_exec(self: PipelineRunner, job_id: str, **_kw: Any) -> JobRunResult:
        self.event_bus.publish(AppEvent(kind="log", job_id=job_id, message="progress 1"))
        self.event_bus.publish(AppEvent(kind="job", job_id=job_id, stage="done", percent=100.0))
        return JobRunResult(
            job_id=job_id,
            run_id="r1",
            status="done",
            srt_path=str(tmp_path / "sample-flush.srt"),
            cue_count=1,
            duration_s=0.1,
        )

    tracker = _TrackingStdout()
    monkeypatch.setattr(PipelineRunner, "execute_job", _fake_exec)
    monkeypatch.setattr(sys, "stdout", tracker)
    rc_run = run_cli(["run", str(sample_vid), "--mode", "ja_only", "--json"], paths=ws)
    assert rc_run == 0
    lines = [json.loads(ln) for ln in tracker.getvalue().splitlines() if ln.strip()]
    assert [ev["kind"] for ev in lines] == ["log", "job", "summary"]
    assert tracker.flush_count >= 3


def test_cli_run_holds_workspace_instance_lock_during_execution(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from types import SimpleNamespace

    from core.paths import WorkspaceInstanceLock

    ws = WorkspacePaths(tmp_path / "cli_lock_ws")
    video = tmp_path / "sample-a.mp4"
    video.write_bytes(b"v")
    observed_peers: list[int] = []

    def _fake_execute(self: PipelineRunner, jid: str, **_kw: Any) -> Any:
        observed_peers.append(WorkspaceInstanceLock(ws).active_peer_count())
        return SimpleNamespace(job_id=jid, status="done")

    monkeypatch.setattr(PipelineRunner, "execute_job", _fake_execute)
    rc = run_cli(["run", str(video), "--json"], paths=ws)
    assert rc == 0
    assert observed_peers == [1]
    assert WorkspaceInstanceLock(ws).active_peer_count() == 0

    # When failed_job_ids cannot be read (e.g., locked DB), CLI releases its slot without sweeping tmp/jobs/.
    retained = ws.jobs_tmp_dir / "failed-job" / "audio" / "keep.wav"
    retained.parent.mkdir(parents=True, exist_ok=True)
    retained.write_bytes(b"keep")
    monkeypatch.setattr(JobStore, "failed_job_ids", lambda self: (_ for _ in ()).throw(OSError("db locked")))
    assert run_cli(["run", str(video), "--json"], paths=ws) == 0
    assert retained.is_file()
    assert WorkspaceInstanceLock(ws).active_peer_count() == 0


def test_reexport_retranslate_srt_import_and_cli_on_exists(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from core.errors import AppError
    from pipeline.publisher import publish_job_outputs, reexport_from_generation

    ws = WorkspacePaths(tmp_path / "reuse_ws")
    ws.ensure_runtime_dirs()
    settings = SettingsManager(ws)
    store = JobStore(ws.web_db_path)
    runner = PipelineRunner(ws, settings, store)

    # 1. Publish a `ja_only` generation and verify re-export rules + retranslate skipping ASR.
    video = tmp_path / "sample-a.mp4"
    video.write_bytes(b"fake-mp4")
    ja_pub = publish_job_outputs(
        ws,
        job_id="orig-ja",
        run_id="r1",
        video_path=video,
        target_srt_path=tmp_path / "sample-a.ja.srt",
        mode="ja_only",
        target_lang="简体中文",
        cues=[{"start": 0.5, "end": 2.5, "speaker": "S01", "text": "おはよう。"}],
        translations=None,
        run_log_path=None,
    )
    with pytest.raises(AppError) as ei:
        reexport_from_generation(ja_pub.generation_dir, mode="zh", target_srt_path=tmp_path / "sample-a.srt")
    assert ei.value.code == "NO_TRANSLATION_IN_ARCHIVE"

    # Retranslate skips ASR completely (assert ASR fails if touched!) and produces a new generation.
    monkeypatch.setattr(
        runner.asr_worker,
        "transcribe_chunks",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("ASR must not run for retranslate/srt")),
    )
    monkeypatch.setattr(runner.translator, "translate_cues", lambda cues, *_a, **_kw: [f"译:{c['text']}" for c in cues])

    ids_rt, _, _ = store.submit_batch(
        [
            NewJobRequest(
                video_path=video,
                output_dir="",
                mode="bilingual",
                target_lang="简体中文",
                backend="llamacpp",
                job_kind="retranslate",
                source_generation_dir=str(ja_pub.generation_dir),
            )
        ]
    )
    res_rt = runner.execute_job(ids_rt[0])
    assert res_rt is not None and res_rt.status == "done" and res_rt.cue_count == 1
    out_bi = (tmp_path / "sample-a.srt").read_text(encoding="utf-8")
    assert "おはよう\n译:おはよう" in out_bi
    # Original ja_only generation remains untouched on disk.
    assert (ja_pub.generation_dir / "manifest.json").is_file()

    # Re-export from the new bilingual generation to zh-only in another folder without GPU.
    rec_rt, _, _, _ = store.get_job(ids_rt[0])
    assert rec_rt is not None and rec_rt["archive_available"] is True and rec_rt["archive_has_translation"] is True
    alt_zh = tmp_path / "other" / "sample-a.srt"
    exported_p, cnt = reexport_from_generation(Path(rec_rt["generation_dir"]), mode="zh", target_srt_path=alt_zh)
    assert exported_p == alt_zh.resolve() and cnt == 1
    alt_txt = alt_zh.read_text(encoding="utf-8")
    assert "译:おはよう" in alt_txt and "おはよう\n译:" not in alt_txt

    # 2. Import standalone Japanese SRT -> skips ASR, writes safe `sample-c.zh.srt` without overwriting source.
    src_srt = tmp_path / "sample-c.srt"
    src_srt_raw = "1\n00:00:01,000 --> 00:00:03,000\nただいま。\n"
    src_srt.write_text(src_srt_raw, encoding="utf-8")
    ids_srt, _, _ = store.submit_batch(
        [
            NewJobRequest(
                video_path=src_srt,
                output_dir="",
                mode="zh",
                target_lang="简体中文",
                backend="llamacpp",
                job_kind="srt",
            )
        ]
    )
    res_srt = runner.execute_job(ids_srt[0])
    assert res_srt is not None and res_srt.status == "done" and res_srt.cue_count == 1
    assert Path(res_srt.srt_path).name == "sample-c.zh.srt"
    assert src_srt.read_text(encoding="utf-8") == src_srt_raw
    assert "译:ただいま" in Path(res_srt.srt_path).read_text(encoding="utf-8")
    store.close()

    # 3. CLI `run --on-exists skip` and `--on-exists rename` with SRT input.
    cli_ws = WorkspacePaths(tmp_path / "cli_on_exists_ws")
    monkeypatch.setattr(
        PipelineRunner,
        "execute_job",
        lambda self, jid, **_kw: self.store.finish_run(
            jid,
            self.store.get_job(jid)[0]["run_id"],
            status="done",
            subtitle_cue_count=1,
        )
        and None,
    )
    # `sample-c.zh.srt` already exists -> `--on-exists skip` skips cleanly.
    assert run_cli(["run", str(src_srt), "--mode", "zh", "--on-exists", "skip"], paths=cli_ws) == 0
    # `--on-exists rename` submits with numbered output `sample-c.zh.1.srt`.
    assert run_cli(["run", str(src_srt), "--mode", "zh", "--on-exists", "rename"], paths=cli_ws) == 0
    st_cli = JobStore(cli_ws.web_db_path)
    try:
        jobs_cli, _, _ = st_cli.list_jobs()
        assert len(jobs_cli) == 1
        assert Path(jobs_cli[0]["output_path"]).name == "sample-c.zh.1.srt"
        assert jobs_cli[0]["job_kind"] == "srt"
    finally:
        st_cli.close()


def test_cli_agent_native_run_config_jobs_models_storage(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import bootstrap
    import cli.models as cli_models_mod
    import launcher
    from core.model_updater import AsrModelPairInfo
    from pipeline import publisher as pub_mod
    from pipeline.runner import JobRunResult

    expected_subs = frozenset({"run", "doctor", "config", "jobs", "models", "storage"})
    assert bootstrap.CLI_PASSTHROUGH_SUBCOMMANDS == expected_subs
    assert launcher.CLI_SUBCOMMANDS == expected_subs

    ws = WorkspacePaths(tmp_path / "agent_cli_ws")
    ws.ensure_runtime_dirs()

    # 1. `config schema --json`, `config set`, `config reset`, and JSON error envelopes (including argparse errors).
    assert run_cli(["config", "schema", "--json"], paths=ws) == 0
    schema_out = json.loads(capsys.readouterr().out)
    assert schema_out["ok"] is True
    by_key = {item["key"]: item for item in schema_out["settings"]}
    assert "ASR_SOURCE_LANG" in by_key and "SUBTITLE_STRIP_PUNCTUATION" in by_key
    assert by_key["API_KEY"]["secret"] is True and by_key["API_KEY"]["default"] == ""

    assert run_cli(["config", "set", "ASR_SOURCE_LANG=en", "TARGET_LANG=English", "--json"], paths=ws) == 0
    set_out = json.loads(capsys.readouterr().out)
    assert set_out["settings"]["ASR_SOURCE_LANG"] == "en"
    assert set_out["settings"]["TARGET_LANG"] == "English"

    assert run_cli(["config", "reset", "ASR_SOURCE_LANG", "TARGET_LANG", "--json"], paths=ws) == 0
    rst_out = json.loads(capsys.readouterr().out)
    assert rst_out["settings"]["ASR_SOURCE_LANG"] == ""
    assert rst_out["settings"]["TARGET_LANG"] == "简体中文"
    assert rst_out["reset_keys"] == ["ASR_SOURCE_LANG", "TARGET_LANG"]

    assert run_cli(["config", "set", "UNKNOWN_KEY=1", "--json"], paths=ws) == 2
    err_cfg = json.loads(capsys.readouterr().out)
    assert err_cfg["ok"] is False and err_cfg["code"] == "UNKNOWN_SETTING"

    assert run_cli(["run", "--totally-invalid-flag", "--json"], paths=ws) == 2
    err_arg = json.loads(capsys.readouterr().out)
    assert err_arg["ok"] is False and err_arg["code"] == "INVALID_ARGS"

    # 2. `run`: directory expansion (non-recursive & --recursive), ignores sibling .srt, `--dry-run --json`.
    media_dir = tmp_path / "batch_media"
    sub_dir = media_dir / "nested"
    sub_dir.mkdir(parents=True)
    v1 = media_dir / "sample-a.mp4"
    v2 = sub_dir / "sample-b.mkv"
    sibling_srt = media_dir / "sample-a.srt"
    v1.write_bytes(b"v1")
    v2.write_bytes(b"v2")
    sibling_srt.write_text("1\n00:00:00,500 --> 00:00:01,500\nexisting\n", encoding="utf-8")

    assert run_cli(["run", str(media_dir), "--on-exists", "skip", "--dry-run", "--json"], paths=ws) == 0
    dry_flat = json.loads(capsys.readouterr().out)
    assert dry_flat["ok"] is True and dry_flat["dry_run"] is True
    assert len(dry_flat["items"]) == 1
    assert Path(dry_flat["items"][0]["input_path"]) == v1.resolve()
    assert dry_flat["items"][0]["skipped"] is True

    assert run_cli(["run", str(media_dir), "--recursive", "--on-exists", "skip", "--dry-run", "--json"], paths=ws) == 0
    dry_rec = json.loads(capsys.readouterr().out)
    assert [Path(it["input_path"]).name for it in dry_rec["items"]] == ["sample-a.mp4", "sample-b.mkv"]

    # 3. `run` single-input `--output` + non-mutating per-run overrides (incl. ASR lang/model, glossary file, --set).
    glossary_file = tmp_path / "terms.txt"
    glossary_file.write_text("Alice-爱丽丝\n", encoding="utf-8")
    custom_out = tmp_path / "custom_out" / "sample-a.custom.srt"
    captured_overrides: list[dict[str, Any]] = []
    captured_jobs: list[dict[str, Any]] = []

    def _capture_exec(self: PipelineRunner, job_id: str, **kw: Any) -> JobRunResult:
        claimed = dict(kw.get("claimed_job") or {})
        captured_overrides.append(dict(kw.get("snapshot_overrides") or {}))
        captured_jobs.append(claimed)
        run_id = str(claimed.get("run_id") or "r-ov")
        self.store.finish_run(
            job_id,
            run_id,
            status="done",
            subtitle_cue_count=2,
            duration_s=0.2,
        )
        return JobRunResult(
            job_id=job_id,
            run_id=run_id,
            status="done",
            srt_path=str(custom_out),
            cue_count=2,
            duration_s=0.2,
        )

    monkeypatch.setattr(PipelineRunner, "execute_job", _capture_exec)
    cfg_before = ws.config_file.read_text(encoding="utf-8") if ws.config_file.is_file() else ""
    rc_ov = run_cli(
        [
            "run",
            str(v1),
            "--output",
            str(custom_out),
            "--source-lang",
            "en",
            "--asr-repo",
            "OpenMOSS-Team/MOSS-Transcribe-Diarize-GGUF",
            "--asr-model",
            "MOSS-Transcribe-Diarize-BF16.gguf",
            "--asr-mmproj",
            "mmproj-MOSS-Transcribe-Diarize-BF16.gguf",
            "--asr-prompt",
            "Transcribe English",
            "--hotwords",
            "Alice",
            "--model",
            "Hy-MT3-7B-Q8_0.gguf",
            "--style",
            "自然口语",
            "--glossary-file",
            str(glossary_file),
            "--filter-vocalisations",
            "--strip-punctuation",
            "--set",
            "SUBTITLE_MAX_SOURCE_CHARS=64",
            "--json",
        ],
        paths=ws,
    )
    assert rc_ov == 0
    _ = capsys.readouterr()
    assert len(captured_overrides) == 1
    ov = captured_overrides[0]
    assert ov["ASR_SOURCE_LANG"] == "en"
    assert ov["ASR_MODEL_REPO"] == "OpenMOSS-Team/MOSS-Transcribe-Diarize-GGUF"
    assert ov["ASR_MODEL_FILE"] == "MOSS-Transcribe-Diarize-BF16.gguf"
    assert ov["ASR_MMPROJ_FILE"] == "mmproj-MOSS-Transcribe-Diarize-BF16.gguf"
    assert ov["ASR_PROMPT"] == "Transcribe English"
    assert ov["ASR_HOTWORDS"] == "Alice"
    assert ov["LOCAL_TRANSLATION_MODEL_FILE"] == "Hy-MT3-7B-Q8_0.gguf"
    assert ov["TRANSLATION_STYLE"] == "自然口语"
    assert "Alice-爱丽丝" in ov["TRANSLATION_CUSTOM_GLOSSARY"]
    assert ov["SUBTITLE_FILTER_VOCALISATIONS"] == "1"
    assert ov["SUBTITLE_STRIP_PUNCTUATION"] == "1"
    assert ov["SUBTITLE_MAX_SOURCE_CHARS"] == "64"
    assert Path(captured_jobs[0]["output_path"]) == custom_out.resolve()
    # Config on disk must NOT have been mutated by per-run flags.
    assert (ws.config_file.read_text(encoding="utf-8") if ws.config_file.is_file() else "") == cfg_before

    # 4. `jobs list / show / subtitles / reexport / retranslate` against a real archived job.
    store = JobStore(ws.web_db_path, recover_interrupted=False)
    try:
        ids, _, _ = store.submit_batch(
            [
                NewJobRequest(
                    video_path=v2,
                    output_dir=str(tmp_path),
                    mode="bilingual",
                    target_lang="简体中文",
                    backend="llamacpp",
                )
            ]
        )
        done_jid = ids[0]
        started = store.start_run(done_jid)
        assert started is not None
        pub = pub_mod.publish_job_outputs(
            ws,
            job_id=done_jid,
            run_id=str(started["run_id"]),
            video_path=v2,
            target_srt_path=Path(started["output_path"]),
            mode="bilingual",
            target_lang="简体中文",
            cues=[{"start": 1.0, "end": 3.0, "speaker": "S01", "text": "本当に？"}],
            translations=["真的吗？！"],
            run_log_path=None,
        )
        store.finish_run(
            done_jid,
            str(started["run_id"]),
            status="done",
            subtitle_cue_count=pub.cue_count,
            duration_s=1.2,
            generation_dir=str(pub.generation_dir),
        )
    finally:
        store.close()

    assert run_cli(["jobs", "list", "--status", "done", "--json"], paths=ws) == 0
    jlist = json.loads(capsys.readouterr().out)
    assert jlist["ok"] is True and any(j["job_id"] == done_jid for j in jlist["jobs"])

    assert run_cli(["jobs", "show", done_jid, "--json"], paths=ws) == 0
    jshow = json.loads(capsys.readouterr().out)
    assert jshow["ok"] is True and jshow["job"]["archive_available"] is True

    assert run_cli(["jobs", "subtitles", done_jid, "--json"], paths=ws) == 0
    jsub = json.loads(capsys.readouterr().out)
    assert jsub["schema_version"] == 1
    assert jsub["cue_count"] == 1 and jsub["cues"][0]["ja"] == "本当に？" and jsub["cues"][0]["translation"] == "真的吗？！"

    reexp_target = tmp_path / "reexported_clean.srt"
    assert (
        run_cli(
            [
                "jobs",
                "reexport",
                done_jid,
                "--mode",
                "zh",
                "--strip-punctuation",
                "--output",
                str(reexp_target),
                "--json",
            ],
            paths=ws,
        )
        == 0
    )
    jrex = json.loads(capsys.readouterr().out)
    assert jrex["ok"] is True and jrex["cue_count"] == 1
    reexp_txt = reexp_target.read_text(encoding="utf-8")
    assert "真的吗" in reexp_txt and "？" not in reexp_txt and "！" not in reexp_txt

    assert (
        run_cli(
            ["jobs", "retranslate", done_jid, "--mode", "zh", "--target-lang", "English", "--dry-run", "--json"],
            paths=ws,
        )
        == 0
    )
    jrt_dry = json.loads(capsys.readouterr().out)
    assert jrt_dry["ok"] is True and jrt_dry["dry_run"] is True and jrt_dry["source_job_id"] == done_jid

    captured_overrides.clear()
    captured_jobs.clear()
    assert (
        run_cli(
            [
                "jobs",
                "retranslate",
                done_jid,
                "--mode",
                "zh",
                "--target-lang",
                "English",
                "--style",
                "concise",
                "--json",
            ],
            paths=ws,
        )
        == 0
    )
    _ = capsys.readouterr()
    assert captured_jobs and captured_jobs[0]["job_kind"] == "retranslate"
    assert Path(captured_jobs[0]["source_generation_dir"]) == pub.generation_dir
    assert captured_overrides[0]["TRANSLATION_STYLE"] == "concise"

    # 5. `models status --json` and `models prepare --ja-only --json`.
    assert run_cli(["models", "status", "--json"], paths=ws) == 0
    mstat = json.loads(capsys.readouterr().out)
    assert mstat["ok"] is True and "runtime" in mstat and "asr" in mstat and "local_llm" in mstat

    monkeypatch.setattr(
        cli_models_mod,
        "ensure_llama_runtime",
        lambda p, s, **kw: (kw["on_status"]("runtime ok"), p.runtime_llama_dir)[1],
    )
    monkeypatch.setattr(
        cli_models_mod,
        "ensure_asr_model_pair",
        lambda p, s, **kw: (
            kw["on_status"]("asr ok"),
            AsrModelPairInfo("repo", "m.gguf", "p.gguf", p.models_dir / "m.gguf", p.models_dir / "p.gguf", "a", "b"),
        )[1],
    )
    assert run_cli(["models", "prepare", "--ja-only", "--json"], paths=ws) == 0
    prep_lines = [json.loads(ln) for ln in capsys.readouterr().out.splitlines() if ln.strip()]
    assert [ev["kind"] for ev in prep_lines] == ["log", "log", "summary"]
    assert prep_lines[-1]["ok"] is True and prep_lines[-1]["local_llm"]["prepared"] is False

    # 6. `storage summary --json` & `storage clean` (`--yes` guard + inflight guard + recommended clean).
    stale_tmp = ws.chunks_tmp_dir / "old.tmp"
    stale_tmp.parent.mkdir(parents=True, exist_ok=True)
    stale_tmp.write_bytes(b"T" * 1024)
    assert run_cli(["storage", "summary", "--json"], paths=ws) == 0
    ssum = json.loads(capsys.readouterr().out)
    assert ssum["ok"] is True and ssum["recommended_bytes"] >= 1024

    assert run_cli(["storage", "clean", "--recommended", "--json"], paths=ws) == 2
    err_yes = json.loads(capsys.readouterr().out)
    assert err_yes["ok"] is False and err_yes["code"] == "CONFIRMATION_REQUIRED"

    # Inflight queued job blocks storage clean.
    inflight_store = JobStore(ws.web_db_path, recover_interrupted=False)
    try:
        q_ids, _, _ = inflight_store.submit_batch(
            [
                NewJobRequest(
                    video_path=v1,
                    output_dir=str(tmp_path / "inflight_out"),
                    mode="zh",
                    target_lang="简体中文",
                    backend="llamacpp",
                )
            ]
        )
        q_jid = q_ids[0]
        assert run_cli(["storage", "clean", "--recommended", "--yes", "--json"], paths=ws) == 2
        err_inf = json.loads(capsys.readouterr().out)
        assert err_inf["ok"] is False and err_inf["code"] == "JOBS_INFLIGHT"
        inflight_store.request_cancel(q_jid)
    finally:
        inflight_store.close()

    assert run_cli(["storage", "clean", "--recommended", "--yes", "--json"], paths=ws) == 0
    sclean = json.loads(capsys.readouterr().out)
    assert sclean["ok"] is True and sclean["freed_bytes"] >= 1024
    assert not stale_tmp.exists()


def test_cli_and_pipeline_audit_fixes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import cli.models as cli_models_mod
    import cli.operations as cli_ops_mod
    from core.errors import AppError
    from core.media import AudioStreamInfo, select_preferred_audio_stream
    from core.model_updater import AsrModelPairInfo
    from core.paths import WorkspaceInstanceLock
    from pipeline import publisher as pub_mod

    ws = WorkspacePaths(tmp_path / "audit_cli_ws")
    ws.ensure_runtime_dirs()

    video = tmp_path / "sample-a.mp4"
    video.write_bytes(b"ORIGINAL-MP4-BYTES")
    sibling_srt = tmp_path / "sample-a.srt"
    sibling_srt.write_text("1\n00:00:00,500 --> 00:00:01,500\n无关原有字幕\n", encoding="utf-8")

    # P1-1: `--output` must end with `.srt` and cannot overwrite the source video.
    assert run_cli(["run", str(video), "--output", str(video), "--json"], paths=ws) == 2
    err_mp4 = json.loads(capsys.readouterr().out)
    assert err_mp4["ok"] is False and err_mp4["code"] == "INVALID_ARGS"
    assert video.read_bytes() == b"ORIGINAL-MP4-BYTES"

    assert run_cli(["run", str(video), "--output", str(tmp_path / "out.txt"), "--json"], paths=ws) == 2
    err_txt = json.loads(capsys.readouterr().out)
    assert err_txt["ok"] is False and err_txt["code"] == "INVALID_ARGS"

    # P1-2 & P2-1: `--dry-run --json` masks secrets and `--set TRANSLATION_BACKEND=openai` works without TypeError.
    secret_val = "sk-very-secret-test-key-98765"
    assert (
        run_cli(
            [
                "run",
                str(video),
                "--set",
                f"API_KEY={secret_val}",
                "--set",
                "TRANSLATION_BACKEND=openai",
                "--model",
                "gpt-test-model",
                "--dry-run",
                "--json",
            ],
            paths=ws,
        )
        == 0
    )
    raw_dry = capsys.readouterr().out
    assert secret_val not in raw_dry
    dry_data = json.loads(raw_dry)
    assert dry_data["ok"] is True
    assert dry_data["backend"] == "openai"
    assert dry_data["overrides"]["LLM_MODEL_NAME"] == "gpt-test-model"
    assert dry_data["overrides"]["API_KEY"] == "sk-v...8765"

    # Invalid backend via `--set TRANSLATION_BACKEND=bogus` yields structured JSON exit 2.
    assert run_cli(["run", str(video), "--set", "TRANSLATION_BACKEND=bogus", "--dry-run", "--json"], paths=ws) == 2
    err_bk = json.loads(capsys.readouterr().out)
    assert err_bk["ok"] is False and err_bk["code"] == "INVALID_ARGS"

    # `models prepare --set TRANSLATION_BACKEND=openai` also works without duplicate-kwarg TypeError.
    monkeypatch.setattr(cli_models_mod, "ensure_llama_runtime", lambda p, _s, **_kw: p.runtime_llama_dir)
    monkeypatch.setattr(
        cli_models_mod,
        "ensure_asr_model_pair",
        lambda p, _s, **_kw: AsrModelPairInfo(
            "repo", "m.gguf", "p.gguf", p.models_dir / "m.gguf", p.models_dir / "p.gguf", "a", "b"
        ),
    )
    assert run_cli(["models", "prepare", "--set", "TRANSLATION_BACKEND=openai", "--json"], paths=ws) == 0
    prep_summary = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert prep_summary["ok"] is True and prep_summary["backend"] == "openai"

    # P1-6: Job exported to custom `--output` keeps its custom output path on default `jobs reexport`
    #       and does NOT clobber unrelated `sample-a.srt` next to the video!
    custom_dir = tmp_path / "custom_dest"
    custom_dir.mkdir()
    custom_srt = custom_dir / "my-special.srt"
    store = JobStore(ws.web_db_path, recover_interrupted=False)
    try:
        ids, _, _ = store.submit_batch(
            [
                NewJobRequest(
                    video_path=video,
                    output_dir="",
                    mode="zh",
                    target_lang="简体中文",
                    backend="llamacpp",
                    explicit_output_srt=str(custom_srt),
                )
            ]
        )
        custom_jid = ids[0]
        started = store.start_run(custom_jid)
        assert started is not None
        pub = pub_mod.publish_job_outputs(
            ws,
            job_id=custom_jid,
            run_id=str(started["run_id"]),
            video_path=video,
            target_srt_path=custom_srt,
            mode="zh",
            target_lang="简体中文",
            cues=[{"start": 1.0, "end": 3.0, "speaker": "S01", "text": "Are you ready?"}],
            translations=["准备好了吗？"],
            run_log_path=None,
            metadata={"source_lang": "en"},
            source_lang="en",
        )
        store.finish_run(
            custom_jid,
            str(started["run_id"]),
            status="done",
            subtitle_cue_count=pub.cue_count,
            duration_s=1.0,
            generation_dir=str(pub.generation_dir),
        )
    finally:
        store.close()

    assert run_cli(["jobs", "reexport", custom_jid, "--strip-punctuation", "--json"], paths=ws) == 0
    rex = json.loads(capsys.readouterr().out)
    assert rex["ok"] is True and Path(rex["output_path"]) == custom_srt.resolve()
    assert "准备好了吗" in custom_srt.read_text(encoding="utf-8") and "？" not in custom_srt.read_text(encoding="utf-8")
    assert "无关原有字幕" in sibling_srt.read_text(encoding="utf-8")

    # P1-2 & P2-1 on `jobs retranslate --dry-run --json` as well.
    assert (
        run_cli(
            [
                "jobs",
                "retranslate",
                custom_jid,
                "--set",
                f"API_KEY={secret_val}",
                "--set",
                "TRANSLATION_BACKEND=openai",
                "--dry-run",
                "--json",
            ],
            paths=ws,
        )
        == 0
    )
    rt_dry_raw = capsys.readouterr().out
    assert secret_val not in rt_dry_raw
    rt_dry = json.loads(rt_dry_raw)
    assert rt_dry["ok"] is True and rt_dry["backend"] == "openai"
    assert Path(rt_dry["output_path"]) == custom_srt.resolve()

    # P1-5: CLI `storage clean` holds `exclusive_maintenance` lock for the whole duration of `clean_storage`.
    stale = ws.chunks_tmp_dir / "cleanme.tmp"
    stale.parent.mkdir(parents=True, exist_ok=True)
    stale.write_bytes(b"X" * 512)
    real_clean = cli_ops_mod.clean_storage
    lock_blocked_peer: list[bool] = []

    def _clean_while_probing_lock(*a: Any, **kw: Any) -> dict[str, Any]:
        peer = WorkspaceInstanceLock(ws, gate_timeout_s=1.0)
        try:
            with peer.exclusive_maintenance(timeout_s=0.15):
                lock_blocked_peer.append(False)
        except RuntimeError:
            lock_blocked_peer.append(True)
        return real_clean(*a, **kw)

    monkeypatch.setattr(cli_ops_mod, "clean_storage", _clean_while_probing_lock)
    assert run_cli(["storage", "clean", "--recommended", "--yes", "--json"], paths=ws) == 0
    _ = capsys.readouterr()
    assert lock_blocked_peer == [True]

    # P2-3: Retranslate inherits archive `source_lang="en"` even when global config sets `ASR_SOURCE_LANG=ja`,
    #       while still allowing explicit per-run `snapshot_overrides={"ASR_SOURCE_LANG": "fr"}`.
    settings = SettingsManager(ws)
    settings.save({"ASR_SOURCE_LANG": "ja"})
    seen_source_langs: list[str] = []

    def _spy_translate(self: Any, cues: list[dict[str, Any]], snapshot: Any, **_kw: Any) -> list[str]:
        seen_source_langs.append(snapshot.asr_source_lang)
        return ["ok" for _ in cues]

    store2 = JobStore(ws.web_db_path, recover_interrupted=False)
    try:
        runner = PipelineRunner(ws, settings, store2)
        monkeypatch.setattr(runner.translator, "translate_cues", _spy_translate.__get__(runner.translator))
        rt_ids, _, _ = store2.submit_batch(
            [
                NewJobRequest(
                    video_path=video,
                    output_dir="",
                    mode="zh",
                    target_lang="简体中文",
                    backend="openai",
                    job_kind="retranslate",
                    source_generation_dir=str(pub.generation_dir),
                    explicit_output_srt=str(custom_dir / "rt-inherit.srt"),
                )
            ]
        )
        res_inh = runner.execute_job(rt_ids[0])
        assert res_inh is not None and res_inh.status == "done"

        rt_ids2, _, _ = store2.submit_batch(
            [
                NewJobRequest(
                    video_path=video,
                    output_dir="",
                    mode="zh",
                    target_lang="简体中文",
                    backend="openai",
                    job_kind="retranslate",
                    source_generation_dir=str(pub.generation_dir),
                    explicit_output_srt=str(custom_dir / "rt-override.srt"),
                )
            ]
        )
        res_ovr = runner.execute_job(rt_ids2[0], snapshot_overrides={"ASR_SOURCE_LANG": "fr"})
        assert res_ovr is not None and res_ovr.status == "done"
    finally:
        store2.close()
    assert seen_source_langs == ["en", "fr"]

    # P2-4: ASCII language title keywords require word boundaries so `eng` does NOT match `Full Length`.
    tricky_streams = (
        AudioStreamInfo(stream_index=1, audio_ordinal=0, language="jpn", title="Full Length Audio", is_default=True),
        AudioStreamInfo(stream_index=2, audio_ordinal=1, language="eng", title="Secondary Track", is_default=False),
    )
    picked_en = select_preferred_audio_stream(tricky_streams, preferred_lang="en")
    assert picked_en is not None and picked_en.audio_ordinal == 1

    tricky_und = (
        AudioStreamInfo(stream_index=1, audio_ordinal=0, language="und", title="Full Length", is_default=False),
        AudioStreamInfo(stream_index=2, audio_ordinal=1, language="und", title="English Dub", is_default=False),
    )
    picked_dub = select_preferred_audio_stream(tricky_und, preferred_lang="en")
    assert picked_dub is not None and picked_dub.audio_ordinal == 1

    # R2-1: `config set` / `config reset` serializes on `workspace.gate` and rejects while exclusive maintenance holds it.
    maint = WorkspaceInstanceLock(ws)
    maint.acquire()
    try:
        with maint.exclusive_maintenance(timeout_s=0.5):
            assert run_cli(["config", "set", "TARGET_LANG=English", "--json"], paths=ws) == 2
            busy_err = json.loads(capsys.readouterr().out)
            assert busy_err["ok"] is False and busy_err["code"] == "WORKSPACE_BUSY"
    finally:
        maint.release(sweep_tmp=False)

    # R2-3: Switching `zh` -> `bilingual` on a custom `--output` video job stays on `my-special.srt`
    #       and does NOT clobber an unrelated `sample-a.srt` inside the custom output dir.
    unrelated_in_custom = custom_dir / "sample-a.srt"
    unrelated_in_custom.write_text("1\n00:00:00,500 --> 00:00:01,500\n同目录无关字幕\n", encoding="utf-8")
    assert run_cli(["jobs", "reexport", custom_jid, "--mode", "bilingual", "--json"], paths=ws) == 0
    rex_bi = json.loads(capsys.readouterr().out)
    assert rex_bi["ok"] is True and Path(rex_bi["output_path"]) == custom_srt.resolve()
    assert "同目录无关字幕" in unrelated_in_custom.read_text(encoding="utf-8")

    assert run_cli(["jobs", "retranslate", custom_jid, "--mode", "bilingual", "--dry-run", "--json"], paths=ws) == 0
    rt_bi = json.loads(capsys.readouterr().out)
    assert rt_bi["ok"] is True and Path(rt_bi["output_path"]) == custom_srt.resolve()

    # R2-4: Exporting into `outputs/` (formal archive dir) is blocked by CLI & publisher, preserving SHA-256 manifest.
    archive_srt = pub.generation_dir / custom_srt.name
    assert archive_srt.is_file()
    assert run_cli(["jobs", "reexport", custom_jid, "--output", str(archive_srt), "--json"], paths=ws) == 2
    err_arc = json.loads(capsys.readouterr().out)
    assert err_arc["ok"] is False and err_arc["code"] == "INVALID_OUTPUT_PATH"
    assert run_cli(["run", str(video), "--output-dir", str(ws.outputs_dir), "--dry-run", "--json"], paths=ws) == 2
    err_od = json.loads(capsys.readouterr().out)
    assert err_od["ok"] is False and err_od["code"] == "INVALID_OUTPUT_PATH"
    assert pub_mod.verify_generation_dir(pub.generation_dir) is not None

    # R2-5: Default/legacy Japanese archive (without `source_lang`) does NOT inherit global `ASR_SOURCE_LANG=en`.
    legacy_pub = pub_mod.publish_job_outputs(
        ws,
        job_id="legacy-ja-job",
        run_id="r-ja",
        video_path=video,
        target_srt_path=custom_dir / "legacy-ja.srt",
        mode="zh",
        target_lang="简体中文",
        cues=[{"start": 0.5, "end": 2.0, "speaker": "S01", "text": "ありがとう。"}],
        translations=["谢谢。"],
        run_log_path=None,
    )
    settings.save({"ASR_SOURCE_LANG": "en"})
    seen_source_langs.clear()
    store3 = JobStore(ws.web_db_path, recover_interrupted=False)
    try:
        runner3 = PipelineRunner(ws, settings, store3)
        monkeypatch.setattr(runner3.translator, "translate_cues", _spy_translate.__get__(runner3.translator))
        ja_rt_ids, _, _ = store3.submit_batch(
            [
                NewJobRequest(
                    video_path=video,
                    output_dir="",
                    mode="zh",
                    target_lang="简体中文",
                    backend="openai",
                    job_kind="retranslate",
                    source_generation_dir=str(legacy_pub.generation_dir),
                    explicit_output_srt=str(custom_dir / "legacy-ja-rt.srt"),
                )
            ]
        )
        res_ja_rt = runner3.execute_job(ja_rt_ids[0])
        assert res_ja_rt is not None and res_ja_rt.status == "done"
    finally:
        store3.close()
    assert seen_source_langs == [""]

    # R2-6: Non-UTF-8 `--glossary-file` returns structured JSON exit 2 error instead of UnicodeDecodeError.
    bad_glossary = tmp_path / "gbk_terms.txt"
    bad_glossary.write_bytes("测试-译文\n".encode("gbk"))
    assert run_cli(["run", str(video), "--glossary-file", str(bad_glossary), "--dry-run", "--json"], paths=ws) == 2
    err_gbk = json.loads(capsys.readouterr().out)
    assert err_gbk["ok"] is False and err_gbk["code"] == "GLOSSARY_READ_ERROR"

    # R3-1: Publisher export layer blocks writing into ANY job's archive under `outputs/` (including cross-job reexport).
    other_archive_srt = legacy_pub.generation_dir / "legacy-ja.srt"
    orig_other_bytes = other_archive_srt.read_bytes()
    with pytest.raises(AppError) as exc_cross:
        pub_mod.reexport_from_generation(
            pub.generation_dir,
            mode="zh",
            target_srt_path=other_archive_srt,
        )
    assert exc_cross.value.code == "INVALID_OUTPUT_PATH"
    assert other_archive_srt.read_bytes() == orig_other_bytes

    pub_to_outputs = pub_mod.publish_job_outputs(
        ws,
        job_id="web-bad-dest",
        run_id="r-bad",
        video_path=video,
        target_srt_path=other_archive_srt,
        mode="zh",
        target_lang="简体中文",
        cues=[{"start": 0.5, "end": 1.5, "speaker": "S01", "text": "はい"}],
        translations=["好的"],
        run_log_path=None,
    )
    assert pub_to_outputs.export_error and "内部归档目录" in pub_to_outputs.export_error
    assert other_archive_srt.read_bytes() == orig_other_bytes

    # R3-2: Cross-mode `zh -> ja_only` reexport & `ja_only -> zh` retranslate default to `rename` on new colliding paths.
    unrelated_ja = custom_dir / "sample-a.ja.srt"
    unrelated_ja.write_text("1\n00:00:00,500 --> 00:00:01,500\n既存日文字幕\n", encoding="utf-8")
    assert run_cli(["jobs", "reexport", custom_jid, "--mode", "ja_only", "--json"], paths=ws) == 0
    rex_ja = json.loads(capsys.readouterr().out)
    assert rex_ja["ok"] is True and Path(rex_ja["output_path"]).name == "sample-a.1.ja.srt"
    assert "既存日文字幕" in unrelated_ja.read_text(encoding="utf-8")

    # Also test `ja_only -> zh` retranslate defaulting to `rename` when `sample-a.srt` already exists in custom_dir.
    ja_store = JobStore(ws.web_db_path, recover_interrupted=False)
    try:
        ja_ids, _, _ = ja_store.submit_batch(
            [
                NewJobRequest(
                    video_path=video,
                    output_dir=str(custom_dir),
                    mode="ja_only",
                    target_lang="简体中文",
                    backend="llamacpp",
                )
            ]
        )
        ja_only_jid = ja_ids[0]
        ja_st = ja_store.start_run(ja_only_jid)
        assert ja_st is not None
        ja_pub = pub_mod.publish_job_outputs(
            ws,
            job_id=ja_only_jid,
            run_id=str(ja_st["run_id"]),
            video_path=video,
            target_srt_path=custom_dir / "sample-a.2.ja.srt",
            mode="ja_only",
            target_lang="简体中文",
            cues=[{"start": 0.5, "end": 1.5, "speaker": "S01", "text": "はい"}],
            translations=None,
            run_log_path=None,
        )
        ja_store.finish_run(
            ja_only_jid,
            str(ja_st["run_id"]),
            status="done",
            subtitle_cue_count=1,
            duration_s=0.5,
            generation_dir=str(ja_pub.generation_dir),
        )
    finally:
        ja_store.close()
    assert run_cli(["jobs", "retranslate", ja_only_jid, "--mode", "zh", "--dry-run", "--json"], paths=ws) == 0
    rt_from_ja = json.loads(capsys.readouterr().out)
    assert rt_from_ja["ok"] is True and rt_from_ja["on_exists"] == "rename"
    assert Path(rt_from_ja["output_path"]).name == "sample-a.1.srt"

    # R3-3: CLI `jobs reexport` participates in `workspace.gate` exclusion while exclusive maintenance holds it.
    maint2 = WorkspaceInstanceLock(ws)
    maint2.acquire()
    try:
        with maint2.exclusive_maintenance(timeout_s=0.5):
            assert run_cli(["jobs", "reexport", custom_jid, "--json"], paths=ws) == 2
            rex_busy = json.loads(capsys.readouterr().out)
            assert rex_busy["ok"] is False and rex_busy["code"] == "WORKSPACE_BUSY"
    finally:
        maint2.release(sweep_tmp=False)

    # R4-5: `jobs reexport` AppError (e.g. TARGET_EXISTS / NO_TRANSLATION_IN_ARCHIVE) must NOT be swallowed by `except RuntimeError` as WORKSPACE_BUSY.
    existing_target = tmp_path / "already_exists_reexport.srt"
    existing_target.write_text("1\n00:00:00,000 --> 00:00:01,000\nexisting\n", encoding="utf-8")
    assert (
        run_cli(
            ["jobs", "reexport", custom_jid, "--output", str(existing_target), "--on-exists", "skip", "--json"],
            paths=ws,
        )
        == 2
    )
    rex_exists = json.loads(capsys.readouterr().out)
    assert rex_exists["ok"] is False and rex_exists["code"] == "TARGET_EXISTS"

    assert run_cli(["jobs", "reexport", ja_only_jid, "--mode", "zh", "--json"], paths=ws) == 2
    rex_no_tr = json.loads(capsys.readouterr().out)
    assert rex_no_tr["ok"] is False and rex_no_tr["code"] == "NO_TRANSLATION_IN_ARCHIVE"

    # R4-3 & R4-4: Mixed new/legacy NVIDIA index forwarding + uniform forced-CUDA compatibility rejection.
    import os
    import types

    from asr import worker as worker_mod
    from core.gpu import discovery as gpu_disc
    from core import llama_runtime as rt_mod
    from core.errors import FatalCudaError
    from core.gpu import GpuCoordinator, GpuDeviceInfo
    import app.diagnostics as diag_mod
    import llm.local_server as ls_mod
    from web.runtime import WebRuntime

    gtx_legacy = GpuDeviceInfo(
        index=0, name="NVIDIA GeForce GTX 1080 Ti", total_mb=11264, free_mb=10200, used_mb=1064, compute_cap="6.1"
    )
    rtx_modern = GpuDeviceInfo(
        index=1, name="NVIDIA GeForce RTX 4060 Ti", total_mb=8188, free_mb=7200, used_mb=988, compute_cap="8.9"
    )

    # R4-4: Forced GPU_BACKEND=cuda with only GTX 1080 Ti fails uniformly in VRAM planner, CLI doctor, and Web runtime.
    snap_forced_cuda = SettingsManager(ws).current().with_overrides(GPU_BACKEND="cuda")
    monkeypatch.setattr(gpu_disc, "probe_nvidia_gpus", lambda: [gtx_legacy])
    with pytest.raises(FatalCudaError, match="不支持 CUDA 13"):
        plan_llama_vram(tmp_path / "missing.gguf", snap_forced_cuda)

    ws_r4 = WorkspacePaths(tmp_path / "r4_cuda_check_ws")
    ws_r4.ensure_runtime_dirs()
    r4_settings = SettingsManager(ws_r4)
    r4_settings.save({"GPU_BACKEND": "cuda"})
    monkeypatch.setattr(diag_mod, "find_media_tool", lambda name, _p=None: Path(f"C:/bin/{name}.exe"))
    monkeypatch.setattr(rt_mod, "probe_gpus", lambda _s=None: [gtx_legacy])
    from app.diagnostics import build_doctor_report
    doc_r4 = build_doctor_report(ws_r4, r4_settings)
    assert doc_r4["ok"] is False and doc_r4["cuda"]["ok"] is False
    assert "不支持 CUDA 13" in doc_r4["cuda"]["warning"]

    web_rt = WebRuntime(ws_r4, start_worker=False)
    try:
        req_r4 = web_rt.model_readiness(include_cuda_probe=True)
        assert req_r4["cuda"]["ok"] is False
        assert "不支持 CUDA 13" in req_r4["cuda"]["warning"]
    finally:
        web_rt.shutdown()

    # R4-3: Mixed CUDA0=GTX 1080 Ti + CUDA1=RTX 4060 Ti binds CUDA1 in VRAM planner, llama-server, and ASR worker.
    snap_auto_r4 = SettingsManager(ws).current().with_overrides(GPU_BACKEND="auto")
    monkeypatch.setattr(gpu_disc, "probe_nvidia_gpus", lambda: [gtx_legacy, rtx_modern])
    plan_mixed_nv = plan_llama_vram(tmp_path / "missing.gguf", snap_auto_r4)
    assert plan_mixed_nv.gpu_index == 1

    rt_cuda = ws_r4.runtime_llama_dir
    rt_cuda.mkdir(parents=True, exist_ok=True)
    srv_name = "llama-server.exe" if os.name == "nt" else "llama-server"
    (rt_cuda / srv_name).write_bytes(b"srv")
    for dll in ("ggml.dll", "ggml-base.dll", "ggml-cuda.dll", "llama.dll", "cublas64_13.dll"):
        (rt_cuda / dll).write_bytes(b"cuda")
    (rt_cuda / "install-meta.json").write_text(
        json.dumps({"version": rt_mod.PINNED_LLAMACPP_VERSION, "tag": rt_mod.PINNED_LLAMACPP_ABI_TAG, "backend": "cuda"}),
        encoding="utf-8",
    )
    fake_gguf_r4 = ws_r4.models_dir / "fake-hymt3.gguf"
    fake_gguf_r4.write_bytes(b"GGUF")
    monkeypatch.setattr(ls_mod, "ensure_llama_runtime", lambda *_a, **_kw: rt_cuda)
    monkeypatch.setattr(ls_mod, "resolve_gguf_files", lambda *_a, **_kw: [fake_gguf_r4])
    monkeypatch.setattr(ls_mod, "terminate_process_tree", lambda *_a, **_kw: True)
    seen_cuda_cmds: list[tuple[list[str], dict[str, str]]] = []

    class _FakeCudaProc:
        pid = 51515

        def poll(self) -> int | None:
            return None

        def kill(self) -> None:
            return None

        def wait(self, timeout: float | None = None) -> int:
            return 0

    class _FakeOkHttp:
        def __init__(self, **_kw: Any) -> None:
            pass

        def __enter__(self) -> "_FakeOkHttp":
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

        def get(self, _url: str) -> Any:
            return types.SimpleNamespace(status_code=200)

    monkeypatch.setattr(
        ls_mod.subprocess,
        "Popen",
        lambda cmd, **kw: (seen_cuda_cmds.append((list(cmd), dict(kw.get("env") or {}))) or _FakeCudaProc()),
    )
    monkeypatch.setattr(ls_mod.httpx, "Client", _FakeOkHttp)
    mgr_r4 = ls_mod.LlamaServerManager(ws_r4, GpuCoordinator())
    try:
        mgr_r4.ensure_running(snap_auto_r4)
        cmd_r4, env_r4 = seen_cuda_cmds[-1]
        assert "-dev" in cmd_r4 and cmd_r4[cmd_r4.index("-dev") + 1] == "CUDA1"
        assert env_r4.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID"
    finally:
        mgr_r4.shutdown()

    # ASR worker also forwards gpu_index=1 and CUDA_DEVICE_ORDER=PCI_BUS_ID.
    seen_worker_load: list[tuple[dict[str, Any], dict[str, str]]] = []
    wm_r4 = worker_mod.AsrWorkerManager(ws_r4, GpuCoordinator())
    monkeypatch.setattr(
        worker_mod.subprocess,
        "Popen",
        lambda cmd, **kw: (seen_worker_load.append(({"cmd": list(cmd)}, dict(kw.get("env") or {}))) or _FakeCudaProc()),
    )
    monkeypatch.setattr(
        wm_r4,
        "_send_command",
        lambda _p, payload, **_kw: (seen_worker_load[-1][0].update(payload) or {"ok": True}),
    )
    monkeypatch.setattr(worker_mod, "terminate_process_tree", lambda *_a, **_kw: True)
    try:
        wm_r4._ensure_worker_loaded(
            rt_cuda,
            fake_gguf_r4,
            fake_gguf_r4,
            gpu_index=1,
            cancel_event=None,
        )
        load_payload, load_env = seen_worker_load[-1]
        assert load_payload["gpu_index"] == 1
        assert load_env.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID"
    finally:
        wm_r4.shutdown()


def test_cli_jobs_retry_delete_proxy_test_and_models_api_check_update(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify new Agent-Native CLI commands: jobs retry/delete, config test-proxy, models list-api/check/update."""
    import cli.models as cli_models_mod
    from cli import run_cli
    from core import model_updater as mu_mod
    from core.errors import AppError, JobCancelledError
    from core.paths import WorkspacePaths
    from core.settings import SettingsManager
    from core.store import JobStore, NewJobRequest
    from pipeline import publisher as pub_mod
    from pipeline import runner as runner_mod

    ws = WorkspacePaths(tmp_path / "ws")
    ws.ensure_runtime_dirs()
    settings = SettingsManager(ws)

    # --- 1. `config test-proxy`: validation, read-only probe, --save, failure redaction, flag guard ---
    assert run_cli(["config", "show", "--save", "--json"], paths=ws) == 2
    assert json.loads(capsys.readouterr().out)["code"] == "INVALID_ARGS"

    assert run_cli(["config", "test-proxy", "--json"], paths=ws) == 2
    assert json.loads(capsys.readouterr().out)["code"] == "PROXY_NOT_CONFIGURED"

    assert run_cli(["config", "test-proxy", "--host", "127.0.0.1", "--port", "99999", "--json"], paths=ws) == 2
    assert json.loads(capsys.readouterr().out)["code"] == "INVALID_PROXY"

    class _FakeResp:
        def __init__(self, status_code: int) -> None:
            self.status_code = status_code

    class _FakeClient:
        def __init__(self, outcome: Any) -> None:
            self._outcome = outcome

        def __enter__(self) -> _FakeClient:
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

        def get(self, url: str) -> _FakeResp:
            if isinstance(self._outcome, Exception):
                raise self._outcome
            return _FakeResp(int(self._outcome))

    seen_proxy_overrides: list[str | None] = []

    def _fake_http_client(_snap: Any, timeout_s: float = 12.0, proxy_override: str | None = None) -> _FakeClient:
        seen_proxy_overrides.append(proxy_override)
        return _FakeClient(401)

    import app.network as net_mod

    # P2-02: JAV_SUB_CLI_PROXY env var must NOT hijack the tested proxy or cause wrong port to be saved.
    monkeypatch.setenv("JAV_SUB_CLI_PROXY", "http://127.0.0.1:8001")
    monkeypatch.setattr(net_mod, "build_sync_http_client", _fake_http_client)
    assert (
        run_cli(
            ["config", "test-proxy", "--protocol", "http", "--host", "127.0.0.1", "--port", "7890", "--json"],
            paths=ws,
        )
        == 0
    )
    probe_ok = json.loads(capsys.readouterr().out)
    assert probe_ok["ok"] is True and probe_ok["saved"] is False and probe_ok["proxy"] == "http://127.0.0.1:7890"
    assert seen_proxy_overrides[-1] == "http://127.0.0.1:7890"
    assert settings.reload().raw("PROXY_HOST") == ""

    assert (
        run_cli(
            ["config", "test-proxy", "--protocol", "http", "--host", "127.0.0.1", "--port", "7890", "--save", "--json"],
            paths=ws,
        )
        == 0
    )
    probe_saved = json.loads(capsys.readouterr().out)
    assert probe_saved["ok"] is True and probe_saved["saved"] is True
    assert seen_proxy_overrides[-1] == "http://127.0.0.1:7890"
    assert settings.reload().raw("PROXY_HOST") == "127.0.0.1"
    assert settings.reload().raw("PROXY_PORT") == "7890"
    monkeypatch.delenv("JAV_SUB_CLI_PROXY", raising=False)

    # P2-02b: custom HF_ENDPOINT with credentials must be redacted in `target` output.
    settings.save({"HF_ENDPOINT": "https://hfuser:hfsecret@hf.example.com"})
    assert run_cli(["config", "test-proxy", "--json"], paths=ws) == 0
    probe_hf_redacted = json.loads(capsys.readouterr().out)
    assert "hfsecret" not in probe_hf_redacted["target"] and "hfuser" not in probe_hf_redacted["target"]
    settings.reset(["HF_ENDPOINT"])

    monkeypatch.setattr(
        net_mod,
        "build_sync_http_client",
        lambda _snap, timeout_s=12.0, proxy_override=None: _FakeClient(
            RuntimeError("proxy failed http://alice:supersecret@127.0.0.1:7890")
        ),
    )
    assert run_cli(["config", "test-proxy", "--json"], paths=ws) == 4
    probe_fail = json.loads(capsys.readouterr().out)
    assert probe_fail["ok"] is False and probe_fail["code"] == "PROXY_TEST_FAILED"
    assert "supersecret" not in probe_fail["message"]

    # --- 2. `models list-api`: missing key, invalid base URL, success, fetch failure ---
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert run_cli(["models", "list-api", "--json"], paths=ws) == 2
    assert json.loads(capsys.readouterr().out)["code"] == "API_KEY_MISSING"

    assert run_cli(["models", "list-api", "--base-url", "ftp://bad-host", "--json"], paths=ws) == 2
    assert json.loads(capsys.readouterr().out)["code"] == "INVALID_BASE_URL"

    seen_api_calls: list[tuple[str, str]] = []

    def _fake_fetch_models(snap: Any, *, api_key_override: str = "", base_url_override: str = "") -> list[str]:
        seen_api_calls.append((snap.raw("API_KEY") or api_key_override, base_url_override))
        return ["deepseek-chat", "gpt-5.4"]

    monkeypatch.setattr(net_mod, "fetch_available_models", _fake_fetch_models)
    # P1-03: saved API_KEY for provider A must NOT be sent to a different origin without explicit `--set API_KEY=...`.
    settings.save({"OPENAI_COMPATIBILITY_BASE_URL": "https://provider-a.example.com/v1", "API_KEY": "sk-saved-a"})
    assert (
        run_cli(
            ["models", "list-api", "--base-url", "https://provider-b.example.com/v1", "--json"],
            paths=ws,
        )
        == 2
    )
    cross_err = json.loads(capsys.readouterr().out)
    assert cross_err["ok"] is False and cross_err["code"] == "API_KEY_MISSING"
    assert seen_api_calls == []

    # P1-02: empty or invalid saved base URL must STILL block reusing saved API_KEY for an overridden base URL.
    ws.config_file.write_text(
        json.dumps({"OPENAI_COMPATIBILITY_BASE_URL": "ftp://invalid-url", "API_KEY": "sk-saved-bad"}),
        encoding="utf-8",
    )
    assert (
        run_cli(
            ["models", "list-api", "--base-url", "https://provider-b.example.com/v1", "--json"],
            paths=ws,
        )
        == 2
    )
    assert json.loads(capsys.readouterr().out)["code"] == "API_KEY_MISSING"
    assert seen_api_calls == []
    settings.reload()
    settings.save({"OPENAI_COMPATIBILITY_BASE_URL": "", "API_KEY": "sk-saved-empty"})
    assert (
        run_cli(
            ["models", "list-api", "--base-url", "https://provider-b.example.com/v1", "--json"],
            paths=ws,
        )
        == 2
    )
    assert json.loads(capsys.readouterr().out)["code"] == "API_KEY_MISSING"
    assert seen_api_calls == []

    # With explicit `--set API_KEY=...` cross-origin succeeds and redacts URL credentials in output.
    assert (
        run_cli(
            [
                "models",
                "list-api",
                "--base-url",
                "https://alice:urlsecret@api.example.com/v1",
                "--set",
                "API_KEY=sk-test-token",
                "--json",
            ],
            paths=ws,
        )
        == 0
    )
    api_out = json.loads(capsys.readouterr().out)
    assert api_out["ok"] is True and api_out["count"] == 2 and api_out["models"] == ["deepseek-chat", "gpt-5.4"]
    assert "sk-test-token" not in json.dumps(api_out)
    assert "urlsecret" not in json.dumps(api_out)
    assert "alice" not in json.dumps(api_out)
    assert "***@api.example.com" in api_out["base_url"]
    assert seen_api_calls == [("sk-test-token", "https://alice:urlsecret@api.example.com/v1")]
    settings.reset(["OPENAI_COMPATIBILITY_BASE_URL", "API_KEY"])

    # --- 3. `models check` & `models update`: dry-run, up-to-date, apply, custom/inflight/cancel guards ---
    target_spec = mu_mod.AsrModelTargetSpec(
        repo=mu_mod.DEFAULT_ASR_MODEL_REPO,
        revision="abcdef1234567890",
        model_file=mu_mod.DEFAULT_ASR_MODEL_FILE,
        mmproj_file=mu_mod.DEFAULT_ASR_MMPROJ_FILE,
        model_sha256="1" * 64,
        mmproj_sha256="2" * 64,
        model_bytes=1024,
        mmproj_bytes=512,
        source="hf_latest",
    )
    avail_state = {
        "state": "available",
        "is_custom": False,
        "update_available": True,
        "active_revision": "0000000",
        "active_summary": "当前：本地权重（可更新至 HF abcdef1）",
        "target_revision": target_spec.revision,
        "changed_files": ["model", "mmproj"],
        "download_bytes": 1536,
        "download_size_label": "1.5 KB",
        "message": "发现 HF 新版本 (abcdef1)",
    }
    monkeypatch.setattr(cli_models_mod, "check_asr_model_update", lambda *_a, **_kw: (dict(avail_state), target_spec))

    assert run_cli(["models", "check", "--json"], paths=ws) == 0
    chk = json.loads(capsys.readouterr().out)
    assert chk["ok"] is True and chk["update_available"] is True and chk["target_revision"] == target_spec.revision

    assert run_cli(["models", "update", "--dry-run", "--json"], paths=ws) == 0
    upd_dry = json.loads(capsys.readouterr().out)
    assert upd_dry["ok"] is True and upd_dry["dry_run"] is True and upd_dry["update_available"] is True

    def _fake_apply_update(
        _ws: Any,
        _snap: Any,
        _target: Any,
        *,
        cancel_event: Any = None,
        on_progress: Any = None,
        before_activate: Any = None,
        trial_loader: Any = None,
    ) -> dict[str, Any]:
        if on_progress is not None:
            on_progress(50.0, "下载中 50%")
        if before_activate is not None:
            before_activate()
        return {
            "updated": True,
            "already_up_to_date": False,
            "repo": target_spec.repo,
            "revision": target_spec.revision,
            "model_path": str(tmp_path / "m.gguf"),
            "mmproj_path": str(tmp_path / "p.gguf"),
            "matches_bundled": False,
            "message": "语音识别模型已更新至 abcdef1，下次任务自动生效",
        }

    monkeypatch.setattr(cli_models_mod, "apply_asr_model_update", _fake_apply_update)
    assert run_cli(["models", "update", "--json"], paths=ws) == 0
    upd_lines = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines()]
    assert any(ev.get("kind") == "progress" and ev.get("percent") == 50.0 for ev in upd_lines)
    assert upd_lines[-1]["kind"] == "summary" and upd_lines[-1]["ok"] is True and upd_lines[-1]["updated"] is True

    # Already up-to-date short-circuits cleanly without download.
    uptodate_state = {**avail_state, "state": "up_to_date", "update_available": False, "message": "当前已是推荐版本"}
    monkeypatch.setattr(cli_models_mod, "check_asr_model_update", lambda *_a, **_kw: (dict(uptodate_state), target_spec))
    assert run_cli(["models", "update", "--bundled", "--json"], paths=ws) == 0
    upd_noop = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines()]
    assert upd_noop[-1]["kind"] == "summary" and upd_noop[-1]["already_up_to_date"] is True

    # Custom ASR config is rejected with exit 2.
    monkeypatch.setattr(
        cli_models_mod,
        "check_asr_model_update",
        lambda *_a, **_kw: ({"is_custom": True, "update_available": False, "message": "custom"}, None),
    )
    assert run_cli(["models", "update", "--json"], paths=ws) == 2
    assert json.loads(capsys.readouterr().out)["code"] == "MODEL_CUSTOM_CONFIG"

    # Cancellation returns exit 130.
    monkeypatch.setattr(cli_models_mod, "check_asr_model_update", lambda *_a, **_kw: (dict(avail_state), target_spec))
    monkeypatch.setattr(
        cli_models_mod,
        "apply_asr_model_update",
        lambda *_a, **_kw: (_ for _ in ()).throw(JobCancelledError("cancelled")),
    )
    assert run_cli(["models", "update", "--json"], paths=ws) == 130
    assert json.loads(capsys.readouterr().out)["code"] == "CANCELLED"

    # --- 4. `jobs retry` & `jobs delete`: failed, export_failed, active/done guards, tmp cleanup ---
    video_a = tmp_path / "sample-a.mp4"
    video_a.write_bytes(b"fake-a")
    video_b = tmp_path / "sample-b.mp4"
    video_b.write_bytes(b"fake-b")
    video_c = tmp_path / "sample-c.mp4"
    video_c.write_bytes(b"fake-c")

    store = JobStore(ws.web_db_path, recover_interrupted=False)
    try:
        j_ids, _, _ = store.submit_batch(
            [
                NewJobRequest(video_path=video_a, output_dir="", mode="ja_only", target_lang="简体中文", backend="llamacpp"),
                NewJobRequest(video_path=video_b, output_dir="", mode="ja_only", target_lang="简体中文", backend="llamacpp"),
                NewJobRequest(video_path=video_c, output_dir="", mode="ja_only", target_lang="简体中文", backend="llamacpp"),
            ]
        )
        jid_fail, jid_exp, jid_active = j_ids

        # Mark jid_fail as failed (and create a retained tmp dir to verify cleanup on delete).
        st1 = store.start_run(jid_fail)
        assert st1 is not None
        store.finish_run(jid_fail, str(st1["run_id"]), status="failed", error_code="PIPELINE_ERROR", error_message="boom")
        (ws.jobs_tmp_dir / jid_fail).mkdir(parents=True, exist_ok=True)
        (ws.jobs_tmp_dir / jid_fail / "audio.wav").write_bytes(b"tmp")

        # Mark jid_exp as export_failed with a valid committed generation archive.
        st2 = store.start_run(jid_exp)
        assert st2 is not None
        pub_exp = pub_mod.publish_job_outputs(
            ws,
            job_id=jid_exp,
            run_id=str(st2["run_id"]),
            video_path=video_b,
            target_srt_path=tmp_path / "sample-b.ja.srt",
            mode="ja_only",
            target_lang="简体中文",
            cues=[{"start": 0.5, "end": 1.5, "speaker": "S01", "text": "はい"}],
            translations=None,
            run_log_path=None,
        )
        (tmp_path / "sample-b.ja.srt").unlink(missing_ok=True)
        store.finish_run(
            jid_exp,
            str(st2["run_id"]),
            status="export_failed",
            generation_dir=str(pub_exp.generation_dir),
            error_code="EXPORT_FAILED",
            error_message="disk full",
        )
    finally:
        store.close()

    # Inflight job blocks `models update` with exit 2.
    assert run_cli(["models", "update", "--json"], paths=ws) == 2
    assert json.loads(capsys.readouterr().out)["code"] == "JOBS_INFLIGHT"

    # Active job cannot be retried or deleted.
    assert run_cli(["jobs", "retry", jid_active, "--dry-run", "--json"], paths=ws) == 2
    assert json.loads(capsys.readouterr().out)["code"] == "JOB_ACTIVE"
    assert run_cli(["jobs", "delete", jid_active, "--json"], paths=ws) == 2
    assert json.loads(capsys.readouterr().out)["code"] == "JOB_ACTIVE"

    # Pause jid_active so it remains an active (non-orphaned) job across CLI sessions.
    st_pause = JobStore(ws.web_db_path, recover_interrupted=False)
    try:
        st_pause.pause_all()
    finally:
        st_pause.close()

    # Dry-run on export_failed reports is_export_retry=True without mutating status;
    # attempting to change mode on export_failed fails cleanly with INVALID_MODE.
    assert run_cli(["jobs", "retry", jid_exp, "--mode", "zh", "--dry-run", "--json"], paths=ws) == 2
    assert json.loads(capsys.readouterr().out)["code"] == "INVALID_MODE"
    assert run_cli(["jobs", "retry", jid_exp, "--dry-run", "--json"], paths=ws) == 0
    retry_dry = json.loads(capsys.readouterr().out)
    assert retry_dry["ok"] is True and retry_dry["is_export_retry"] is True and retry_dry["previous_status"] == "export_failed"

    # Real retry on export_failed re-exports directly from committed archive without running ASR/FFmpeg.
    assert run_cli(["jobs", "retry", jid_exp, "--json"], paths=ws) == 0
    retry_exp_lines = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines()]
    assert retry_exp_lines[-1]["kind"] == "summary" and retry_exp_lines[-1]["ok"] is True
    assert (tmp_path / "sample-b.ja.srt").is_file()

    # Completed job cannot be retried (guides user to reexport/retranslate).
    assert run_cli(["jobs", "retry", jid_exp, "--dry-run", "--json"], paths=ws) == 2
    assert json.loads(capsys.readouterr().out)["code"] == "JOB_ALREADY_DONE"

    # Dry-run & real retry on failed job supports `--mode` override (e.g. zh -> ja_only with `.ja.srt` target).
    assert run_cli(["jobs", "retry", jid_fail, "--mode", "ja_only", "--dry-run", "--json"], paths=ws) == 0
    retry_mode_dry = json.loads(capsys.readouterr().out)
    assert retry_mode_dry["ok"] is True and retry_mode_dry["mode"] == "ja_only"
    assert str(retry_mode_dry["output_path"]).lower().endswith(".ja.srt")

    # Real retry on failed job runs cleanly via PipelineRunner and supports overrides.
    def _fake_retry_exec(self: Any, job_id: str, **kw: Any) -> runner_mod.JobRunResult:
        claimed = kw["claimed_job"]
        assert claimed["status"] == "running"
        assert claimed["mode"] == "ja_only"
        self.store.finish_run(job_id, str(claimed["run_id"]), status="done", subtitle_cue_count=1, duration_s=0.2)
        return runner_mod.JobRunResult(
            job_id=job_id,
            run_id=str(claimed["run_id"]),
            status="done",
            srt_path=str(claimed["output_path"]),
            cue_count=1,
            duration_s=0.2,
        )

    monkeypatch.setattr(runner_mod.PipelineRunner, "execute_job", _fake_retry_exec)
    assert run_cli(
        ["jobs", "retry", jid_fail, "--mode", "ja_only", "--set", "SUBTITLE_STRIP_PUNCTUATION=1", "--json"],
        paths=ws,
    ) == 0
    retry_fail_lines = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines()]
    assert retry_fail_lines[-1]["kind"] == "summary" and retry_fail_lines[-1]["ok"] is True

    # `jobs delete`: argument validation, single delete + tmp cleanup, --finished bulk clear.
    assert run_cli(["jobs", "delete", "--json"], paths=ws) == 2
    assert json.loads(capsys.readouterr().out)["code"] == "INVALID_ARGS"
    assert run_cli(["jobs", "delete", jid_fail, "--finished", "--json"], paths=ws) == 2
    assert json.loads(capsys.readouterr().out)["code"] == "INVALID_ARGS"

    assert run_cli(["jobs", "delete", jid_fail, "--json"], paths=ws) == 0
    del_one = json.loads(capsys.readouterr().out)
    assert del_one["ok"] is True and del_one["deleted"] is True and del_one["job_id"] == jid_fail
    assert not (ws.jobs_tmp_dir / jid_fail).exists()

    # Deleting again reports JOB_DELETED.
    assert run_cli(["jobs", "delete", jid_fail, "--json"], paths=ws) == 2
    assert json.loads(capsys.readouterr().out)["code"] == "JOB_DELETED"

    # Bulk clear removes jid_exp (done) while leaving jid_active (paused) untouched.
    assert run_cli(["jobs", "delete", "--finished", "--json"], paths=ws) == 0
    del_fin = json.loads(capsys.readouterr().out)
    assert del_fin["ok"] is True and del_fin["removed"] == [jid_exp] and del_fin["count"] == 1
    assert run_cli(["jobs", "show", jid_active, "--json"], paths=ws) == 0
    assert json.loads(capsys.readouterr().out)["job"]["status"] == "paused"

    # `jobs retry --failed`: mutual-exclusion arg validation, dry-run ordering, and batch execution.
    assert run_cli(["jobs", "retry", "--json"], paths=ws) == 2
    assert json.loads(capsys.readouterr().out)["code"] == "INVALID_ARGS"
    assert run_cli(["jobs", "retry", jid_active, "--failed", "--json"], paths=ws) == 2
    assert json.loads(capsys.readouterr().out)["code"] == "INVALID_ARGS"

    v_f1 = tmp_path / "sample-failed-batch-1.mp4"
    v_f2 = tmp_path / "sample-failed-batch-2.mp4"
    v_can = tmp_path / "sample-cancelled-batch-3.mp4"
    for p in (v_f1, v_f2, v_can):
        p.write_bytes(b"v")
    st_fb = JobStore(ws.web_db_path, recover_interrupted=False, advance_epoch=False)
    try:
        fb_ids, _, _ = st_fb.submit_batch(
            [
                NewJobRequest(video_path=v_f1, output_dir="", mode="zh", target_lang="简体中文", backend="llamacpp"),
                NewJobRequest(video_path=v_f2, output_dir="", mode="zh", target_lang="简体中文", backend="llamacpp"),
                NewJobRequest(video_path=v_can, output_dir="", mode="zh", target_lang="简体中文", backend="llamacpp"),
            ]
        )
        for fid in fb_ids[:2]:
            s = st_fb.start_run(fid)
            assert s is not None
            st_fb.finish_run(fid, str(s["run_id"]), status="failed", error_code="API_ERROR")
        st_fb.request_cancel(fb_ids[2])
    finally:
        st_fb.close()

    assert run_cli(["jobs", "retry", "--failed", "--dry-run", "--json"], paths=ws) == 0
    fb_dry = json.loads(capsys.readouterr().out)
    assert fb_dry["ok"] is True and fb_dry["failed_batch"] is True
    assert [it["job_id"] for it in fb_dry["items"]] == fb_ids[:2]

    ran_order: list[str] = []

    def _fake_failed_batch_exec(self: Any, job_id: str, **kw: Any) -> runner_mod.JobRunResult:
        claimed = kw["claimed_job"]
        ran_order.append(job_id)
        self.store.finish_run(job_id, str(claimed["run_id"]), status="done", subtitle_cue_count=1, duration_s=0.1)
        return runner_mod.JobRunResult(
            job_id=job_id,
            run_id=str(claimed["run_id"]),
            status="done",
            srt_path=str(claimed["output_path"]),
            cue_count=1,
            duration_s=0.1,
        )

    monkeypatch.setattr(runner_mod.PipelineRunner, "execute_job", _fake_failed_batch_exec)
    assert run_cli(["jobs", "retry", "--failed", "--json"], paths=ws) == 0
    fb_lines = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines()]
    assert fb_lines[-1]["kind"] == "summary" and fb_lines[-1]["ok"] is True
    assert ran_order == fb_ids[:2]
    assert run_cli(["jobs", "show", fb_ids[2], "--json"], paths=ws) == 0
    assert json.loads(capsys.readouterr().out)["job"]["status"] == "cancelled"

    # P1/P2: CLI `jobs retry --failed` uses identical candidate selection for dry-run & real run
    # (never silently sweeps a stale `running` row), and cancelling during job #1 preserves unstarted
    # `export_failed` status + archive untouched!
    v_stale = tmp_path / "sample-stale-running.mp4"
    v_lazy1 = tmp_path / "sample-lazy-1.mp4"
    v_lazy2 = tmp_path / "sample-lazy-2.mp4"
    for p in (v_stale, v_lazy1, v_lazy2):
        p.write_bytes(b"v")
    gen_keep = ws.outputs_dir / "keep_export_gen"
    gen_keep.mkdir(parents=True, exist_ok=True)
    st_lz = JobStore(ws.web_db_path, recover_interrupted=False, advance_epoch=False)
    try:
        stale_rec = st_lz.submit_and_start(
            NewJobRequest(video_path=v_stale, output_dir="", mode="zh", target_lang="简体中文", backend="llamacpp")
        )
        lz1_rec = st_lz.submit_and_start(
            NewJobRequest(video_path=v_lazy1, output_dir="", mode="zh", target_lang="简体中文", backend="llamacpp")
        )
        st_lz.finish_run(str(lz1_rec["id"]), str(lz1_rec["run_id"]), status="failed", error_code="API_ERROR")
        lz2_rec = st_lz.submit_and_start(
            NewJobRequest(video_path=v_lazy2, output_dir="", mode="zh", target_lang="简体中文", backend="llamacpp")
        )
        st_lz.finish_run(
            str(lz2_rec["id"]),
            str(lz2_rec["run_id"]),
            status="export_failed",
            generation_dir=str(gen_keep),
            error_code="TARGET_EXISTS",
        )
    finally:
        st_lz.close()

    assert run_cli(["jobs", "retry", "--failed", "--dry-run", "--json"], paths=ws) == 0
    lz_dry = json.loads(capsys.readouterr().out)
    assert [it["job_id"] for it in lz_dry["items"]] == [str(lz1_rec["id"]), str(lz2_rec["id"])]
    assert str(stale_rec["id"]) not in [it["job_id"] for it in lz_dry["items"]]

    lazy_executed: list[str] = []

    def _cancel_first_exec(self: Any, job_id: str, **kw: Any) -> runner_mod.JobRunResult:
        claimed = kw["claimed_job"]
        lazy_executed.append(job_id)
        self.store.finish_run(job_id, str(claimed["run_id"]), status="cancelled", error_code="CANCELLED")
        return runner_mod.JobRunResult(
            job_id=job_id,
            run_id=str(claimed["run_id"]),
            status="cancelled",
            srt_path="",
            cue_count=0,
            duration_s=0.05,
        )

    monkeypatch.setattr(runner_mod.PipelineRunner, "execute_job", _cancel_first_exec)
    assert run_cli(["jobs", "retry", "--failed", "--json"], paths=ws) == 130
    capsys.readouterr()
    assert lazy_executed == [str(lz1_rec["id"])]
    # Unstarted job #2 MUST remain untouched as `export_failed` with its `generation_dir` preserved!
    assert run_cli(["jobs", "show", str(lz2_rec["id"]), "--json"], paths=ws) == 0
    lz2_after = json.loads(capsys.readouterr().out)["job"]
    assert lz2_after["status"] == "export_failed"
    assert lz2_after["generation_dir"] == str(gen_keep)

    # Silence unused import lint if AppError checked via monkeypatch error path.
    monkeypatch.setattr(
        net_mod,
        "fetch_available_models",
        lambda *_a, **_kw: (_ for _ in ()).throw(AppError("MODELS_FETCH_FAILED", "HTTP 502")),
    )
    assert run_cli(["models", "list-api", "--json"], paths=ws) == 4
    assert json.loads(capsys.readouterr().out)["code"] == "MODELS_FETCH_FAILED"

    # Also verify `apply_asr_model_update` checks `before_activate` AFTER `ensure_llama_runtime` and BEFORE trial GPU load & manifest write (P2-01).
    call_order: list[str] = []
    fake_m = tmp_path / "staged-model.gguf"
    fake_p = tmp_path / "staged-mmproj.gguf"
    fake_m.write_bytes(b"m")
    fake_p.write_bytes(b"p")
    monkeypatch.setattr(mu_mod, "inspect_local_asr_pair", lambda *_a, **_kw: None)
    monkeypatch.setattr(mu_mod, "_download_and_stage_pair", lambda *_a, **_kw: (fake_m, fake_p))

    def _fake_ensure_rt(*_a: Any, **_kw: Any) -> Path:
        call_order.append("ensure_runtime")
        return tmp_path / "rt"

    monkeypatch.setattr(mu_mod, "ensure_llama_runtime", _fake_ensure_rt)
    monkeypatch.setattr(
        mu_mod,
        "write_active_asr_manifest",
        lambda *_a, **_kw: call_order.append("manifest"),
    )
    upd_res = mu_mod.apply_asr_model_update(
        ws,
        settings.current(),
        target_spec,
        before_activate=lambda: call_order.append("before_activate"),
        trial_loader=lambda *_a: call_order.append("trial_load"),
    )
    assert upd_res["updated"] is True
    assert call_order == ["ensure_runtime", "before_activate", "trial_load", "before_activate", "manifest"]

    # P2-01 mutex: holding `acquire_model_update_lock` blocks BOTH `models update` AND first-time `ensure_asr_model_pair`.
    monkeypatch.setattr(cli_models_mod, "check_asr_model_update", lambda *_a, **_kw: (dict(avail_state), target_spec))
    with mu_mod.acquire_model_update_lock(ws, timeout_s=0.2):
        assert run_cli(["models", "update", "--json"], paths=ws) == 2
        assert json.loads(capsys.readouterr().out)["code"] == "MODEL_UPDATE_IN_PROGRESS"
        with pytest.raises(AppError) as exc_first_lock:
            mu_mod.ensure_asr_model_pair(ws, settings.current())
        assert exc_first_lock.value.code == "MODEL_UPDATE_IN_PROGRESS"

    # Bundled dry-run missing-local wording says "内置推荐权重", not "HF 最新权重".
    bundled_state, _ = mu_mod.check_asr_model_update(ws, settings.current(), use_bundled=True)
    assert "内置推荐权重" in bundled_state["message"] and "HF 最新权重" not in bundled_state["message"]


def test_long_filename_short_temp_and_export_failed_cli_reexport_rescue(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Issue #32: keep export sibling temp names short for 255-byte NAS limits and allow reexport rescue on export_failed."""
    import os
    from cli import run_cli
    from core import paths as paths_mod
    from core.paths import WorkspacePaths
    from core.store import JobStore, NewJobRequest
    from pipeline import publisher as pub_mod

    # 1. `write_srt_with_policy` uses a short ASCII sibling temp name (never appending suffixes to a 240-byte filename).
    long_stem = "あ" * 80  # 240 UTF-8 bytes; `<stem>.srt` is 244 UTF-8 bytes (legal on Linux/SMB 255-byte NAME_MAX).
    dest_srt = tmp_path / f"{long_stem}.srt"
    created_temp_names: list[str] = []
    real_os_open = os.open

    def _spy_os_open(path: Any, flags: int, mode: int = 0o777) -> int:
        p = Path(path)
        if p.parent == tmp_path and p.name.endswith(".tmp"):
            created_temp_names.append(p.name)
        return real_os_open(path, flags, mode)

    monkeypatch.setattr(os, "open", _spy_os_open)
    actual = pub_mod.write_srt_with_policy(
        b"1\n00:00:00,500 --> 00:00:01,500\nhello\n",
        dest_srt,
        on_exists="overwrite",
    )
    assert actual == dest_srt.resolve()
    assert dest_srt.is_file()
    assert len(created_temp_names) == 1
    assert created_temp_names[0].startswith("javsub_srt_")
    assert not created_temp_names[0].startswith(".")
    assert len(created_temp_names[0].encode("utf-8")) <= 32

    # 2. `write_bytes_atomic` falls back to short `javsub_tmp_` prefix when target name > 200 UTF-8 bytes.
    atomic_target = tmp_path / f"{long_stem}.json"
    seen_prefixes: list[str] = []
    real_mkstemp = paths_mod.tempfile.mkstemp

    def _spy_mkstemp(*a: Any, **kw: Any) -> Any:
        seen_prefixes.append(str(kw.get("prefix", "")))
        return real_mkstemp(*a, **kw)

    monkeypatch.setattr(paths_mod.tempfile, "mkstemp", _spy_mkstemp)
    paths_mod.write_bytes_atomic(atomic_target, b"{}")
    assert atomic_target.read_bytes() == b"{}"
    assert seen_prefixes == ["javsub_tmp_"]

    # 3. CLI `jobs reexport` rescues an `export_failed` job into another directory and marks it `done`.
    ws = WorkspacePaths(tmp_path / "ws_rescue")
    ws.ensure_runtime_dirs()
    vid = tmp_path / "sample-a.mp4"
    vid.write_bytes(b"fake-video")
    rescue_dir = tmp_path / "rescue_out"
    rescue_dir.mkdir()

    store = JobStore(ws.web_db_path, recover_interrupted=False)
    try:
        jids, _, _ = store.submit_batch(
            [NewJobRequest(video_path=vid, output_dir="", mode="zh", target_lang="简体中文", backend="llamacpp")]
        )
        jid = jids[0]
        started = store.start_run(jid)
        assert started is not None
        pub = pub_mod.publish_job_outputs(
            ws,
            job_id=jid,
            run_id=str(started["run_id"]),
            video_path=vid,
            target_srt_path=tmp_path / "sample-a.srt",
            mode="zh",
            target_lang="简体中文",
            cues=[{"start": 0.5, "end": 1.5, "speaker": "S01", "text": "はい"}],
            translations=["好的"],
            run_log_path=None,
        )
        (tmp_path / "sample-a.srt").unlink(missing_ok=True)
        store.finish_run(
            jid,
            str(started["run_id"]),
            status="export_failed",
            generation_dir=str(pub.generation_dir),
            error_code="EXPORT_FAILED",
            error_message="path too long",
        )
    finally:
        store.close()

    assert run_cli(["jobs", "reexport", jid, "--output-dir", str(rescue_dir), "--json"], paths=ws) == 0
    rex = json.loads(capsys.readouterr().out)
    assert rex["ok"] is True and rex["recovered"] is True
    assert Path(rex["output_path"]).parent == rescue_dir.resolve()
    assert Path(rex["output_path"]).is_file()

    assert run_cli(["jobs", "show", jid, "--json"], paths=ws) == 0
    shown = json.loads(capsys.readouterr().out)["job"]
    assert shown["status"] == "done" and shown["archive_available"] is True
    assert Path(shown["output_path"]) == Path(rex["output_path"])

    # 4. P1-01: `export_failed` job created with `on_exists=skip` MUST NOT overwrite existing subtitle on reexport.
    vid_skip = tmp_path / "sample-skip.mp4"
    vid_skip.write_bytes(b"fake-skip")
    existing_srt = tmp_path / "sample-skip.srt"
    existing_srt.write_text("1\n00:00:00,500 --> 00:00:01,500\nORIGINAL_KEEP\n", encoding="utf-8")
    st_skip = JobStore(ws.web_db_path, recover_interrupted=False)
    try:
        s_ids, _, _ = st_skip.submit_batch(
            [
                NewJobRequest(
                    video_path=vid_skip,
                    output_dir="",
                    mode="zh",
                    target_lang="简体中文",
                    backend="llamacpp",
                    on_exists="skip",
                )
            ]
        )
        jid_skip = s_ids[0]
        st_run = st_skip.start_run(jid_skip)
        assert st_run is not None
        pub_skip = pub_mod.publish_job_outputs(
            ws,
            job_id=jid_skip,
            run_id=str(st_run["run_id"]),
            video_path=vid_skip,
            target_srt_path=existing_srt,
            mode="zh",
            target_lang="简体中文",
            cues=[{"start": 0.5, "end": 1.5, "speaker": "S01", "text": "はい"}],
            translations=["新译文"],
            run_log_path=None,
            on_exists="skip",
        )
        assert pub_skip.export_error
        st_skip.finish_run(
            jid_skip,
            str(st_run["run_id"]),
            status="export_failed",
            generation_dir=str(pub_skip.generation_dir),
            error_code="TARGET_EXISTS",
            error_message=pub_skip.export_error,
        )
    finally:
        st_skip.close()

    assert run_cli(["jobs", "reexport", jid_skip, "--json"], paths=ws) == 2
    assert json.loads(capsys.readouterr().out)["code"] == "TARGET_EXISTS"
    assert "ORIGINAL_KEEP" in existing_srt.read_text(encoding="utf-8")

    # Explicit `--on-exists overwrite` IS allowed to overwrite and recover.
    assert run_cli(["jobs", "reexport", jid_skip, "--on-exists", "overwrite", "--json"], paths=ws) == 0
    rex_ow = json.loads(capsys.readouterr().out)
    assert rex_ow["ok"] is True and rex_ow["recovered"] is True
    assert "新译文" in existing_srt.read_text(encoding="utf-8")

    # 5. P1-02: `prepare_retry(..., expected_run_id=..., allow_done=False)` rejects concurrent recovery to `done`.
    st_race = JobStore(ws.web_db_path, recover_interrupted=False)
    try:
        r_ids, _, _ = st_race.submit_batch(
            [NewJobRequest(video_path=vid, output_dir="", mode="zh", target_lang="简体中文", backend="llamacpp")]
        )
        jid_race = r_ids[0]
        r_start = st_race.start_run(jid_race)
        assert r_start is not None
        orig_rid = str(r_start["run_id"])
        st_race.finish_run(
            jid_race,
            orig_rid,
            status="export_failed",
            generation_dir=str(pub.generation_dir),
            error_code="EXPORT_FAILED",
            error_message="temp error",
        )
        recovered = st_race.mark_export_recovered(
            jid_race,
            orig_rid,
            mode="zh",
            output_dir=str(rescue_dir),
            output_srt_path=str(rescue_dir / "raced.srt"),
            subtitle_cue_count=1,
        )
        assert recovered is not None and recovered["status"] == "done"
        with pytest.raises(ValueError, match="已完成"):
            st_race.prepare_retry(
                jid_race,
                backend="llamacpp",
                target_lang="简体中文",
                max_workers=4,
                start_immediately=True,
                expected_run_id=orig_rid,
                allow_done=False,
            )
        after_race, _, _, _ = st_race.get_job(jid_race)
        assert after_race is not None and after_race["status"] == "done" and after_race["generation_dir"] == str(pub.generation_dir)

        # 6. P2-03: `jobs retry --dry-run` honors DB `explicit_output_srt` even when it equaled the original default name.
        srt_in = tmp_path / "sample-p203.ja.srt"
        srt_in.write_text("1\n00:00:00,500 --> 00:00:01,500\nテスト\n", encoding="utf-8")
        default_zh = (tmp_path / "sample-p203.zh.srt").resolve()
        p_ids, _, _ = st_race.submit_batch(
            [
                NewJobRequest(
                    video_path=srt_in,
                    output_dir="",
                    mode="zh",
                    target_lang="简体中文",
                    backend="llamacpp",
                    job_kind="srt",
                    explicit_output_srt=str(default_zh),
                )
            ]
        )
        jid_p203 = p_ids[0]
        p_start = st_race.start_run(jid_p203)
        assert p_start is not None
        st_race.finish_run(jid_p203, str(p_start["run_id"]), status="failed", error_code="PIPELINE_ERROR", error_message="err")
    finally:
        st_race.close()

    assert run_cli(["jobs", "retry", jid_p203, "--target-lang", "English", "--dry-run", "--json"], paths=ws) == 0
    dry_p203 = json.loads(capsys.readouterr().out)
    assert Path(dry_p203["output_path"]) == default_zh

    # 7. CLI `jobs reexport --output` rescuing `export_failed` clears stale original `output_dir`.
    stale_dir = tmp_path / "stale_orig_dir"
    stale_dir.mkdir()
    alt_out_file = tmp_path / "alt_rescue_dir" / "rescued-explicit.srt"
    alt_out_file.parent.mkdir()
    st_out = JobStore(ws.web_db_path, recover_interrupted=False)
    try:
        o_ids, _, _ = st_out.submit_batch(
            [NewJobRequest(video_path=vid, output_dir=str(stale_dir), mode="zh", target_lang="简体中文", backend="llamacpp")]
        )
        jid_out = o_ids[0]
        o_start = st_out.start_run(jid_out)
        assert o_start is not None
        st_out.finish_run(
            jid_out,
            str(o_start["run_id"]),
            status="export_failed",
            generation_dir=str(pub.generation_dir),
            error_code="EXPORT_FAILED",
            error_message="stale dir gone",
        )
    finally:
        st_out.close()

    assert run_cli(["jobs", "reexport", jid_out, "--output", str(alt_out_file), "--json"], paths=ws) == 0
    rex_out = json.loads(capsys.readouterr().out)
    assert rex_out["ok"] is True and rex_out["recovered"] is True and alt_out_file.is_file()
    assert run_cli(["jobs", "show", jid_out, "--json"], paths=ws) == 0
    shown_out = json.loads(capsys.readouterr().out)["job"]
    assert shown_out["status"] == "done" and shown_out["output_dir"] == "" and Path(shown_out["output_path"]) == alt_out_file.resolve()


def test_audit_cli_workspace_busy_protocol_help_and_readonly_epoch(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    from cli.parser import build_parser

    ws = WorkspacePaths(tmp_path / "cli_audit_ws")
    ws.ensure_runtime_dirs()

    # 1. `--protocol` help matches VALID_PROXY_PROTOCOLS (no stale `socks5h`).
    parser = build_parser()
    sub_actions = [a for a in parser._actions if hasattr(a, "choices") and isinstance(a.choices, dict)]
    cfg_parser = sub_actions[0].choices["config"]
    proto_action = next(a for a in cfg_parser._actions if "--protocol" in a.option_strings)
    assert "socks5h" not in str(proto_action.help)
    assert "socks5" in str(proto_action.help)

    # 2. Read-only `jobs list` does not advance SQLite epoch.
    st_init = JobStore(ws.web_db_path)
    epoch_before = st_init.epoch
    st_init.close()
    assert run_cli(["jobs", "list", "--json"], paths=ws) == 0
    _ = capsys.readouterr()
    st_after = JobStore(ws.web_db_path, advance_epoch=False)
    try:
        assert st_after.epoch == epoch_before
    finally:
        st_after.close()

    # 3. `models prepare` and `run` catch workspace lock RuntimeError and emit structured WORKSPACE_BUSY JSON.
    from core.paths import WorkspaceInstanceLock

    monkeypatch.setattr(
        WorkspaceInstanceLock,
        "acquire",
        lambda _self: (_ for _ in ()).throw(RuntimeError("工作区正忙")),
    )
    assert run_cli(["models", "prepare", "--json"], paths=ws) == 2
    err_prep = json.loads(capsys.readouterr().out)
    assert err_prep["ok"] is False and err_prep["code"] == "WORKSPACE_BUSY"

    vid = tmp_path / "sample-busy.mp4"
    vid.write_bytes(b"v")
    assert run_cli(["run", str(vid), "--json"], paths=ws) == 2
    err_run = json.loads(capsys.readouterr().out)
    assert err_run["ok"] is False and err_run["code"] == "WORKSPACE_BUSY"


def test_cli_doctor_status_cancel_scope_and_runtime_only_prepare(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    import app.diagnostics as diag_mod
    import cli.models as cli_models_mod
    from cli.parser import parse_set_pairs
    from core import llama_runtime as rt_mod
    from core.gpu import GpuDeviceInfo
    from core.model_updater import AsrModelPairInfo

    ws = WorkspacePaths(tmp_path / "cli_rt_consistency_ws")
    ws.ensure_runtime_dirs()

    fake_gpu = GpuDeviceInfo(
        index=0,
        name="AMD Radeon RX 7800 XT",
        total_mb=16368,
        used_mb=1568,
        free_mb=14800,
        driver_version="",
        backend="vulkan",
        vendor="amd",
    )
    monkeypatch.setattr(diag_mod, "find_media_tool", lambda name, _ws=None: tmp_path / f"{name}.exe")
    monkeypatch.setattr(
        diag_mod,
        "select_runtime_spec",
        lambda _snap, _ws=None, **_kw: (rt_mod.PINNED_VULKAN_RUNTIME, [fake_gpu]),
    )
    monkeypatch.setattr(
        cli_models_mod,
        "select_runtime_spec",
        lambda _snap, _ws=None, **_kw: (rt_mod.PINNED_VULKAN_RUNTIME, [fake_gpu]),
    )
    monkeypatch.setattr(
        rt_mod,
        "select_runtime_spec",
        lambda _snap, _ws=None, **_kw: (rt_mod.PINNED_VULKAN_RUNTIME, [fake_gpu]),
    )

    # 1. External LLAMACPP_SERVER_PATH does NOT mark managed ASR runtime ready, and
    #    `doctor` respects LLAMACPP_AUTO_DOWNLOAD=0 while keeping exit code semantics (0).
    ext_srv = tmp_path / "external-llama-server.exe"
    ext_srv.write_bytes(b"exe")
    sm = SettingsManager(ws)
    sm.save({"LLAMACPP_AUTO_DOWNLOAD": "0", "LLAMACPP_SERVER_PATH": str(ext_srv)})
    snap = sm.current()
    assert rt_mod.check_llama_runtime_ready(ws, snap, backend="vulkan") == (False, "missing_dir")
    assert rt_mod.check_llama_runtime_ready(ws, snap, backend="vulkan", require_ggml_dlls=False) == (True, None)

    assert run_cli(["doctor"], paths=ws) == 0
    doc_out = capsys.readouterr().out
    assert "未就绪（已关闭自动下载）" in doc_out
    assert "首次使用时自动下载" not in doc_out

    # 2. `models status` prints localized Chinese missing reason in text mode, raw code in JSON.
    monkeypatch.setattr(
        diag_mod,
        "check_llama_runtime_ready",
        lambda _ws, _snap, **_kw: (False, "missing_ggml_dlls"),
    )
    assert run_cli(["models", "status"], paths=ws) == 0
    status_txt = capsys.readouterr().out
    assert "缺少 GGML 推理动态库" in status_txt
    assert "missing_ggml_dlls" not in status_txt

    assert run_cli(["models", "status", "--json"], paths=ws) == 0
    status_json = json.loads(capsys.readouterr().out)
    assert status_json["runtime"]["ready"] is False
    assert status_json["runtime"]["missing_reason"] == "missing_ggml_dlls"

    # 3. `models prepare` checks cancel_event between stages even when subsequent models hit cache.
    sm.save({"LLAMACPP_AUTO_DOWNLOAD": "1", "LLAMACPP_SERVER_PATH": ""})

    def _cancel_during_runtime(p: WorkspacePaths, _s, **kw):
        kw["cancel_event"].set()
        return p.runtime_llama_dir

    asr_called: list[bool] = []
    monkeypatch.setattr(cli_models_mod, "ensure_llama_runtime", _cancel_during_runtime)
    monkeypatch.setattr(
        cli_models_mod,
        "ensure_asr_model_pair",
        lambda p, _s, **_kw: (
            asr_called.append(True),
            AsrModelPairInfo("repo", "m.gguf", "p.gguf", p.models_dir / "m.gguf", p.models_dir / "p.gguf", "a", "b"),
        )[1],
    )
    assert run_cli(["models", "prepare", "--json"], paths=ws) == 130
    cancel_env = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert cancel_env["ok"] is False and cancel_env["code"] == "CANCELLED"
    assert asr_called == []

    # 4. `models prepare` human-readable completion message reflects prepared scope.
    monkeypatch.setattr(cli_models_mod, "ensure_llama_runtime", lambda p, _s, **_kw: p.runtime_llama_dir)
    monkeypatch.setattr(
        cli_models_mod,
        "resolve_gguf_files",
        lambda p, *_a, **_kw: [p.models_dir / "llm.gguf"],
    )
    assert run_cli(["models", "prepare", "--ja-only"], paths=ws) == 0
    ja_out = capsys.readouterr().out
    assert "运行库与语音识别模型已准备就绪。" in ja_out
    assert "本地翻译模型" not in ja_out

    assert run_cli(["models", "prepare"], paths=ws) == 0
    full_out = capsys.readouterr().out
    assert "运行库、语音识别与本地翻译模型已全部准备就绪。" in full_out

    # 5. `models prepare --runtime-only`: mutual exclusion + fresh install avoids double-probe +
    #    already-installed path runs GGML verification once without downloading models.
    assert run_cli(["models", "prepare", "--runtime-only", "--ja-only", "--json"], paths=ws) == 2
    err_ja = json.loads(capsys.readouterr().out)
    assert err_ja["ok"] is False and err_ja["code"] == "INVALID_ARGS"

    assert run_cli(["models", "prepare", "--runtime-only", "--backend", "llamacpp", "--json"], paths=ws) == 2
    err_bk = json.loads(capsys.readouterr().out)
    assert err_bk["ok"] is False and err_bk["code"] == "INVALID_ARGS"

    fake_dev = {
        "name": "Vulkan0",
        "description": "AMD Radeon RX 7800 XT",
        "backend": "vulkan",
        "total_mb": 16368,
        "free_mb": 14800,
    }
    verify_calls: list[tuple[Path, str]] = []
    monkeypatch.setattr(
        cli_models_mod,
        "ensure_asr_model_pair",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("runtime-only must not prepare ASR")),
    )
    monkeypatch.setattr(
        cli_models_mod,
        "resolve_gguf_files",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("runtime-only must not prepare LLM")),
    )
    monkeypatch.setattr(
        cli_models_mod,
        "verify_llama_runtime_devices",
        lambda rdir, _snap, *, backend: (verify_calls.append((rdir, backend)), [fake_dev])[1],
    )

    # Fresh install populates `probe_devices_out` -> no redundant second probe.
    def _fresh_install(p: WorkspacePaths, _s, **kw):
        kw["probe_devices_out"].append(fake_dev)
        return p.runtime_llama_dir

    monkeypatch.setattr(cli_models_mod, "ensure_llama_runtime", _fresh_install)
    assert run_cli(["models", "prepare", "--runtime-only", "--set", "GPU_BACKEND=vulkan", "--json"], paths=ws) == 0
    rt_fresh = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert rt_fresh["ok"] is True and rt_fresh["runtime_only"] is True
    assert rt_fresh["gpu_backend"] == "vulkan"
    assert rt_fresh["devices"][0]["name"] == "Vulkan0"
    assert rt_fresh["asr"]["prepared"] is False and rt_fresh["local_llm"]["prepared"] is False
    assert verify_calls == []

    # Already-installed runtime does not populate `probe_devices_out` -> verifies once and prints devices.
    captured_selected: list[object] = []

    def _existing_rt(p: WorkspacePaths, _s, **kw):
        captured_selected.append(kw.get("selected_runtime"))
        return p.runtime_llama_dir

    monkeypatch.setattr(cli_models_mod, "ensure_llama_runtime", _existing_rt)
    assert run_cli(["models", "prepare", "--runtime-only"], paths=ws) == 0
    rt_txt = capsys.readouterr().out
    assert "本地 Vulkan 推理运行库自检通过" in rt_txt
    assert "AMD Radeon RX 7800 XT" in rt_txt
    assert verify_calls == [(ws.runtime_llama_dir, "vulkan")]
    assert captured_selected and captured_selected[0] == (rt_mod.PINNED_VULKAN_RUNTIME, [fake_gpu])

    # 6. Typo in `--set GPU_BACKEND=...` is rejected; mixed-case values normalize cleanly to lowercase.
    assert run_cli(["models", "prepare", "--runtime-only", "--set", "GPU_BACKEND=vulakn", "--json"], paths=ws) == 2
    err_gpu = json.loads(capsys.readouterr().out)
    assert err_gpu["ok"] is False and err_gpu["code"] == "INVALID_ARGS"
    assert parse_set_pairs(["GPU_BACKEND=Vulkan"]) == {"GPU_BACKEND": "vulkan"}
    assert parse_set_pairs(["GPU_BACKEND=CUDA"]) == {"GPU_BACKEND": "cuda"}
    assert sm.current().with_overrides(**parse_set_pairs(["GPU_BACKEND=Vulkan"])).get("GPU_BACKEND") == "vulkan"
    assert sm.current().with_overrides(**parse_set_pairs(["GPU_BACKEND=CUDA"])).get("GPU_BACKEND") == "cuda"

    # 7. Real `ensure_llama_runtime` honors `selected_runtime` without re-probing hardware.
    hub_probe_calls: list[int] = []
    monkeypatch.setattr(
        rt_mod,
        "select_runtime_spec",
        lambda *_a, **_kw: (hub_probe_calls.append(1), (rt_mod.PINNED_CUDA13_RUNTIME, []))[1],
    )
    monkeypatch.setattr(rt_mod, "_runtime_missing_reason", lambda *_a, **_kw: None)
    monkeypatch.setattr(cli_models_mod, "ensure_llama_runtime", rt_mod.ensure_llama_runtime)
    verify_calls.clear()
    assert run_cli(["models", "prepare", "--runtime-only", "--json"], paths=ws) == 0
    rt_reused = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert rt_reused["ok"] is True and rt_reused["gpu_backend"] == "vulkan"
    assert hub_probe_calls == []
    assert verify_calls == [(ws.runtime_llama_dir, "vulkan")]

    # 8. Ctrl+C followed by a FatalCudaError timeout still exits as CANCELLED (130), not CUDA_FATAL (4).
    from core.errors import FatalCudaError

    def _cancel_then_timeout(_p: WorkspacePaths, _s, **kw):
        kw["cancel_event"].set()
        raise FatalCudaError("本地 Vulkan 推理运行库设备自检超时（>45s）")

    monkeypatch.setattr(cli_models_mod, "ensure_llama_runtime", _cancel_then_timeout)
    assert run_cli(["models", "prepare", "--runtime-only", "--json"], paths=ws) == 130
    cancel_timeout = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert cancel_timeout["ok"] is False and cancel_timeout["code"] == "CANCELLED"
