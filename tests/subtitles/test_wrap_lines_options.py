"""Unit & integration tests for SubtitleOptions and Issue #52 (SUBTITLE_WRAP_LINES)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from cli import run_cli
from core.archive import render_srt_from_generation
from core.mux import prepare_mux_tracks_from_generation
from core.paths import WorkspacePaths
from core.settings import SettingsManager
from core.store import JobStore, NewJobRequest
from pipeline.publisher import publish_job_outputs, reexport_from_generation
from subtitles.ja_style import format_ja_cue
from subtitles.options import SubtitleOptions
from subtitles.srt import build_srt_and_bilingual_records
from subtitles.zh_style import format_target_cue


def _make_ws(root: Path) -> WorkspacePaths:
    ws = WorkspacePaths(root=root)
    ws.ensure_runtime_dirs()
    return ws


def test_format_cues_wrap_lines_toggle_across_languages_and_dialogue() -> None:
    zh_long = "今天下午我们打算一起去海边散步顺便看看日落风景"
    ja_long = "今日の午後はみんなで海辺を散歩して夕日を見に行こうと思います"
    en_two_line = "We are going to walk along the beach\nand watch the sunset together."

    # Chinese: default wraps to 2 lines; wrap_lines=False stays single line
    assert "\n" in format_target_cue(zh_long, target_lang="简体中文", wrap_lines=True)
    zh_single = format_target_cue(zh_long, target_lang="简体中文", wrap_lines=False)
    assert "\n" not in zh_single
    assert "今天下午" in zh_single and "日落风景" in zh_single

    # Japanese: default wraps to 2 lines; wrap_lines=False stays single line
    assert "\n" in format_ja_cue(ja_long, wrap_lines=True)
    ja_single = format_ja_cue(ja_long, wrap_lines=False)
    assert "\n" not in ja_single
    assert "今日の午後" in ja_single and "思います" in ja_single

    # Non-Chinese target (English): default keeps 2-line input; wrap_lines=False flattens to 1 line
    assert "\n" in format_target_cue(en_two_line, target_lang="English", wrap_lines=True)
    en_single = format_target_cue(en_two_line, target_lang="English", wrap_lines=False)
    assert "\n" not in en_single
    assert en_single == "We are going to walk along the beach and watch the sunset together."

    # Multi-speaker dialogue lines MUST remain 2 lines even when wrap_lines=False!
    zh_dlg = "- 你真的确定要去吗\n- 当然了快走吧"
    ja_dlg = "- 本当に行くつもりなの？\n- もちろん、早く行こう"
    en_dlg = "- Are you really sure?\n- Yes, let's go."
    assert format_target_cue(zh_dlg, target_lang="简体中文", wrap_lines=False).count("\n") == 1
    assert format_ja_cue(ja_dlg, wrap_lines=False).count("\n") == 1
    assert format_target_cue(en_dlg, target_lang="English", wrap_lines=False).count("\n") == 1


def test_bilingual_srt_and_archive_preserve_source_when_wrap_lines_disabled(tmp_path: Path) -> None:
    ws = _make_ws(tmp_path / "ws")
    video = tmp_path / "sample-a.mp4"
    video.write_bytes(b"fake-video")
    target_srt = tmp_path / "sample-a.srt"

    cues = [
        {
            "start": 1.0,
            "end": 5.0,
            "speaker": "S01",
            "text": "今日の午後はみんなで海辺を散歩して夕日を見に行こうと思います。",
        }
    ]
    translations = ["今天下午我们打算一起去海边散步顺便看看日落风景。"]

    # Bilingual mode with wrap_lines=False: exactly 2 lines (1 JA + 1 ZH), no intra-language wrapping
    srt_nowrap, records = build_srt_and_bilingual_records(
        cues,
        translations,
        mode="bilingual",
        target_lang="简体中文",
        options=SubtitleOptions(strip_punctuation=False, wrap_lines=False),
    )
    body_lines = [ln for ln in srt_nowrap.strip().splitlines()][2:]
    assert len(body_lines) == 2
    assert "今日の午後" in body_lines[0]
    assert "今天下午" in body_lines[1]
    # Archive records keep raw untouched text
    assert records[0]["ja"] == cues[0]["text"]
    assert records[0]["translation"] == translations[0]

    # Publish with wrap_lines=False, then re-export and mux with wrap_lines=True/False dynamically
    pub = publish_job_outputs(
        ws,
        job_id="job-wrap-1",
        run_id="run-1",
        video_path=video,
        target_srt_path=target_srt,
        mode="zh",
        target_lang="简体中文",
        cues=cues,
        translations=translations,
        run_log_path=None,
        options=SubtitleOptions(wrap_lines=False),
    )
    assert pub.export_error == ""
    exported_lines = target_srt.read_text(encoding="utf-8").strip().splitlines()[2:]
    assert len(exported_lines) == 1

    # Dynamic re-export with wrap_lines=True produces wrapped 2 lines from the same archive
    reexp_wrapped = tmp_path / "sample-a.wrapped.srt"
    reexport_from_generation(
        pub.generation_dir,
        mode="zh",
        target_srt_path=reexp_wrapped,
        target_lang="简体中文",
        options=SubtitleOptions(wrap_lines=True),
    )
    assert len(reexp_wrapped.read_text(encoding="utf-8").strip().splitlines()[2:]) == 2

    # Archive render & MKV track preparation honor SubtitleOptions(wrap_lines=False)
    rendered_ja, _, _, _ = render_srt_from_generation(
        pub.generation_dir,
        mode="ja_only",
        options=SubtitleOptions(wrap_lines=False),
    )
    assert len(rendered_ja.strip().splitlines()[2:]) == 1

    prepared = prepare_mux_tracks_from_generation(
        ws,
        pub.generation_dir,
        mode="dual",
        target_lang="简体中文",
        options=SubtitleOptions(wrap_lines=False),
    )
    try:
        assert len(prepared.tracks) == 2
        for trk in prepared.tracks:
            assert len(trk.path.read_text(encoding="utf-8").strip().splitlines()[2:]) == 1
    finally:
        import shutil

        shutil.rmtree(prepared.stage_dir, ignore_errors=True)


def test_cli_wrap_lines_flags_across_run_reexport_and_mux(
    tmp_path: Path,
    capsys: Any,
) -> None:
    ws = _make_ws(tmp_path / "ws")
    video = tmp_path / "sample-b.mp4"
    video.write_bytes(b"fake-video-bytes")
    out_srt = tmp_path / "sample-b.srt"

    # 1. `run --no-wrap-lines --dry-run --json` puts SUBTITLE_WRAP_LINES="0" in overrides
    rc = run_cli(["run", str(video), "--no-wrap-lines", "--dry-run", "--json"], paths=ws)
    assert rc == 0
    run_plan = json.loads(capsys.readouterr().out)
    assert run_plan["overrides"]["SUBTITLE_WRAP_LINES"] == "0"

    # 2. Seed finished job with long cue archive and verify `jobs reexport --no-wrap-lines` & `jobs mux --no-wrap-lines --dry-run`
    settings = SettingsManager(ws)
    assert settings.current().wrap_lines is True
    store = JobStore(ws.web_db_path, recover_interrupted=False, advance_epoch=False)
    try:
        job = store.submit_and_start(
            NewJobRequest(
                video_path=str(video),
                mode="zh",
                output_dir="",
                backend="llamacpp",
                target_lang="简体中文",
                max_workers=4,
            )
        )
        pub = publish_job_outputs(
            ws,
            job_id=job["job_id"],
            run_id=job["run_id"],
            video_path=video,
            target_srt_path=out_srt,
            mode="zh",
            target_lang="简体中文",
            cues=[{"start": 1.0, "end": 5.0, "speaker": "S01", "text": "今日の午後はみんなで海辺を散歩して夕日を見に行こうと思います。"}],
            translations=["今天下午我们打算一起去海边散步顺便看看日落风景。"],
            run_log_path=None,
            options=SubtitleOptions(wrap_lines=True),
        )
        store.finish_run(
            job["job_id"],
            job["run_id"],
            status="done",
            subtitle_cue_count=pub.cue_count,
            generation_dir=str(pub.generation_dir),
            output_srt_path=str(pub.exported_srt_path),
        )
        job_id = job["job_id"]
    finally:
        store.close()

    # Re-export with --no-wrap-lines -> single line SRT + wrap_lines=False in JSON
    reexp_path = tmp_path / "sample-b.nowrap.srt"
    assert (
        run_cli(
            ["jobs", "reexport", job_id, "--no-wrap-lines", "--output", str(reexp_path), "--json"],
            paths=ws,
        )
        == 0
    )
    rex_out = json.loads(capsys.readouterr().out)
    assert rex_out["ok"] is True
    assert rex_out["wrap_lines"] is False
    assert len(reexp_path.read_text(encoding="utf-8").strip().splitlines()[2:]) == 1

    # Mux dry-run with --no-wrap-lines -> reports wrap_lines=False in JSON
    assert (
        run_cli(
            ["jobs", "mux", job_id, "--no-wrap-lines", "--dry-run", "--json"],
            paths=ws,
        )
        == 0
    )
    mux_out = json.loads(capsys.readouterr().out)
    assert mux_out["ok"] is True
    assert mux_out["wrap_lines"] is False


def test_export_failed_retry_honors_subtitle_options_without_retranscribing(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """Fast recovery of an `export_failed` job must re-render from verified archive with new SubtitleOptions."""
    from pipeline.runner import PipelineRunner

    ws = _make_ws(tmp_path / "ws")
    video = tmp_path / "sample-retry.mp4"
    video.write_bytes(b"fake-video-bytes")
    out_srt = tmp_path / "sample-retry.srt"

    store = JobStore(ws.web_db_path, recover_interrupted=False, advance_epoch=False)
    try:
        job = store.submit_and_start(
            NewJobRequest(
                video_path=str(video),
                mode="zh",
                output_dir="",
                backend="llamacpp",
                target_lang="简体中文",
                max_workers=4,
            )
        )
        # Initial archive was staged with wrap_lines=True (2-line staged SRT) and marked export_failed.
        pub = publish_job_outputs(
            ws,
            job_id=job["job_id"],
            run_id=job["run_id"],
            video_path=video,
            target_srt_path=out_srt,
            mode="zh",
            target_lang="简体中文",
            cues=[{"start": 1.0, "end": 5.0, "speaker": "S01", "text": "今日の午後はみんなで海辺を散歩して夕日を見に行こうと思います。"}],
            translations=["今天下午我们打算一起去海边散步顺便看看日落风景。"],
            run_log_path=None,
            options=SubtitleOptions(wrap_lines=True),
        )
        out_srt.unlink(missing_ok=True)
        store.finish_run(
            job["job_id"],
            job["run_id"],
            status="export_failed",
            subtitle_cue_count=pub.cue_count,
            generation_dir=str(pub.generation_dir),
            output_srt_path=str(out_srt),
            error_code="EXPORT_FAILED",
            error_message="simulated export error",
        )
        retried = store.prepare_retry(
            job["job_id"],
            backend="llamacpp",
            target_lang="简体中文",
            max_workers=4,
            paused=False,
            start_immediately=True,
        )
        assert retried is not None

        settings = SettingsManager(ws)
        runner = PipelineRunner(ws, settings, store)
        # Ensure media/ASR/LLM stages are never invoked on fast export recovery.
        monkeypatch.setattr("pipeline.runner.prepare_job_audio", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("should not re-run ASR")))
        res = runner.execute_job(
            retried["job_id"],
            claimed_job=retried,
            snapshot_overrides={"SUBTITLE_WRAP_LINES": "0", "SUBTITLE_STRIP_PUNCTUATION": "1"},
        )
        assert res is not None and res.status == "done"
        body_lines = out_srt.read_text(encoding="utf-8").strip().splitlines()[2:]
        assert len(body_lines) == 1
        assert "今天下午我们打算一起去海边散步顺便看看日落风景" in body_lines[0]
    finally:
        store.close()


def test_issue55_windows_exclusive_srt_publish_uses_rename_not_hardlink(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """Issue #55: on Windows NTFS, `skip`/`rename` SRT export uses `os.rename` (not `os.link`) so Everything indexes it."""
    import os

    from core.errors import AppError
    from pipeline.publisher import write_srt_with_policy

    if os.name != "nt":
        return

    def _forbid_link(*_a: object, **_kw: object) -> None:
        raise AssertionError("os.link must not be called on Windows SRT export (breaks Everything USN indexing)")

    monkeypatch.setattr(os, "link", _forbid_link)

    dest = tmp_path / "sample-a.ja.srt"
    payload = "1\n00:00:01,000 --> 00:00:03,000\nおはよう\n".encode()

    # 1. `skip` creates new file atomically via os.rename with zero leftover .tmp files
    out1 = write_srt_with_policy(payload, dest, on_exists="skip")
    assert out1 == dest.resolve()
    assert dest.read_bytes() == payload
    assert list(tmp_path.glob("javsub_srt_*.tmp")) == []

    # 2. `skip` on existing file raises TARGET_EXISTS without overwriting and cleans up .tmp
    try:
        write_srt_with_policy(b"NEW", dest, on_exists="skip")
        raise AssertionError("expected TARGET_EXISTS")
    except AppError as exc:
        assert exc.code == "TARGET_EXISTS"
    assert dest.read_bytes() == payload
    assert list(tmp_path.glob("javsub_srt_*.tmp")) == []

    # 3. `rename` preserves existing file and atomically creates `.1.ja.srt` via os.rename
    out2 = write_srt_with_policy(b"SECOND", dest, on_exists="rename")
    assert out2.name == "sample-a.1.ja.srt"
    assert out2.read_bytes() == b"SECOND"
    assert dest.read_bytes() == payload
    assert list(tmp_path.glob("javsub_srt_*.tmp")) == []
