"""Web/CLI behavioral parity contracts and architecture layer guardrails."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from cli import run_cli
from core.paths import WorkspacePaths
from core.settings import SettingsManager
from core.store import JobStore, NewJobRequest
from pipeline.publisher import publish_job_outputs
from web.runtime import WebRuntime


def _seed_finished_srt_job(
    ws: WorkspacePaths,
    store: JobStore,
    src_srt: Path,
    *,
    mode: str = "zh",
    target_lang: str = "简体中文",
    explicit_output_srt: str = "",
) -> tuple[str, Path]:
    ids, _, _ = store.submit_batch(
        [
            NewJobRequest(
                video_path=src_srt,
                output_dir="",
                mode=mode,
                target_lang=target_lang,
                backend="llamacpp",
                job_kind="srt",
                explicit_output_srt=explicit_output_srt,
            )
        ]
    )
    job_id = ids[0]
    started = store.start_run(job_id)
    assert started is not None
    run_id = str(started["run_id"])
    job, _, _, _ = store.get_job(job_id)
    assert job is not None
    out_path = Path(str(job["output_path"])).expanduser().resolve()
    pub = publish_job_outputs(
        ws,
        job_id=job_id,
        run_id=run_id,
        video_path=src_srt,
        target_srt_path=out_path,
        mode=mode,
        target_lang=target_lang,
        cues=[{"start": 0.5, "end": 2.5, "speaker": "S01", "text": "おはよう。"}],
        translations=["早安。"],
        run_log_path=None,
    )
    store.finish_run(
        job_id,
        run_id,
        status="done",
        generation_dir=str(pub.generation_dir),
        output_srt_path=str(pub.exported_srt_path),
        subtitle_cue_count=pub.cue_count,
        duration_s=1.0,
    )
    return (job_id, pub.exported_srt_path)


def test_web_and_cli_retranslate_srt_target_lang_parity(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Changing target_lang on an SRT retranslate must yield the same default output path in Web and CLI."""
    ws_cli = WorkspacePaths(tmp_path / "ws_cli")
    ws_web = WorkspacePaths(tmp_path / "ws_web")
    ws_cli.ensure_runtime_dirs()
    ws_web.ensure_runtime_dirs()

    media_dir = tmp_path / "media"
    media_dir.mkdir()
    src_srt = media_dir / "sample-a.srt"
    src_srt.write_text("1\n00:00:00,500 --> 00:00:02,500\nおはよう。\n", encoding="utf-8")

    # 1. Default output (`sample-a.zh.srt`) -> switch TARGET_LANG to English -> both must plan `sample-a.en.srt`.
    store_cli = JobStore(ws_cli.web_db_path, recover_interrupted=False, advance_epoch=False)
    job_cli, out_cli = _seed_finished_srt_job(ws_cli, store_cli, src_srt, mode="zh", target_lang="简体中文")
    store_cli.close()
    assert out_cli.name == "sample-a.zh.srt"
    SettingsManager(ws_cli).save({"TARGET_LANG": "English"})

    rc = run_cli(["jobs", "retranslate", job_cli, "--dry-run", "--json"], paths=ws_cli)
    assert rc == 0
    cli_plan = json.loads(capsys.readouterr().out)

    store_web = JobStore(ws_web.web_db_path, recover_interrupted=False, advance_epoch=False)
    job_web, out_web = _seed_finished_srt_job(ws_web, store_web, src_srt, mode="zh", target_lang="简体中文")
    store_web.close()
    assert out_web.name == "sample-a.zh.srt"
    SettingsManager(ws_web).save({"TARGET_LANG": "English"})

    rt = WebRuntime(ws_web, start_worker=False)
    try:
        web_res = rt.retranslate_job(job_web)
    finally:
        rt.store.close()

    expected_en = (media_dir / "sample-a.en.srt").resolve()
    assert Path(web_res["job"]["output_path"]).resolve() == expected_en
    assert Path(cli_plan["output_path"]).resolve() == expected_en

    # 2. Switch mode from `zh` to `bilingual` on SRT retranslate -> both must plan `sample-a.bilingual.srt`.
    rc_bi = run_cli(["jobs", "retranslate", job_cli, "--mode", "bilingual", "--dry-run", "--json"], paths=ws_cli)
    assert rc_bi == 0
    cli_bi = json.loads(capsys.readouterr().out)

    rt2 = WebRuntime(ws_web, start_worker=False)
    try:
        web_bi = rt2.retranslate_job(job_web, mode="bilingual")
    finally:
        rt2.store.close()

    expected_bi = (media_dir / "sample-a.bilingual.srt").resolve()
    assert Path(web_bi["job"]["output_path"]).resolve() == expected_bi
    assert Path(cli_bi["output_path"]).resolve() == expected_bi

    # 3. Custom explicit original output path (`custom-name.srt`) -> preserved by both on same-mode retranslate.
    src_srt_custom = media_dir / "sample-b.srt"
    src_srt_custom.write_text("1\n00:00:00,500 --> 00:00:02,500\nおはよう。\n", encoding="utf-8")
    custom_out = (media_dir / "custom-name.srt").resolve()

    store_cli2 = JobStore(ws_cli.web_db_path, recover_interrupted=False, advance_epoch=False)
    job_cli_c, _ = _seed_finished_srt_job(
        ws_cli,
        store_cli2,
        src_srt_custom,
        mode="zh",
        target_lang="简体中文",
        explicit_output_srt=str(custom_out),
    )
    store_cli2.close()

    rc_c = run_cli(["jobs", "retranslate", job_cli_c, "--dry-run", "--json"], paths=ws_cli)
    assert rc_c == 0
    cli_c = json.loads(capsys.readouterr().out)

    store_web2 = JobStore(ws_web.web_db_path, recover_interrupted=False, advance_epoch=False)
    job_web_c, _ = _seed_finished_srt_job(
        ws_web,
        store_web2,
        src_srt_custom,
        mode="zh",
        target_lang="简体中文",
        explicit_output_srt=str(custom_out),
    )
    store_web2.close()

    rt3 = WebRuntime(ws_web, start_worker=False)
    try:
        web_c = rt3.retranslate_job(job_web_c)
    finally:
        rt3.store.close()

    assert Path(web_c["job"]["output_path"]).resolve() == custom_out
    assert Path(cli_c["output_path"]).resolve() == custom_out


def test_core_layer_has_no_reverse_imports_to_upper_layers() -> None:
    """`src/core` must remain a lower layer without importing `pipeline`, `app`, `web`, or `cli`."""
    core_root = Path(__file__).resolve().parents[2] / "src" / "core"
    forbidden = {"pipeline", "app", "web", "cli"}
    violations: list[str] = []
    for py_file in sorted(core_root.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                if top in forbidden:
                    violations.append(f"{py_file.name}:{node.lineno} -> from {node.module}")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in forbidden:
                        violations.append(f"{py_file.name}:{node.lineno} -> import {alias.name}")
    assert not violations, f"Reverse core imports found: {violations}"


def test_reexport_active_conflict_policy_is_unified_across_web_and_cli(
    tmp_path: Path,
) -> None:
    """`plan_reexport_target` conflicts on overwrite against an active target, while rename safely avoids it."""
    from app.export import plan_reexport_target

    ws = WorkspacePaths(tmp_path / "ws_reexp_conflict")
    ws.ensure_runtime_dirs()
    media_dir = tmp_path / "media"
    media_dir.mkdir()
    src_vid = media_dir / "sample-a.mp4"
    src_vid.write_bytes(b"video")

    store = JobStore(ws.web_db_path, recover_interrupted=False, advance_epoch=False)
    try:
        ids, _, _ = store.submit_batch(
            [NewJobRequest(video_path=src_vid, output_dir="", mode="zh", target_lang="简体中文", backend="llamacpp")]
        )
        jid = ids[0]
        started = store.start_run(jid)
        assert started is not None
        out_srt = (media_dir / "sample-a.srt").resolve()
        pub = publish_job_outputs(
            ws,
            job_id=jid,
            run_id=str(started["run_id"]),
            video_path=src_vid,
            target_srt_path=out_srt,
            mode="zh",
            target_lang="简体中文",
            cues=[{"start": 0.5, "end": 2.0, "speaker": "S01", "text": "おはよう"}],
            translations=["早安"],
            run_log_path=None,
        )
        store.finish_run(
            jid,
            str(started["run_id"]),
            status="done",
            generation_dir=str(pub.generation_dir),
            output_srt_path=str(pub.exported_srt_path),
            subtitle_cue_count=pub.cue_count,
            duration_s=1.0,
        )
        # Seed a separate active queued job targeting the same `sample-a.ja.srt` path.
        store.submit_batch(
            [NewJobRequest(video_path=src_vid, output_dir="", mode="ja_only", target_lang="简体中文", backend="llamacpp")],
            paused=True,
        )
        done_job, _, _, _ = store.get_job(jid)
        assert done_job is not None

        # Default mode switch (`zh` -> `ja_only`) uses `rename`, so it does NOT conflict (will auto-number).
        plan_rename = plan_reexport_target(ws, store, done_job, mode="ja_only")
        assert plan_rename.on_exists == "rename"
        assert plan_rename.conflict is False

        # Explicit `overwrite` against the active target MUST report `conflict=True`.
        plan_overwrite = plan_reexport_target(ws, store, done_job, mode="ja_only", on_exists="overwrite")
        assert plan_overwrite.conflict is True
    finally:
        store.close()
