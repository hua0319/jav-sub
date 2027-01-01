"""Targeted regression tests for P0/P1 audit fixes and core refactor invariants."""

from __future__ import annotations

import ast
import asyncio
import json
import sys
import zipfile
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest

from core.errors import AppError
from core.paths import WorkspaceInstanceLock, WorkspacePaths
from core.release_bundle import sha256_bytes
from core.settings import SettingsManager
from core.store import JobStore, NewJobRequest


# ---------------------------------------------------------------------------
# 1. P0: Custom ASR model download (model_updater.ensure_asr_model_pair)
# ---------------------------------------------------------------------------


def test_custom_asr_model_pair_download_does_not_raise_type_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from core import model_updater as mu_mod

    ws = WorkspacePaths(tmp_path / "custom_asr_ws")
    ws.ensure_runtime_dirs()
    snap = SettingsManager(ws).current().with_overrides(
        ASR_MODEL_REPO="custom-org/custom-moss-gguf",
        ASR_MODEL_FILE="custom-model.gguf",
        ASR_MMPROJ_FILE="custom-mmproj.gguf",
    )

    m_path = tmp_path / "custom-model.gguf"
    p_path = tmp_path / "custom-mmproj.gguf"
    m_path.write_bytes(b"GGUF-MODEL")
    p_path.write_bytes(b"GGUF-MMPROJ")

    monkeypatch.setattr(mu_mod, "resolve_gguf_files", lambda *_a, **_kw: [m_path, p_path])
    pair = mu_mod.ensure_asr_model_pair(ws, snap)
    assert isinstance(pair, mu_mod.AsrModelPairInfo)
    assert pair.repo == "custom-org/custom-moss-gguf"
    assert pair.model_path == m_path
    assert pair.mmproj_path == p_path


# ---------------------------------------------------------------------------
# 2. P0: Pure-stdlib bootstrap.py & core/release_bundle.py + update verification
# ---------------------------------------------------------------------------


def test_bootstrap_and_release_bundle_strictly_stdlib_only() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    stdlib = set(sys.stdlib_module_names) | {"__future__"}

    for rel, allowed_local in (
        ("src/core/release_bundle.py", set()),
        ("bootstrap.py", {"core"}),
    ):
        path = repo_root / rel
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        violations: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top not in stdlib and top not in allowed_local:
                        violations.append(f"{rel}:{node.lineno} import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                if top not in stdlib and top not in allowed_local:
                    violations.append(f"{rel}:{node.lineno} from {node.module}")
        assert not violations, f"Non-stdlib imports found: {violations}"


def test_release_bundle_full_light_hydration_and_corrupt_meta_rejection(tmp_path: Path) -> None:
    from core import release_bundle as rb

    install_root = tmp_path / "install"
    (install_root / "bin").mkdir(parents=True)
    bin_bytes = b"FAKE-FFMPEG-BIN"
    (install_root / "bin" / "ffmpeg.exe").write_bytes(bin_bytes)
    src_bytes = b"print('v2')\n"
    index_bytes = json.dumps(
        {"schema": rb.RELEASE_INDEX_SCHEMA, "files": ["src/app.py", "bin/ffmpeg.exe", rb.RELEASE_INDEX_NAME]}
    ).encode("utf-8")

    manifest = {
        "schema": rb.RELEASE_MANIFEST_SCHEMA,
        "version": "1.2.3",
        "git": {"dirty": False, "commit": "abc1234"},
        "files": [
            {"root": "dist", "path": "src/app.py", "sha256": sha256_bytes(src_bytes), "size": len(src_bytes)},
            {"root": "dist", "path": "bin/ffmpeg.exe", "sha256": sha256_bytes(bin_bytes), "size": len(bin_bytes)},
            {
                "root": "dist",
                "path": rb.RELEASE_INDEX_NAME,
                "sha256": sha256_bytes(index_bytes),
                "size": len(index_bytes),
            },
        ],
    }
    manifest_bytes = json.dumps(manifest).encode("utf-8")

    # 1. Light update zip omits unchanged bin/ffmpeg.exe; hydrate_staged_bin copies it from install_root.
    updates_dir = tmp_path / "updates"
    updates_dir.mkdir()
    manifest_path = updates_dir / rb.RELEASE_MANIFEST_NAME
    manifest_path.write_bytes(manifest_bytes)

    light_zip = tmp_path / "light.zip"
    with zipfile.ZipFile(light_zip, "w") as zf:
        zf.writestr("src/app.py", src_bytes)
        zf.writestr(rb.RELEASE_INDEX_NAME, index_bytes)

    stage_dir = updates_dir / "staged"
    rb.extract_update_zip_safely(light_zip, stage_dir)
    bin_entries = rb.local_bin_matches_manifest(install_root, manifest)
    assert bin_entries == [("bin/ffmpeg.exe", sha256_bytes(bin_bytes))]
    rb.hydrate_staged_bin(install_root, stage_dir, bin_entries)
    indexed = rb.verify_staged_manifest(stage_dir, manifest)
    assert indexed == ["src/app.py", "bin/ffmpeg.exe", rb.RELEASE_INDEX_NAME]
    assert (stage_dir / "bin" / "ffmpeg.exe").read_bytes() == bin_bytes

    # 2. verify_pending_update_meta accepts a valid staged bundle and rejects tampering/traversal.
    meta = {
        "version": "1.2.3",
        "staged_dir": "staged",
        "manifest_file": rb.RELEASE_MANIFEST_NAME,
        "manifest_sha256": sha256_bytes(manifest_bytes),
    }
    ok_stage, ok_man_path, ok_man_obj, ok_files = rb.verify_pending_update_meta(updates_dir, meta)
    assert ok_stage == stage_dir.resolve()
    assert ok_man_path == manifest_path.resolve()
    assert ok_man_obj["version"] == "1.2.3"
    assert ok_files == ["src/app.py", "bin/ffmpeg.exe", rb.RELEASE_INDEX_NAME]

    # Tampered staged file fails verification.
    (stage_dir / "src" / "app.py").write_bytes(b"TAMPERED")
    with pytest.raises(ValueError):
        rb.verify_pending_update_meta(updates_dir, meta)

    # Traversal outside updates_dir fails verification.
    bad_meta = {**meta, "staged_dir": "../escape"}
    with pytest.raises(ValueError):
        rb.verify_pending_update_meta(updates_dir, bad_meta)

    # Zip-slip member rejected on extraction.
    slip_zip = tmp_path / "slip.zip"
    with zipfile.ZipFile(slip_zip, "w") as zf:
        zf.writestr("../escape.txt", b"bad")
    with pytest.raises(ValueError):
        rb.extract_update_zip_safely(slip_zip, tmp_path / "stage_slip")


# ---------------------------------------------------------------------------
# 3. P1: Vocalisation 13-char 3-turn cycle exemption
# ---------------------------------------------------------------------------


def test_vocalisation_cycle_exemption_uses_raw_text_and_shared_rules() -> None:
    from asr.quality import find_multi_turn_cycle_run

    # 13-char 3-turn vocalisation cycle MUST NOT be misclassified as hallucination.
    base_voc = [
        {"speaker": "S01", "text": "はぁ…っ"},
        {"speaker": "S01", "text": "あっ、あっ…"},
        {"speaker": "S01", "text": "はぁっ…"},
    ]
    voc_turns = [
        {"start": i * 1.0, "end": i * 1.0 + 0.8, **base_voc[i % 3]}
        for i in range(12)
    ]
    assert find_multi_turn_cycle_run(voc_turns) is None

    # Genuine non-vocalisation periodic loop MUST still be detected.
    base_real = [
        {"speaker": "S01", "text": "今日はいい天気ですね。"},
        {"speaker": "S01", "text": "これから駅まで行きます。"},
    ]
    real_turns = [
        {"start": i * 1.0, "end": i * 1.0 + 0.8, **base_real[i % 2]}
        for i in range(10)
    ]
    assert find_multi_turn_cycle_run(real_turns) is not None


# ---------------------------------------------------------------------------
# 4. P1: MossGgmlEngine._init_context NULL ctx / batch_ext safety
# ---------------------------------------------------------------------------


def test_moss_engine_init_context_failure_resets_n_ctx_and_guards_batch() -> None:
    from asr.moss_ggml_engine import MossGgmlEngine

    eng = MossGgmlEngine.__new__(MossGgmlEngine)
    eng.ctx = None
    eng.batch_ext = None
    eng.n_ctx = 4096
    eng.n_seq_max = 1
    eng.kv_unified = False
    eng.model = 12345
    eng.n_embd = 64
    eng.n_batch = 512
    eng.n_ubatch = 512
    eng.n_threads = 4
    eng.l = MagicMock()
    eng.l.llama_context_default_params.return_value = MagicMock()
    eng.l.llama_init_from_model.return_value = None

    with pytest.raises(RuntimeError):
        eng._init_context(8192)
    assert eng.ctx is None
    assert eng.batch_ext is None
    assert eng.n_ctx == 0

    # If ctx succeeds but batch allocation fails (NULL or exception), ctx is freed and n_ctx stays 0.
    eng.l.llama_init_from_model.return_value = 99999
    eng.l.llama_batch_ext_init.return_value = None
    with pytest.raises(RuntimeError, match="Failed to initialize llama_batch_ext"):
        eng._init_context(8192)
    eng.l.llama_free.assert_called_with(99999)
    assert eng.ctx is None
    assert eng.batch_ext is None
    assert eng.n_ctx == 0

    eng.l.llama_free.reset_mock()
    eng.l.llama_batch_ext_init.side_effect = RuntimeError("oom batch")
    with pytest.raises(RuntimeError, match="oom batch"):
        eng._init_context(8192)
    eng.l.llama_free.assert_called_with(99999)
    assert eng.ctx is None
    assert eng.batch_ext is None
    assert eng.n_ctx == 0


# ---------------------------------------------------------------------------
# 5. P1: GpuCoordinator stuck/draining & GpuPoolCoordinator retry_cleanup
# ---------------------------------------------------------------------------


def test_gpu_coordinator_stuck_clears_draining_and_pool_retry_emits_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from core.gpu import coordinator as coord_mod
    from core.gpu import GpuCoordinator, GpuPoolCoordinator

    monkeypatch.setattr(coord_mod, "terminate_process_tree", lambda *_a, **_kw: False)
    alive_proc = MagicMock()
    alive_proc.pid = 99999
    alive_proc.poll.return_value = None

    coord = GpuCoordinator()
    coord.set_llm_draining(True)
    coord.record_stuck_process("llm", alive_proc, stop_fn=lambda: False)
    snap = coord.status_snapshot()
    assert snap["stuck"] is True
    assert snap["draining"] is False

    # When retry_cleanup still cannot stop the process, stuck remains True and draining remains False.
    snap2 = coord.retry_cleanup()
    assert snap2["stuck"] is True
    assert snap2["draining"] is False

    # When stop_fn succeeds, stuck clears to False and draining clears to False.
    coord.set_llm_draining(True)
    coord._stuck["llm-99999"].stop_fn = lambda: True
    snap3 = coord.retry_cleanup()
    assert snap3["stuck"] is False
    assert snap3["draining"] is False

    # Pool retry_cleanup emits exactly ONE on_change notification across multiple slots.
    events: list[dict[str, Any]] = []
    pool = GpuPoolCoordinator(slot_count=2, on_change=events.append)
    p1 = MagicMock(pid=11111)
    p1.poll.return_value = None
    p2 = MagicMock(pid=22222)
    p2.poll.return_value = None
    pool.slot(0).record_stuck_process("llm", p1, stop_fn=lambda: True)
    pool.slot(1).record_stuck_process("llm", p2, stop_fn=lambda: True)
    events.clear()
    after = pool.retry_cleanup()
    assert after["stuck"] is False
    assert len(events) == 1


# ---------------------------------------------------------------------------
# 6. P1: API context-overflow prefix drop & local Stage 2 English aliases
# ---------------------------------------------------------------------------


def test_api_context_overflow_drops_full_prefix_without_bisection_storm(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import re
    from llm import translator as translator_mod
    from llm.translator import SubtitleTranslator

    ws = WorkspacePaths(tmp_path / "ctx_overflow_ws")
    ws.ensure_runtime_dirs()
    snap = SettingsManager(ws).save(
        {
            "TRANSLATION_BACKEND": "openai",
            "API_KEY": "sk-test-key",
            "LLM_MODEL_NAME": "gpt-test",
            "TRANSLATION_MAX_WORKERS": "1",
        }
    )

    cues = [{"id": i, "text": f"これは長い台詞テスト{i}です。"} for i in range(8)]
    calls: list[tuple[list[int], bool]] = []

    def _fake_openai(messages: list[dict[str, str]], **_kw: Any) -> str:
        user_msg = messages[1]["content"]
        m = re.search(r"requested_ids\s*=\s*(\[[^\]]*\])", user_msg)
        assert m is not None
        ids = [int(x) for x in json.loads(m.group(1))]
        has_prefix = "【全片字幕 JSON】" in user_msg
        calls.append((ids, has_prefix))
        if has_prefix:
            raise translator_mod.ResponseTruncatedError("maximum context length exceeded", context_overflow=True)
        return json.dumps(
            {"translations": [{"id": i, "text": f"译文 {i}"} for i in ids]},
            ensure_ascii=False,
        )

    monkeypatch.setattr(translator_mod, "call_openai_chat", _fake_openai)
    tr = SubtitleTranslator(ws, gpu=translator_mod.GpuCoordinator())
    out = tr.translate_cues(cues, snap)
    assert out == [f"译文 {i}" for i in range(8)]
    assert len(calls) == 2
    assert calls[0] == (list(range(8)), True)
    assert calls[1] == (list(range(8)), False)


def test_local_stage2_supports_english_aliases_and_non_ja_echo(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from core.gpu import GpuCoordinator
    from llm.local_server import LocalServerEndpoint
    from llm.vram import LlamaVramPlan
    from llm.translator import SubtitleTranslator

    ws = WorkspacePaths(tmp_path / "en_alias_ws")
    ws.ensure_runtime_dirs()
    snap = SettingsManager(ws).save(
        {
            "TRANSLATION_BACKEND": "llamacpp",
            "TARGET_LANG": "英语",
            "ASR_SOURCE_LANG": "ko",
        }
    )

    calls_seen: list[tuple[list[dict[str, str]], str]] = []

    def _fake_local_call(_base_url: str, messages: list[dict[str, str]], **kw: Any) -> str:
        calls_seen.append((messages, str(kw.get("grammar") or "")))
        if len(calls_seen) <= 2:
            return "안녕하세요"  # Initial + Stage 1 echo -> triggers Stage 2!
        return "Hello there"

    fake_model = tmp_path / "hymt.gguf"
    fake_model.write_bytes(b"gguf")
    fake_ep = LocalServerEndpoint(
        base_url="http://127.0.0.1:18080",
        model_path=fake_model,
        plan=LlamaVramPlan(ctx_per_slot=4096, parallel=1, total_ctx=4096, estimated_vram_mib=4096.0),
    )

    tr = SubtitleTranslator(ws, gpu=GpuCoordinator())
    monkeypatch.setattr(tr.local_server, "ensure_running", lambda *_a, **_kw: fake_ep)
    monkeypatch.setattr(tr.local_server, "shutdown", lambda *_a, **_kw: True)
    monkeypatch.setattr("llm.translator.call_llamacpp_chat", _fake_local_call)

    out = tr.translate_cues([{"id": 0, "text": "안녕하세요"}], snap)
    assert out == ["Hello there"]
    assert len(calls_seen) == 3
    # Non-Japanese source must NOT apply the Japanese-only NO_KANA_PLAIN_GBNF grammar!
    assert calls_seen[-1][1] == ""


# ---------------------------------------------------------------------------
# 7. P1 (Elevated): End-to-End API Key Cross-Origin Protection
# ---------------------------------------------------------------------------


def test_api_key_cross_origin_protection_settings_web_cli_and_runtime(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    import app.network as net_mod
    from cli import run_cli
    from llm.transport import call_openai_chat
    from web.app import create_app

    ws = WorkspacePaths(tmp_path / "cross_origin_ws")
    ws.ensure_runtime_dirs()
    sm = SettingsManager(ws)

    # 1. SettingsManager.save: same-origin path change keeps API_KEY; cross-origin clears it!
    sm.save({"OPENAI_COMPATIBILITY_BASE_URL": "https://provider-a.example/v1", "API_KEY": "sk-provider-a"})
    same_origin = sm.save({"OPENAI_COMPATIBILITY_BASE_URL": "https://provider-a.example/v2"})
    assert same_origin.raw("API_KEY") == "sk-provider-a"
    assert same_origin.api_key_cleared_by_origin_change is False

    cross_origin = sm.save({"OPENAI_COMPATIBILITY_BASE_URL": "https://provider-b.example/v1"})
    assert cross_origin.raw("API_KEY") == ""
    assert cross_origin.api_key_cleared_by_origin_change is True
    assert sm.reload().raw("API_KEY") == ""

    # Changing origin WITH an explicit new API_KEY saves the new key cleanly.
    with_new_key = sm.save(
        {"OPENAI_COMPATIBILITY_BASE_URL": "https://provider-c.example/v1", "API_KEY": "sk-provider-c"}
    )
    assert with_new_key.raw("API_KEY") == "sk-provider-c"
    assert with_new_key.api_key_cleared_by_origin_change is False

    # SettingsManager.reset on Base URL (returning to default OpenRouter origin) also clears API_KEY!
    after_reset = sm.reset(["OPENAI_COMPATIBILITY_BASE_URL"])
    assert after_reset.raw("API_KEY") == ""
    assert after_reset.api_key_cleared_by_origin_change is True

    # 2. ConfigSnapshot.with_overrides cross-origin clears API_KEY and call_openai_chat fails closed!
    saved_a = sm.save({"OPENAI_COMPATIBILITY_BASE_URL": "https://provider-a.example/v1", "API_KEY": "sk-a-secret"})
    overridden = saved_a.with_overrides(OPENAI_COMPATIBILITY_BASE_URL="https://evil.example/v1")
    assert overridden.raw("API_KEY") == ""
    assert overridden.api_key_cleared_by_origin_change is True
    with pytest.raises(AppError) as exc_chat:
        call_openai_chat(
            [{"role": "user", "content": "hi"}],
            snapshot=overridden.with_overrides(LLM_MODEL_NAME="gpt-test"),
        )
    assert exc_chat.value.code == "API_KEY_MISSING"

    # 3. Web API: GET /api/models?base_url=<other> blocked; POST /api/settings cross-origin clears key & signals flag!
    fetched_calls: list[Any] = []
    monkeypatch.setattr(
        net_mod,
        "fetch_available_models",
        lambda *a, **kw: (fetched_calls.append((a, kw)), ["m1"])[1],
    )
    app = create_app(paths=ws, start_background_probes=False, start_worker=False)

    async def _web_check() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:2233") as client:
            r_cross_models = await client.get("/api/models", params={"base_url": "https://evil.example/v1"})
            assert r_cross_models.status_code == 400
            assert r_cross_models.json()["code"] == "API_KEY_MISSING"
            assert fetched_calls == []

            r_save_cross = await client.post(
                "/api/settings",
                json={"OPENAI_COMPATIBILITY_BASE_URL": "https://provider-d.example/v1"},
            )
            assert r_save_cross.status_code == 200
            body = r_save_cross.json()
            assert body["has_api_key"] is False
            assert body.get("api_key_cleared") is True

    try:
        asyncio.run(_web_check())
    finally:
        app.state.runtime.shutdown()

    # 4. CLI `config set` cross-origin clears API_KEY & reports `api_key_cleared: true`;
    #    CLI `models list-api --set OPENAI_COMPATIBILITY_BASE_URL=<other>` blocks saved key.
    sm.save({"OPENAI_COMPATIBILITY_BASE_URL": "https://provider-a.example/v1", "API_KEY": "sk-cli-a"})
    assert (
        run_cli(
            [
                "models",
                "list-api",
                "--set",
                "OPENAI_COMPATIBILITY_BASE_URL=https://evil.example/v1",
                "--json",
            ],
            paths=ws,
        )
        == 2
    )
    assert json.loads(capsys.readouterr().out)["code"] == "API_KEY_MISSING"
    assert fetched_calls == []

    assert (
        run_cli(
            ["config", "set", "OPENAI_COMPATIBILITY_BASE_URL=https://provider-e.example/v1", "--json"],
            paths=ws,
        )
        == 0
    )
    cli_cfg = json.loads(capsys.readouterr().out)
    assert cli_cfg["api_key_cleared"] is True
    assert sm.reload().raw("API_KEY") == ""


# ---------------------------------------------------------------------------
# 8. P1: Store rename retry active-output reservation & storage lock fail-closed
# ---------------------------------------------------------------------------


def test_store_rename_retry_avoids_in_queue_active_output_not_on_disk(tmp_path: Path) -> None:
    ws = WorkspacePaths(tmp_path / "retry_rename_ws")
    ws.ensure_runtime_dirs()
    v1 = tmp_path / "sample-a.mp4"
    v1.write_bytes(b"v")
    store = JobStore(ws.web_db_path, recover_interrupted=False)
    try:
        ids1, _, _ = store.submit_batch(
            [
                NewJobRequest(
                    video_path=v1,
                    output_dir="",
                    mode="zh",
                    target_lang="简体中文",
                    backend="llamacpp",
                    on_exists="rename",
                )
            ]
        )
        jid_fail = ids1[0]
        started = store.start_run(jid_fail)
        assert started is not None
        store.finish_run(jid_fail, str(started["run_id"]), status="failed", error_code="API_ERROR")

        store.submit_batch(
            [
                NewJobRequest(
                    video_path=v1,
                    output_dir="",
                    mode="zh",
                    target_lang="简体中文",
                    backend="llamacpp",
                    on_exists="overwrite",
                )
            ],
            paused=True,
        )
        assert not (tmp_path / "sample-a.srt").exists()

        retried = store.prepare_retry(jid_fail, backend="llamacpp", target_lang="简体中文", max_workers=4)
        assert retried is not None
        assert Path(str(retried["output_path"])).name == "sample-a.1.srt"
    finally:
        store.close()


def test_storage_lock_probe_fail_closed_and_prefetch_leftovers_covered(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import filelock
    from core import storage as st_mod

    ws = WorkspacePaths(tmp_path / "storage_cov_ws")
    ws.ensure_runtime_dirs()
    ws.prefetch_lock_path.parent.mkdir(parents=True, exist_ok=True)
    ws.prefetch_lock_path.write_bytes(b"")
    orphan_pf = ws.prefetch_tmp_dir / "orphan-session"
    orphan_pf.mkdir(parents=True, exist_ok=True)
    (orphan_pf / "audio.wav").write_bytes(b"W" * 4096)

    snap = SettingsManager(ws).current()
    prot = st_mod.build_storage_protection(ws, snap)

    # Unexpected OSError during FileLock.acquire -> fail closed (prefetch NOT included in cleanup!).
    monkeypatch.setattr(filelock.FileLock, "acquire", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("perm")))
    summary_locked = st_mod.scan_storage(ws, snap, prot)
    cats_locked = {c["id"]: c for c in summary_locked["categories"]}
    assert cats_locked["temp_and_uv"]["bytes"] == 0
    assert cats_locked["failed_and_leftovers"]["bytes"] == 0

    # When lock probe succeeds, orphan prefetch is included in temp_and_uv, and failed-job prefetch in failed_and_leftovers!
    monkeypatch.undo()
    failed_pf = ws.prefetch_tmp_dir / "sess1" / "failed_job_1"
    failed_pf.mkdir(parents=True, exist_ok=True)
    (failed_pf / "audio.wav").write_bytes(b"F" * 8192)
    prot_failed = st_mod.build_storage_protection(ws, snap, failed_tmp_ids={"failed_job_1"})
    summary_idle = st_mod.scan_storage(ws, snap, prot_failed)
    cats_idle = {c["id"]: c for c in summary_idle["categories"]}
    assert cats_idle["temp_and_uv"]["bytes"] >= 4096
    assert cats_idle["failed_and_leftovers"]["bytes"] >= 8192


# ---------------------------------------------------------------------------
# 9. P1: CLI models update preserves epoch, rejects peers, handles KeyboardInterrupt
# ---------------------------------------------------------------------------


def test_cli_models_update_epoch_peers_and_keyboard_interrupt(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    import cli.models as cli_models_mod
    from cli import run_cli
    from core import model_updater as mu_mod

    ws = WorkspacePaths(tmp_path / "cli_mu_ws")
    ws.ensure_runtime_dirs()
    st0 = JobStore(ws.web_db_path, recover_interrupted=False)
    epoch_before = st0.epoch
    st0.close()

    target = mu_mod.AsrModelTargetSpec(
        repo=mu_mod.DEFAULT_ASR_MODEL_REPO,
        revision="1234567890abcdef",
        model_file=mu_mod.DEFAULT_ASR_MODEL_FILE,
        mmproj_file=mu_mod.DEFAULT_ASR_MMPROJ_FILE,
        model_sha256="a" * 64,
        mmproj_sha256="b" * 64,
        model_bytes=100,
        mmproj_bytes=100,
        source="hf_latest",
    )
    avail = {
        "state": "available",
        "is_custom": False,
        "update_available": True,
        "active_revision": "0000000",
        "target_revision": target.revision,
        "changed_files": ["model"],
        "download_bytes": 100,
        "download_size_label": "100 B",
        "message": "update available",
    }
    monkeypatch.setattr(cli_models_mod, "check_asr_model_update", lambda *_a, **_kw: (dict(avail), target))

    # 1. Active peer blocks `models update` with MODEL_UPDATE_BLOCKED (exit 2).
    monkeypatch.setattr(WorkspaceInstanceLock, "active_peer_count", lambda _self: 1)
    assert run_cli(["models", "update", "--json"], paths=ws) == 2
    assert json.loads(capsys.readouterr().out)["code"] == "MODEL_UPDATE_BLOCKED"

    # 2. Successful update does NOT bump SQLite epoch.
    monkeypatch.setattr(WorkspaceInstanceLock, "active_peer_count", lambda _self: 0)

    def _ok_apply(_ws: Any, _snap: Any, _target: Any, *, before_activate: Any = None, **_kw: Any) -> dict[str, Any]:
        if before_activate:
            before_activate()
        return {"updated": True, "message": "ok"}

    monkeypatch.setattr(cli_models_mod, "apply_asr_model_update", _ok_apply)
    assert run_cli(["models", "update", "--json"], paths=ws) == 0
    _ = capsys.readouterr()
    st1 = JobStore(ws.web_db_path, recover_interrupted=False, advance_epoch=False)
    try:
        assert st1.epoch == epoch_before
    finally:
        st1.close()

    # 3. KeyboardInterrupt maps to exit 130 CANCELLED.
    def _kbd_interrupt(*_a: Any, **_kw: Any) -> dict[str, Any]:
        raise KeyboardInterrupt()

    monkeypatch.setattr(cli_models_mod, "apply_asr_model_update", _kbd_interrupt)
    assert run_cli(["models", "update", "--json"], paths=ws) == 130
    assert json.loads(capsys.readouterr().out)["code"] == "CANCELLED"


# ---------------------------------------------------------------------------
# 10. P1: Relative LLAMACPP_SERVER_PATH & CUDA cudart_sha256 mismatch
# ---------------------------------------------------------------------------


def test_llama_runtime_relative_server_path_and_cudart_sha_validation(tmp_path: Path) -> None:
    from core import llama_runtime as rt_mod

    ws = WorkspacePaths(tmp_path / "rt_rel_ws")
    ws.ensure_runtime_dirs()
    rel_srv = ws.root / "custom_bin" / "llama-server.exe"
    rel_srv.parent.mkdir(parents=True)
    rel_srv.write_bytes(b"exe")

    snap = SettingsManager(ws).current().with_overrides(LLAMACPP_SERVER_PATH="custom_bin/llama-server.exe")
    assert rt_mod.check_llama_runtime_ready(ws, snap, require_ggml_dlls=False) == (True, None)
    assert rt_mod.ensure_llama_runtime(ws, snap, require_ggml_dlls=False) == rel_srv.parent.resolve()

    # cudart reuse rejects mismatched cudart_sha256 in install-meta.json.
    rt_dir = ws.runtime_llama_dir
    rt_dir.mkdir(parents=True)
    (rt_dir / rt_mod.REQUIRED_CUDA_DLL).write_bytes(b"old-cudart")
    meta_file = rt_dir / "install-meta.json"
    meta_file.write_text(
        json.dumps({"backend": "cuda", "cudart_installed": True, "cudart_sha256": "0" * 64}),
        encoding="utf-8",
    )
    assert rt_mod._can_reuse_existing_cudart(rt_dir, rt_mod.PINNED_CUDA13_RUNTIME) is False

    meta_file.write_text(
        json.dumps(
            {
                "backend": "cuda",
                "cudart_installed": True,
                "cudart_sha256": rt_mod.PINNED_CUDA13_RUNTIME.cudart_sha256,
            }
        ),
        encoding="utf-8",
    )
    assert rt_mod._can_reuse_existing_cudart(rt_dir, rt_mod.PINNED_CUDA13_RUNTIME) is True


# ---------------------------------------------------------------------------
# 11. Follow-up review fixes: chained overrides + env key, transient update OSError,
#     release-files.json vs manifest consistency, and ASR idle-tick critical section.
# ---------------------------------------------------------------------------


def test_api_key_cross_origin_blocks_env_fallback_across_chained_overrides_and_reload(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from core.settings import resolve_api_key
    from llm.transport import call_openai_chat, fetch_available_models

    monkeypatch.setenv("OPENAI_API_KEY", "sk-env-secret-999")
    ws = WorkspacePaths(tmp_path / "env_cross_origin_ws")
    ws.ensure_runtime_dirs()
    sm = SettingsManager(ws)

    # 1. Initial configured origin allows OPENAI_API_KEY fallback.
    init_snap = sm.current()
    assert resolve_api_key(init_snap, allow_env_fallback=True) == "sk-env-secret-999"

    # 2. Chained with_overrides() (e.g. CLI --set + runner.py job merge) MUST preserve block against env key!
    step1 = init_snap.with_overrides(OPENAI_COMPATIBILITY_BASE_URL="https://evil.example/v1")
    step2 = step1.with_overrides(
        TRANSLATION_BACKEND="openai",
        TARGET_LANG="简体中文",
        TRANSLATION_MAX_WORKERS="4",
        LLM_MODEL_NAME="gpt-test",
    )
    assert step2.api_key_origin_blocked is True
    with pytest.raises(AppError) as exc_chain:
        call_openai_chat([{"role": "user", "content": "hi"}], snapshot=step2)
    assert exc_chain.value.code == "API_KEY_MISSING"

    # Providing an explicit API_KEY for the new origin clears the block.
    step3 = step2.with_overrides(API_KEY="sk-new-explicit")
    assert step3.api_key_origin_blocked is False
    assert resolve_api_key(step3, allow_env_fallback=True) == "sk-new-explicit"

    # 3. SettingsManager.save(Base URL) -> SettingsManager.reload() -> chained with_overrides() STILL blocks env key!
    sm.save({"OPENAI_COMPATIBILITY_BASE_URL": "https://provider-a.example/v1", "API_KEY": "sk-saved-a"})
    sm.save({"OPENAI_COMPATIBILITY_BASE_URL": "https://provider-b.example/v1"})
    reloaded = sm.reload()
    merged_for_job = reloaded.with_overrides(
        TRANSLATION_BACKEND="openai",
        TARGET_LANG="简体中文",
        LLM_MODEL_NAME="gpt-test",
    )
    assert merged_for_job.api_key_origin_blocked is True
    with pytest.raises(AppError) as exc_reload:
        call_openai_chat([{"role": "user", "content": "hi"}], snapshot=merged_for_job)
    assert exc_reload.value.code == "API_KEY_MISSING"

    # 4. Direct fetch_available_models with cross-origin base_url_override is also blocked.
    saved_a = sm.save({"OPENAI_COMPATIBILITY_BASE_URL": "https://provider-a.example/v1", "API_KEY": "sk-saved-a"})
    with pytest.raises(AppError) as exc_models:
        fetch_available_models(saved_a, base_url_override="https://evil.example/v1")
    assert exc_models.value.code == "API_KEY_MISSING"


def test_api_key_cross_process_env_origin_binding_and_cli_explicit_override(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    import llm.transport as transport_mod
    from app.network import list_remote_api_models
    from cli import run_cli
    from core.settings import resolve_api_key
    from llm.transport import call_openai_chat

    monkeypatch.setenv("API_KEY", "sk-env-api-key")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-env-openai-key")
    monkeypatch.delenv("OPENAI_COMPATIBILITY_BASE_URL", raising=False)

    ws = WorkspacePaths(tmp_path / "cross_proc_env_ws")
    ws.ensure_runtime_dirs()

    # 1. Default origin (no custom URL on disk) allows env credentials.
    sm1 = SettingsManager(ws)
    assert sm1.current().raw("API_KEY") == "sk-env-api-key"
    assert resolve_api_key(sm1.current(), allow_env_fallback=True) == "sk-env-api-key"

    # 2. Switch provider in process 1 -> brand-new SettingsManager (process 2) MUST block
    #    BOTH `API_KEY` and `OPENAI_API_KEY` env vars!
    sm1.save({"OPENAI_COMPATIBILITY_BASE_URL": "https://provider-b.example/v1"})
    sm2 = SettingsManager(ws)
    snap2 = sm2.current()
    assert snap2.raw("API_KEY") == ""
    assert snap2.api_key_origin_blocked is True
    with pytest.raises(AppError) as exc_chat:
        call_openai_chat(
            [{"role": "user", "content": "hi"}],
            snapshot=snap2.with_overrides(LLM_MODEL_NAME="gpt-test"),
        )
    assert exc_chat.value.code == "API_KEY_MISSING"
    with pytest.raises(AppError) as exc_list:
        list_remote_api_models(snap2, allow_env_key=True)
    assert exc_list.value.code == "API_KEY_MISSING"

    # 3. Resetting back to default origin without a new key STILL blocks env credentials across processes.
    sm2.reset(["OPENAI_COMPATIBILITY_BASE_URL"])
    sm3 = SettingsManager(ws)
    assert sm3.current().raw("API_KEY") == ""
    assert sm3.current().api_key_origin_blocked is True
    with pytest.raises(AppError) as exc_reset:
        resolve_api_key(sm3.current(), allow_env_fallback=True)
    assert exc_reset.value.code == "API_KEY_MISSING"

    # 4. Hand-edited config.json with custom URL (no "API_KEY" key at all) also blocks unscoped env keys.
    ws.config_file.write_text(
        json.dumps({"OPENAI_COMPATIBILITY_BASE_URL": "https://provider-custom.example/v1"}),
        encoding="utf-8",
    )
    sm4 = SettingsManager(ws)
    assert sm4.current().raw("API_KEY") == ""
    assert sm4.current().api_key_origin_blocked is True

    # 5. Saved key for custom provider is preserved and NOT overwritten by unscoped shell `API_KEY`.
    ws.config_file.write_text(
        json.dumps(
            {
                "OPENAI_COMPATIBILITY_BASE_URL": "https://provider-custom.example/v1",
                "API_KEY": "sk-custom-saved",
            }
        ),
        encoding="utf-8",
    )
    sm5 = SettingsManager(ws)
    assert sm5.current().raw("API_KEY") == "sk-custom-saved"

    # 6. CLI `models list-api --base-url <other> --set API_KEY=<new>` MUST succeed through real
    #    `list_remote_api_models -> fetch_available_models -> resolve_api_key` (HTTP stubbed only).
    seen_requests: list[tuple[str, dict[str, str]]] = []

    class _FakeResp:
        status_code = 200

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return {"data": [{"id": "model-b-1"}, {"id": "model-b-2"}]}

    class _FakeClient:
        def __enter__(self) -> _FakeClient:
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

        def get(self, url: str, *, headers: dict[str, str]) -> _FakeResp:
            seen_requests.append((url, dict(headers)))
            return _FakeResp()

    monkeypatch.setattr(transport_mod, "build_sync_http_client", lambda *_a, **_kw: _FakeClient())

    rc = run_cli(
        [
            "models",
            "list-api",
            "--base-url",
            "https://provider-b.example/v1",
            "--set",
            "API_KEY=sk-explicit-new-b",
            "--json",
        ],
        paths=ws,
    )
    assert rc == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["ok"] is True
    assert cli_out["models"] == ["model-b-1", "model-b-2"]
    assert seen_requests == [
        (
            "https://provider-b.example/v1/models",
            {"Authorization": "Bearer sk-explicit-new-b"},
        )
    ]

    # Without explicit API_KEY, cross-origin CLI list-api fails closed and issues zero HTTP requests.
    seen_requests.clear()
    rc_blocked = run_cli(
        [
            "models",
            "list-api",
            "--base-url",
            "https://provider-b.example/v1",
            "--json",
        ],
        paths=ws,
    )
    assert rc_blocked == 2
    assert json.loads(capsys.readouterr().out)["code"] == "API_KEY_MISSING"
    assert seen_requests == []

    # 7. Same-origin env pair (`OPENAI_COMPATIBILITY_BASE_URL` + `OPENAI_API_KEY`) works, while
    #    env-only URL override without env key does NOT leak config.json's key from another origin.
    monkeypatch.setenv("OPENAI_COMPATIBILITY_BASE_URL", "https://provider-env.example/v1")
    monkeypatch.delenv("API_KEY", raising=False)
    sm_env_pair = SettingsManager(ws)
    assert sm_env_pair.current().raw("API_KEY") == ""
    assert resolve_api_key(sm_env_pair.current(), allow_env_fallback=True) == "sk-env-openai-key"

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    sm_env_url_only = SettingsManager(ws)
    assert sm_env_url_only.current().raw("API_KEY") == ""
    with pytest.raises(AppError) as exc_env_only:
        resolve_api_key(sm_env_url_only.current(), allow_env_fallback=True)
    assert exc_env_only.value.code == "API_KEY_MISSING"

    # 8. Blank/whitespace `OPENAI_COMPATIBILITY_BASE_URL` env var MUST be ignored during merge so
    #    it never wipes out a custom saved Base URL and redirects the saved key to the default origin.
    for blank_env_url in ("", "   \t  "):
        monkeypatch.setenv("OPENAI_COMPATIBILITY_BASE_URL", blank_env_url)
        sm_blank = SettingsManager(ws)
        snap_blank = sm_blank.current()
        assert snap_blank.raw("OPENAI_COMPATIBILITY_BASE_URL") == "https://provider-custom.example/v1"
        assert snap_blank.raw("API_KEY") == "sk-custom-saved"
        seen_requests.clear()
        list_remote_api_models(snap_blank, allow_env_key=True)
        assert seen_requests == [
            (
                "https://provider-custom.example/v1/models",
                {"Authorization": "Bearer sk-custom-saved"},
            )
        ]


def test_release_bundle_index_manifest_consistency_and_transient_oserror_retention(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import bootstrap
    from core import release_bundle as rb

    def _build_staged(
        root: Path,
        *,
        index_files: list[str],
    ) -> tuple[Path, dict[str, Any]]:
        stage_dir = root / "staged"
        stage_dir.mkdir(parents=True, exist_ok=True)
        src_bytes = b"print('ok')\n"
        bin_bytes = b"bin-data"
        idx_bytes = json.dumps({"schema": rb.RELEASE_INDEX_SCHEMA, "files": index_files}).encode("utf-8")
        (stage_dir / "src").mkdir(parents=True, exist_ok=True)
        (stage_dir / "bin").mkdir(parents=True, exist_ok=True)
        (stage_dir / "src" / "app.py").write_bytes(src_bytes)
        (stage_dir / "bin" / "ffmpeg.exe").write_bytes(bin_bytes)
        (stage_dir / rb.RELEASE_INDEX_NAME).write_bytes(idx_bytes)
        manifest = {
            "schema": rb.RELEASE_MANIFEST_SCHEMA,
            "git": {"commit": "abc1234", "dirty": False},
            "files": [
                {"root": "dist", "path": "src/app.py", "sha256": sha256_bytes(src_bytes)},
                {"root": "dist", "path": "bin/ffmpeg.exe", "sha256": sha256_bytes(bin_bytes)},
                {"root": "dist", "path": rb.RELEASE_INDEX_NAME, "sha256": sha256_bytes(idx_bytes)},
            ],
        }
        return stage_dir, manifest

    # 1. Extra file in release-files.json missing from manifest/stage -> rejected.
    s1, m1 = _build_staged(
        tmp_path / "case_extra",
        index_files=["src/app.py", "bin/ffmpeg.exe", rb.RELEASE_INDEX_NAME, "src/ghost.py"],
    )
    with pytest.raises(ValueError, match="未在清单登记"):
        rb.verify_staged_manifest(s1, m1)

    # 2. File present in manifest/stage but omitted from release-files.json -> rejected.
    s2, m2 = _build_staged(
        tmp_path / "case_missing",
        index_files=["src/app.py", rb.RELEASE_INDEX_NAME],
    )
    with pytest.raises(ValueError, match="遗漏清单声明"):
        rb.verify_staged_manifest(s2, m2)

    # 3. Case-insensitive duplicate in release-files.json -> rejected.
    s3, m3 = _build_staged(
        tmp_path / "case_dup",
        index_files=["src/app.py", "src/APP.py", "bin/ffmpeg.exe", rb.RELEASE_INDEX_NAME],
    )
    with pytest.raises(ValueError, match="重复条目"):
        rb.verify_staged_manifest(s3, m3)

    # 3b. Case-insensitive duplicate in release-manifest.json itself -> rejected.
    s3b, m3b = _build_staged(
        tmp_path / "case_manifest_dup",
        index_files=["src/app.py", "bin/ffmpeg.exe", rb.RELEASE_INDEX_NAME],
    )
    m3b["files"].append(
        {"root": "dist", "path": "src/APP.py", "sha256": sha256_bytes(b"print('ok')\n")}
    )
    with pytest.raises(ValueError, match=r"release-manifest\.json 包含重复条目"):
        rb.verify_staged_manifest(s3b, m3b)

    # 4. Real stat() PermissionError on staged_dir / manifest / index / pending file preserves updates_dir
    #    (never swallowed into False -> ValueError -> rmtree on Python 3.14!), while real missing file cleans up.
    install_base = tmp_path / "install_retry"
    updates_dir = install_base / "tmp" / "updates"
    s_ok, m_ok = _build_staged(
        updates_dir,
        index_files=["src/app.py", "bin/ffmpeg.exe", rb.RELEASE_INDEX_NAME],
    )
    man_bytes = json.dumps(m_ok).encode("utf-8")
    manifest_file = updates_dir / rb.RELEASE_MANIFEST_NAME
    manifest_file.write_bytes(man_bytes)
    pending_file = updates_dir / rb.PENDING_UPDATE_NAME
    pending_file.write_text(
        json.dumps(
            {
                "version": "1.2.3",
                "staged_dir": "staged",
                "manifest_file": rb.RELEASE_MANIFEST_NAME,
                "manifest_sha256": sha256_bytes(man_bytes),
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(bootstrap, "active_other_window_exists", lambda _b: False)
    orig_stat = Path.stat
    for locked_target in (
        pending_file,
        s_ok,
        manifest_file,
        s_ok / rb.RELEASE_INDEX_NAME,
        s_ok / "src" / "app.py",
    ):
        target_resolved = locked_target.resolve()

        def _deny_target(self: Path, *a: Any, _t: Path = target_resolved, **kw: Any) -> Any:
            if self.resolve() == _t:
                raise PermissionError(13, f"locked by AV: {self}")
            return orig_stat(self, *a, **kw)

        monkeypatch.setattr(Path, "stat", _deny_target)
        with pytest.raises(RuntimeError, match="已保留更新包"):
            bootstrap.apply_pending_update_if_present(install_base)
        monkeypatch.setattr(Path, "stat", orig_stat)
        assert pending_file.is_file() and s_ok.is_dir()

    # Deterministic corruption (missing declared file -> ValueError) still cleans up updates_dir.
    (s_ok / "bin" / "ffmpeg.exe").unlink()
    assert bootstrap.apply_pending_update_if_present(install_base) == "none"
    assert not updates_dir.exists()


def test_asr_idle_tick_atomic_detach_guards_busy_job_and_terminates_outside_lock(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from asr import worker as worker_mod
    from core.gpu import GpuCoordinator

    ws = WorkspacePaths(tmp_path / "asr_idle_race_ws")
    ws.ensure_runtime_dirs()

    slot_lock = MagicMock()
    slot_lock.is_job_held.return_value = False
    mgr = worker_mod.AsrWorkerManager(ws, gpu=GpuCoordinator(), slot_lock=slot_lock)

    proc = MagicMock()
    proc.poll.return_value = None
    proc.stdin = MagicMock(closed=False)
    proc.stdout = MagicMock(closed=False)
    mgr._proc = proc

    # 1. When `_busy` is True at deadline, `_on_idle_tick` MUST NOT detach or terminate `_proc`.
    mgr._busy = True
    try:
        mgr._on_idle_tick(deadline=0.0)
        assert mgr._proc is proc
        proc.stdin.write.assert_not_called()
    finally:
        mgr._busy = False
        with mgr._lock:
            mgr._cancel_idle_timer_unlocked()

    # 2. When `slot_lock.is_job_held()` is True at deadline, `_on_idle_tick` MUST NOT detach `_proc`.
    slot_lock.is_job_held.return_value = True
    try:
        mgr._on_idle_tick(deadline=0.0)
        assert mgr._proc is proc
        proc.stdin.write.assert_not_called()
    finally:
        slot_lock.is_job_held.return_value = False
        with mgr._lock:
            mgr._cancel_idle_timer_unlocked()

    # 3. When truly idle, `_on_idle_tick` detaches `_proc` under `_lock` and terminates outside `_lock`;
    #    if a new worker spawns during termination, `mark_asr_resident(False)` is NOT called!
    lock_free_during_terminate: list[bool] = []
    new_proc = MagicMock()
    new_proc.poll.return_value = None

    def _fake_wait(timeout: float = 4.0) -> int:
        acquired = mgr._lock.acquire(blocking=False)
        lock_free_during_terminate.append(acquired)
        if acquired:
            # Simulate a new job spawning a fresh worker while old detached proc exits.
            mgr._proc = new_proc
            mgr._lock.release()
        return 0

    proc.wait.side_effect = _fake_wait
    mgr._on_idle_tick(deadline=0.0)
    assert lock_free_during_terminate == [True]
    assert mgr._proc is new_proc
    slot_lock.mark_asr_resident.assert_not_called()
    mgr._proc = None
