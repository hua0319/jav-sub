"""Unit tests for GPU arbitration, fatal CUDA detection, media hashing, and self-updater."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

import bootstrap
from core.errors import FatalCudaError, is_fatal_cuda_error
from core.gpu import GpuCoordinator
from core.media import compute_media_fingerprint
from core.paths import WorkspacePaths
from core.updater import (
    PENDING_UPDATE_FILE,
    RELEASE_INDEX_NAME,
    RELEASE_INDEX_SCHEMA,
    RELEASE_MANIFEST_SCHEMA,
    UPDATE_MANIFEST_NAME,
    parse_strict_semver,
    validate_safe_relpath,
    verify_staged_manifest,
)


def test_fatal_cuda_error_catches_ggml_and_llama_native_failures() -> None:
    assert is_fatal_cuda_error(FatalCudaError("no gpu"))
    assert is_fatal_cuda_error(RuntimeError("Whisper encoder CUDA graph compute failed (status=-2)"))
    assert is_fatal_cuda_error(RuntimeError("llama_process(step) failed at pos=128 (rc=1)"))
    assert is_fatal_cuda_error(RuntimeError("llama_get_logits_ith(-1) returned NULL"))
    assert is_fatal_cuda_error(RuntimeError("CUDA out of memory creating llama_context"))
    assert not is_fatal_cuda_error(ValueError("ordinary json parse error"))


def test_gpu_coordinator_evicts_previous_owner_on_stage_switch() -> None:
    from core.errors import AppError

    gpu = GpuCoordinator()
    evicted: list[str] = []
    gpu.register_evict_hook("asr", lambda: evicted.append("asr") or True)
    gpu.register_evict_hook("llm", lambda: evicted.append("llm") or True)

    with gpu.lease("asr"):
        assert gpu.status_snapshot()["owner"] == "asr"
        assert evicted == ["llm"]

    evicted.clear()
    with gpu.lease("llm"):
        snap = gpu.status_snapshot()
        assert snap["owner"] == "llm"
        assert snap["active_leases"] == 1
        assert evicted == ["asr"]
        with pytest.raises(AppError) as exc_info:
            with gpu.lease("llm", timeout_s=0.1):
                pass
        assert exc_info.value.code == "GPU_WAIT_TIMEOUT"


def test_media_fingerprint_distinguishes_different_file_sizes(tmp_path: Path) -> None:
    block = b"A" * (5 * 1024 * 1024)
    f1 = tmp_path / "v1.mp4"
    f2 = tmp_path / "v2.mp4"
    f1.write_bytes(block + b"X" * 1024 + block)
    f2.write_bytes(block + b"X" * 4096 + block)
    assert compute_media_fingerprint(f1) != compute_media_fingerprint(f2)


def test_semver_and_update_path_safety() -> None:
    assert parse_strict_semver("v1.2.3") == (1, 2, 3)
    assert parse_strict_semver("1.2.3-rc1") is None
    assert validate_safe_relpath("src/web/app.py") == "src/web/app.py"
    for bad in ("../outside.py", "config/config.json", "models/x.gguf", "CON.txt", "C:/abs.py"):
        with pytest.raises(ValueError):
            validate_safe_relpath(bad)


def test_bootstrap_dependency_fingerprint_ignores_project_version_bump(tmp_path: Path) -> None:
    def _write_pair(root: Path, ver: str) -> None:
        root.mkdir(parents=True, exist_ok=True)
        (root / "pyproject.toml").write_text(
            f'[project]\nname = "jav-sub"\nversion = "{ver}"\ndependencies = ["httpx"]\n',
            encoding="utf-8",
        )
        (root / "uv.lock").write_text(
            f'version = 1\n\n[[package]]\nname = "jav-sub"\nversion = "{ver}"\nsource = {{ virtual = "." }}\n'
            '[[package]]\nname = "httpx"\nversion = "0.28.0"\n',
            encoding="utf-8",
        )

    r1 = tmp_path / "v1"
    r2 = tmp_path / "v2"
    _write_pair(r1, "1.0.2")
    _write_pair(r2, "1.1.0")
    assert bootstrap.compute_dependency_fingerprint(r1) == bootstrap.compute_dependency_fingerprint(r2)


def test_staged_update_manifest_reverification_and_overlay(tmp_path: Path) -> None:
    install_root = WorkspacePaths(tmp_path / "install").root
    install_root.mkdir(parents=True)
    (install_root / "jav-sub.exe").write_bytes(b"old-exe")
    (install_root / "launcher.py").write_text("# old\n", encoding="utf-8")
    (install_root / "src" / "obsolete").mkdir(parents=True)
    (install_root / "src" / "obsolete" / "dead.py").write_text("x = 1\n", encoding="utf-8")
    (install_root / "config").mkdir()
    (install_root / "config" / "config.json").write_text('{"API_KEY":"keep-me"}', encoding="utf-8")

    payload_files: dict[str, bytes] = {
        "jav-sub.exe": b"new-exe-v110",
        "launcher.py": b"# new launcher\n",
        "pyproject.toml": b'[project]\nname = "jav-sub"\nversion = "1.1.0"\n',
        "uv.lock": b"version = 1\n",
        "src/core/paths.py": b"# paths\n",
    }
    index_bytes = json.dumps(
        {"schema": RELEASE_INDEX_SCHEMA, "files": sorted([*payload_files.keys(), RELEASE_INDEX_NAME])},
        indent=2,
    ).encode("utf-8")
    payload_files[RELEASE_INDEX_NAME] = index_bytes

    updates_dir = install_root / "tmp" / "updates"
    staged_dir = updates_dir / "staged"
    for rel, raw in payload_files.items():
        dst = staged_dir / Path(*rel.split("/"))
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(raw)

    manifest = {
        "schema": RELEASE_MANIFEST_SCHEMA,
        "git": {"commit": "abcdef123456", "dirty": False},
        "dist_root": "jav-sub",
        "files": [
            {
                "path": rel,
                "root": "dist",
                "category": "payload",
                "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
            for rel, raw in sorted(payload_files.items())
        ],
    }
    verified_list = verify_staged_manifest(staged_dir, manifest)
    assert "launcher.py" in verified_list

    man_bytes = json.dumps(manifest).encode("utf-8")
    (updates_dir / UPDATE_MANIFEST_NAME).write_bytes(man_bytes)
    (updates_dir / PENDING_UPDATE_FILE).write_text(
        json.dumps(
            {
                "schema": "pending_update_v2",
                "version": "1.1.0",
                "staged_dir": "staged",
                "manifest_file": UPDATE_MANIFEST_NAME,
                "manifest_sha256": hashlib.sha256(man_bytes).hexdigest(),
                "files": verified_list,
            }
        ),
        encoding="utf-8",
    )

    outcome = bootstrap.apply_pending_update_if_present(install_root)
    assert outcome == "applied"
    assert (install_root / "jav-sub.exe").read_bytes() == b"new-exe-v110"
    assert not (install_root / "src" / "obsolete" / "dead.py").exists()
    assert (install_root / "config" / "config.json").read_text(encoding="utf-8") == '{"API_KEY":"keep-me"}'
    assert any(install_root.glob("jav-sub.exe.old*"))
    bootstrap.cleanup_old_exe_backups(install_root)
    assert not any(install_root.glob("jav-sub.exe.old*"))


def test_bootstrap_help_succeeds_under_cp1252_stdout(monkeypatch: pytest.MonkeyPatch) -> None:
    import io
    import sys

    raw = io.BytesIO()
    cp1252_stream = io.TextIOWrapper(raw, encoding="cp1252", errors="strict")
    monkeypatch.setattr(sys, "stdout", cp1252_stream)
    with pytest.raises(SystemExit) as exc_info:
        bootstrap.main(["--help"])
    assert exc_info.value.code == 0
    cp1252_stream.flush()
    assert "jav-sub" in raw.getvalue().decode("utf-8")


def test_asr_model_updater_paired_manifest_opt_in_dismiss_and_hf_precedence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import time

    import httpx

    from asr.cache import compute_asr_signature
    from asr.moss_spec import DEFAULT_ASR_MMPROJ_FILE, DEFAULT_ASR_MODEL_FILE, DEFAULT_ASR_MODEL_REPO
    from core import model_updater as mu_mod
    from core.hub import repo_dir_slug
    from core.settings import SettingsManager

    old_m = b"old-moss-decoder-bytes-v1"
    old_p = b"old-moss-mmproj-bytes-v1"
    bun_m = b"bundled-moss-decoder-bytes-v2"
    bun_p = b"bundled-moss-mmproj-bytes-v2"
    hf_m = b"hf-newer-moss-decoder-bytes-v3"
    # Note: hf_latest keeps bundled mmproj unchanged to verify single-file download & reuse!
    hf_p = bun_p

    sha = lambda b: hashlib.sha256(b).hexdigest()
    rev_bun = "a" * 40
    rev_hf = "b" * 40
    rev_bad = "c" * 40
    bad_m = b"incompatible-moss-decoder-v4"

    state_box: dict[str, object] = {"remote_rev": rev_hf, "remote_m": hf_m, "remote_p": hf_p, "downloads": []}

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == f"/api/models/{DEFAULT_ASR_MODEL_REPO}":
            rm = state_box["remote_m"]
            rp = state_box["remote_p"]
            assert isinstance(rm, bytes) and isinstance(rp, bytes)
            return httpx.Response(
                200,
                json={
                    "sha": state_box["remote_rev"],
                    "siblings": [
                        {"rfilename": DEFAULT_ASR_MODEL_FILE, "size": len(rm), "lfs": {"oid": sha(rm), "size": len(rm)}},
                        {"rfilename": DEFAULT_ASR_MMPROJ_FILE, "size": len(rp), "lfs": {"oid": sha(rp), "size": len(rp)}},
                    ],
                },
            )
        file_map = {
            f"/{DEFAULT_ASR_MODEL_REPO}/resolve/{rev_bun}/{DEFAULT_ASR_MODEL_FILE}": bun_m,
            f"/{DEFAULT_ASR_MODEL_REPO}/resolve/{rev_bun}/{DEFAULT_ASR_MMPROJ_FILE}": bun_p,
            f"/{DEFAULT_ASR_MODEL_REPO}/resolve/{rev_hf}/{DEFAULT_ASR_MODEL_FILE}": hf_m,
            f"/{DEFAULT_ASR_MODEL_REPO}/resolve/{rev_hf}/{DEFAULT_ASR_MMPROJ_FILE}": hf_p,
            f"/{DEFAULT_ASR_MODEL_REPO}/resolve/{rev_bad}/{DEFAULT_ASR_MODEL_FILE}": bad_m,
            f"/{DEFAULT_ASR_MODEL_REPO}/resolve/{rev_bad}/{DEFAULT_ASR_MMPROJ_FILE}": hf_p,
        }
        body = file_map.get(path)
        if body is None:
            return httpx.Response(404)
        downloads = state_box["downloads"]
        assert isinstance(downloads, list)
        downloads.append(path)
        return httpx.Response(200, content=body)

    transport = httpx.MockTransport(_mock_handler)
    monkeypatch.setattr(
        mu_mod,
        "build_sync_http_client",
        lambda *_a, **_kw: httpx.Client(transport=transport, follow_redirects=True),
    )

    bundled_spec = mu_mod.AsrModelTargetSpec(
        repo=DEFAULT_ASR_MODEL_REPO,
        revision=rev_bun,
        model_file=DEFAULT_ASR_MODEL_FILE,
        mmproj_file=DEFAULT_ASR_MMPROJ_FILE,
        model_sha256=sha(bun_m),
        mmproj_sha256=sha(bun_p),
        model_bytes=len(bun_m),
        mmproj_bytes=len(bun_p),
        source="bundled",
    )
    monkeypatch.setattr(mu_mod, "get_bundled_asr_spec", lambda: bundled_spec)
    monkeypatch.setattr(mu_mod, "ensure_llama_runtime", lambda *_a, **_kw: tmp_path / "rt")

    ws = WorkspacePaths(tmp_path / "model_ws")
    ws.ensure_runtime_dirs()
    settings = SettingsManager(ws)
    settings.save({"HF_ENDPOINT": "https://hf.mock.local"})

    trial_calls: list[tuple[str, str]] = []
    evict_calls: list[int] = []
    fail_trial = {"enabled": False, "cancel_mgr": None}

    def _fake_trial(_rt: Path, m_p: Path, p_p: Path) -> None:
        trial_calls.append((m_p.name, p_p.name))
        if fail_trial["cancel_mgr"] is not None:
            fail_trial["cancel_mgr"].cancel_update()
            return
        if fail_trial["enabled"]:
            raise RuntimeError("incompatible GGUF dim")

    def _fake_evict() -> bool:
        evict_calls.append(1)
        return True

    # 0. When no local model exists yet, check_hf_latest result must survive a subsequent status(refresh=True).
    empty_mgr = mu_mod.AsrModelUpdateManager(
        ws, settings, evict_asr_worker=_fake_evict, trial_loader=_fake_trial
    )
    st_empty_check = empty_mgr.check_hf_latest()
    assert st_empty_check["can_update"] is True
    st_empty_refresh = empty_mgr.status(refresh=True, allow_compute_hash=True)
    assert st_empty_refresh["can_update"] is True and st_empty_refresh["target_revision"] == rev_hf

    # Malformed non-hex40 commit sha from an untrusted mirror must be rejected.
    state_box["remote_rev"] = "../../escape"
    st_bad_rev = empty_mgr.check_hf_latest()
    assert st_bad_rev["state"] == "error"
    state_box["remote_rev"] = rev_hf

    # 1. Seed legacy direct-dir old weights -> ready=True (old model still usable), update available.
    legacy_dir = ws.models_dir / repo_dir_slug(DEFAULT_ASR_MODEL_REPO)
    legacy_dir.mkdir(parents=True, exist_ok=True)
    (legacy_dir / DEFAULT_ASR_MODEL_FILE).write_bytes(old_m)
    (legacy_dir / DEFAULT_ASR_MMPROJ_FILE).write_bytes(old_p)

    mgr = mu_mod.AsrModelUpdateManager(
        ws, settings, evict_asr_worker=_fake_evict, trial_loader=_fake_trial
    )
    st1 = mgr.status(refresh=True, allow_compute_hash=True)
    assert st1["ready"] is True
    assert st1["update_available"] is True
    assert st1["show_sidebar_notice"] is True
    assert st1["changed_files"] == ["model", "mmproj"]

    old_pair = mu_mod.inspect_local_asr_pair(ws, settings.current())
    assert old_pair is not None
    old_sig = compute_asr_signature(
        settings.current(), model_sha256=old_pair.model_sha256, mmproj_sha256=old_pair.mmproj_sha256
    )

    # Dismissing hides sidebar notice for this exact hash pair.
    st_dis = mgr.dismiss_current_update()
    assert st_dis["dismissed"] is True
    assert st_dis["show_sidebar_notice"] is False

    # 2. Updating to bundled pair switches manifest atomically over legacy direct-dir files.
    mgr.start_update()
    deadline = time.monotonic() + 5.0
    while mgr.is_updating() and time.monotonic() < deadline:
        time.sleep(0.05)
    st2 = mgr.status()
    assert st2["state"] == "up_to_date", st2["message"]
    assert st2["active_matches_bundled"] is True
    assert trial_calls == []  # Bundled verified pair skips redundant GPU trial-load.

    bun_pair = mu_mod.inspect_local_asr_pair(ws, settings.current())
    assert bun_pair is not None
    assert bun_pair.model_sha256 == sha(bun_m)
    assert bun_pair.mmproj_sha256 == sha(bun_p)
    bun_sig = compute_asr_signature(
        settings.current(), model_sha256=bun_pair.model_sha256, mmproj_sha256=bun_pair.mmproj_sha256
    )
    assert bun_sig != old_sig

    # 3. Manual "Check HF Latest" finds single-file change (model only), downloads ONLY model,
    #    runs trial-load, persists hf_manual, and does NOT prompt to downgrade back to bundled on restart.
    downloads = state_box["downloads"]
    assert isinstance(downloads, list)
    downloads.clear()
    st_hf = mgr.check_hf_latest()
    assert st_hf["update_available"] is True
    assert st_hf["changed_files"] == ["model"]
    assert st_hf["download_bytes"] == len(hf_m)

    mgr.start_update()
    deadline = time.monotonic() + 5.0
    while mgr.is_updating() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert len(downloads) == 1
    assert downloads[0].endswith(DEFAULT_ASR_MODEL_FILE)
    assert len(trial_calls) == 1
    assert len(evict_calls) == 1  # Idle resident ASR worker must be evicted before GPU trial-load.

    # Simulate app restart: fresh manager must stay up_to_date without prompting to switch back to bundled A.
    mgr_restarted = mu_mod.AsrModelUpdateManager(
        ws, settings, evict_asr_worker=_fake_evict, trial_loader=_fake_trial
    )
    st_restart = mgr_restarted.status(refresh=True, allow_compute_hash=True)
    assert st_restart["ready"] is True
    assert st_restart["update_available"] is False
    assert st_restart["show_sidebar_notice"] is False
    assert st_restart["active_revision"] == rev_hf

    # 4a. Cancelling during trial-load must NOT switch the active manifest.
    state_box["remote_rev"] = rev_bad
    state_box["remote_m"] = bad_m
    fail_trial["cancel_mgr"] = mgr_restarted
    mgr_restarted.check_hf_latest()
    mgr_restarted.start_update()
    deadline = time.monotonic() + 5.0
    while mgr_restarted.is_updating() and time.monotonic() < deadline:
        time.sleep(0.05)
    fail_trial["cancel_mgr"] = None
    after_cancel = mu_mod.inspect_local_asr_pair(ws, settings.current())
    assert after_cancel is not None and after_cancel.model_sha256 == sha(hf_m)

    # 4b. Failed trial-load preserves previous active manifest untouched.
    fail_trial["enabled"] = True
    mgr_restarted.check_hf_latest()
    mgr_restarted.start_update()
    deadline = time.monotonic() + 5.0
    while mgr_restarted.is_updating() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert mgr_restarted.status()["state"] == "error"
    after_fail = mu_mod.inspect_local_asr_pair(ws, settings.current())
    assert after_fail is not None and after_fail.model_sha256 == sha(hf_m)

    # 5. Custom explicit model path disables update prompts.
    settings.save({"ASR_GGUF_PATH": str(legacy_dir / DEFAULT_ASR_MODEL_FILE)})
    st_custom = mgr_restarted.status(refresh=True, allow_compute_hash=True)
    assert st_custom["is_custom"] is True
    assert st_custom["update_available"] is False
    assert st_custom["show_sidebar_notice"] is False


def test_asr_model_background_hf_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import time

    from asr.moss_spec import DEFAULT_ASR_MMPROJ_FILE, DEFAULT_ASR_MODEL_FILE, DEFAULT_ASR_MODEL_REPO
    from core import model_updater as mu_mod
    from core.hub import repo_dir_slug
    from core.settings import SettingsManager

    sha = lambda b: hashlib.sha256(b).hexdigest()  # noqa: E731
    bun_m, bun_p = b"bundled-model-v1", b"bundled-mmproj-v1"
    hf_m = b"hf-newer-model-v2"
    rev_bun, rev_hf = "a" * 40, "b" * 40

    bundled_spec = mu_mod.AsrModelTargetSpec(
        repo=DEFAULT_ASR_MODEL_REPO,
        revision=rev_bun,
        model_file=DEFAULT_ASR_MODEL_FILE,
        mmproj_file=DEFAULT_ASR_MMPROJ_FILE,
        model_sha256=sha(bun_m),
        mmproj_sha256=sha(bun_p),
        model_bytes=len(bun_m),
        mmproj_bytes=len(bun_p),
        source="bundled",
    )
    hf_same_spec = mu_mod.AsrModelTargetSpec(
        repo=DEFAULT_ASR_MODEL_REPO,
        revision=rev_bun,
        model_file=DEFAULT_ASR_MODEL_FILE,
        mmproj_file=DEFAULT_ASR_MMPROJ_FILE,
        model_sha256=sha(bun_m),
        mmproj_sha256=sha(bun_p),
        model_bytes=len(bun_m),
        mmproj_bytes=len(bun_p),
        source="hf_latest",
    )
    hf_newer_spec = mu_mod.AsrModelTargetSpec(
        repo=DEFAULT_ASR_MODEL_REPO,
        revision=rev_hf,
        model_file=DEFAULT_ASR_MODEL_FILE,
        mmproj_file=DEFAULT_ASR_MMPROJ_FILE,
        model_sha256=sha(hf_m),
        mmproj_sha256=sha(bun_p),
        model_bytes=len(hf_m),
        mmproj_bytes=len(bun_p),
        source="hf_latest",
    )

    remote_box: dict[str, Any] = {"spec": hf_newer_spec, "error": None, "calls": 0}

    def _fake_fetch(*_a: Any, **_kw: Any) -> mu_mod.AsrModelTargetSpec:
        remote_box["calls"] += 1
        if remote_box["error"] is not None:
            raise remote_box["error"]
        return remote_box["spec"]

    monkeypatch.setattr(mu_mod, "get_bundled_asr_spec", lambda: bundled_spec)
    monkeypatch.setattr(mu_mod, "fetch_hf_asr_latest", _fake_fetch)

    ws = WorkspacePaths(tmp_path / "bg_model_ws")
    ws.ensure_runtime_dirs()
    settings = SettingsManager(ws)
    mgr = mu_mod.AsrModelUpdateManager(ws, settings)

    # 1. No local weights yet -> skips remote HF call completely.
    st_empty = mgr.check_hf_latest(background=True)
    assert remote_box["calls"] == 0
    assert st_empty["state"] == "idle"

    # Seed local weights matching bundled spec.
    local_dir = ws.models_dir / repo_dir_slug(DEFAULT_ASR_MODEL_REPO)
    local_dir.mkdir(parents=True, exist_ok=True)
    (local_dir / DEFAULT_ASR_MODEL_FILE).write_bytes(bun_m)
    (local_dir / DEFAULT_ASR_MMPROJ_FILE).write_bytes(bun_p)
    st_local = mgr.status(refresh=True, allow_compute_hash=True)
    assert st_local["state"] == "up_to_date"
    assert st_local["source"] == "bundled"

    # 2. Auto-check disabled -> skips remote HF call completely.
    settings.save({"JAV_SUB_DISABLE_UPDATE_CHECK": "1"})
    st_disabled = mgr.check_hf_latest(background=True)
    assert remote_box["calls"] == 0
    assert st_disabled["state"] == "up_to_date"
    settings.save({"JAV_SUB_DISABLE_UPDATE_CHECK": "0"})

    # 3. Remote matches bundled -> leaves bundled status untouched.
    remote_box["spec"] = hf_same_spec
    st_same = mgr.check_hf_latest(background=True)
    assert remote_box["calls"] == 1
    assert st_same["state"] == "up_to_date"
    assert st_same["source"] == "bundled"

    # 4. Network error in background mode -> swallowed without entering error state.
    remote_box["error"] = RuntimeError("offline timeout")
    st_err = mgr.check_hf_latest(background=True)
    assert remote_box["calls"] == 2
    assert st_err["state"] == "up_to_date"
    remote_box["error"] = None

    # 5. Newer HF pair discovered via startup background refresh -> surfaces sidebar notice.
    remote_box["spec"] = hf_newer_spec
    mgr.start_background_refresh(check_remote=True)
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        st_bg = mgr.status()
        if st_bg["source"] == "hf_latest" and st_bg["update_available"]:
            break
        time.sleep(0.02)
    st_bg = mgr.status()
    assert st_bg["state"] == "available"
    assert st_bg["source"] == "hf_latest"
    assert st_bg["update_available"] is True
    assert st_bg["show_sidebar_notice"] is True
    assert st_bg["changed_files"] == ["model"]
    assert "HF" in st_bg["notice_summary"]

    # 6. Dismiss is preserved across background re-checks and status(refresh=True),
    #    while an explicit manual check re-surfaces the notice.
    st_dismissed = mgr.dismiss_current_update()
    assert st_dismissed["show_sidebar_notice"] is False

    st_bg_again = mgr.check_hf_latest(background=True)
    assert st_bg_again["update_available"] is True
    assert st_bg_again["dismissed"] is True
    assert st_bg_again["show_sidebar_notice"] is False
    assert st_bg_again["can_update"] is True
    assert mgr.status(refresh=True, allow_compute_hash=True)["show_sidebar_notice"] is False

    st_manual = mgr.check_hf_latest()
    assert st_manual["update_available"] is True
    assert st_manual["show_sidebar_notice"] is True

    # 7. Concurrent local refresh started before HF discovery must not overwrite newer HF state.
    mgr_race = mu_mod.AsrModelUpdateManager(ws, settings)
    orig_inspect = mu_mod.inspect_local_asr_pair
    injected = {"done": False}

    def _race_inspect(*args: Any, **kwargs: Any) -> Any:
        pair = orig_inspect(*args, **kwargs)
        if not injected["done"]:
            injected["done"] = True
            mgr_race.check_hf_latest(background=True)
        return pair

    monkeypatch.setattr(mu_mod, "inspect_local_asr_pair", _race_inspect)
    st_stale = mgr_race.refresh_local_status(allow_compute_hash=True, emit=False)
    assert st_stale["source"] == "hf_latest"
    assert st_stale["update_available"] is True
    assert mgr_race.status()["source"] == "hf_latest"


def _make_mock_release_fixture(
    *,
    version: str = "1.2.0",
    bin_bytes: bytes = b"ffmpeg-v1-shared-dll",
    light_override_files: dict[str, bytes] | None = None,
    light_status: int = 200,
    corrupt_light_sha: bool = False,
    include_light_asset: bool = True,
    body: str | None = None,
    extra_files: dict[str, bytes] | None = None,
) -> tuple[Any, str, list[str]]:
    import http.server
    import io
    import socket
    import threading
    import zipfile

    from core.updater import (
        UPDATE_ARCHIVE_NAME,
        UPDATE_LIGHT_ARCHIVE_NAME,
        UPDATE_LIGHT_SHA256_NAME,
        UPDATE_SHA256_NAME,
    )

    files: dict[str, bytes] = {
        "jav-sub.exe": f"exe-{version}".encode("utf-8"),
        "launcher.py": f"# launcher {version}\n".encode("utf-8"),
        "pyproject.toml": f'[project]\nname = "jav-sub"\nversion = "{version}"\n'.encode("utf-8"),
        "uv.lock": b"version = 1\n",
        "src/core/paths.py": f"# paths {version}\n".encode("utf-8"),
        "bin/ffmpeg.exe": bin_bytes,
    }
    if extra_files:
        files.update(extra_files)
    files[RELEASE_INDEX_NAME] = json.dumps(
        {"schema": RELEASE_INDEX_SCHEMA, "files": sorted([*files.keys(), RELEASE_INDEX_NAME])}
    ).encode("utf-8")

    manifest_bytes = json.dumps(
        {
            "schema": RELEASE_MANIFEST_SCHEMA,
            "git": {"commit": "1234567890abcdef", "dirty": False},
            "dist_root": "jav-sub",
            "files": [
                {
                    "path": rel,
                    "root": "dist",
                    "category": "binary" if rel.endswith(".exe") else "payload",
                    "bytes": len(raw),
                    "sha256": hashlib.sha256(raw).hexdigest(),
                }
                for rel, raw in sorted(files.items())
            ],
        }
    ).encode("utf-8")

    def _zip_dict(mapping: dict[str, bytes]) -> bytes:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for rel, raw in sorted(mapping.items()):
                zf.writestr(f"jav-sub/{rel}", raw)
        return buf.getvalue()

    full_zip = _zip_dict(files)
    full_sha = hashlib.sha256(full_zip).hexdigest()

    light_map = (
        light_override_files
        if light_override_files is not None
        else {k: v for k, v in files.items() if not k.startswith("bin/")}
    )
    light_zip = _zip_dict(light_map)
    light_sha = ("0" * 64) if corrupt_light_sha else hashlib.sha256(light_zip).hexdigest()

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])
    base = f"http://127.0.0.1:{port}"

    assets: list[dict[str, Any]] = [
        {
            "name": UPDATE_ARCHIVE_NAME,
            "browser_download_url": f"{base}/{UPDATE_ARCHIVE_NAME}",
            "digest": f"sha256:{full_sha}",
        },
        {
            "name": UPDATE_SHA256_NAME,
            "browser_download_url": f"{base}/{UPDATE_SHA256_NAME}",
        },
        {
            "name": UPDATE_MANIFEST_NAME,
            "browser_download_url": f"{base}/{UPDATE_MANIFEST_NAME}",
        },
    ]
    if include_light_asset:
        assets.extend(
            [
                {
                    "name": UPDATE_LIGHT_ARCHIVE_NAME,
                    "browser_download_url": f"{base}/{UPDATE_LIGHT_ARCHIVE_NAME}",
                    "digest": f"sha256:{light_sha}",
                },
                {
                    "name": UPDATE_LIGHT_SHA256_NAME,
                    "browser_download_url": f"{base}/{UPDATE_LIGHT_SHA256_NAME}",
                },
            ]
        )

    rel_json = json.dumps(
        {
            "tag_name": f"v{version}",
            "draft": False,
            "prerelease": False,
            "html_url": f"{base}/release",
            "body": f"v{version}" if body is None else body,
            "assets": assets,
        }
    ).encode("utf-8")

    routes: dict[str, tuple[int, str, bytes]] = {
        "/latest": (200, "application/json", rel_json),
        f"/{UPDATE_ARCHIVE_NAME}": (200, "application/zip", full_zip),
        f"/{UPDATE_SHA256_NAME}": (200, "text/plain", f"{full_sha}  {UPDATE_ARCHIVE_NAME}\n".encode("ascii")),
        f"/{UPDATE_LIGHT_ARCHIVE_NAME}": (
            light_status,
            "application/zip" if light_status == 200 else "text/plain",
            light_zip if light_status == 200 else b"missing",
        ),
        f"/{UPDATE_LIGHT_SHA256_NAME}": (
            200,
            "text/plain",
            f"{light_sha}  {UPDATE_LIGHT_ARCHIVE_NAME}\n".encode("ascii"),
        ),
        f"/{UPDATE_MANIFEST_NAME}": (200, "application/json", manifest_bytes),
    }
    requested: list[str] = []

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            requested.append(self.path)
            hit = routes.get(self.path)
            if not hit:
                self.send_response(404)
                self.end_headers()
                return
            code, ctype, body = hit
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, _fmt: str, *_a: Any) -> None:
            return

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return (srv, f"{base}/latest", requested)


def _seed_install(root: Path, *, bin_bytes: bytes | None = b"ffmpeg-v1-shared-dll") -> WorkspacePaths:
    ws = WorkspacePaths(root)
    ws.ensure_runtime_dirs()
    (ws.root / "pyproject.toml").write_text('[project]\nname = "jav-sub"\nversion = "1.1.0"\n', encoding="utf-8")
    (ws.root / "jav-sub.exe").write_bytes(b"exe-1.1.0")
    (ws.root / "launcher.py").write_text("# old\n", encoding="utf-8")
    (ws.root / "src" / "core").mkdir(parents=True, exist_ok=True)
    (ws.root / "src" / "core" / "paths.py").write_text("# old\n", encoding="utf-8")
    (ws.root / "src" / "dead.py").write_text("# obsolete\n", encoding="utf-8")
    if bin_bytes is not None:
        (ws.root / "bin").mkdir(parents=True, exist_ok=True)
        (ws.root / "bin" / "ffmpeg.exe").write_bytes(bin_bytes)
    return ws


def test_lightweight_update_web_and_cli_paths_and_fallbacks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import time

    from core.updater import UPDATE_ARCHIVE_NAME, UPDATE_LIGHT_ARCHIVE_NAME, UpdateManager

    def _run_web_upgrade(ws: WorkspacePaths, api_url: str) -> dict[str, Any]:
        mgr = UpdateManager(paths=ws, release_api_url=api_url)
        st = mgr.check_for_updates()
        assert st["update_available"] is True
        mgr.start_upgrade()
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            cur = mgr.status()
            if cur["state"] in ("ready", "error", "available"):
                return cur
            time.sleep(0.03)
        raise AssertionError(f"UpdateManager timed out: {mgr.status()}")

    # 1. Web UI happy path: matching bin/ uses jav-sub-update.zip only (no full zip fetch)
    #    and preserves local bin/ffmpeg.exe after hardlinked staging cleanup.
    srv, url, reqs = _make_mock_release_fixture()
    try:
        ws = _seed_install(tmp_path / "w_ok")
        st = _run_web_upgrade(ws, url)
        assert st["state"] == "ready", st
        assert f"/{UPDATE_LIGHT_ARCHIVE_NAME}" in reqs
        assert f"/{UPDATE_ARCHIVE_NAME}" not in reqs
        assert bootstrap.apply_pending_update_if_present(ws.root) == "applied"
        assert (ws.root / "bin" / "ffmpeg.exe").read_bytes() == b"ffmpeg-v1-shared-dll"
        assert (ws.root / "src" / "core" / "paths.py").read_text(encoding="utf-8") == "# paths 1.2.0\n"
        assert (ws.root / "jav-sub.exe").read_bytes() == b"exe-1.2.0"
        assert not (ws.root / "src" / "dead.py").exists()
    finally:
        srv.shutdown()

    # 2. Web UI: changed bin/ skips light archive and downloads full archive directly.
    srv, url, reqs = _make_mock_release_fixture(bin_bytes=b"ffmpeg-v2-upgraded")
    try:
        ws = _seed_install(tmp_path / "w_bin_diff", bin_bytes=b"ffmpeg-v1-old")
        st = _run_web_upgrade(ws, url)
        assert st["state"] == "ready", st
        assert f"/{UPDATE_LIGHT_ARCHIVE_NAME}" not in reqs
        assert f"/{UPDATE_ARCHIVE_NAME}" in reqs
        assert bootstrap.apply_pending_update_if_present(ws.root) == "applied"
        assert (ws.root / "bin" / "ffmpeg.exe").read_bytes() == b"ffmpeg-v2-upgraded"
    finally:
        srv.shutdown()

    # 3. Web UI: HTTP 404 on light archive falls back to full archive.
    srv, url, reqs = _make_mock_release_fixture(light_status=404)
    try:
        ws = _seed_install(tmp_path / "w_404")
        st = _run_web_upgrade(ws, url)
        assert st["state"] == "ready", st
        assert f"/{UPDATE_LIGHT_ARCHIVE_NAME}" in reqs
        assert f"/{UPDATE_ARCHIVE_NAME}" in reqs
    finally:
        srv.shutdown()

    # 4. Web UI: light archive missing a manifest-declared file falls back to full archive.
    srv, url, reqs = _make_mock_release_fixture(
        light_override_files={"launcher.py": b"# incomplete\n"}
    )
    try:
        ws = _seed_install(tmp_path / "w_mismatch")
        st = _run_web_upgrade(ws, url)
        assert st["state"] == "ready", st
        assert f"/{UPDATE_LIGHT_ARCHIVE_NAME}" in reqs
        assert f"/{UPDATE_ARCHIVE_NAME}" in reqs
    finally:
        srv.shutdown()

    # 5. Web UI: light archive SHA-256 mismatch aborts WITHOUT downloading full archive.
    srv, url, reqs = _make_mock_release_fixture(corrupt_light_sha=True)
    try:
        ws = _seed_install(tmp_path / "w_bad_sha")
        st = _run_web_upgrade(ws, url)
        assert st["state"] == "error"
        assert "SHA-256" in st["message"]
        assert f"/{UPDATE_LIGHT_ARCHIVE_NAME}" in reqs
        assert f"/{UPDATE_ARCHIVE_NAME}" not in reqs
    finally:
        srv.shutdown()

    # 6. CLI `--update` parity: happy light path, 404 fallback, mismatch fallback, and SHA-256 abort.
    srv, url, reqs = _make_mock_release_fixture()
    try:
        ws = _seed_install(tmp_path / "c_ok")
        monkeypatch.setattr(bootstrap, "GITHUB_LATEST_RELEASE_URL", url)
        assert bootstrap.run_cli_online_update(ws.root, yes=True) == 0
        assert f"/{UPDATE_LIGHT_ARCHIVE_NAME}" in reqs
        assert f"/{UPDATE_ARCHIVE_NAME}" not in reqs
        assert (ws.root / "bin" / "ffmpeg.exe").read_bytes() == b"ffmpeg-v1-shared-dll"
        assert (ws.root / "src" / "core" / "paths.py").read_text(encoding="utf-8") == "# paths 1.2.0\n"
    finally:
        srv.shutdown()

    srv, url, reqs = _make_mock_release_fixture(light_status=404)
    try:
        ws = _seed_install(tmp_path / "c_404")
        monkeypatch.setattr(bootstrap, "GITHUB_LATEST_RELEASE_URL", url)
        assert bootstrap.run_cli_online_update(ws.root, yes=True) == 0
        assert f"/{UPDATE_LIGHT_ARCHIVE_NAME}" in reqs
        assert f"/{UPDATE_ARCHIVE_NAME}" in reqs
    finally:
        srv.shutdown()

    srv, url, reqs = _make_mock_release_fixture(
        light_override_files={"launcher.py": b"# incomplete\n"}
    )
    try:
        ws = _seed_install(tmp_path / "c_mismatch")
        monkeypatch.setattr(bootstrap, "GITHUB_LATEST_RELEASE_URL", url)
        assert bootstrap.run_cli_online_update(ws.root, yes=True) == 0
        assert f"/{UPDATE_LIGHT_ARCHIVE_NAME}" in reqs
        assert f"/{UPDATE_ARCHIVE_NAME}" in reqs
    finally:
        srv.shutdown()

    srv, url, reqs = _make_mock_release_fixture(corrupt_light_sha=True)
    try:
        ws = _seed_install(tmp_path / "c_bad_sha")
        monkeypatch.setattr(bootstrap, "GITHUB_LATEST_RELEASE_URL", url)
        with pytest.raises(RuntimeError, match="SHA-256"):
            bootstrap.run_cli_online_update(ws.root, yes=True)
        assert f"/{UPDATE_LIGHT_ARCHIVE_NAME}" in reqs
        assert f"/{UPDATE_ARCHIVE_NAME}" not in reqs
    finally:
        srv.shutdown()

    # 7. CLI overlay failure midway MUST keep pending-update.json + staged files for recovery.
    srv, url, reqs = _make_mock_release_fixture()
    try:
        ws = _seed_install(tmp_path / "c_resume")
        monkeypatch.setattr(bootstrap, "GITHUB_LATEST_RELEASE_URL", url)
        real_write = bootstrap.write_bytes_atomic
        tripped = {"done": False}

        def _flaky_write(path: Path, data: bytes) -> None:
            if path.name == "uv.lock" and path.parent == ws.root and not tripped["done"]:
                tripped["done"] = True
                raise PermissionError("simulated lock on uv.lock")
            real_write(path, data)

        monkeypatch.setattr(bootstrap, "write_bytes_atomic", _flaky_write)
        with pytest.raises(PermissionError):
            bootstrap.run_cli_online_update(ws.root, yes=True)
        monkeypatch.setattr(bootstrap, "write_bytes_atomic", real_write)
        assert (ws.root / "tmp" / "updates" / PENDING_UPDATE_FILE).is_file()
        assert bootstrap.apply_pending_update_if_present(ws.root) == "applied"
        assert (ws.root / "jav-sub.exe").read_bytes() == b"exe-1.2.0"
    finally:
        srv.shutdown()

    # 8. Non-dict release-files.json inside light archive triggers clean fallback on both Web & CLI.
    srv, url, reqs = _make_mock_release_fixture(
        light_override_files={RELEASE_INDEX_NAME: b'["not-an-object"]'}
    )
    try:
        ws = _seed_install(tmp_path / "w_list_idx")
        st = _run_web_upgrade(ws, url)
        assert st["state"] == "ready", st
        assert f"/{UPDATE_ARCHIVE_NAME}" in reqs

        reqs.clear()
        ws_cli = _seed_install(tmp_path / "c_list_idx")
        monkeypatch.setattr(bootstrap, "GITHUB_LATEST_RELEASE_URL", url)
        assert bootstrap.run_cli_online_update(ws_cli.root, yes=True) == 0
        assert f"/{UPDATE_ARCHIVE_NAME}" in reqs
    finally:
        srv.shutdown()

    # 9. HTTP 200 empty .sha256 sidecar is rejected in CLI (not treated as missing 404).
    srv, url, _reqs = _make_mock_release_fixture()
    try:
        base_url = url.rsplit("/latest", 1)[0]
        orig_get = bootstrap.http_get_bytes
        monkeypatch.setattr(
            bootstrap,
            "http_get_bytes",
            lambda u, **kw: b"" if u.endswith(".sha256") else orig_get(u, **kw),
        )
        ws = _seed_install(tmp_path / "c_empty_sha")
        monkeypatch.setattr(bootstrap, "GITHUB_LATEST_RELEASE_URL", f"{base_url}/latest")
        with pytest.raises(RuntimeError, match=r"\.sha256"):
            bootstrap.run_cli_online_update(ws.root, yes=True)
    finally:
        srv.shutdown()


def test_cli_online_update_echoes_release_notes_and_bundled_fallback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import io

    # 1. Remote GitHub Markdown release notes are formatted cleanly and printed once before upgrade.
    md_body = (
        "## 本次更新\n\n"
        "### 多显卡并行处理\n"
        "- 新增 `GPU_MAX_WORKERS` 与 **多卡 FIFO** 调度。\n"
        "- 修复若干问题。\n"
    )
    srv, url, _reqs = _make_mock_release_fixture(version="1.2.0", body=md_body)
    try:
        ws = _seed_install(tmp_path / "cli_notes_remote")
        monkeypatch.setattr(bootstrap, "GITHUB_LATEST_RELEASE_URL", url)
        assert bootstrap.run_cli_online_update(ws.root, yes=True) == 0
        out = capsys.readouterr().out
        assert "--- v1.2.0 更新内容 ---" in out
        assert "[多显卡并行处理]" in out
        assert "  - 新增 GPU_MAX_WORKERS 与 多卡 FIFO 调度。" in out
        assert "###" not in out
        assert "**" not in out
        assert "`" not in out
        assert out.count("--- v1.2.0 更新内容 ---") == 1
        assert "已成功升级至 v1.2.0。" in out
    finally:
        srv.shutdown()

    # 2. Empty remote body falls back to echoing bundled release-notes.md after applying update.
    bundled_md = "## 本次更新\n\n### 随包回退\n- 离线仍可查看 `release-notes.md`。\n"
    srv2, url2, _reqs2 = _make_mock_release_fixture(
        version="1.2.1",
        body="",
        extra_files={"src/web/static/release-notes.md": bundled_md.encode("utf-8")},
    )
    try:
        ws2 = _seed_install(tmp_path / "cli_notes_bundled")
        monkeypatch.setattr(bootstrap, "GITHUB_LATEST_RELEASE_URL", url2)
        assert bootstrap.run_cli_online_update(ws2.root, yes=True) == 0
        out2 = capsys.readouterr().out
        assert "已成功升级至 v1.2.1。" in out2
        assert "[随包回退]" in out2
        assert "  - 离线仍可查看 release-notes.md。" in out2
        assert out2.index("已成功升级至 v1.2.1。") < out2.index("[随包回退]")
    finally:
        srv2.shutdown()

    # 3. Unencodable Unicode characters under a GBK console degrade cleanly instead of crashing.
    class _GbkBuffer(io.TextIOWrapper):
        pass

    raw_buf = io.BytesIO()
    gbk_stream = _GbkBuffer(raw_buf, encoding="gbk", errors="strict")
    monkeypatch.setattr("sys.stdout", gbk_stream)
    bootstrap._safe_print_cli("更新完成 \U0001f680 GPU_MAX_WORKERS")
    gbk_stream.flush()
    decoded = raw_buf.getvalue().decode("gbk")
    assert "更新完成" in decoded and "GPU_MAX_WORKERS" in decoded


def test_asr_model_updater_check_race_does_not_clobber_update_or_newer_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading
    import time

    from asr.moss_spec import DEFAULT_ASR_MMPROJ_FILE, DEFAULT_ASR_MODEL_FILE, DEFAULT_ASR_MODEL_REPO
    from core import model_updater as mu_mod
    from core.settings import SettingsManager

    ws = WorkspacePaths(tmp_path / "mu_race_ws")
    ws.ensure_runtime_dirs()
    mgr = mu_mod.AsrModelUpdateManager(ws, SettingsManager(ws))

    def _spec(rev: str) -> mu_mod.AsrModelTargetSpec:
        return mu_mod.AsrModelTargetSpec(
            repo=DEFAULT_ASR_MODEL_REPO,
            revision=rev,
            model_file=DEFAULT_ASR_MODEL_FILE,
            mmproj_file=DEFAULT_ASR_MMPROJ_FILE,
            model_sha256="1" * 64,
            mmproj_sha256="2" * 64,
            model_bytes=10,
            mmproj_bytes=10,
            source="hf_latest",
        )

    monkeypatch.setattr(mu_mod, "get_bundled_asr_spec", lambda: _spec("a" * 40))
    monkeypatch.setattr(mu_mod, "inspect_local_asr_pair", lambda *_a, **_kw: None)

    # 1. A manual check timing out after start_update() must not reset downloading state or allow a second worker.
    check_entered = threading.Event()
    release_check = threading.Event()
    dl_entered = threading.Event()
    release_dl = threading.Event()
    dl_starts: list[int] = []

    def _slow_failing_fetch(*_a: Any, **_kw: Any) -> mu_mod.AsrModelTargetSpec:
        check_entered.set()
        release_check.wait(timeout=5.0)
        raise TimeoutError("stale check timed out")

    def _slow_download(*_a: Any, **_kw: Any) -> tuple[Path, Path]:
        dl_starts.append(1)
        dl_entered.set()
        release_dl.wait(timeout=5.0)
        raise mu_mod.JobCancelledError("stop")

    monkeypatch.setattr(mu_mod, "fetch_hf_asr_latest", _slow_failing_fetch)
    monkeypatch.setattr(mu_mod, "_download_and_stage_pair", _slow_download)

    t_chk = threading.Thread(target=mgr.check_hf_latest)
    t_chk.start()
    assert check_entered.wait(timeout=5.0)

    mgr.start_update()
    assert dl_entered.wait(timeout=5.0)

    release_check.set()
    t_chk.join(timeout=5.0)
    assert mgr.is_updating() is True
    assert mgr.status()["state"] == "downloading"
    mgr.start_update()
    assert dl_starts == [1]

    release_dl.set()
    deadline = time.monotonic() + 5.0
    while mgr.is_updating() and time.monotonic() < deadline:
        time.sleep(0.02)

    # 2. A slower earlier check completing after a newer check must not overwrite the newer revision.
    first_entered = threading.Event()
    release_first = threading.Event()
    call_idx = 0

    def _out_of_order_fetch(*_a: Any, **_kw: Any) -> mu_mod.AsrModelTargetSpec:
        nonlocal call_idx
        call_idx += 1
        if call_idx == 1:
            first_entered.set()
            release_first.wait(timeout=5.0)
            return _spec("c" * 40)
        return _spec("d" * 40)

    monkeypatch.setattr(mu_mod, "fetch_hf_asr_latest", _out_of_order_fetch)
    t1 = threading.Thread(target=mgr.check_hf_latest)
    t1.start()
    assert first_entered.wait(timeout=5.0)
    mgr.check_hf_latest()
    assert mgr.status()["target_revision"] == "d" * 40
    release_first.set()
    t1.join(timeout=5.0)
    assert mgr.status()["target_revision"] == "d" * 40


def test_updater_rate_limit_redirect_fallback_and_friendly_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpx

    from core import updater as upd_mod
    from core.hub import format_network_error
    from core.llama_runtime import PINNED_LLAMACPP_ABI_TAG, PINNED_LLAMACPP_VERSION

    assert (PINNED_LLAMACPP_VERSION, PINNED_LLAMACPP_ABI_TAG) == ("v1.1.1", "b12977")

    ws = WorkspacePaths(tmp_path / "upd_rl_ws")
    ws.ensure_runtime_dirs()
    (ws.root / "pyproject.toml").write_text('[project]\nname = "jav-sub"\nversion = "1.1.4"\n', encoding="utf-8")

    api_url = "https://api.github.com/repos/jaykwok/jav-sub/releases/latest"
    latest_page = "https://github.com/jaykwok/jav-sub/releases/latest"
    scenario: dict[str, Any] = {"api_status": 403, "api_headers": {"x-ratelimit-remaining": "0"}, "api_body": "rate limit exceeded", "redirect_to": "https://github.com/jaykwok/jav-sub/releases/tag/v1.1.5", "page_hits": 0}

    def _handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if url == api_url:
            return httpx.Response(scenario["api_status"], headers=scenario["api_headers"], text=scenario["api_body"])
        if url == latest_page:
            scenario["page_hits"] += 1
            return httpx.Response(302, headers={"location": scenario["redirect_to"]})
        if url == scenario["redirect_to"]:
            return httpx.Response(200, text="<html>release</html>")
        return httpx.Response(404)

    transport = httpx.MockTransport(_handler)
    orig_client = httpx.Client
    monkeypatch.setattr(upd_mod.httpx, "Client", lambda **kw: orig_client(transport=transport, follow_redirects=kw.get("follow_redirects", True)))
    mgr = upd_mod.UpdateManager(ws, release_api_url=api_url, release_latest_page_url=latest_page)

    # 1. Rate-limited 403 falls back to releases/latest redirect and pins all fixed download assets to v1.1.5.
    st = mgr.check_for_updates()
    assert st["state"] == "available"
    assert st["update_available"] is True
    assert st["latest_version"] == "1.1.5"
    assert st["error_detail"] == ""
    assert st["html_url"] == "https://github.com/jaykwok/jav-sub/releases/tag/v1.1.5"
    assert st["download_url"].endswith("/releases/download/v1.1.5/jav-sub-windows-x64.zip")
    assert st["light_download_url"].endswith("/releases/download/v1.1.5/jav-sub-update.zip")
    assert st["manifest_url"].endswith("/releases/download/v1.1.5/release-manifest.json")
    assert scenario["page_hits"] == 1

    # 2. HTTP 429 also uses redirect fallback.
    scenario["api_status"], scenario["api_headers"], scenario["api_body"] = 429, {}, "too many requests"
    st429 = mgr.check_for_updates()
    assert st429["state"] == "available" and scenario["page_hits"] == 2

    # 3. Redirect outside this repository is rejected cleanly with friendly Chinese message + releases link + detail.
    mgr._state["html_url"] = ""
    scenario["api_status"], scenario["api_headers"], scenario["api_body"] = 403, {"retry-after": "60"}, "rate limit"
    scenario["redirect_to"] = "https://github.com/other/repo/releases/tag/v9.9.9"
    st_bad = mgr.check_for_updates()
    assert st_bad["state"] == "error"
    assert "请求过于频繁" in st_bad["message"]
    assert "developer.mozilla.org" not in st_bad["message"]
    assert "Fallback redirect failed" in st_bad["error_detail"]
    assert st_bad["html_url"] == upd_mod.GITHUB_RELEASES_PAGE_URL

    # 4. Plain 403 (no rate-limit header/body) does NOT attempt redirect fallback.
    hits_before = scenario["page_hits"]
    scenario["api_status"], scenario["api_headers"], scenario["api_body"] = 403, {}, "forbidden by proxy"
    st_plain = mgr.check_for_updates()
    assert scenario["page_hits"] == hits_before
    assert st_plain["state"] == "error" and "拒绝访问" in st_plain["message"]
    assert st_plain["error_detail"]

    # 5. Friendly timeout & proxy formatting.
    msg_to, det_to = format_network_error(httpx.ReadTimeout("timed out"), action="检查模型更新")
    msg_px, det_px = format_network_error(httpx.ProxyError("proxy refused"), action="检查更新")
    assert "超时" in msg_to and "ReadTimeout" in det_to
    assert "代理" in msg_px and "ProxyError" in det_px

    # 6. CLI online update allows paused-only state.db (preserving paused rows) while still blocking queued/running jobs.
    import bootstrap
    from core.store import JobStore, NewJobRequest

    vid = tmp_path / "sample-a.mp4"
    vid.write_bytes(b"v")

    cli_ws_paused = _seed_install(tmp_path / "cli_upd_paused")
    st_db = JobStore(cli_ws_paused.web_db_path)
    try:
        paused_ids, _, _ = st_db.submit_batch(
            [NewJobRequest(video_path=vid, output_dir="", mode="ja_only", target_lang="简体中文", backend="llamacpp")],
            paused=True,
        )
    finally:
        st_db.close()
    assert bootstrap._has_unfinished_jobs_in_db(cli_ws_paused.root) is False
    srv_p, url_p, _ = _make_mock_release_fixture(version="1.2.0")
    try:
        monkeypatch.setattr(bootstrap, "GITHUB_LATEST_RELEASE_URL", url_p)
        assert bootstrap.run_cli_online_update(cli_ws_paused.root, yes=True) == 0
    finally:
        srv_p.shutdown()
    st_after = JobStore(cli_ws_paused.web_db_path, recover_interrupted=True)
    try:
        rec_after, _, _, _ = st_after.get_job(paused_ids[0])
        assert rec_after is not None and rec_after["status"] == "paused"
    finally:
        st_after.close()

    cli_ws_queued = WorkspacePaths(tmp_path / "cli_upd_queued")
    cli_ws_queued.ensure_runtime_dirs()
    st_db_q = JobStore(cli_ws_queued.web_db_path)
    try:
        st_db_q.submit_batch(
            [NewJobRequest(video_path=vid, output_dir="", mode="ja_only", target_lang="简体中文", backend="llamacpp")],
            paused=False,
        )
    finally:
        st_db_q.close()
    assert bootstrap._has_unfinished_jobs_in_db(cli_ws_queued.root) is True
    assert bootstrap.run_cli_online_update(cli_ws_queued.root, yes=True) == 1


def test_vulkan_luid_filter_drops_idd_virtual_display_clones() -> None:
    from core.gpu import discovery as gpu_mod

    # 1. Single Intel Arc A770 + Windows IDD virtual display clone (same name/VRAM, different LUID)
    #    must collapse to the 1 real physical GPU matching Vulkan's deviceLUID.
    dxgi_single_plus_idd = [
        {
            "name": "Intel(R) Arc(TM) A770 Graphics",
            "vendor_id": 0x8086,
            "vendor": "intel",
            "total_mb": 16256,
            "free_mb": 14800,
            "used_mb": 1456,
            "device_id": "luid:0:52942",
        },
        {
            "name": "Intel(R) Arc(TM) A770 Graphics",
            "vendor_id": 0x8086,
            "vendor": "intel",
            "total_mb": 16256,
            "free_mb": 14800,
            "used_mb": 1456,
            "device_id": "luid:0:98233",
        },
    ]
    vk_single = [
        {
            "name": "Intel(R) Arc(TM) A770 Graphics",
            "vendor_id": 0x8086,
            "vendor": "intel",
            "device_type": 2,
            "total_mb": 16256,
            "device_id": "luid:0:52942",
        }
    ]
    filtered_one = gpu_mod._filter_dxgi_adapters_by_vulkan(dxgi_single_plus_idd, vk_single)
    assert len(filtered_one) == 1
    assert filtered_one[0]["device_id"] == "luid:0:52942"
    assert filtered_one[0]["free_mb"] == 14800

    # 2. Genuine dual A770 + 1 IDD virtual clone -> keeps exactly the 2 real physical A770s.
    dxgi_dual_plus_idd = [
        *dxgi_single_plus_idd,
        {
            "name": "Intel(R) Arc(TM) A770 Graphics",
            "vendor_id": 0x8086,
            "vendor": "intel",
            "total_mb": 16256,
            "free_mb": 15900,
            "used_mb": 356,
            "device_id": "luid:0:77777",
        },
    ]
    vk_dual = [
        *vk_single,
        {
            "name": "Intel(R) Arc(TM) A770 Graphics",
            "vendor_id": 0x8086,
            "vendor": "intel",
            "device_type": 2,
            "total_mb": 16256,
            "device_id": "luid:0:77777",
        },
    ]
    filtered_two = gpu_mod._filter_dxgi_adapters_by_vulkan(dxgi_dual_plus_idd, vk_dual)
    assert [d["device_id"] for d in filtered_two] == ["luid:0:52942", "luid:0:77777"]

    # 3. Headless discrete Vulkan GPU absent from DXGI is preserved; empty Vulkan list falls back cleanly.
    vk_headless = [
        *vk_single,
        {
            "name": "AMD Radeon RX 7900 XTX",
            "vendor_id": 0x1002,
            "vendor": "amd",
            "device_type": 2,
            "total_mb": 24576,
            "device_id": "luid:0:88888",
        },
    ]
    filtered_headless = gpu_mod._filter_dxgi_adapters_by_vulkan(dxgi_single_plus_idd, vk_headless)
    assert [d["device_id"] for d in filtered_headless] == ["luid:0:52942", "luid:0:88888"]
    assert gpu_mod._filter_dxgi_adapters_by_vulkan(dxgi_single_plus_idd, []) == dxgi_single_plus_idd

    # 4. P2: Incomplete Vulkan LUID coverage (e.g. iGPU has LUID, dGPU exposes UUID only) MUST fall back
    #    conservatively to the full DXGI list so real discrete GPUs are never dropped.
    vk_partial_luid = [
        {
            "name": "Intel UHD Graphics",
            "vendor_id": 0x8086,
            "vendor": "intel",
            "device_type": 1,
            "total_mb": 128,
            "device_id": "luid:0:10001",
        },
        {
            "name": "Intel(R) Arc(TM) A770 Graphics",
            "vendor_id": 0x8086,
            "vendor": "intel",
            "device_type": 2,
            "total_mb": 16256,
            "device_id": "vk:abcdef0123456789abcdef0123456789",
        },
    ]
    assert gpu_mod._filter_dxgi_adapters_by_vulkan(dxgi_single_plus_idd, vk_partial_luid) == dxgi_single_plus_idd


def test_update_manager_check_seq_prevents_stale_check_clobbering_download(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import threading

    from core.updater import UpdateManager

    ws = _seed_install(tmp_path / "upd_seq_race")
    srv, url, _reqs = _make_mock_release_fixture(version="1.9.0")
    try:
        mgr = UpdateManager(paths=ws, release_api_url=url)
        st0 = mgr.check_for_updates()
        assert st0["state"] == "available"

        entered = threading.Event()
        release = threading.Event()
        real_build = __import__("core.updater", fromlist=["build_sync_http_client"]).build_sync_http_client

        class _DelayedClient:
            def __init__(self, inner: Any) -> None:
                self._inner = inner

            def __enter__(self) -> Any:
                self._inner.__enter__()
                return self

            def __exit__(self, *a: Any) -> Any:
                return self._inner.__exit__(*a)

            def get(self, *a: Any, **kw: Any) -> Any:
                entered.set()
                release.wait(timeout=5.0)
                return self._inner.get(*a, **kw)

        import core.updater as upd_mod

        monkeypatch.setattr(upd_mod, "build_sync_http_client", lambda *a, **kw: _DelayedClient(real_build(*a, **kw)))

        stale_thread = threading.Thread(target=mgr.check_for_updates, daemon=True)
        stale_thread.start()
        assert entered.wait(timeout=3.0)

        # Transition into `downloading` while the earlier check is still in flight.
        dl_block = threading.Event()
        monkeypatch.setattr(mgr, "_run_download_and_stage", lambda *_a, **_kw: dl_block.wait(timeout=5.0))
        mgr.start_upgrade()
        assert mgr.is_updating() is True
        assert mgr.status()["state"] == "downloading"

        # Now let the stale check complete -> MUST NOT overwrite `downloading` back to `available`.
        release.set()
        stale_thread.join(timeout=5.0)
        assert mgr.is_updating() is True
        assert mgr.status()["state"] == "downloading"
        dl_block.set()
    finally:
        srv.shutdown()


def test_multitrack_audio_selection_prefers_japanese_main_track_and_maps_ffmpeg(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import subprocess
    import wave

    from core import media as media_mod
    from core.media import AudioStreamInfo, extract_audio_16k_wav, probe_media_info, select_preferred_audio_stream

    s_eng = AudioStreamInfo(stream_index=1, audio_ordinal=0, language="eng", title="English Dub", is_default=True)
    s_jpn_comm = AudioStreamInfo(stream_index=2, audio_ordinal=1, language="jpn", title="Director Commentary", is_comment=True)
    s_jpn_main = AudioStreamInfo(stream_index=3, audio_ordinal=2, language="jpn", title="Japanese 2.0", is_default=False)

    picked = select_preferred_audio_stream([s_eng, s_jpn_comm, s_jpn_main], preferred_lang="ja")
    assert picked == s_jpn_main

    # When no Japanese track exists, keep default non-commentary track.
    s_unk = AudioStreamInfo(stream_index=1, audio_ordinal=0, language="und", is_default=True)
    s_comm = AudioStreamInfo(stream_index=2, audio_ordinal=1, language="und", title="副音声")
    assert select_preferred_audio_stream([s_unk, s_comm], preferred_lang="ja") == s_unk

    # Verify probe_media_info parses ffprobe JSON and selects track #1 (jpn).
    ffprobe_json = json.dumps(
        {
            "format": {"duration": "123.45"},
            "streams": [
                {"index": 0, "codec_type": "video", "codec_name": "h264"},
                {
                    "index": 1,
                    "codec_type": "audio",
                    "codec_name": "aac",
                    "channels": 2,
                    "disposition": {"default": 1, "comment": 0},
                    "tags": {"language": "eng"},
                },
                {
                    "index": 2,
                    "codec_type": "audio",
                    "codec_name": "aac",
                    "channels": 2,
                    "disposition": {"default": 0, "comment": 0},
                    "tags": {"language": "jpn", "title": "日本語"},
                },
            ],
        }
    )
    monkeypatch.setattr(media_mod, "find_media_tool", lambda name, _p=None: Path(f"C:/bin/{name}.exe"))
    monkeypatch.setattr(
        media_mod,
        "run_cancellable_command",
        lambda cmd, **_kw: subprocess.CompletedProcess(cmd, 0, stdout=ffprobe_json, stderr=""),
    )
    info = probe_media_info(tmp_path / "sample-a.mkv")
    assert info.duration_s == pytest.approx(123.45)
    assert len(info.audio_streams) == 2
    assert info.selected_audio is not None and info.selected_audio.audio_ordinal == 1

    # Verify extract_audio_16k_wav passes `-map 0:a:1` when `audio_stream_ordinal=1`.
    captured_cmd: list[str] = []

    def _fake_ffmpeg(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        captured_cmd.extend(cmd)
        out_p = Path(cmd[-1])
        with wave.open(str(out_p), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(b"\x00\x00" * 1600)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(media_mod, "run_cancellable_command", _fake_ffmpeg)
    wav_out = tmp_path / "out.wav"
    extract_audio_16k_wav(tmp_path / "sample-a.mkv", wav_out, audio_stream_ordinal=1)
    assert wav_out.is_file()
    map_idx = captured_cmd.index("-map")
    assert captured_cmd[map_idx + 1] == "0:a:1"


def test_amd_vulkan_gpu_discovery_dxgi_normalization_and_error_classification(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from core import gpu as gpu_mod
    from core.errors import GpuVramBelowMinimumError, classify_job_error
    from core.gpu import discovery as gpu_disc
    from core.settings import SettingsManager

    gib = 1024 * 1024 * 1024
    raw_dxgi = [
        # Integrated Ryzen iGPU listed first
        {
            "name": "AMD Radeon(TM) Graphics",
            "vendor_id": 0x1002,
            "flags": 0,
            "luid": (10, 0),
            "dedicated_bytes": int(0.5 * gib),
            "budget_bytes": int(0.45 * gib),
            "current_usage_bytes": 32 * 1024 * 1024,
        },
        # Discrete AMD GPU listed twice with identical LUID (multi-output)
        {
            "name": "AMD Radeon RX 7800 XT",
            "vendor_id": 0x1002,
            "flags": 0,
            "luid": (20, 0),
            "dedicated_bytes": 16 * gib,
            "budget_bytes": 15 * gib,
            "current_usage_bytes": 512 * 1024 * 1024,
        },
        {
            "name": "AMD Radeon RX 7800 XT",
            "vendor_id": 0x1002,
            "flags": 0,
            "luid": (20, 0),
            "dedicated_bytes": 16 * gib,
            "budget_bytes": 15 * gib,
            "current_usage_bytes": 512 * 1024 * 1024,
        },
        # Software render driver & zero-VRAM adapter must be filtered out
        {
            "name": "Microsoft Basic Render Driver",
            "vendor_id": 0x1414,
            "flags": 0x2,
            "luid": (30, 0),
            "dedicated_bytes": 0,
            "budget_bytes": 8 * gib,
            "current_usage_bytes": 0,
        },
        # Intel discrete GPU (Arc A770 16 GB) & Intel integrated GPU (UHD 770 128 MB)
        {
            "name": "Intel(R) Arc(TM) A770 Graphics",
            "vendor_id": 0x8086,
            "flags": 0,
            "luid": (40, 0),
            "dedicated_bytes": 16 * gib,
            "budget_bytes": 14 * gib,
            "current_usage_bytes": 0,
        },
        {
            "name": "Intel(R) UHD Graphics 770",
            "vendor_id": 0x8086,
            "flags": 0,
            "luid": (50, 0),
            "dedicated_bytes": 128 * 1024 * 1024,
            "budget_bytes": 4 * gib,
            "current_usage_bytes": 0,
        },
    ]

    normalized = gpu_disc._normalize_dxgi_adapters(raw_dxgi)
    assert len(normalized) == 4
    assert all(a["name"] != "Microsoft Basic Render Driver" for a in normalized)

    monkeypatch.setattr(gpu_disc, "_enum_dxgi_hardware_adapters", lambda: normalized)
    vk_devs = gpu_mod.probe_vulkan_gpus(include_non_amd=False)
    amd_devs = [d for d in vk_devs if d.vendor == "amd"]
    assert len(vk_devs) == 3
    assert len(amd_devs) == 2
    assert amd_devs[0].name == "AMD Radeon RX 7800 XT"
    assert amd_devs[0].index == 0
    assert amd_devs[0].total_mb == 16384
    assert amd_devs[0].free_mb == 14848
    assert amd_devs[0].backend == "vulkan" and amd_devs[0].vendor == "amd"
    assert amd_devs[1].name == "AMD Radeon(TM) Graphics" and amd_devs[1].total_mb == 512

    ws = WorkspacePaths(tmp_path / "gpu_sel_ws")
    ws.ensure_runtime_dirs()
    settings = SettingsManager(ws)
    snap_auto = settings.current()

    nv_card = gpu_mod.GpuDeviceInfo(
        index=0, name="RTX 4060 Ti", total_mb=8188, free_mb=7000, used_mb=1188, compute_cap="8.9"
    )
    monkeypatch.setattr(gpu_disc, "probe_nvidia_gpus", lambda: [nv_card])
    assert gpu_mod.probe_gpus(snap_auto)[0].backend == "cuda"
    assert gpu_mod.allow_all_vulkan_discrete_devices(snap_auto) is False

    # Legacy NVIDIA (Pascal GTX 10-series, compute_cap 6.1 < 7.5) automatically falls back to Vulkan in auto mode,
    # and raises a clear error if user explicitly forces GPU_BACKEND=cuda.
    gtx_1080 = gpu_mod.GpuDeviceInfo(
        index=0,
        name="NVIDIA GeForce GTX 1080 Ti",
        total_mb=11264,
        free_mb=10200,
        used_mb=1064,
        driver_version="576.02",
        compute_cap="6.1",
    )
    assert gpu_mod.supports_cuda13(nv_card) is True
    assert gpu_mod.supports_cuda13(gtx_1080) is False
    # R4-1: Legacy NVIDIA name fallback when old drivers omit compute_cap or return N/A (must not misclassify Turing GTX 1660 Ti).
    gtx_1080_na = gpu_mod.GpuDeviceInfo(
        index=0, name="NVIDIA GeForce GTX 1080 Ti", total_mb=11264, free_mb=10200, used_mb=1064, compute_cap="N/A"
    )
    gtx_1080_empty = gpu_mod.GpuDeviceInfo(
        index=0, name="NVIDIA GeForce GTX 1080 Ti", total_mb=11264, free_mb=10200, used_mb=1064, compute_cap=""
    )
    gtx_1660_empty = gpu_mod.GpuDeviceInfo(
        index=0, name="NVIDIA GeForce GTX 1660 Ti", total_mb=8192, free_mb=7200, used_mb=992, compute_cap=""
    )
    assert gpu_mod.supports_cuda13(gtx_1080_na) is False
    assert gpu_mod.supports_cuda13(gtx_1080_empty) is False
    assert gpu_mod.supports_cuda13(gtx_1660_empty) is True

    # Default 5120 MiB floor (Issue #53): admits 6 GB discrete GPUs while rejecting <= 4 GB GPUs
    # with non-isolatable `GpuVramBelowMinimumError`.
    assert gpu_mod.DEFAULT_MIN_PHYSICAL_VRAM_MB == 5120
    assert gpu_mod.RECOMMENDED_LOCAL_LLM_VRAM_MB == 7168
    assert snap_auto.get("GPU_MIN_PHYSICAL_VRAM_MB") == 5120
    gpu_6g = gpu_mod.GpuDeviceInfo(index=0, name="RTX 2060", total_mb=6144, free_mb=5500, used_mb=644, compute_cap="7.5")
    monkeypatch.setattr(gpu_disc, "probe_nvidia_gpus", lambda: [gpu_6g])
    assert gpu_mod.require_cuda_gpu(snapshot=snap_auto).name == "RTX 2060"
    gpu_4g = gpu_mod.GpuDeviceInfo(index=0, name="GTX 1650", total_mb=4096, free_mb=3500, used_mb=596, compute_cap="7.5")
    monkeypatch.setattr(gpu_disc, "probe_nvidia_gpus", lambda: [gpu_4g])
    with pytest.raises(GpuVramBelowMinimumError, match="低于当前最低显存要求 5120 MB"):
        gpu_mod.require_cuda_gpu(snapshot=snap_auto)
    rx_7600_8g = gpu_mod.GpuDeviceInfo(
        index=0, name="AMD Radeon RX 7600", total_mb=7949, free_mb=6800, used_mb=1149, backend="vulkan", vendor="amd"
    )
    monkeypatch.setattr(gpu_disc, "probe_nvidia_gpus", lambda: [])
    monkeypatch.setattr(
        gpu_disc,
        "_enum_dxgi_hardware_adapters",
        lambda: [{"name": rx_7600_8g.name, "vendor_id": 0x1002, "vendor": "amd", "total_mb": 7949, "free_mb": 6800, "used_mb": 1149}],
    )
    assert gpu_mod.require_cuda_gpu(snapshot=snap_auto).name == "AMD Radeon RX 7600"

    monkeypatch.setattr(gpu_disc, "probe_nvidia_gpus", lambda: [gtx_1080])
    monkeypatch.setattr(gpu_disc, "_enum_dxgi_hardware_adapters", lambda: [])
    auto_legacy_nv = gpu_mod.probe_gpus(snap_auto)
    assert len(auto_legacy_nv) == 1
    assert auto_legacy_nv[0].name == "NVIDIA GeForce GTX 1080 Ti"
    assert auto_legacy_nv[0].backend == "vulkan" and auto_legacy_nv[0].vendor == "nvidia"
    assert gpu_mod.allow_all_vulkan_discrete_devices(snap_auto) is True
    with pytest.raises(FatalCudaError, match="不支持 CUDA 13"):
        gpu_mod.require_cuda_gpu(snapshot=snap_auto.with_overrides(GPU_BACKEND="cuda"))

    monkeypatch.setattr(gpu_disc, "_enum_dxgi_hardware_adapters", lambda: normalized)

    # Without NVIDIA GPUs, auto falls back to AMD & Intel discrete Vulkan (AMD dGPU > Intel dGPU > AMD iGPU; 128 MB Intel iGPU excluded).
    monkeypatch.setattr(gpu_disc, "probe_nvidia_gpus", lambda: [])
    auto_vk = gpu_mod.probe_gpus(snap_auto)
    assert [d.name for d in auto_vk] == [
        "AMD Radeon RX 7800 XT",
        "Intel(R) Arc(TM) A770 Graphics",
        "AMD Radeon(TM) Graphics",
    ]
    assert gpu_mod.require_cuda_gpu(min_physical_vram_mb=4096, snapshot=snap_auto).name == "AMD Radeon RX 7800 XT"

    # Intel Arc-only system (plus Intel UHD 128 MB iGPU) automatically discovers Intel Arc A770 on Vulkan.
    intel_only_dxgi = [a for a in normalized if a["vendor"] == "intel"]
    monkeypatch.setattr(gpu_disc, "_enum_dxgi_hardware_adapters", lambda: intel_only_dxgi)
    auto_intel = gpu_mod.probe_gpus(snap_auto)
    assert [d.name for d in auto_intel] == ["Intel(R) Arc(TM) A770 Graphics"]
    assert auto_intel[0].backend == "vulkan" and auto_intel[0].vendor == "intel"

    # A 2 GiB AMD Ryzen BIOS-UMA iGPU must NEVER outrank a 16 GiB Intel Arc or 11 GiB legacy GTX 1080 Ti in DXGI discovery.
    amd_uma_2g = {
        "name": "AMD Radeon(TM) Graphics",
        "vendor_id": 0x1002,
        "vendor": "amd",
        "total_mb": 2048,
        "free_mb": 1900,
        "used_mb": 148,
    }
    monkeypatch.setattr(gpu_disc, "_enum_dxgi_hardware_adapters", lambda: [amd_uma_2g, intel_only_dxgi[0]])
    assert gpu_mod.probe_gpus(snap_auto)[0].name == "Intel(R) Arc(TM) A770 Graphics"

    gtx_dxgi = {
        "name": "NVIDIA GeForce GTX 1080 Ti",
        "vendor_id": 0x10DE,
        "vendor": "nvidia",
        "total_mb": 11264,
        "free_mb": 10200,
        "used_mb": 1064,
    }
    monkeypatch.setattr(gpu_disc, "probe_nvidia_gpus", lambda: [gtx_1080])
    monkeypatch.setattr(gpu_disc, "_enum_dxgi_hardware_adapters", lambda: [amd_uma_2g, gtx_dxgi])
    assert gpu_mod.probe_gpus(snap_auto)[0].name == "NVIDIA GeForce GTX 1080 Ti"
    monkeypatch.setattr(gpu_disc, "probe_nvidia_gpus", lambda: [])

    # Intel iGPU-only system (128 MB) returns no eligible GPUs in auto mode.
    monkeypatch.setattr(gpu_disc, "_enum_dxgi_hardware_adapters", lambda: [intel_only_dxgi[1]])
    assert gpu_mod.probe_gpus(snap_auto) == []

    monkeypatch.setattr(gpu_disc, "_enum_dxgi_hardware_adapters", lambda: normalized)

    # Forced cuda fails when no NVIDIA GPU is present even if AMD/Intel exists.
    snap_cuda = snap_auto.with_overrides(GPU_BACKEND="cuda")
    assert gpu_mod.probe_gpus(snap_cuda) == []
    with pytest.raises(FatalCudaError, match="NVIDIA CUDA"):
        gpu_mod.require_cuda_gpu(snapshot=snap_cuda)

    # Forced vulkan allows all hardware DXGI adapters (discrete tier first: AMD > Intel, then iGPUs).
    snap_vk = snap_auto.with_overrides(GPU_BACKEND="vulkan")
    vk_forced = gpu_mod.probe_gpus(snap_vk)
    assert [d.name for d in vk_forced] == [
        "AMD Radeon RX 7800 XT",
        "Intel(R) Arc(TM) A770 Graphics",
        "AMD Radeon(TM) Graphics",
        "Intel(R) UHD Graphics 770",
    ]

    # Vulkan fatal errors map cleanly to OUT_OF_MEMORY / CUDA_ERROR.
    oom_err = RuntimeError("ggml_vulkan: vk::Device::allocateMemory: ErrorOutOfDeviceMemory")
    assert is_fatal_cuda_error(oom_err)
    assert classify_job_error(oom_err)[0] == "OUT_OF_MEMORY"

    lost_err = RuntimeError("ggml_vulkan: vk::Queue::submit: ErrorDeviceLost")
    assert is_fatal_cuda_error(lost_err)
    assert classify_job_error(lost_err)[0] == "CUDA_ERROR"


def test_hub_vulkan_runtime_selection_legacy_cuda_compat_and_install(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import io
    import os
    import zipfile

    import httpx

    from core import llama_runtime as rt_mod
    from core.gpu import GpuDeviceInfo
    from core.settings import SettingsManager

    ws = WorkspacePaths(tmp_path / "hub_vk_ws")
    ws.ensure_runtime_dirs()
    settings = SettingsManager(ws)

    # 1. Legacy CUDA install-meta.json (without `backend` key) stays ready for CUDA without re-download,
    #    while Vulkan backend detects `backend_mismatch`.
    rt_dir = ws.runtime_llama_dir
    rt_dir.mkdir(parents=True, exist_ok=True)
    server_name = "llama-server.exe" if os.name == "nt" else "llama-server"
    (rt_dir / server_name).write_bytes(b"srv")
    for dll in ("ggml.dll", "ggml-base.dll", "ggml-cuda.dll", "llama.dll", "cublas64_13.dll"):
        (rt_dir / dll).write_bytes(b"dll")
    (rt_dir / "install-meta.json").write_text(
        json.dumps({"version": rt_mod.PINNED_LLAMACPP_VERSION, "tag": rt_mod.PINNED_LLAMACPP_ABI_TAG, "cudart_installed": True}),
        encoding="utf-8",
    )
    assert rt_mod._runtime_missing_reason(rt_dir, backend="cuda", require_ggml_dlls=True) is None
    if os.name == "nt":
        assert rt_mod._runtime_missing_reason(rt_dir, backend="vulkan", require_ggml_dlls=True) == "backend_mismatch"

    # 2. Strict discrete GPU filtering (single source of truth in core.gpu):
    #    IGPU with 32 GiB shared RAM must NOT beat discrete GPUs; AMD & Intel discrete GPUs are accepted
    #    in auto mode (AMD ranked first), while other discrete GPUs (e.g. legacy NVIDIA) require allow_non_amd_vulkan=True.
    from core import gpu as gpu_mod

    assert rt_mod.select_ggml_discrete_devices is gpu_mod.select_ggml_discrete_devices
    assert rt_mod.runtime_spec_for_backend("cuda").display_name == "CUDA"
    assert rt_mod.runtime_spec_for_backend("cuda").server_args == ()
    assert rt_mod.runtime_spec_for_backend("vulkan").display_name == "Vulkan"
    assert rt_mod.runtime_spec_for_backend("vulkan").server_args == ("-fa", "on", "-sm", "none")

    raw_ggml_devs = [
        {"name": "Vulkan0", "description": "AMD Radeon(TM) Graphics", "type": 3, "total_mb": 32768, "free_mb": 28000},
        {"name": "Vulkan1", "description": "AMD Radeon RX 7800 XT", "type": 1, "total_mb": 16368, "free_mb": 14800},
        {"name": "Vulkan2", "description": "Intel(R) Arc(TM) A770", "type": 1, "total_mb": 16384, "free_mb": 15000},
        {"name": "Vulkan3", "description": "NVIDIA GeForce GTX 1060", "type": 1, "total_mb": 6144, "free_mb": 5600},
    ]
    sel_auto, primary_auto = gpu_mod.select_ggml_discrete_devices(
        raw_ggml_devs, backend="vulkan", allow_non_amd_vulkan=False
    )
    # Auto mode accepts AMD & Intel discrete GPUs (same 16 GiB tier -> AMD ranked first), excludes iGPU and NVIDIA-on-Vulkan.
    assert [d["name"] for d in sel_auto] == ["Vulkan1", "Vulkan2"]
    assert primary_auto == "Vulkan1"

    # R4-2: Shared GiB-tier ranking keeps DXGI pre-check and GGML runtime selection aligned
    # (a 2 GiB discrete AMD card must NOT outrank a 16 GiB Intel Arc or 11 GiB GTX 1080 Ti).
    mixed_small_amd_vs_arc = [
        {"name": "Vulkan0", "description": "AMD Radeon RX 550", "type": 1, "total_mb": 2048, "free_mb": 1800},
        {"name": "Vulkan1", "description": "Intel(R) Arc(TM) A770", "type": 1, "total_mb": 16384, "free_mb": 15000},
    ]
    sel_mixed_arc, pri_mixed_arc = gpu_mod.select_ggml_discrete_devices(
        mixed_small_amd_vs_arc, backend="vulkan", allow_non_amd_vulkan=False
    )
    assert pri_mixed_arc == "Vulkan1" and [d["name"] for d in sel_mixed_arc] == ["Vulkan1", "Vulkan0"]

    mixed_small_amd_vs_gtx = [
        {"name": "Vulkan0", "description": "AMD Radeon RX 550", "type": 1, "total_mb": 2048, "free_mb": 1800},
        {"name": "Vulkan1", "description": "NVIDIA GeForce GTX 1080 Ti", "type": 1, "total_mb": 11264, "free_mb": 10000},
    ]
    sel_mixed_gtx, pri_mixed_gtx = gpu_mod.select_ggml_discrete_devices(
        mixed_small_amd_vs_gtx, backend="vulkan", allow_non_amd_vulkan=True
    )
    assert pri_mixed_gtx == "Vulkan1" and [d["name"] for d in sel_mixed_gtx] == ["Vulkan1", "Vulkan0"]

    gpu_info = gpu_mod.ggml_device_to_gpu_info(sel_auto[0], index=0)
    assert gpu_info.runtime_name == "Vulkan1"
    assert gpu_info.memory_kind == "dedicated"
    assert gpu_info.backend == "vulkan" and gpu_info.vendor == "amd"
    assert gpu_info.total_mb == 16368 and gpu_info.free_mb == 14800 and gpu_info.used_mb == 1568

    # MOSS audio encoder reuses the exact same discrete selector (AMD Vulkan1 ranked ahead of Intel Vulkan0; Intel alone works in auto).
    import types
    import asr.moss_ggml_engine as moss_mod

    fake_libs = types.SimpleNamespace(
        ggml_base=types.SimpleNamespace(
            ggml_backend_dev_init=lambda dev, _p: f"backend:{dev}",
            ggml_backend_get_default_buffer_type=lambda backend: f"buft:{backend}",
        ),
        ggml=types.SimpleNamespace(),
    )
    mixed_collected = [
        (
            {"name": "Vulkan0", "description": "Intel(R) Arc(TM) A770", "type": 1, "backend": "vulkan", "total_mb": 16384, "free_mb": 15000},
            "dev_intel",
        ),
        (
            {"name": "Vulkan1", "description": "AMD Radeon RX 7800 XT", "type": 1, "backend": "vulkan", "total_mb": 16368, "free_mb": 14800},
            "dev_amd",
        ),
        (
            {"name": "Vulkan2", "description": "NVIDIA GeForce GTX 1060", "type": 1, "backend": "vulkan", "total_mb": 6144, "free_mb": 5600},
            "dev_nv_vk",
        ),
    ]
    monkeypatch.setattr(moss_mod, "_collect_ggml_gpu_devices", lambda _libs: mixed_collected)
    monkeypatch.setattr(moss_mod.MossAudioEncoderGgml, "_load_mmproj_weights", lambda self: None)
    enc_auto = moss_mod.MossAudioEncoderGgml(fake_libs, tmp_path / "mmproj.gguf", allow_non_amd_vulkan=False)
    assert enc_auto.device_name == "Vulkan1" and enc_auto.gpu_dev == "dev_amd"

    # Intel Arc-only works automatically in auto mode.
    monkeypatch.setattr(moss_mod, "_collect_ggml_gpu_devices", lambda _libs: [mixed_collected[0]])
    enc_intel_auto = moss_mod.MossAudioEncoderGgml(fake_libs, tmp_path / "mmproj.gguf", allow_non_amd_vulkan=False)
    assert enc_intel_auto.device_name == "Vulkan0" and enc_intel_auto.gpu_dev == "dev_intel"

    # Non-AMD/Intel Vulkan (e.g. NVIDIA GTX 1060 on Vulkan) requires explicit GPU_BACKEND=vulkan (allow_non_amd_vulkan=True).
    monkeypatch.setattr(moss_mod, "_collect_ggml_gpu_devices", lambda _libs: [mixed_collected[2]])
    with pytest.raises(RuntimeError, match="ggml GPU 设备不可用"):
        moss_mod.MossAudioEncoderGgml(fake_libs, tmp_path / "mmproj.gguf", allow_non_amd_vulkan=False)
    enc_forced = moss_mod.MossAudioEncoderGgml(fake_libs, tmp_path / "mmproj.gguf", allow_non_amd_vulkan=True)
    assert enc_forced.device_name == "Vulkan2" and enc_forced.gpu_dev == "dev_nv_vk"

    # Model updater default trial-load runs in an isolated subprocess and forwards `allow_non_amd_vulkan`.
    from core import model_updater as mu_mod

    seen_trial_flags: list[bool] = []

    def _fake_subproc_trial(
        _rt_dir: Path,
        _model_path: Path,
        _mmproj_path: Path,
        *,
        gpu_index: int = 0,
        backend: str = "",
        allow_non_amd_vulkan: bool = False,
        timeout_s: float = 120.0,
        **_extra: object,
    ) -> None:
        del gpu_index, backend, timeout_s, _extra
        seen_trial_flags.append(bool(allow_non_amd_vulkan))

    monkeypatch.setattr(mu_mod, "trial_load_asr_model_subprocess", _fake_subproc_trial)
    upd_mgr = mu_mod.AsrModelUpdateManager(ws, settings)
    upd_mgr._default_trial_load(rt_dir, tmp_path / "m.gguf", tmp_path / "mmproj.gguf")
    settings.save({"GPU_BACKEND": "vulkan"})
    upd_mgr._default_trial_load(rt_dir, tmp_path / "m.gguf", tmp_path / "mmproj.gguf")
    settings.save({"GPU_BACKEND": "auto"})
    assert seen_trial_flags == [False, True]

    intel_only = [raw_ggml_devs[2]]
    sel_intel_auto, primary_intel_auto = rt_mod.select_ggml_discrete_devices(
        intel_only, backend="vulkan", allow_non_amd_vulkan=False
    )
    assert [d["name"] for d in sel_intel_auto] == ["Vulkan2"] and primary_intel_auto == "Vulkan2"

    nv_vk_only = [raw_ggml_devs[3]]
    assert rt_mod.select_ggml_discrete_devices(nv_vk_only, backend="vulkan", allow_non_amd_vulkan=False) == ([], "")
    sel_forced, primary_forced = rt_mod.select_ggml_discrete_devices(
        nv_vk_only, backend="vulkan", allow_non_amd_vulkan=True
    )
    assert [d["name"] for d in sel_forced] == ["Vulkan3"] and primary_forced == "Vulkan3"

    # IGPU-only system yields zero discrete GPUs (both AMD and Intel iGPUs).
    assert rt_mod.select_ggml_discrete_devices([raw_ggml_devs[0]], backend="vulkan", allow_non_amd_vulkan=True) == ([], "")

    # Non-zero exit code from subprocess ggml probe must fail loudly even with stdout.
    import subprocess as sp_mod

    orig_run = rt_mod.subprocess.run
    monkeypatch.setattr(
        rt_mod.subprocess,
        "run",
        lambda cmd, **_kw: sp_mod.CompletedProcess(
            cmd,
            1,
            stdout=f'{rt_mod.GGML_PROBE_JSON_PREFIX}{{"ok": true, "devices": []}}\n',
            stderr="crash",
        ),
    )
    with pytest.raises(FatalCudaError, match="异常退出"):
        rt_mod.probe_ggml_discrete_gpus(rt_dir, backend="vulkan")
    monkeypatch.setattr(rt_mod.subprocess, "run", orig_run)

    # 3. Full mocked Vulkan install downloads only the single Vulkan zip (no cudart), probes discrete GPUs,
    #    and writes backend metadata without persisting stale `primary_device`.
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(server_name, b"vk-server")
        for dll in ("ggml.dll", "ggml-base.dll", "ggml-vulkan.dll", "llama.dll"):
            zf.writestr(dll, b"vk-dll")
    vk_zip_bytes = buf.getvalue()
    vk_zip_sha = hashlib.sha256(vk_zip_bytes).hexdigest()

    fake_vk_spec = rt_mod.PinnedRuntimeSpec(
        version=rt_mod.PINNED_LLAMACPP_VERSION,
        tag=rt_mod.PINNED_LLAMACPP_ABI_TAG,
        archive_name="llama-b12977-bin-win-vulkan-x64.zip",
        archive_url="https://mock.local/llama-b12977-bin-win-vulkan-x64.zip",
        archive_sha256=vk_zip_sha,
        cudart_name="",
        cudart_url="",
        cudart_sha256="",
        backend="vulkan",
        display_name="Vulkan",
        size_hint="~37 MB",
    )
    monkeypatch.setattr(rt_mod, "PINNED_VULKAN_RUNTIME", fake_vk_spec)

    amd_gpu = GpuDeviceInfo(
        index=0,
        name="AMD Radeon RX 7800 XT",
        total_mb=16368,
        free_mb=14800,
        used_mb=1568,
        backend="vulkan",
        vendor="amd",
    )
    monkeypatch.setattr(rt_mod, "probe_gpus", lambda _snap=None: [amd_gpu])

    downloaded_urls: list[str] = []

    def _mock_handler(req: httpx.Request) -> httpx.Response:
        downloaded_urls.append(str(req.url))
        if str(req.url) == fake_vk_spec.archive_url:
            return httpx.Response(200, content=vk_zip_bytes, headers={"Content-Length": str(len(vk_zip_bytes))})
        return httpx.Response(404)

    monkeypatch.setattr(
        rt_mod,
        "build_sync_http_client",
        lambda *_a, **_kw: httpx.Client(transport=httpx.MockTransport(_mock_handler)),
    )
    monkeypatch.setattr(
        rt_mod,
        "probe_ggml_discrete_gpus",
        lambda _rt_dir, **_kw: (sel_auto, primary_auto),
    )

    snap = settings.current()
    installed_dir = rt_mod.ensure_llama_runtime(ws, snap, require_ggml_dlls=True)
    assert installed_dir == rt_dir
    assert downloaded_urls == [fake_vk_spec.archive_url]
    meta = json.loads((rt_dir / "install-meta.json").read_text(encoding="utf-8"))
    assert meta["backend"] == "vulkan"
    assert "primary_device" not in meta
    assert meta["devices"] == [
        "Vulkan1: AMD Radeon RX 7800 XT (16368 MiB, 14800 MiB free)",
        "Vulkan2: Intel(R) Arc(TM) A770 (16384 MiB, 15000 MiB free)",
    ]
    assert meta["cudart_installed"] is False
    assert rt_mod.check_llama_runtime_ready(ws, snap) == (True, None)


def test_download_progress_logger_xet_dual_progress_throttle_retry_cancel_and_bg_wait(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import logging
    import threading
    import types

    import httpx
    from huggingface_hub.utils._xet_progress_reporting import XetDownloadProgressReporter

    from core import hub as hub_mod
    from core import model_updater as mu_mod
    from core.errors import AppError, JobCancelledError
    from core.settings import SettingsManager

    # 1. Throttling rules: >= 5% step, >= 1s min interval, <= 30s slow heartbeat, no duplicate on idle.
    clock_now = [100.0]
    logs: list[str] = []
    mib = 1024 * 1024
    total_100 = 100 * mib
    pl = hub_mod.DownloadProgressLogger("本地翻译模型", logs.append, total_bytes=total_100, clock=lambda: clock_now[0])
    pl.emit_start(total_100)
    assert len(logs) == 1 and "100 MiB" in logs[0]

    # < 1s min interval suppresses even a 10% jump.
    clock_now[0] = 100.5
    pl.update(done_bytes=10 * mib, total_bytes=total_100)
    assert len(logs) == 1

    # >= 1s and >= 5% emits progress with percentage, size, and speed.
    clock_now[0] = 102.0
    pl.update(done_bytes=20 * mib, total_bytes=total_100)
    assert len(logs) == 2 and "20%" in logs[-1] and "20 MiB / 100 MiB" in logs[-1] and "MiB/s" in logs[-1]

    # < 5% jump within < 30s is suppressed.
    clock_now[0] = 110.0
    pl.update(done_bytes=22 * mib, total_bytes=total_100)
    assert len(logs) == 2

    # Slow download: after >= 30s with new bytes, emits heartbeat.
    clock_now[0] = 133.0
    pl.update(done_bytes=23 * mib, total_bytes=total_100)
    assert len(logs) == 3 and "23%" in logs[-1]

    # No new bytes after another 40s must NOT emit duplicate line.
    clock_now[0] = 175.0
    pl.update(done_bytes=23 * mib, total_bytes=total_100)
    assert len(logs) == 3

    # Near-completion (99.6%) must floor to 99%, never rounding up to 100% before completion/verification.
    clock_now[0] = 177.0
    pl.update(done_bytes=996 * 1024 * 1024, total_bytes=1000 * 1024 * 1024)
    assert "99%" in logs[-1] and "100%" not in logs[-1]

    # 2. Unknown total size + resume baseline.
    unk_logs: list[str] = []
    clock_now[0] = 200.0
    unk = hub_mod.DownloadProgressLogger("测试权重", unk_logs.append, clock=lambda: clock_now[0])
    unk.emit_start(0)
    clock_now[0] = 231.0
    unk.update(done_bytes=12 * mib, total_bytes=0)
    assert len(unk_logs) == 2 and "已下载 12 MiB" in unk_logs[-1]

    # 3. Real `XetDownloadProgressReporter` dual-progress sequence:
    #    transfer 30/100 -> bytes 50/100 + transfer 37/100 -> bytes 100/100 -> transfer 65/100
    #    must report 50% from file reconstruction, speed from network transfer, and never drop to 65%.
    xet_logs: list[str] = []
    clock_now[0] = 300.0
    xet_pl = hub_mod.DownloadProgressLogger("本地翻译模型", xet_logs.append, clock=lambda: clock_now[0])
    tqdm_cls = hub_mod._make_hf_progress_tqdm_class(xet_pl)
    with XetDownloadProgressReporter(
        reconstruction_desc="model: reconstructing",
        transfer_desc="model: downloading",
        total=total_100,
        log_level=logging.INFO,
        name="test.xet",
        tqdm_class=tqdm_cls,
    ) as reporter:
        assert reporter._aggregated is True
        clock_now[0] = 302.0
        reporter.update_progress(
            types.SimpleNamespace(
                total_bytes=total_100,
                total_bytes_completed=0,
                total_bytes_completion_rate=0.0,
                total_transfer_bytes_completed=30 * mib,
                total_transfer_bytes_completion_rate=15.0 * mib,
            )
        )
        clock_now[0] = 304.0
        reporter.update_progress(
            types.SimpleNamespace(
                total_bytes=total_100,
                total_bytes_completed=50 * mib,
                total_bytes_completion_rate=25.0 * mib,
                total_transfer_bytes_completed=37 * mib,
                total_transfer_bytes_completion_rate=10.0 * mib,
            )
        )
        clock_now[0] = 306.0
        reporter.update_progress(
            types.SimpleNamespace(
                total_bytes=total_100,
                total_bytes_completed=100 * mib,
                total_bytes_completion_rate=25.0 * mib,
                total_transfer_bytes_completed=37 * mib,
                total_transfer_bytes_completion_rate=0.0,
            )
        )
        clock_now[0] = 308.0
        reporter.update_progress(
            types.SimpleNamespace(
                total_bytes=total_100,
                total_bytes_completed=100 * mib,
                total_bytes_completion_rate=0.0,
                total_transfer_bytes_completed=65 * mib,
                total_transfer_bytes_completion_rate=14.0 * mib,
            )
        )
    xet_pl.emit_done(verified=False)
    assert xet_logs[0].startswith("正在下载本地翻译模型")
    assert any("50%" in line and "50 MiB / 100 MiB" in line for line in xet_logs)
    assert not any("65%" in line for line in xet_logs)
    assert xet_logs[-1] == "本地翻译模型下载完成"

    # Simultaneous first-tick Xet reconstruction (50 MiB) + smaller transfer (10 MiB) at t=2s:
    # must NOT display inflated 25.0 MiB/s reconstruction speed before transfer bytes arrive.
    sim_logs: list[str] = []
    clock_now[0] = 350.0
    sim_pl = hub_mod.DownloadProgressLogger("本地翻译模型", sim_logs.append, clock=lambda: clock_now[0])
    sim_cls = hub_mod._make_hf_progress_tqdm_class(sim_pl)
    with XetDownloadProgressReporter(
        reconstruction_desc="model: reconstructing",
        transfer_desc="model: downloading",
        total=total_100,
        log_level=logging.INFO,
        name="test.xet.sim",
        tqdm_class=sim_cls,
    ) as sim_rep:
        clock_now[0] = 352.0
        sim_rep.update_progress(
            types.SimpleNamespace(
                total_bytes=total_100,
                total_bytes_completed=50 * mib,
                total_bytes_completion_rate=25.0 * mib,
                total_transfer_bytes_completed=10 * mib,
                total_transfer_bytes_completion_rate=5.0 * mib,
            )
        )
        clock_now[0] = 354.0
        sim_rep.update_progress(
            types.SimpleNamespace(
                total_bytes=total_100,
                total_bytes_completed=60 * mib,
                total_bytes_completion_rate=5.0 * mib,
                total_transfer_bytes_completed=20 * mib,
                total_transfer_bytes_completion_rate=5.0 * mib,
            )
        )
    assert any("50%" in line and "MiB/s" not in line for line in sim_logs)
    assert any("60%" in line and "2.5 MiB/s" in line for line in sim_logs)
    assert not any("25.0 MiB/s" in line for line in sim_logs)

    # HTTP retry rewind via tqdm negative update emits a single retry line without backwards percentages.
    rw_logs: list[str] = []
    clock_now[0] = 400.0
    rw_pl = hub_mod.DownloadProgressLogger("本地翻译模型", rw_logs.append, clock=lambda: clock_now[0])
    rw_cls = hub_mod._make_hf_progress_tqdm_class(rw_pl)
    bar = rw_cls(total=total_100, initial=0)
    clock_now[0] = 402.0
    bar.update(40 * mib)
    bar.update_transfer(40 * mib)
    bar.update(-40 * mib)
    bar.update_transfer(-40 * mib)
    assert sum("正在重试" in line for line in rw_logs) == 1

    # 4. Cache hit in `resolve_gguf_files` produces ZERO download logs.
    ws = WorkspacePaths(tmp_path / "prog_ws")
    ws.ensure_runtime_dirs()
    snap = SettingsManager(ws).current()
    cached_dir = ws.models_dir / hub_mod.repo_dir_slug("org/repo")
    cached_dir.mkdir(parents=True, exist_ok=True)
    (cached_dir / "model.gguf").write_bytes(b"cached-gguf")
    cache_logs: list[str] = []
    out_cached = hub_mod.resolve_gguf_files(
        ws,
        snap,
        "org/repo",
        ("model.gguf",),
        file_labels=("本地翻译模型",),
        on_status=cache_logs.append,
    )
    assert out_cached == [(cached_dir / "model.gguf").resolve()]
    assert cache_logs == []

    # Active download in `resolve_gguf_files` passes `tqdm_class` to `hf_hub_download`, reports completion,
    # and respects `cancel_event` immediately after download without falsely reporting completion.
    import huggingface_hub as hf_hub_mod

    dl_logs: list[str] = []
    dl_file = tmp_path / "downloaded-hymt.gguf"
    dl_file.write_bytes(b"GGUF-DATA")

    def _fake_hf_dl(**kw: Any) -> str:
        tcls = kw["tqdm_class"]
        with tcls(total=total_100, initial=0) as bar:
            bar.update(total_100)
        return str(dl_file)

    monkeypatch.setattr(hf_hub_mod, "hf_hub_download", _fake_hf_dl)
    out_dl = hub_mod.resolve_gguf_files(
        ws,
        snap,
        "org/new-repo",
        ("hymt.gguf",),
        file_labels=("本地翻译模型",),
        on_status=dl_logs.append,
    )
    assert out_dl == [dl_file.resolve()]
    assert dl_logs[0].startswith("正在下载本地翻译模型")
    assert dl_logs[-1] == "本地翻译模型下载完成"

    cancel_after_ev = threading.Event()
    cancel_after_logs: list[str] = []

    def _fake_hf_dl_cancel(**kw: Any) -> str:
        tcls = kw["tqdm_class"]
        with tcls(total=total_100, initial=0) as bar:
            cancel_after_ev.set()
            bar.update(10 * mib)
        return str(dl_file)

    monkeypatch.setattr(hf_hub_mod, "hf_hub_download", _fake_hf_dl_cancel)
    with pytest.raises(JobCancelledError):
        hub_mod.resolve_gguf_files(
            ws,
            snap,
            "org/cancel-repo",
            ("hymt.gguf",),
            file_labels=("本地翻译模型",),
            cancel_event=cancel_after_ev,
            on_status=cancel_after_logs.append,
        )
    assert not any("下载完成" in line for line in cancel_after_logs)

    # 5. `stream_download_verified`: retry emits on_retry and succeeds with verified done;
    #    hash mismatch and cancellation never report completion and cancellation never retries.
    payload = b"hello-verified-payload"
    payload_sha = hashlib.sha256(payload).hexdigest()
    attempts_seen = [0]

    def _retry_handler(_req: httpx.Request) -> httpx.Response:
        attempts_seen[0] += 1
        if attempts_seen[0] == 1:
            return httpx.Response(503)
        return httpx.Response(200, content=payload, headers={"Content-Length": str(len(payload))})

    from core import llama_runtime as rt_mod

    monkeypatch.setattr(hub_mod.time, "sleep", lambda _s: None)
    retry_logs: list[str] = []
    with httpx.Client(transport=httpx.MockTransport(_retry_handler)) as client:
        rt_mod._download_verified_zip(
            client,
            "https://mock.local/runtime.zip",
            tmp_path / "rt.zip",
            payload_sha,
            label="Vulkan 推理引擎",
            on_status=retry_logs.append,
        )
    assert attempts_seen[0] == 2
    assert any("正在重试（第 2/3 次）" in line for line in retry_logs)
    assert retry_logs[-1] == "Vulkan 推理引擎下载完成，校验通过"

    bad_logs: list[str] = []
    with httpx.Client(
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, content=b"corrupt"))
    ) as client:
        with pytest.raises(AppError) as exc_info:
            rt_mod._download_verified_zip(
                client,
                "https://mock.local/bad.zip",
                tmp_path / "bad.zip",
                payload_sha,
                label="Vulkan 推理引擎",
                on_status=bad_logs.append,
            )
    assert "SHA-256 校验不匹配" in str(exc_info.value)
    assert not any("下载完成" in line for line in bad_logs)

    cancel_ev = threading.Event()
    cancel_ev.set()
    cancel_logs: list[str] = []
    cancel_hits = [0]

    def _never_called(_r: httpx.Request) -> httpx.Response:
        cancel_hits[0] += 1
        return httpx.Response(200, content=payload)

    with httpx.Client(transport=httpx.MockTransport(_never_called)) as client:
        with pytest.raises(JobCancelledError):
            rt_mod._download_verified_zip(
                client,
                "https://mock.local/cancel.zip",
                tmp_path / "cancel.zip",
                payload_sha,
                label="Vulkan 推理引擎",
                cancel_event=cancel_ev,
                on_status=cancel_logs.append,
            )
    assert cancel_hits[0] == 0
    assert not any("正在重试" in line or "下载完成" in line for line in cancel_logs)

    # 6. `ensure_asr_model_pair` logs per-file start & verified completion without touching modal `on_progress`.
    asr_m = b"moss-main-bytes"
    asr_p = b"moss-proj-bytes"
    fake_spec = mu_mod.AsrModelTargetSpec(
        repo=mu_mod.DEFAULT_ASR_MODEL_REPO,
        revision="a" * 40,
        model_file=mu_mod.DEFAULT_ASR_MODEL_FILE,
        mmproj_file=mu_mod.DEFAULT_ASR_MMPROJ_FILE,
        model_sha256=hashlib.sha256(asr_m).hexdigest(),
        mmproj_sha256=hashlib.sha256(asr_p).hexdigest(),
        model_bytes=len(asr_m),
        mmproj_bytes=len(asr_p),
        source="bundled",
    )
    monkeypatch.setattr(mu_mod, "get_bundled_asr_spec", lambda: fake_spec)

    def _asr_http(req: httpx.Request) -> httpx.Response:
        body = asr_m if req.url.path.endswith(f"/{mu_mod.DEFAULT_ASR_MODEL_FILE}") else asr_p
        return httpx.Response(200, content=body, headers={"Content-Length": str(len(body))})

    monkeypatch.setattr(
        mu_mod,
        "build_sync_http_client",
        lambda *_a, **_kw: httpx.Client(transport=httpx.MockTransport(_asr_http)),
    )
    asr_logs: list[str] = []
    mu_mod.ensure_asr_model_pair(ws, snap, on_status=asr_logs.append)
    assert any("正在下载语音识别模型" in line for line in asr_logs)
    assert any("语音识别模型下载完成，校验通过" == line for line in asr_logs)
    assert any("正在下载音频投影模型" in line for line in asr_logs)
    assert any("音频投影模型下载完成，校验通过" == line for line in asr_logs)

    # 7. Background prefetch lock wait in `ensure_llama_runtime` emits the waiting message exactly once.
    bg_logs: list[str] = []
    bg_seen = threading.Event()
    rt_dir = ws.runtime_llama_dir
    rt_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(rt_mod, "_runtime_missing_reason", lambda *_a, **_kw: None)
    monkeypatch.setattr(rt_mod, "select_runtime_spec", lambda *_a, **_kw: (rt_mod.PINNED_VULKAN_RUNTIME, []))

    with rt_mod._RUNTIME_LOCK:
        rt_mod._RUNTIME_INSTALLING = True

    def _on_bg_status(msg: str) -> None:
        bg_logs.append(msg)
        bg_seen.set()

    def _release_once_waiting() -> None:
        bg_seen.wait(timeout=2.0)
        with rt_mod._RUNTIME_LOCK:
            rt_mod._RUNTIME_INSTALLING = False
            rt_mod._RUNTIME_LOCK.notify_all()

    t_rel = threading.Thread(target=_release_once_waiting, daemon=True)
    t_rel.start()
    try:
        got_dir = rt_mod.ensure_llama_runtime(ws, snap, on_status=_on_bg_status)
        assert got_dir == rt_dir
    finally:
        with rt_mod._RUNTIME_LOCK:
            rt_mod._RUNTIME_INSTALLING = False
            rt_mod._RUNTIME_LOCK.notify_all()
        t_rel.join(timeout=2.0)
    assert bg_logs == ["本地 Vulkan 推理运行库正在后台下载，等待准备完成..."]


def test_sequential_read_selection_fallback_progress_and_wav_validation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import struct
    import subprocess
    import wave

    from core import media as media_mod
    from core.errors import AppError

    def _write_valid_wav(path: Path, n_samples: int = 1600) -> None:
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(b"\x01\x00" * n_samples)

    # 1. probe_media_info & should_use_sequential_audio_read distinguish MP4/MOV video, audio-only, attached_pic, MKV.
    monkeypatch.setattr(media_mod, "find_media_tool", lambda name, _p=None: Path(f"C:/bin/{name}.exe"))

    def _probe_with(payload: dict[str, Any]) -> media_mod.MediaProbeInfo:
        monkeypatch.setattr(
            media_mod,
            "run_cancellable_command",
            lambda cmd, **_kw: subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr=""),
        )
        return media_mod.probe_media_info(tmp_path / "sample-a.mp4")

    mp4_video = _probe_with(
        {
            "format": {"duration": "120.0", "format_name": "mov,mp4,m4a,3gp,3g2,mj2"},
            "streams": [
                {"index": 0, "codec_type": "video", "disposition": {"attached_pic": 0}},
                {"index": 1, "codec_type": "audio", "channels": 2, "duration": "119.5"},
                {"index": 2, "codec_type": "audio", "channels": 2, "duration": "N/A"},
                {"index": 3, "codec_type": "audio", "channels": 2, "duration": "NaN"},
                {"index": 4, "codec_type": "audio", "channels": 2, "duration": "inf"},
                {"index": 5, "codec_type": "audio", "channels": 2},
            ],
        }
    )
    assert mp4_video.has_video_stream is True
    assert media_mod.should_use_sequential_audio_read(mp4_video) is True
    assert mp4_video.audio_streams[0].duration_s == pytest.approx(119.5)
    assert [s.duration_s for s in mp4_video.audio_streams[1:]] == [None, None, None, None]

    mp4_audio_only = _probe_with(
        {
            "format": {"duration": "120.0", "format_name": "mov,mp4,m4a,3gp,3g2,mj2"},
            "streams": [{"index": 0, "codec_type": "audio", "channels": 2}],
        }
    )
    assert mp4_audio_only.has_video_stream is False
    assert media_mod.should_use_sequential_audio_read(mp4_audio_only) is False

    mp4_cover_only = _probe_with(
        {
            "format": {"duration": "120.0", "format_name": "mov,mp4,m4a,3gp,3g2,mj2"},
            "streams": [
                {"index": 0, "codec_type": "audio", "channels": 2},
                {"index": 1, "codec_type": "video", "disposition": {"attached_pic": 1}},
            ],
        }
    )
    assert mp4_cover_only.has_video_stream is False
    assert media_mod.should_use_sequential_audio_read(mp4_cover_only) is False

    mkv_video = _probe_with(
        {
            "format": {"duration": "120.0", "format_name": "matroska,webm"},
            "streams": [
                {"index": 0, "codec_type": "video", "disposition": {"attached_pic": 0}},
                {"index": 1, "codec_type": "audio", "channels": 2},
            ],
        }
    )
    assert mkv_video.has_video_stream is True
    assert media_mod.should_use_sequential_audio_read(mkv_video) is False

    # 2. WAV validation: normal passes; -1 byte, -2 bytes, 0xFFFFFFFF header, and >= 4 GiB fail.
    wav_ok = tmp_path / "ok.wav"
    _write_valid_wav(wav_ok, 1600)
    assert media_mod.is_valid_16k_wav(wav_ok) is True

    raw_ok = wav_ok.read_bytes()
    wav_m1 = tmp_path / "trunc1.wav"
    wav_m1.write_bytes(raw_ok[:-1])
    assert media_mod.is_valid_16k_wav(wav_m1) is False

    wav_m2 = tmp_path / "trunc2.wav"
    wav_m2.write_bytes(raw_ok[:-2])
    assert media_mod.is_valid_16k_wav(wav_m2) is False

    wav_ffff = tmp_path / "ffff.wav"
    buf_ffff = bytearray(raw_ok)
    data_idx = buf_ffff.index(b"data")
    struct.pack_into("<I", buf_ffff, 4, 0xFFFFFFFF)
    struct.pack_into("<I", buf_ffff, data_idx + 4, 0xFFFFFFFF)
    wav_ffff.write_bytes(bytes(buf_ffff))
    assert media_mod.is_valid_16k_wav(wav_ffff) is False

    # 3. Sequential read appends `-map 0:V:0 -c:v copy -f null -`, monotonic progress, and whitelisted fallback.
    seen_cmds: list[list[str]] = []
    warns: list[str] = []
    pcts: list[float] = []

    def _fake_seq_fallback(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        seen_cmds.append(list(cmd))
        on_line = kw.get("on_stdout_line")
        on_poll = kw.get("on_poll")
        if "-map" in cmd and "0:V:0" in cmd:
            if on_line and on_poll:
                on_line("out_time_us=11881625\n")
                on_poll()
                on_line("out_time_us=3000000\n")  # regressed out_time_us must not decrease progress
                on_poll()
            return subprocess.CompletedProcess(
                cmd, 1, stdout="", stderr="[vost#1:0/copy] Non-monotonous DTS in output stream 1:0"
            )
        # Fallback sparse run succeeds.
        partial_p = Path(cmd[-1])
        _write_valid_wav(partial_p, 1600)
        if on_line and on_poll:
            on_line("out_time_us=12000000\n")
            on_poll()
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(media_mod, "run_cancellable_command", _fake_seq_fallback)
    # Pre-seed a truncated cached WAV to confirm automatic invalidation + re-extraction!
    target_wav = tmp_path / "cached_bad.wav"
    target_wav.write_bytes(raw_ok[:-1])
    out = media_mod.extract_audio_16k_wav(
        tmp_path / "sample-a.mp4",
        target_wav,
        sequential_video_read=True,
        duration_s=12.0,
        on_progress=pcts.append,
        on_warning=warns.append,
    )
    assert out == target_wav.resolve()
    assert media_mod.is_valid_16k_wav(target_wav) is True
    assert len(seen_cmds) == 2
    assert seen_cmds[0][-6:] == ["-map", "0:V:0", "-c:v", "copy", "-f", "null", "-"][-6:]
    assert "-fs" in seen_cmds[0]
    assert seen_cmds[0][seen_cmds[0].index("-fs") + 1] == str(media_mod.WAV_MAX_STANDARD_BYTES)
    assert "-fs" in seen_cmds[1]
    assert "0:V:0" in seen_cmds[0] and "0:V:0" not in seen_cmds[1]
    assert any("自动回退" in w for w in warns)
    # Monotonic progress: strictly non-decreasing, capped <= 0.99 before finish, 1.0 at end.
    assert pcts[-1] == pytest.approx(1.0)
    assert all(p <= 0.99 for p in pcts[:-1])
    assert pcts == sorted(pcts)

    # 4. Non-whitelisted errors (disk full, permission, audio-track map error, unknown) must NOT trigger fallback.
    for bad_stderr in (
        "Error writing trailer: No space left on device",
        "Permission denied",
        "Stream map '' matches no streams.\nFailed to set value '0:a:9' for option 'map': Invalid argument",
        "Invalid data found when processing input",
    ):
        attempts = 0

        def _fake_no_fallback(
            cmd: list[str], *, _err: str = bad_stderr, **_kw: Any
        ) -> subprocess.CompletedProcess[str]:
            nonlocal attempts
            attempts += 1
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr=_err)

        monkeypatch.setattr(media_mod, "run_cancellable_command", _fake_no_fallback)
        with pytest.raises(AppError) as exc_nf:
            media_mod.extract_audio_16k_wav(
                tmp_path / "sample-a.mp4",
                tmp_path / f"nf_{abs(hash(bad_stderr))}.wav",
                sequential_video_read=True,
            )
        assert exc_nf.value.code == "AUDIO_EXTRACT_FAILED"
        assert attempts == 1

    # 5. >= 4 GiB partial WAV triggers clear diagnostic warning with duration/sizes/stderr and clean error.
    big_warns: list[str] = []
    big_target = tmp_path / "overflow.wav"
    orig_stat = Path.stat

    def _fake_big_ffmpeg(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        partial_p = Path(cmd[-1])
        _write_valid_wav(partial_p, 1600)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="[wav @ 000] Filesize 4GB exceeded")

    monkeypatch.setattr(media_mod, "run_cancellable_command", _fake_big_ffmpeg)

    def _fake_stat(self: Path, *args: Any, **kwargs: Any) -> Any:
        st = orig_stat(self, *args, **kwargs)
        if self.name == f".{big_target.stem}.partial.wav":
            import types

            return types.SimpleNamespace(
                st_mode=st.st_mode,
                st_size=media_mod.WAV_MAX_STANDARD_BYTES + 123,
            )
        return st

    monkeypatch.setattr(Path, "stat", _fake_stat)
    with pytest.raises(AppError) as exc_4g:
        media_mod.extract_audio_16k_wav(
            tmp_path / "sample-b.mp4",
            big_target,
            duration_s=7200.0,
            on_warning=big_warns.append,
        )
    assert exc_4g.value.code == "AUDIO_EXTRACT_FAILED"
    assert "4 GiB" in exc_4g.value.user_message
    assert any(
        "source_duration=7200.00s" in w
        and "theoretical_pcm=230400000 bytes" in w
        and "Filesize 4GB exceeded" in w
        for w in big_warns
    )
    assert not big_target.exists()

    # 6. Truncated source audio warning: warn-only when WAV is significantly shorter than audio stream duration.
    monkeypatch.setattr(Path, "stat", orig_stat)

    def _fake_short_wav_ffmpeg(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        partial_p = Path(cmd[-1])
        _write_valid_wav(partial_p, 16000 * 6)  # 6.0s extracted
        return subprocess.CompletedProcess(
            cmd, 0, stdout="", stderr="Packet corrupt (stream = 0, dts = 92672)."
        )

    monkeypatch.setattr(media_mod, "run_cancellable_command", _fake_short_wav_ffmpeg)
    short_warns: list[str] = []
    short_target = tmp_path / "short_warn.wav"
    res_short = media_mod.extract_audio_16k_wav(
        tmp_path / "truncated.mp4",
        short_target,
        duration_s=12.0,
        audio_duration_s=12.0,
        on_warning=short_warns.append,
    )
    assert res_short == short_target.resolve()
    assert media_mod.is_valid_16k_wav(short_target) is True
    assert any("6.0s" in w and "12.0s" in w and "Packet corrupt" in w for w in short_warns)

    # Reusing the cached truncated WAV still emits the shortfall warning without invoking FFmpeg.
    cache_warns: list[str] = []
    cache_pcts: list[float] = []
    monkeypatch.setattr(
        media_mod,
        "run_cancellable_command",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("cache hit should not invoke ffmpeg")),
    )
    res_cached = media_mod.extract_audio_16k_wav(
        tmp_path / "truncated.mp4",
        short_target,
        duration_s=12.0,
        audio_duration_s=12.0,
        on_progress=cache_pcts.append,
        on_warning=cache_warns.append,
    )
    assert res_cached == short_target.resolve()
    assert cache_pcts == [1.0]
    assert any("6.0s" in w and "12.0s" in w for w in cache_warns)
    monkeypatch.setattr(media_mod, "run_cancellable_command", _fake_short_wav_ffmpeg)

    # Missing/non-finite or within-tolerance audio_duration_s must skip warning cleanly.
    for benign_dur in (None, float("nan"), float("inf"), 6.2):
        no_warns: list[str] = []
        benign_target = tmp_path / f"benign_{benign_dur}.wav"
        media_mod.extract_audio_16k_wav(
            tmp_path / "ok.mp4",
            benign_target,
            duration_s=12.0,
            audio_duration_s=benign_dur,
            on_warning=no_warns.append,
        )
        assert no_warns == []


def test_raw_pcm16_ultralong_selection_disk_check_fs_cap_and_loader(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import shutil
    import subprocess
    import wave

    import numpy as np

    from core import media as media_mod
    from core.errors import AppError

    # 1. Selection & dynamic -fs cap.
    assert media_mod.should_use_raw_pcm_audio(7200.0, 7200.0) is False
    assert media_mod.should_use_raw_pcm_audio(None, float("nan")) is False
    assert media_mod.should_use_raw_pcm_audio(172502.64, 172502.64) is True  # 47.92h (~5.14 GiB)

    lim_wav = media_mod._compute_audio_fs_limit(raw_pcm=False, duration_s=7200.0)
    assert lim_wav == media_mod.WAV_MAX_STANDARD_BYTES
    lim_48h = media_mod._compute_audio_fs_limit(raw_pcm=True, duration_s=172502.64)
    assert media_mod.WAV_MAX_STANDARD_BYTES < lim_48h < media_mod.RAW_PCM_MAX_BYTES
    lim_huge = media_mod._compute_audio_fs_limit(raw_pcm=True, duration_s=5_000_000.0)
    assert lim_huge == media_mod.RAW_PCM_MAX_BYTES

    # 2. Stale `.partial.pcm` is cleaned BEFORE checking free space; insufficient space aborts before FFmpeg.
    stale_partial = tmp_path / ".mega.partial.pcm"
    stale_partial.write_bytes(b"stale-leftover")
    stale_existed_at_disk_check: list[bool] = []
    monkeypatch.setattr(media_mod, "find_media_tool", lambda name, _p=None: Path(f"C:/bin/{name}.exe"))

    def _low_disk_usage(_p: Path) -> Any:
        stale_existed_at_disk_check.append(stale_partial.exists())
        return shutil._ntuple_diskusage(10 * (1 << 30), 9 * (1 << 30), 1 * (1 << 30))

    monkeypatch.setattr(shutil, "disk_usage", _low_disk_usage)
    monkeypatch.setattr(
        media_mod,
        "run_cancellable_command",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("ffmpeg must not run when disk space is insufficient")),
    )
    with pytest.raises(AppError) as exc_space:
        media_mod.extract_audio_16k_wav(
            tmp_path / "mega.mp4",
            tmp_path / "mega.pcm",
            duration_s=172502.64,
            audio_duration_s=172502.64,
        )
    assert exc_space.value.code == "INSUFFICIENT_DISK_SPACE"
    assert stale_existed_at_disk_check == [False]
    assert not stale_partial.exists()

    # 3. Raw `.pcm` extraction passes `-f s16le` + dynamic `-fs`, validates alignment, and matches WAV loader.
    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda _p: shutil._ntuple_diskusage(100 * (1 << 30), 10 * (1 << 30), 90 * (1 << 30)),
    )
    pcm_samples = np.arange(-8000, 8000, dtype="<i2")
    pcm_bytes = pcm_samples.tobytes()
    seen_pcm_cmd: list[str] = []

    def _fake_pcm_ffmpeg(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        seen_pcm_cmd.extend(cmd)
        partial_p = Path(cmd[cmd.index("-fs") + 2])
        partial_p.write_bytes(pcm_bytes)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(media_mod, "run_cancellable_command", _fake_pcm_ffmpeg)
    pcm_out = tmp_path / "mega.pcm"
    media_mod.extract_audio_16k_wav(
        tmp_path / "mega.mp4",
        pcm_out,
        sequential_video_read=True,
        duration_s=172502.64,
        audio_duration_s=172502.64,
    )
    assert "-f" in seen_pcm_cmd and seen_pcm_cmd[seen_pcm_cmd.index("-f") + 1] == "s16le"
    assert seen_pcm_cmd[seen_pcm_cmd.index("-fs") + 1] == str(lim_48h)
    assert media_mod.is_valid_16k_wav(pcm_out, max_bytes=lim_48h) is True
    assert media_mod.get_wav_duration(pcm_out) == pytest.approx(1.0)

    # When free disk space (5.50 GiB) is above estimated PCM (5.14 GiB) but below dynamic 6.49 GiB cap,
    # `-fs` is clamped to `free - 256 MiB` (5.25 GiB) so runaway PTS cannot fill the disk.
    tight_free = int(5.50 * (1 << 30))
    expected_clamped_fs = tight_free - media_mod.RAW_PCM_DISK_MARGIN_BYTES
    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda _p: shutil._ntuple_diskusage(100 * (1 << 30), 100 * (1 << 30) - tight_free, tight_free),
    )
    seen_tight_cmd: list[str] = []

    def _fake_tight_pcm(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        seen_tight_cmd.extend(cmd)
        partial_p = Path(cmd[cmd.index("-fs") + 2])
        partial_p.write_bytes(pcm_bytes)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(media_mod, "run_cancellable_command", _fake_tight_pcm)
    media_mod.extract_audio_16k_wav(
        tmp_path / "mega_tight.mp4",
        tmp_path / "mega_tight.pcm",
        duration_s=172502.64,
        audio_duration_s=172502.64,
    )
    assert int(seen_tight_cmd[seen_tight_cmd.index("-fs") + 1]) == expected_clamped_fs
    assert expected_clamped_fs < lim_48h

    # Odd-byte `.pcm` is rejected by validation.
    odd_pcm = tmp_path / "odd.pcm"
    odd_pcm.write_bytes(pcm_bytes[:-1])
    assert media_mod.is_valid_16k_wav(odd_pcm) is False

    # `load_wav_16k_float32` on `.pcm` matches `.wav` bit-for-bit (full & frame-sliced).
    wav_ref = tmp_path / "ref.wav"
    with wave.open(str(wav_ref), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(pcm_bytes)
    np.testing.assert_array_equal(
        media_mod.load_wav_16k_float32(pcm_out),
        media_mod.load_wav_16k_float32(wav_ref),
    )
    np.testing.assert_array_equal(
        media_mod.load_wav_16k_float32(pcm_out, start_frame=123, end_frame=4567),
        media_mod.load_wav_16k_float32(wav_ref, start_frame=123, end_frame=4567),
    )


def test_cn_mirror_hf_endpoint_precedence_range_resume_modelscope_and_bootstrap(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import hashlib
    import io
    import threading
    import zipfile
    import httpx
    import bootstrap
    import core.hub as hub_mod
    from core.errors import AppError, JobCancelledError
    from core.settings import CN_DEFAULT_HF_ENDPOINT, DEFAULT_HF_ENDPOINT, SettingsManager

    ws = WorkspacePaths(tmp_path / "cn_mirror_ws")
    ws.ensure_runtime_dirs()
    mgr = SettingsManager(ws)

    # 1. CN_MIRROR_ENABLED vs explicit HF_ENDPOINT priority.
    assert mgr.current().cn_mirror_enabled is False
    assert mgr.current().hf_endpoint == DEFAULT_HF_ENDPOINT

    snap_cn = mgr.save({"CN_MIRROR_ENABLED": "1"})
    assert snap_cn.cn_mirror_enabled is True
    assert snap_cn.hf_endpoint == CN_DEFAULT_HF_ENDPOINT

    snap_override = mgr.save({"CN_MIRROR_ENABLED": "1", "HF_ENDPOINT": "https://mirror.example.org/"})
    assert snap_override.hf_endpoint == "https://mirror.example.org"

    # Reset back to CN mirror without manual override.
    snap_cn = mgr.save({"CN_MIRROR_ENABLED": "1", "HF_ENDPOINT": ""})
    assert snap_cn.hf_endpoint == CN_DEFAULT_HF_ENDPOINT

    # 2. True HTTP Range resume in `stream_download_verified`:
    #    (a) Mid-stream drop preserves `.part`, retry sends `Range: bytes=N-` and completes on 206.
    monkeypatch.setattr(hub_mod.time, "sleep", lambda _s: None)
    first_chunk_len = 70 * 1024
    full_blob = (b"A" * first_chunk_len) + (b"B" * (30 * 1024))
    full_sha = hashlib.sha256(full_blob).hexdigest()
    seen_ranges: list[str] = []
    drop_once = [True]

    class _DroppingStream(httpx.SyncByteStream):
        def __iter__(self):
            yield full_blob[:first_chunk_len]
            raise httpx.ReadError("simulated mid-stream reset")

    def _range_handler(req: httpx.Request) -> httpx.Response:
        rng = req.headers.get("Range", "")
        seen_ranges.append(rng)
        if not rng and drop_once[0]:
            drop_once[0] = False
            return httpx.Response(
                200,
                headers={"Content-Length": str(len(full_blob))},
                stream=_DroppingStream(),
            )
        if rng.startswith("bytes="):
            start = int(rng.split("=", 1)[1].split("-", 1)[0])
            chunk = full_blob[start:]
            return httpx.Response(
                206,
                headers={
                    "Content-Range": f"bytes {start}-{len(full_blob) - 1}/{len(full_blob)}",
                    "Content-Length": str(len(chunk)),
                },
                content=chunk,
            )
        return httpx.Response(200, headers={"Content-Length": str(len(full_blob))}, content=full_blob)

    dest_resume = tmp_path / "resumed.bin"
    verifying_calls = [0]
    with httpx.Client(transport=httpx.MockTransport(_range_handler)) as client:
        hub_mod.stream_download_verified(
            "https://mock.local/resumed.bin",
            dest_resume,
            client=client,
            expected_sha256=full_sha,
            expected_bytes=len(full_blob),
            attempts=3,
            on_verifying=lambda: verifying_calls.__setitem__(0, verifying_calls[0] + 1),
        )
    assert dest_resume.read_bytes() == full_blob
    assert seen_ranges == ["", f"bytes={64 * 1024}-"]
    assert verifying_calls[0] == 1
    assert not dest_resume.with_name(f".{dest_resume.name}.part").exists()

    #    (b) Server ignoring Range (200) cleanly overwrites from 0 without doubling file.
    dest_200 = tmp_path / "ignore_range.bin"
    dest_200.with_name(f".{dest_200.name}.part").write_bytes(full_blob[:120])
    with httpx.Client(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(200, headers={"Content-Length": str(len(full_blob))}, content=full_blob)
        )
    ) as client:
        hub_mod.stream_download_verified(
            "https://mock.local/ignore_range.bin",
            dest_200,
            client=client,
            expected_sha256=full_sha,
            expected_bytes=len(full_blob),
            attempts=2,
        )
    assert dest_200.read_bytes() == full_blob

    #    (c) HTTP 416 resets `.part` and downloads cleanly in the same attempt.
    dest_416 = tmp_path / "range_416.bin"
    dest_416.with_name(f".{dest_416.name}.part").write_bytes(b"stale-prefix")
    seen_416: list[str] = []

    def _handler_416(req: httpx.Request) -> httpx.Response:
        rng = req.headers.get("Range", "")
        seen_416.append(rng)
        if rng:
            return httpx.Response(416)
        return httpx.Response(200, headers={"Content-Length": str(len(full_blob))}, content=full_blob)

    with httpx.Client(transport=httpx.MockTransport(_handler_416)) as client:
        hub_mod.stream_download_verified(
            "https://mock.local/range_416.bin",
            dest_416,
            client=client,
            expected_sha256=full_sha,
            expected_bytes=len(full_blob),
            attempts=1,
        )
    assert dest_416.read_bytes() == full_blob
    assert seen_416 == ["bytes=12-", ""]

    #    (d) Full-length corrupt `.part` fails hash check, gets unlinked, and re-downloads cleanly.
    dest_corrupt_part = tmp_path / "corrupt_part.bin"
    dest_corrupt_part.with_name(f".{dest_corrupt_part.name}.part").write_bytes(b"X" * len(full_blob))
    with httpx.Client(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(200, headers={"Content-Length": str(len(full_blob))}, content=full_blob)
        )
    ) as client:
        hub_mod.stream_download_verified(
            "https://mock.local/corrupt_part.bin",
            dest_corrupt_part,
            client=client,
            expected_sha256=full_sha,
            expected_bytes=len(full_blob),
            attempts=1,
        )
    assert dest_corrupt_part.read_bytes() == full_blob

    #    (e) Cancellation mid-stream keeps non-empty `.part` so subsequent resume succeeds.
    dest_cancel = tmp_path / "cancel_resume.bin"
    cancel_ev = threading.Event()

    class _CancelMidStream(httpx.SyncByteStream):
        def __iter__(self):
            yield full_blob[:first_chunk_len]
            cancel_ev.set()
            yield full_blob[first_chunk_len:]

    with httpx.Client(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(
                200,
                headers={"Content-Length": str(len(full_blob))},
                stream=_CancelMidStream(),
            )
        )
    ) as client:
        with pytest.raises(JobCancelledError):
            hub_mod.stream_download_verified(
                "https://mock.local/cancel_resume.bin",
                dest_cancel,
                client=client,
                expected_sha256=full_sha,
                expected_bytes=len(full_blob),
                attempts=1,
                cancel_event=cancel_ev,
            )
    kept_part = dest_cancel.with_name(f".{dest_cancel.name}.part")
    assert kept_part.is_file() and kept_part.stat().st_size == 64 * 1024

    #    (f) Corrupted `.part` prefix under `retry_non_app_only=True` auto-recovers with one clean fetch from 0.
    dest_bad_prefix = tmp_path / "bad_prefix.bin"
    dest_bad_prefix.with_name(f".{dest_bad_prefix.name}.part").write_bytes(b"Z" * 1024)
    seen_bad_prefix_ranges: list[str] = []

    def _bad_prefix_handler(req: httpx.Request) -> httpx.Response:
        rng = req.headers.get("Range", "")
        seen_bad_prefix_ranges.append(rng)
        if rng.startswith("bytes="):
            start = int(rng.split("=", 1)[1].split("-", 1)[0])
            chunk = full_blob[start:]
            return httpx.Response(
                206,
                headers={
                    "Content-Range": f"bytes {start}-{len(full_blob) - 1}/{len(full_blob)}",
                    "Content-Length": str(len(chunk)),
                },
                content=chunk,
            )
        return httpx.Response(200, headers={"Content-Length": str(len(full_blob))}, content=full_blob)

    with httpx.Client(transport=httpx.MockTransport(_bad_prefix_handler)) as client:
        hub_mod.stream_download_verified(
            "https://mock.local/bad_prefix.bin",
            dest_bad_prefix,
            client=client,
            expected_sha256=full_sha,
            expected_bytes=len(full_blob),
            attempts=2,
            on_mismatch=lambda exp, act: AppError("MODEL_HASH_MISMATCH", f"mismatch {exp} != {act}"),
            retry_non_app_only=True,
        )
    assert dest_bad_prefix.read_bytes() == full_blob
    assert seen_bad_prefix_ranges == ["bytes=1024-", ""]

    #    (g) Server returning chunked/partial valid 206 windows advances Range without discarding progress.
    dest_chunked_206 = tmp_path / "chunked_206.bin"
    dest_chunked_206.with_name(f".{dest_chunked_206.name}.part").write_bytes(full_blob[:20_000])
    seen_chunked_ranges: list[str] = []

    def _chunked_206_handler(req: httpx.Request) -> httpx.Response:
        rng = req.headers.get("Range", "")
        seen_chunked_ranges.append(rng)
        assert rng.startswith("bytes=")
        start = int(rng.split("=", 1)[1].split("-", 1)[0])
        end = min(len(full_blob), start + 45_000)
        chunk = full_blob[start:end]
        return httpx.Response(
            206,
            headers={
                "Content-Range": f"bytes {start}-{end - 1}/{len(full_blob)}",
                "Content-Length": str(len(chunk)),
            },
            content=chunk,
        )

    with httpx.Client(transport=httpx.MockTransport(_chunked_206_handler)) as client:
        hub_mod.stream_download_verified(
            "https://mock.local/chunked_206.bin",
            dest_chunked_206,
            client=client,
            expected_sha256=full_sha,
            expected_bytes=len(full_blob),
            attempts=1,
        )
    assert dest_chunked_206.read_bytes() == full_blob
    assert seen_chunked_ranges == ["bytes=20000-", "bytes=65000-"]

    #    (h) More than 64 valid 206 segments complete cleanly without losing progress.
    dest_many_206 = tmp_path / "many_206.bin"
    dest_many_206.with_name(f".{dest_many_206.name}.part").write_bytes(full_blob[:1000])
    many_steps = [0]

    def _many_206_handler(req: httpx.Request) -> httpx.Response:
        rng = req.headers.get("Range", "")
        assert rng.startswith("bytes=")
        many_steps[0] += 1
        start = int(rng.split("=", 1)[1].split("-", 1)[0])
        end = min(len(full_blob), start + 1500)
        chunk = full_blob[start:end]
        return httpx.Response(
            206,
            headers={
                "Content-Range": f"bytes {start}-{end - 1}/{len(full_blob)}",
                "Content-Length": str(len(chunk)),
            },
            content=chunk,
        )

    with httpx.Client(transport=httpx.MockTransport(_many_206_handler)) as client:
        hub_mod.stream_download_verified(
            "https://mock.local/many_206.bin",
            dest_many_206,
            client=client,
            expected_sha256=full_sha,
            expected_bytes=len(full_blob),
            attempts=1,
        )
    assert dest_many_206.read_bytes() == full_blob
    assert many_steps[0] > 64

    # 3. ModelScope direct download for Hy-MT3-7B-GGUF + automatic fallback to HF.
    ms_blob = b"GGUF-HYMT3-TEST-WEIGHTS"
    ms_sha = hashlib.sha256(ms_blob).hexdigest()
    ms_urls: list[str] = []

    def _ms_handler(req: httpx.Request) -> httpx.Response:
        ms_urls.append(str(req.url))
        if "/api/v1/models/Tencent-Hunyuan/Hy-MT3-7B-GGUF/repo/files" in str(req.url):
            return httpx.Response(
                200,
                json={
                    "Data": {
                        "Files": [
                            {
                                "Name": "Hy-MT3-7B-Q4_K_M.gguf",
                                "Revision": "77aa635be52a634a6f6429d9b4243c30ddbd0dba",
                                "Sha256": ms_sha,
                                "Size": len(ms_blob),
                            }
                        ]
                    }
                },
            )
        return httpx.Response(200, headers={"Content-Length": str(len(ms_blob))}, content=ms_blob)

    monkeypatch.setattr(
        hub_mod,
        "build_sync_http_client",
        lambda *_a, **_kw: httpx.Client(transport=httpx.MockTransport(_ms_handler)),
    )
    ms_paths = hub_mod.resolve_gguf_files(
        ws,
        snap_cn,
        "tencent/Hy-MT3-7B-GGUF",
        ("Hy-MT3-7B-Q4_K_M.gguf",),
        file_labels=("本地翻译模型",),
    )
    assert len(ms_paths) == 1
    assert ms_paths[0] == (ws.models_dir / "tencent-Hy-MT3-7B-GGUF" / "Hy-MT3-7B-Q4_K_M.gguf").resolve()
    assert ms_paths[0].read_bytes() == ms_blob
    assert any("resolve/77aa635be52a634a6f6429d9b4243c30ddbd0dba/Hy-MT3-7B-Q4_K_M.gguf" in u for u in ms_urls)

    # Fallback to HuggingFace (`hf-mirror.com`) when ModelScope errors out.
    import huggingface_hub

    ws_fb = WorkspacePaths(tmp_path / "cn_mirror_fb_ws")
    ws_fb.ensure_runtime_dirs()
    hf_called: list[dict[str, Any]] = []
    fb_file = tmp_path / "hf_fallback.gguf"
    fb_file.write_bytes(b"hf-fallback-bytes")

    def _fake_hf_download(**kw: Any) -> str:
        hf_called.append(dict(kw))
        return str(fb_file)

    monkeypatch.setattr(
        hub_mod,
        "build_sync_http_client",
        lambda *_a, **_kw: httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(503))),
    )
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _fake_hf_download)
    fb_logs: list[str] = []
    fb_paths = hub_mod.resolve_gguf_files(
        ws_fb,
        snap_cn,
        "tencent/Hy-MT3-7B-GGUF",
        ("Hy-MT3-7B-Q8_0.gguf",),
        file_labels=("本地翻译模型",),
        on_status=fb_logs.append,
    )
    assert fb_paths == [fb_file.resolve()]
    assert len(hf_called) == 1 and hf_called[0]["endpoint"] == CN_DEFAULT_HF_ENDPOINT
    assert hf_called[0].get("token") is False
    assert any("回退 Hugging Face" in line for line in fb_logs)

    # Incomplete ModelScope metadata (missing Sha256 / non-40-hex revision / zero size) must reject and fall back to HF.
    ws_bad_meta = WorkspacePaths(tmp_path / "cn_mirror_bad_meta_ws")
    ws_bad_meta.ensure_runtime_dirs()
    hf_called.clear()
    monkeypatch.setattr(
        hub_mod,
        "build_sync_http_client",
        lambda *_a, **_kw: httpx.Client(
            transport=httpx.MockTransport(
                lambda _r: httpx.Response(
                    200,
                    json={
                        "Data": {
                            "Files": [
                                {
                                    "Name": "Hy-MT3-7B-Q4_K_M.gguf",
                                    "Revision": "master",
                                    "Sha256": "",
                                    "Size": 0,
                                }
                            ]
                        }
                    },
                )
            )
        ),
    )
    bad_meta_paths = hub_mod.resolve_gguf_files(
        ws_bad_meta,
        snap_cn,
        "tencent/Hy-MT3-7B-GGUF",
        ("Hy-MT3-7B-Q4_K_M.gguf",),
    )
    assert bad_meta_paths == [fb_file.resolve()]
    assert len(hf_called) == 1 and hf_called[0].get("token") is False

    # User-specified custom HF_ENDPOINT keeps default HF auth behavior (does NOT force token=False).
    ws_custom_hf = WorkspacePaths(tmp_path / "custom_hf_ws")
    ws_custom_hf.ensure_runtime_dirs()
    hf_called.clear()
    snap_custom = SettingsManager(ws_custom_hf).save(
        {"CN_MIRROR_ENABLED": "1", "HF_ENDPOINT": "https://private-hf.example.org"}
    )
    hub_mod.resolve_gguf_files(ws_custom_hf, snap_custom, "org/custom-repo", ("m.gguf",))
    assert len(hf_called) == 1
    assert hf_called[0]["endpoint"] == "https://private-hf.example.org"
    assert "token" not in hf_called[0]

    # 4. `bootstrap.py`: first-run slow-probe mirror prompt, Tsinghua `uv` bootstrap, and hashed mirror sync.
    boot_dir = tmp_path / "boot_mirror_dir"
    boot_dir.mkdir(parents=True)

    class _FakeStdin(io.StringIO):
        def isatty(self) -> bool:
            return True

    monkeypatch.setattr(bootstrap, "http_get_bytes", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("timeout")))
    monkeypatch.setattr(bootstrap.sys, "stdin", _FakeStdin("m\n\n"))
    picked_proxy, picked_mirror = bootstrap.maybe_prompt_first_run_proxy(boot_dir, yes=False)
    assert picked_proxy == "" and picked_mirror is True
    assert json.loads((boot_dir / "config" / "config.json").read_text(encoding="utf-8"))["CN_MIRROR_ENABLED"] == "1"

    # Tsinghua PEP 691 JSON `uv` wheel bootstrap picks highest stable semver (0.14.0 over lexicographically later 0.9.9,
    # skipping pre-releases and yanked files) and verifies SHA-256.
    uv_buf = io.BytesIO()
    with zipfile.ZipFile(uv_buf, "w") as zf:
        zf.writestr("uv-0.14.0.data/scripts/uv.exe", b"FAKE-UV-0.14.0")
    uv_whl = uv_buf.getvalue()
    uv_whl_sha = hashlib.sha256(uv_whl).hexdigest()
    uv_fetch_urls: list[str] = []

    def _fake_http_get(url: str, **_kw: Any) -> bytes:
        uv_fetch_urls.append(url)
        if url == bootstrap.CN_PYPI_UV_SIMPLE_URL:
            return json.dumps(
                {
                    "files": [
                        {
                            "filename": "uv-0.14.0-py3-none-win_amd64.whl",
                            "url": "../../packages/uv-0.14.0-py3-none-win_amd64.whl",
                            "hashes": {"sha256": uv_whl_sha},
                        },
                        {
                            "filename": "uv-0.15.0rc1-py3-none-win_amd64.whl",
                            "url": "../../packages/uv-0.15.0rc1-py3-none-win_amd64.whl",
                            "hashes": {"sha256": "0" * 64},
                        },
                        {
                            "filename": "uv-0.99.0-py3-none-win_amd64.whl",
                            "url": "../../packages/uv-0.99.0-py3-none-win_amd64.whl",
                            "hashes": {"sha256": "0" * 64},
                            "yanked": True,
                        },
                        {
                            "filename": "uv-0.9.9-py3-none-win_amd64.whl",
                            "url": "../../packages/uv-0.9.9-py3-none-win_amd64.whl",
                            "hashes": {"sha256": "1" * 64},
                        },
                    ]
                }
            ).encode("utf-8")
        return uv_whl

    monkeypatch.setattr(bootstrap.shutil, "which", lambda _name: None)
    monkeypatch.setattr(bootstrap, "http_get_bytes", _fake_http_get)
    bootstrapped_uv = bootstrap.find_or_bootstrap_uv(boot_dir, cn_mirror=True)
    assert bootstrapped_uv == boot_dir / "bin" / "uv.exe"
    assert bootstrapped_uv.read_bytes() == b"FAKE-UV-0.14.0"
    assert uv_fetch_urls[0] == bootstrap.CN_PYPI_UV_SIMPLE_URL
    assert uv_fetch_urls[1].endswith("uv-0.14.0-py3-none-win_amd64.whl")

    # If downloading the wheel bytes from domestic mirror fails after index succeeds, fall back cleanly to official PyPI.
    boot_fb_dir = tmp_path / "boot_uv_fb_dir"
    boot_fb_dir.mkdir(parents=True)
    fb_uv_urls: list[str] = []

    def _fake_http_get_dl_fail(url: str, **_kw: Any) -> bytes:
        fb_uv_urls.append(url)
        if url == bootstrap.CN_PYPI_UV_SIMPLE_URL:
            return json.dumps(
                {
                    "files": [
                        {
                            "filename": "uv-0.14.0-py3-none-win_amd64.whl",
                            "url": "../../packages/uv-0.14.0-py3-none-win_amd64.whl",
                            "hashes": {"sha256": uv_whl_sha},
                        }
                    ]
                }
            ).encode("utf-8")
        if "tuna.tsinghua.edu.cn" in url:
            raise OSError("simulated mirror wheel download timeout")
        if url == bootstrap.PYPI_UV_JSON_URL:
            return json.dumps(
                {
                    "urls": [
                        {
                            "filename": "uv-0.14.0-py3-none-win_amd64.whl",
                            "url": "https://files.pythonhosted.org/packages/uv-0.14.0-py3-none-win_amd64.whl",
                            "digests": {"sha256": uv_whl_sha},
                        }
                    ]
                }
            ).encode("utf-8")
        return uv_whl

    monkeypatch.setattr(bootstrap, "http_get_bytes", _fake_http_get_dl_fail)
    boot_fb_uv = bootstrap.find_or_bootstrap_uv(boot_fb_dir, cn_mirror=True)
    assert boot_fb_uv.read_bytes() == b"FAKE-UV-0.14.0"
    assert bootstrap.PYPI_UV_JSON_URL in fb_uv_urls

    # Missing SHA-256 or wheel missing uv.exe on domestic mirror must also fall back to official PyPI.
    for mirror_case in ("missing_sha", "missing_exe"):
        case_dir = tmp_path / f"boot_uv_{mirror_case}"
        case_dir.mkdir(parents=True)
        bad_zip_buf = io.BytesIO()
        with zipfile.ZipFile(bad_zip_buf, "w") as zf:
            zf.writestr("README.txt", b"no exe here")
        bad_zip = bad_zip_buf.getvalue()
        bad_zip_sha = hashlib.sha256(bad_zip).hexdigest()
        case_urls: list[str] = []

        def _case_http_get(
            url: str,
            *,
            _case: str = mirror_case,
            _urls: list[str] = case_urls,
            _bad_zip: bytes = bad_zip,
            _bad_sha: str = bad_zip_sha,
            **_kw: Any,
        ) -> bytes:
            _urls.append(url)
            if url == bootstrap.CN_PYPI_UV_SIMPLE_URL:
                hashes = {} if _case == "missing_sha" else {"sha256": _bad_sha}
                return json.dumps(
                    {
                        "files": [
                            {
                                "filename": "uv-0.14.0-py3-none-win_amd64.whl",
                                "url": "../../packages/uv-0.14.0-py3-none-win_amd64.whl",
                                "hashes": hashes,
                            }
                        ]
                    }
                ).encode("utf-8")
            if "tuna.tsinghua.edu.cn" in url:
                return _bad_zip
            if url == bootstrap.PYPI_UV_JSON_URL:
                return json.dumps(
                    {
                        "urls": [
                            {
                                "filename": "uv-0.14.0-py3-none-win_amd64.whl",
                                "url": "https://files.pythonhosted.org/packages/uv-0.14.0-py3-none-win_amd64.whl",
                                "digests": {"sha256": uv_whl_sha},
                            }
                        ]
                    }
                ).encode("utf-8")
            return uv_whl

        monkeypatch.setattr(bootstrap, "http_get_bytes", _case_http_get)
        got_uv = bootstrap.find_or_bootstrap_uv(case_dir, cn_mirror=True)
        assert got_uv.read_bytes() == b"FAKE-UV-0.14.0"
        assert bootstrap.PYPI_UV_JSON_URL in case_urls

    # `sync_environment(..., cn_mirror=True)` exports locked hashes, tries NJU -> npmmirror, and falls back
    # Tsinghua -> Tencent -> official PyPI when CN PyPI mirrors fail.
    sync_dir = tmp_path / "boot_sync_cn"
    sync_dir.mkdir(parents=True)
    (sync_dir / "pyproject.toml").write_text('[project]\nname = "jav-sub"\nversion = "1.1.16"\n', encoding="utf-8")
    (sync_dir / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    seen_sync_calls: list[tuple[list[str], str]] = []
    venv_attempts = [0]
    pip_attempts = [0]

    class _RunRes:
        def __init__(self, rc: int) -> None:
            self.returncode = rc

    def _fake_subproc_run(cmd: list[str], **kw: Any) -> _RunRes:
        env = kw.get("env") or {}
        seen_sync_calls.append((list(cmd), str(env.get("UV_PYTHON_INSTALL_MIRROR", ""))))
        if len(cmd) >= 2 and cmd[1] == "export":
            out_idx = cmd.index("-o") + 1
            Path(cmd[out_idx]).write_text("idna==3.11 --hash=sha256:abc\n", encoding="utf-8")
            return _RunRes(0)
        if len(cmd) >= 2 and cmd[1] == "venv":
            venv_attempts[0] += 1
            if venv_attempts[0] == 1:
                return _RunRes(1)  # Simulate NJU failure -> falls back to npmmirror
            py = bootstrap.venv_python_exe(sync_dir)
            py.parent.mkdir(parents=True, exist_ok=True)
            py.write_bytes(b"py")
            return _RunRes(0)
        if len(cmd) >= 3 and cmd[1:3] == ["pip", "install"]:
            pip_attempts[0] += 1
            if pip_attempts[0] <= 2:
                return _RunRes(1)  # Simulate Tsinghua + Tencent failure -> falls back to official PyPI
            return _RunRes(0)
        return _RunRes(0)

    monkeypatch.setattr(bootstrap, "find_or_bootstrap_uv", lambda *_a, **_kw: Path("uv.exe"))
    monkeypatch.setattr(bootstrap, "verify_venv_imports", lambda *_a, **_kw: (True, ""))
    monkeypatch.setattr(bootstrap.subprocess, "run", _fake_subproc_run)
    bootstrap.sync_environment(sync_dir, cn_mirror=True, yes=True)
    assert seen_sync_calls[0][0][1:5] == ["export", "--frozen", "--no-dev", "--no-emit-project"]
    assert seen_sync_calls[1][1] == bootstrap.CN_PYTHON_INSTALL_MIRRORS[0]
    assert seen_sync_calls[2][1] == bootstrap.CN_PYTHON_INSTALL_MIRRORS[1]
    pip_cmd_tsinghua = seen_sync_calls[3][0]
    pip_cmd_tencent = seen_sync_calls[4][0]
    pip_cmd_official = seen_sync_calls[5][0]
    assert "--require-hashes" in pip_cmd_tsinghua and bootstrap.CN_PYPI_SIMPLE_MIRRORS[0] in pip_cmd_tsinghua
    assert "--no-cache" in pip_cmd_tsinghua
    assert "--require-hashes" in pip_cmd_tencent and bootstrap.CN_PYPI_SIMPLE_MIRRORS[1] in pip_cmd_tencent
    assert "--require-hashes" in pip_cmd_official and "--default-index" not in pip_cmd_official

    # 5. Offline hint appears on llama.cpp runtime download failure.
    from core import llama_runtime as rt_mod

    with pytest.raises(AppError) as rt_err:
        with httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(503))) as client:
            rt_mod._download_verified_zip(
                client,
                "https://mock.local/llama.zip",
                tmp_path / "llama.zip",
                "0" * 64,
                label="CUDA 推理引擎",
                offline_hint="可手动下载 llama-b12977.zip 解压至 models/runtime/llama-cpp/",
            )
    assert "models/runtime/llama-cpp/" in rt_err.value.user_message

    # 6. Lock init failure inside `ensure_llama_runtime` must always reset `_RUNTIME_INSTALLING`.
    import filelock

    ws_lock_err = WorkspacePaths(tmp_path / "rt_lock_err_ws")
    ws_lock_err.ensure_runtime_dirs()
    snap_lock_err = SettingsManager(ws_lock_err).current()
    monkeypatch.setattr(
        rt_mod,
        "select_runtime_spec",
        lambda *_a, **_kw: (rt_mod.PINNED_VULKAN_RUNTIME, [object()]),
    )
    monkeypatch.setattr(
        filelock,
        "FileLock",
        lambda *_a, **_kw: (_ for _ in ()).throw(PermissionError("simulated lock init denied")),
    )
    with pytest.raises(PermissionError, match="simulated lock init denied"):
        rt_mod.ensure_llama_runtime(ws_lock_err, snap_lock_err)
    assert rt_mod._RUNTIME_INSTALLING is False


def test_direct_audio_input_extensions_probe_fallback_mux_guard_and_ffmpeg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    from app.jobs import expand_run_inputs
    import core.media as media_mod
    from core.errors import AppError
    from core.mux import validate_mux_inputs

    expected_audio = {".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".wma"}
    assert expected_audio <= media_mod.AUDIO_EXTENSIONS
    assert media_mod.AUDIO_EXTENSIONS <= media_mod.MEDIA_EXTENSIONS
    assert media_mod.VIDEO_EXTENSIONS <= media_mod.MEDIA_EXTENSIONS
    assert media_mod.MEDIA_EXTENSIONS <= media_mod.INPUT_EXTENSIONS
    assert media_mod.AUDIO_EXTENSIONS.isdisjoint(media_mod.VIDEO_EXTENSIONS)

    # CLI folder expansion picks up all 7 audio formats alongside video while skipping `.srt`.
    audio_dir = tmp_path / "audio_lib"
    audio_dir.mkdir()
    for ext in sorted(expected_audio):
        (audio_dir / f"sample-a{ext}").write_bytes(b"audio")
    (audio_dir / "sample-a.srt").write_text("1\n00:00:00,500 --> 00:00:01,500\nテスト\n", encoding="utf-8")
    expanded = expand_run_inputs([str(audio_dir)], recursive=True)
    assert {p.suffix.lower() for p in expanded} == expected_audio

    # Same-directory same-stem audio is shadowed by video during folder auto-scan,
    # while standalone audio survives and explicit file selection keeps user order.
    mix_dir = tmp_path / "mix_same_stem"
    mix_dir.mkdir()
    mix_mp3 = mix_dir / "sample-a.mp3"
    mix_mp4 = mix_dir / "sample-a.mp4"
    mix_only_mp3 = mix_dir / "sample-b.mp3"
    mix_mp3.write_bytes(b"a")
    mix_mp4.write_bytes(b"v")
    mix_only_mp3.write_bytes(b"b")
    expanded_mix = expand_run_inputs([str(mix_dir)], recursive=True)
    assert [p.name for p in expanded_mix] == ["sample-a.mp4", "sample-b.mp3"]
    explicit_mix = expand_run_inputs([str(mix_mp3), str(mix_mp4)], recursive=False)
    assert [p.name for p in explicit_mix] == ["sample-a.mp3", "sample-a.mp4"]

    # Model updater displays unified `推荐版本` without doc-commit hash divergence when weights match bundled SHA-256.
    import core.model_updater as mu_mod
    from core.events import EventBus
    from core.settings import SettingsManager

    bundled = mu_mod.get_bundled_asr_spec()
    doc_rev = "058cbde3a6b8bf8d1490d09fab1c21fb26559a58"
    active_doc = mu_mod.AsrModelPairInfo(
        repo=bundled.repo,
        model_file=bundled.model_file,
        mmproj_file=bundled.mmproj_file,
        model_path=tmp_path / bundled.model_file,
        mmproj_path=tmp_path / bundled.mmproj_file,
        model_sha256=bundled.model_sha256,
        mmproj_sha256=bundled.mmproj_sha256,
        revision=doc_rev,
        installed_via="hf_manual",
    )
    doc_target = mu_mod.AsrModelTargetSpec(
        repo=bundled.repo,
        revision=doc_rev,
        model_file=bundled.model_file,
        mmproj_file=bundled.mmproj_file,
        model_sha256=bundled.model_sha256,
        mmproj_sha256=bundled.mmproj_sha256,
        model_bytes=bundled.model_bytes,
        mmproj_bytes=bundled.mmproj_bytes,
        source="hf_latest",
    )
    ws_mu = WorkspacePaths(tmp_path / "mu_summary_ws")
    ws_mu.ensure_runtime_dirs()
    mgr_mu = mu_mod.AsrModelUpdateManager(
        ws_mu,
        SettingsManager(ws_mu),
        GpuCoordinator(),
        EventBus(),
    )
    st_bundled = mgr_mu._evaluate_against_target(active_doc, doc_target, set(), explicit_remote=True)
    assert st_bundled["state"] == "up_to_date"
    assert st_bundled["active_matches_bundled"] is True
    assert st_bundled["active_summary"] == "当前：推荐版本"
    assert st_bundled["message"] == "当前已是推荐版本"
    assert st_bundled["active_revision"] == doc_rev

    # MKV mux validation rejects pure audio sources cleanly.
    mp3_path = audio_dir / "sample-a.mp3"
    with pytest.raises(AppError) as mux_err:
        validate_mux_inputs(mp3_path, tmp_path / "out.mkv")
    assert mux_err.value.code == "MUX_UNSUPPORTED_SOURCE"
    assert "纯音频" in mux_err.value.user_message

    # `probe_media_info` falls back to selected audio stream duration when container `format.duration` is N/A.
    fake_probe = json.dumps(
        {
            "format": {"duration": "N/A", "format_name": "aac"},
            "streams": [
                {"index": 0, "codec_type": "audio", "codec_name": "aac", "channels": 2, "duration": "12.5"}
            ],
        }
    )

    class _FakeProc:
        returncode = 0
        stdout = fake_probe
        stderr = ""

    monkeypatch.setattr(media_mod, "find_media_tool", lambda *_a, **_kw: Path("ffprobe.exe"))
    monkeypatch.setattr(media_mod, "run_cancellable_command", lambda *_a, **_kw: _FakeProc())
    probed = media_mod.probe_media_info(audio_dir / "sample-a.aac")
    assert probed.duration_s == pytest.approx(12.5)
    assert probed.has_video_stream is False
    assert media_mod.should_use_sequential_audio_read(probed) is False

    # Restore real tools and smoke-verify FFmpeg probe + 16 kHz WAV extraction on all 7 audio formats when available.
    monkeypatch.undo()
    try:
        ffmpeg_exe = str(media_mod.find_media_tool("ffmpeg"))
    except AppError:
        return
    real_dir = tmp_path / "real_audio"
    real_dir.mkdir()
    codec_specs = [
        ("sample-a.mp3", ["-c:a", "libmp3lame", "-b:a", "96k"]),
        ("sample-a.wav", ["-c:a", "pcm_s16le"]),
        ("sample-a.flac", ["-c:a", "flac"]),
        ("sample-a.m4a", ["-c:a", "aac", "-b:a", "96k"]),
        ("sample-a.aac", ["-c:a", "aac", "-b:a", "96k", "-f", "adts"]),
        ("sample-a.ogg", ["-c:a", "libvorbis"]),
        ("sample-a.wma", ["-c:a", "wmav2", "-b:a", "96k"]),
    ]
    for fname, args in codec_specs:
        src_audio = real_dir / fname
        enc = subprocess.run(
            [
                ffmpeg_exe,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:duration=1.2",
                *args,
                str(src_audio),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert enc.returncode == 0, f"failed encoding {fname}: {enc.stderr}"
        info = media_mod.probe_media_info(src_audio)
        assert info.duration_s > 0.5
        assert info.has_video_stream is False
        assert media_mod.should_use_sequential_audio_read(info) is False
        out_wav = real_dir / f"{fname}.16k.wav"
        media_mod.extract_audio_16k_wav(
            src_audio,
            out_wav,
            sequential_video_read=False,
            duration_s=info.duration_s,
            audio_duration_s=info.selected_audio.duration_s if info.selected_audio else None,
        )
        assert media_mod.is_valid_16k_wav(out_wav)
        assert media_mod.get_wav_duration(out_wav) == pytest.approx(1.2, abs=0.25)


def test_network_media_path_matrix_and_runner_sequential_read_forwarding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #33: disable sequential video-track read on UNC/mapped network drives while keeping local HDD/extended paths."""
    import numpy as np
    from core import media as media_mod
    from core.events import EventBus
    from core.media import AudioStreamInfo, MediaProbeInfo
    from core.paths import WorkspacePaths
    from core.settings import SettingsManager
    from core.store import JobStore, NewJobRequest
    from pipeline import runner as runner_mod

    mp4_info = MediaProbeInfo(
        duration_s=120.0,
        audio_streams=(AudioStreamInfo(stream_index=1, audio_ordinal=0, language="jpn", duration_s=120.0),),
        selected_audio=AudioStreamInfo(stream_index=1, audio_ordinal=0, language="jpn", duration_s=120.0),
        format_name="mov,mp4,m4a,3gp,3g2,mj2",
        has_video_stream=True,
    )
    mkv_info = MediaProbeInfo(
        duration_s=120.0,
        audio_streams=mp4_info.audio_streams,
        selected_audio=mp4_info.selected_audio,
        format_name="matroska,webm",
        has_video_stream=True,
    )
    audio_only_info = MediaProbeInfo(
        duration_s=120.0,
        audio_streams=mp4_info.audio_streams,
        selected_audio=mp4_info.selected_audio,
        format_name="mov,mp4,m4a,3gp,3g2,mj2",
        has_video_stream=False,
    )

    drive_map = {"D:\\": 3, "Z:\\": 4}  # 3 = DRIVE_FIXED, 4 = DRIVE_REMOTE
    monkeypatch.setattr(media_mod, "_get_windows_drive_type", lambda root: drive_map.get(root.upper(), 3))

    assert media_mod.is_network_media_path(r"D:\media\sample-a.mp4") is False
    assert media_mod.is_network_media_path(r"\\?\D:\media\sample-a.mp4") is False
    assert media_mod.is_network_media_path(r"\\nas\share\sample-a.mp4") is True
    assert media_mod.is_network_media_path(r"\\?\UNC\nas\share\sample-a.mp4") is True
    assert media_mod.is_network_media_path(r"Z:\cloud\sample-a.mp4") is True
    assert media_mod.is_network_media_path(r"\\?\Z:\cloud\sample-a.mp4") is True

    assert media_mod.should_use_sequential_audio_read(mp4_info, r"D:\media\sample-a.mp4") is True
    assert media_mod.should_use_sequential_audio_read(mp4_info, r"\\?\D:\media\sample-a.mp4") is True
    assert media_mod.should_use_sequential_audio_read(mp4_info, r"\\nas\share\sample-a.mp4") is False
    assert media_mod.should_use_sequential_audio_read(mp4_info, r"\\?\UNC\nas\share\sample-a.mp4") is False
    assert media_mod.should_use_sequential_audio_read(mp4_info, r"Z:\cloud\sample-a.mp4") is False
    assert media_mod.should_use_sequential_audio_read(mkv_info, r"D:\media\sample-a.mkv") is False
    assert media_mod.should_use_sequential_audio_read(audio_only_info, r"D:\media\sample-a.m4a") is False

    # Drive query failure (returns None) falls back to preserving existing local behavior.
    monkeypatch.setattr(media_mod, "_get_windows_drive_type", lambda _root: None)
    assert media_mod.is_network_media_path(r"Z:\cloud\sample-a.mp4") is False
    assert media_mod.should_use_sequential_audio_read(mp4_info, r"Z:\cloud\sample-a.mp4") is True

    # PipelineRunner forwards `video_path` into `should_use_sequential_audio_read` and logs network policy.
    ws = WorkspacePaths(tmp_path / "ws_net_read")
    ws.ensure_runtime_dirs()
    settings = SettingsManager(ws)
    bus = EventBus()
    store = JobStore(ws.web_db_path, recover_interrupted=False)
    vid = tmp_path / "sample-net.mp4"
    vid.write_bytes(b"fake-net-mp4")

    seen_seq_flags: list[bool] = []
    monkeypatch.setattr(media_mod, "is_network_media_path", lambda p: Path(p).name == "sample-net.mp4")
    monkeypatch.setattr(runner_mod, "probe_media_info", lambda *_a, **_kw: mp4_info)

    def _fake_extract(_v: Path, out_wav: Path, **kw: Any) -> Path:
        seen_seq_flags.append(bool(kw.get("sequential_video_read")))
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        import wave

        with wave.open(str(out_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(np.zeros(16000 * 2, dtype="<i2").tobytes())
        return out_wav

    monkeypatch.setattr(runner_mod, "extract_audio_16k_wav", _fake_extract)
    runner = runner_mod.PipelineRunner(ws, settings, store, event_bus=bus)
    monkeypatch.setattr(
        runner.asr_worker,
        "transcribe_chunks",
        lambda *_a, **_kw: [{"start": 0.2, "end": 1.2, "speaker": "S01", "text": "はい"}],
    )
    try:
        jids, _, _ = store.submit_batch(
            [NewJobRequest(video_path=vid, output_dir="", mode="ja_only", target_lang="简体中文", backend="llamacpp")]
        )
        res = runner.execute_job(jids[0])
        assert res is not None and res.status == "done"
        assert seen_seq_flags == [False]
        run_log = ws.job_logs_dir / jids[0] / f"{vid.stem}.run.log"
        assert "跳过顺序视频轨读取" in run_log.read_text(encoding="utf-8")
    finally:
        store.close()


def test_audit_p0_p1_error_redaction_hf_endpoint_and_trial_load_subprocess(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import subprocess as sp_mod

    import httpx

    from core import hub as hub_mod
    from core import model_updater as mu_mod
    from core.errors import classify_job_error, is_fatal_cuda_error
    from core.settings import SPEC_BY_KEY, SettingsManager, validate_hf_endpoint

    # 1. `httpx.ProxyError` classifies as NETWORK_ERROR and redacts HTTP/SOCKS5 credentials;
    #    AppError, ValueError, and PIPELINE_ERROR also redact credentials.
    from core.errors import AppError

    code_p, msg_p = classify_job_error(httpx.ProxyError("tunnel http://alice:supersecret@127.0.0.1:7890 failed"))
    assert code_p == "NETWORK_ERROR" and "supersecret" not in msg_p
    code_s, msg_s = classify_job_error(httpx.ProxyError("tunnel socks5://alice:sockspw@127.0.0.1:1080 failed"))
    assert code_s == "NETWORK_ERROR" and "sockspw" not in msg_s
    code_app, msg_app = classify_job_error(AppError("NET_ERR", "via socks5h://u:apppw@127.0.0.1:1080"))
    assert code_app == "NET_ERR" and "apppw" not in msg_app
    code_g, msg_g = classify_job_error(RuntimeError("failed via http://bob:mysecretpw@127.0.0.1:8080"))
    assert code_g == "PIPELINE_ERROR" and "mysecretpw" not in msg_g
    net_msg, net_raw = hub_mod.format_network_error(
        AppError("NET_ERR", "connect socks5://u:secret99@127.0.0.1:1080"), action="下载"
    )
    assert "secret99" not in net_msg and "secret99" not in net_raw
    val_msg, val_raw = hub_mod.format_network_error(
        ValueError("bad proxy socks5h://u:valpw88@127.0.0.1:1080"), action="下载"
    )
    assert "valpw88" not in val_msg and "valpw88" not in val_raw

    # 2. Underscore `OUT_OF_DEVICE_MEMORY` is caught by `is_fatal_cuda_error`.
    assert is_fatal_cuda_error(RuntimeError("ggml_vulkan: VK_ERROR_OUT_OF_DEVICE_MEMORY"))

    # 3. Retired `HF_HOME` is removed from SETTINGS_SPECS; `validate_hf_endpoint` validates URLs strictly.
    assert "HF_HOME" not in SPEC_BY_KEY
    assert validate_hf_endpoint("") == ""
    assert validate_hf_endpoint("https://hf-mirror.com/") == "https://hf-mirror.com"
    with pytest.raises(ValueError):
        validate_hf_endpoint("ftp://bad.example")
    with pytest.raises(ValueError):
        validate_hf_endpoint("not-a-valid-url")

    # 4. Real `python -m asr.worker --probe-devices` subprocess imports cleanly and emits structured JSON prefix.
    import os
    import sys

    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    probe_env = dict(os.environ)
    probe_env["PYTHONPATH"] = src_dir + os.pathsep + probe_env.get("PYTHONPATH", "")
    probe_env["PYTHONIOENCODING"] = "utf-8"
    empty_rt = tmp_path / "empty_rt"
    empty_rt.mkdir()
    real_probe = sp_mod.run(
        [sys.executable, "-m", "asr.worker", "--probe-devices", str(empty_rt)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30.0,
        env=probe_env,
    )
    assert "ImportError" not in real_probe.stderr
    from core import llama_runtime as rt_mod

    prefix_lines = [ln for ln in real_probe.stdout.splitlines() if ln.startswith(rt_mod.GGML_PROBE_JSON_PREFIX)]
    assert len(prefix_lines) == 1
    parsed_probe = json.loads(prefix_lines[0][len(rt_mod.GGML_PROBE_JSON_PREFIX):])
    assert parsed_probe["ok"] is False and "error" in parsed_probe

    # 5. `trial_load_asr_model_subprocess` forwards `--gpu-index`, `--backend`, and `CUDA_DEVICE_ORDER`.
    from asr.worker import _parse_trial_load_flags
    from core.gpu import GpuDeviceInfo

    assert _parse_trial_load_flags(["--gpu-index", "1", "--backend", "cuda", "--allow-non-amd-vulkan"]) == (
        1,
        "cuda",
        True,
    )
    seen_calls: list[tuple[list[str], dict[str, str]]] = []

    def _fake_run(cmd: list[str], **kw: Any) -> sp_mod.CompletedProcess[str]:
        seen_calls.append((list(cmd), dict(kw.get("env") or {})))
        return sp_mod.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")

    monkeypatch.setattr(mu_mod.subprocess, "run", _fake_run)
    mu_mod.trial_load_asr_model_subprocess(
        tmp_path / "rt",
        tmp_path / "m.gguf",
        tmp_path / "p.gguf",
        gpu_index=1,
        backend="cuda",
        allow_non_amd_vulkan=False,
    )
    assert seen_calls
    cmd0, env0 = seen_calls[0]
    assert "--trial-load" in cmd0
    assert cmd0[cmd0.index("--gpu-index") + 1] == "1"
    assert cmd0[cmd0.index("--backend") + 1] == "cuda"
    assert env0.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID"

    # `_resolve_trial_load_target` passes real multi-GPU index & backend matching formal ASR selection.
    ws_trial = WorkspacePaths(tmp_path / "trial_target_ws")
    ws_trial.ensure_runtime_dirs()
    snap_trial = SettingsManager(ws_trial).current()
    rtx_idx1 = GpuDeviceInfo(index=1, name="RTX 4060 Ti", total_mb=8188, free_mb=7200, used_mb=988, compute_cap="8.9")
    monkeypatch.setattr(
        mu_mod,
        "select_runtime_spec",
        lambda *_a, **_kw: (rt_mod.PINNED_CUDA13_RUNTIME, [rtx_idx1]),
    )
    trial_target = mu_mod._resolve_trial_load_target(ws_trial, snap_trial)
    assert trial_target[:3] == (1, "cuda", False)
    assert trial_target[3] is not None and trial_target[3].device_index == 1

    monkeypatch.setattr(
        mu_mod.subprocess,
        "run",
        lambda cmd, **_kw: sp_mod.CompletedProcess(cmd, 1, stdout="", stderr="bad gguf\n"),
    )
    with pytest.raises(FatalCudaError, match="bad gguf"):
        mu_mod.trial_load_asr_model_subprocess(tmp_path / "rt", tmp_path / "m.gguf", tmp_path / "p.gguf")

    # 6. `WorkspaceInstanceLock._sweep_disposable_tmp()` skips `tmp/mux/` while cross-process `mux.lock` is held.
    from core.mux import acquire_mux_slot
    from core.paths import WorkspaceInstanceLock

    ws_mux = WorkspacePaths(tmp_path / "mux_sweep_ws")
    ws_mux.ensure_runtime_dirs()
    active_mux_stage = ws_mux.mux_tmp_dir / "active-stage"
    active_mux_stage.mkdir(parents=True, exist_ok=True)
    stage_srt = active_mux_stage / "track.srt"
    stage_srt.write_text("1\n00:00:00,500 --> 00:00:01,500\nhi\n", encoding="utf-8")

    inst_lock = WorkspaceInstanceLock(ws_mux)
    with acquire_mux_slot(ws_mux, timeout_s=0.2):
        inst_lock._sweep_disposable_tmp(preserve_job_ids=set())
        assert stage_srt.is_file(), "Active mux staging dir must not be deleted while mux.lock is held"
    inst_lock._sweep_disposable_tmp(preserve_job_ids=set())
    assert not ws_mux.mux_tmp_dir.exists()


def test_windows_system32_fallbacks_when_path_missing_and_na_memory_tolerance(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import os
    import subprocess as sp_mod

    from core.gpu import discovery as gpu_mod
    from core import paths as paths_mod
    from web import security as sec_mod

    if os.name != "nt":
        pytest.skip("Windows System32 fallback test")

    fake_win = tmp_path / "Windows"
    sys32 = fake_win / "System32"
    ps_dir = sys32 / "WindowsPowerShell" / "v1.0"
    ps_dir.mkdir(parents=True)
    fake_nvsmi = sys32 / "nvidia-smi.exe"
    fake_taskkill = sys32 / "taskkill.exe"
    fake_ps = ps_dir / "powershell.exe"
    fake_nvsmi.write_bytes(b"nvsmi")
    fake_taskkill.write_bytes(b"taskkill")
    fake_ps.write_bytes(b"ps")

    monkeypatch.setattr(paths_mod.shutil, "which", lambda _name: None)
    monkeypatch.setenv("SystemRoot", str(fake_win))
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    assert gpu_mod.find_nvidia_smi() == str(fake_nvsmi)
    assert paths_mod.find_windows_system_exe("taskkill") == str(fake_taskkill)
    assert sec_mod._powershell_exe() == str(fake_ps)

    # `probe_nvidia_gpus()` derives `free_mb` when `memory.free` is `[N/A]` instead of dropping the GPU.
    monkeypatch.setattr(
        gpu_mod.subprocess,
        "run",
        lambda cmd, **_kw: sp_mod.CompletedProcess(
            cmd,
            0,
            stdout="0, NVIDIA GeForce RTX 5070 Ti, 16303, [N/A], 2534, 621.47, 12.0\n",
            stderr="",
        ),
    )
    gpus = gpu_mod.probe_nvidia_gpus()
    assert len(gpus) == 1
    assert gpus[0].name == "NVIDIA GeForce RTX 5070 Ti"
    assert gpus[0].total_mb == 16303
    assert gpus[0].used_mb == 2534
    assert gpus[0].free_mb == 16303 - 2534
    assert gpus[0].compute_cap == "12.0"
    assert gpu_mod.supports_cuda13(gpus[0]) is True


def test_runtime_prefetch_emits_warn_on_failure_and_preserves_zip_until_probe_succeeds(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import hashlib
    import io
    import os
    import subprocess as sp_mod
    import zipfile

    import httpx

    from core import llama_runtime as rt_mod
    from core.events import EventBus
    from core.gpu import GpuDeviceInfo
    from core.settings import SettingsManager

    ws = WorkspacePaths(tmp_path / "prefetch_resilience_ws")
    ws.ensure_runtime_dirs()
    snap = SettingsManager(ws).current()

    server_name = "llama-server.exe" if os.name == "nt" else "llama-server"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(server_name, b"vk-srv")
        for dll in ("ggml.dll", "ggml-base.dll", "ggml-vulkan.dll", "llama.dll"):
            zf.writestr(dll, b"vk-dll")
    vk_zip_bytes = buf.getvalue()
    vk_zip_sha = hashlib.sha256(vk_zip_bytes).hexdigest()

    fake_vk_spec = rt_mod.PinnedRuntimeSpec(
        version=rt_mod.PINNED_LLAMACPP_VERSION,
        tag=rt_mod.PINNED_LLAMACPP_ABI_TAG,
        archive_name="llama-b12977-bin-win-vulkan-x64.zip",
        archive_url="https://mock.local/llama-b12977-bin-win-vulkan-x64.zip",
        archive_sha256=vk_zip_sha,
        cudart_name="",
        cudart_url="",
        cudart_sha256="",
        backend="vulkan",
        display_name="Vulkan",
        size_hint="~37 MB",
    )
    amd_gpu = GpuDeviceInfo(
        index=0,
        name="AMD Radeon RX 7800 XT",
        total_mb=16368,
        free_mb=14800,
        used_mb=1568,
        backend="vulkan",
        vendor="amd",
    )
    monkeypatch.setattr(rt_mod, "PINNED_VULKAN_RUNTIME", fake_vk_spec)
    monkeypatch.setattr(rt_mod, "probe_gpus", lambda _s=None: [amd_gpu])

    downloads: list[str] = []

    def _mock_handler(req: httpx.Request) -> httpx.Response:
        downloads.append(str(req.url))
        return httpx.Response(200, content=vk_zip_bytes, headers={"Content-Length": str(len(vk_zip_bytes))})

    monkeypatch.setattr(
        rt_mod,
        "build_sync_http_client",
        lambda *_a, **_kw: httpx.Client(transport=httpx.MockTransport(_mock_handler)),
    )

    # 1. `probe_ggml_discrete_gpus` uses a 45s timeout.
    seen_timeouts: list[float] = []

    def _capture_timeout(cmd: list[str], **kw: Any) -> sp_mod.CompletedProcess[str]:
        seen_timeouts.append(float(kw.get("timeout", 0)))
        return sp_mod.CompletedProcess(
            cmd,
            0,
            stdout=f'{rt_mod.GGML_PROBE_JSON_PREFIX}{{"ok": true, "devices": [{{"name": "Vulkan0", "description": "AMD Radeon RX 7800 XT", "type": 1, "backend": "vulkan", "total_mb": 16368, "free_mb": 14800}}]}}\n',
            stderr="",
        )

    orig_sp_run = sp_mod.run
    monkeypatch.setattr(rt_mod.subprocess, "run", _capture_timeout)
    devs, _ = rt_mod.probe_ggml_discrete_gpus(tmp_path, backend="vulkan")
    assert len(devs) == 1 and seen_timeouts == [45.0]

    # TimeoutExpired produces a clean localized timeout message without leaking raw command argv.
    def _raise_timeout(cmd: list[str], **_kw: Any) -> sp_mod.CompletedProcess[str]:
        raise sp_mod.TimeoutExpired(cmd=cmd, timeout=45)

    monkeypatch.setattr(rt_mod.subprocess, "run", _raise_timeout)
    with pytest.raises(FatalCudaError) as timeout_exc:
        rt_mod.probe_ggml_discrete_gpus(tmp_path, backend="vulkan")
    monkeypatch.setattr(rt_mod.subprocess, "run", orig_sp_run)
    assert "自检超时" in timeout_exc.value.user_message
    assert "asr.worker" not in timeout_exc.value.user_message

    # 2. Failed self-check preserves the verified zip in `.downloads` and emits a redacted warn event in prefetch.
    probe_calls = 0

    def _flaky_probe(*_a: Any, **_kw: Any) -> tuple[list[dict[str, Any]], str]:
        nonlocal probe_calls
        probe_calls += 1
        if probe_calls == 1:
            raise FatalCudaError("驱动过旧（代理 http://u:secret42@127.0.0.1:7890）")
        return (
            [{"name": "Vulkan0", "description": "AMD Radeon RX 7800 XT", "total_mb": 16368, "free_mb": 14800}],
            "Vulkan0",
        )

    monkeypatch.setattr(rt_mod, "probe_ggml_discrete_gpus", _flaky_probe)
    bus = EventBus()
    rt_mod._PREFETCH_THREAD = None
    rt_mod.start_llama_runtime_prefetch(ws, snap, bus)
    assert rt_mod._PREFETCH_THREAD is not None
    rt_mod._PREFETCH_THREAD.join(timeout=10.0)

    warn_logs = [item for item in bus.recent_logs() if item.get("level") == "warn"]
    assert len(warn_logs) == 1
    assert "后台准备本地 Vulkan 推理运行库未完成" in warn_logs[0]["message"]
    assert "驱动过旧" in warn_logs[0]["message"]
    assert "secret42" not in warn_logs[0]["message"]
    cached_zip = ws.models_dir / "runtime" / ".downloads" / fake_vk_spec.archive_name
    assert cached_zip.is_file() and len(downloads) == 1

    # 3. Retry reuses the preserved zip (zero extra HTTP downloads); post-install unlink OSError never fails install.
    orig_unlink = Path.unlink

    def _fail_zip_unlink(self: Path, missing_ok: bool = False) -> None:
        if self == cached_zip:
            raise PermissionError("simulated AV handle lock on zip")
        orig_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", _fail_zip_unlink)
    probed_out: list[dict[str, Any]] = []
    rt_dir = rt_mod.ensure_llama_runtime(ws, snap, probe_devices_out=probed_out)
    monkeypatch.setattr(Path, "unlink", orig_unlink)
    assert rt_dir == ws.runtime_llama_dir
    assert len(downloads) == 1
    assert cached_zip.is_file()  # Cleanup was skipped best-effort while install succeeded.
    assert len(probed_out) == 1 and probed_out[0]["name"] == "Vulkan0"
