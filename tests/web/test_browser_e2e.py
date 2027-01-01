"""Real Microsoft Edge / Chromium CDP end-to-end interactive UI regression test."""

from __future__ import annotations

import asyncio
import hashlib
import http.server
import io
import json
import socket
import subprocess
import threading
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import pytest
import uvicorn

from core.paths import WorkspacePaths
from core.updater import (
    RELEASE_INDEX_NAME,
    RELEASE_INDEX_SCHEMA,
    RELEASE_MANIFEST_SCHEMA,
    UPDATE_ARCHIVE_NAME,
    UPDATE_MANIFEST_NAME,
    UPDATE_SHA256_NAME,
)
from web.app import create_app


def _find_chromium() -> Path | None:
    for candidate in (
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    ):
        if candidate.is_file():
            return candidate
    return None


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _start_mock_github_release_server(version: str = "1.9.0") -> tuple[http.server.ThreadingHTTPServer, str]:
    files = {
        "jav-sub.exe": b"exe-bytes",
        "launcher.py": b"# launcher\n",
        "pyproject.toml": f'[project]\nname = "jav-sub"\nversion = "{version}"\n'.encode("utf-8"),
        "uv.lock": b"version = 1\n",
        "src/core/paths.py": b"# paths\n",
    }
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
                    "category": "payload",
                    "bytes": len(raw),
                    "sha256": hashlib.sha256(raw).hexdigest(),
                }
                for rel, raw in sorted(files.items())
            ],
        }
    ).encode("utf-8")

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel, raw in sorted(files.items()):
            zf.writestr(f"jav-sub/{rel}", raw)
    zip_bytes = buf.getvalue()
    zip_sha = hashlib.sha256(zip_bytes).hexdigest()

    port = _free_port()
    base = f"http://127.0.0.1:{port}"
    rel_json = json.dumps(
        {
            "tag_name": f"v{version}",
            "draft": False,
            "prerelease": False,
            "html_url": f"{base}/release",
            "body": f"## v{version}\n- Faster MOSS GGML runtime",
            "assets": [
                {
                    "name": UPDATE_ARCHIVE_NAME,
                    "browser_download_url": f"{base}/{UPDATE_ARCHIVE_NAME}",
                    "digest": f"sha256:{zip_sha}",
                },
                {
                    "name": UPDATE_SHA256_NAME,
                    "browser_download_url": f"{base}/{UPDATE_SHA256_NAME}",
                },
                {
                    "name": UPDATE_MANIFEST_NAME,
                    "browser_download_url": f"{base}/{UPDATE_MANIFEST_NAME}",
                },
            ],
        }
    ).encode("utf-8")

    routes = {
        "/latest": ("application/json", rel_json),
        f"/{UPDATE_ARCHIVE_NAME}": ("application/zip", zip_bytes),
        f"/{UPDATE_SHA256_NAME}": ("text/plain", f"{zip_sha}  {UPDATE_ARCHIVE_NAME}\n".encode("ascii")),
        f"/{UPDATE_MANIFEST_NAME}": ("application/json", manifest_bytes),
    }

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            hit = routes.get(self.path)
            if not hit:
                self.send_response(404)
                self.end_headers()
                return
            ctype, body = hit
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, _fmt: str, *_a: Any) -> None:
            return

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return (srv, f"{base}/latest")


@pytest.mark.e2e
def test_browser_e2e_interactive_clicks_sse_and_updater(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    browser_exe = _find_chromium()
    if browser_exe is None:
        pytest.skip("No Edge/Chrome binary available")

    import websockets

    rel_srv, rel_api_url = _start_mock_github_release_server("1.9.0")
    monkeypatch.setenv("JAV_SUB_RELEASE_API_URL", rel_api_url)

    # Seed mock HF server + legacy local MOSS weights so we also verify the opt-in model update UI.
    from asr.moss_spec import DEFAULT_ASR_MMPROJ_FILE, DEFAULT_ASR_MODEL_FILE, DEFAULT_ASR_MODEL_REPO
    from core import model_updater as mu_mod
    from core.hub import repo_dir_slug

    old_m_bytes = b"e2e-old-moss-model"
    old_p_bytes = b"e2e-old-moss-mmproj"
    new_m_bytes = b"e2e-new-moss-model"
    new_p_bytes = b"e2e-new-moss-mmproj"
    rev_new = "e" * 40
    new_m_sha = hashlib.sha256(new_m_bytes).hexdigest()
    new_p_sha = hashlib.sha256(new_p_bytes).hexdigest()

    hf_routes = {
        f"/api/models/{DEFAULT_ASR_MODEL_REPO}?blobs=true": (
            "application/json",
            json.dumps(
                {
                    "sha": rev_new,
                    "siblings": [
                        {"rfilename": DEFAULT_ASR_MODEL_FILE, "size": len(new_m_bytes), "lfs": {"oid": new_m_sha, "size": len(new_m_bytes)}},
                        {"rfilename": DEFAULT_ASR_MMPROJ_FILE, "size": len(new_p_bytes), "lfs": {"oid": new_p_sha, "size": len(new_p_bytes)}},
                    ],
                }
            ).encode("utf-8"),
        ),
        f"/{DEFAULT_ASR_MODEL_REPO}/resolve/{rev_new}/{DEFAULT_ASR_MODEL_FILE}": ("application/octet-stream", new_m_bytes),
        f"/{DEFAULT_ASR_MODEL_REPO}/resolve/{rev_new}/{DEFAULT_ASR_MMPROJ_FILE}": ("application/octet-stream", new_p_bytes),
    }

    class _MockHfHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            hit = hf_routes.get(self.path)
            if not hit:
                self.send_response(404)
                self.end_headers()
                return
            ctype, body = hit
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, _fmt: str, *_a: Any) -> None:
            return

    hf_port = _free_port()
    hf_srv = http.server.ThreadingHTTPServer(("127.0.0.1", hf_port), _MockHfHandler)
    threading.Thread(target=hf_srv.serve_forever, daemon=True).start()

    monkeypatch.setattr(
        mu_mod,
        "get_bundled_asr_spec",
        lambda: mu_mod.AsrModelTargetSpec(
            repo=DEFAULT_ASR_MODEL_REPO,
            revision=rev_new,
            model_file=DEFAULT_ASR_MODEL_FILE,
            mmproj_file=DEFAULT_ASR_MMPROJ_FILE,
            model_sha256=new_m_sha,
            mmproj_sha256=new_p_sha,
            model_bytes=len(new_m_bytes),
            mmproj_bytes=len(new_p_bytes),
            source="bundled",
        ),
    )

    ws = WorkspacePaths(tmp_path / "e2e_install")
    ws.ensure_runtime_dirs()
    (ws.root / "pyproject.toml").write_text('[project]\nname = "jav-sub"\nversion = "1.1.0"\n', encoding="utf-8")
    (ws.config_file).write_text(
        json.dumps({"HF_ENDPOINT": f"http://127.0.0.1:{hf_port}"}),
        encoding="utf-8",
    )
    legacy_dir = ws.models_dir / repo_dir_slug(DEFAULT_ASR_MODEL_REPO)
    legacy_dir.mkdir(parents=True, exist_ok=True)
    (legacy_dir / DEFAULT_ASR_MODEL_FILE).write_bytes(old_m_bytes)
    (legacy_dir / DEFAULT_ASR_MMPROJ_FILE).write_bytes(old_p_bytes)
    # Copy static icon assets so `/assets/images/icon.png` returns HTTP 200 without 404 console errors.
    repo_assets = Path(__file__).resolve().parents[2] / "src" / "assets" / "images"
    dst_assets = ws.root / "src" / "assets" / "images"
    dst_assets.mkdir(parents=True, exist_ok=True)
    for img in repo_assets.glob("*"):
        (dst_assets / img.name).write_bytes(img.read_bytes())

    sample_video = tmp_path / "sample-a.mp4"
    sample_video.write_bytes(b"fake-video-content")
    import app.network as net_mod
    import web.app as web_app_mod

    monkeypatch.setattr(web_app_mod, "pick_native_videos", lambda: [str(sample_video)])
    monkeypatch.setattr(
        net_mod,
        "fetch_available_models",
        lambda *_a, **_kw: ["deepseek/deepseek-v4-flash", "openai/gpt-5.2-mini"],
    )

    restarted = threading.Event()
    app = create_app(
        paths=ws,
        on_restart_for_update=restarted.set,
        start_background_probes=False,
    )
    # Stub job execution so submitted job completes cleanly with a real verified archive in E2E.
    from pipeline.publisher import publish_job_outputs

    def _fast_done(
        job_id: str,
        cancel_event: Any = None,
        claimed_job: Any = None,
        is_pause_requested: Any = None,
    ) -> Any:
        del cancel_event, is_pause_requested
        rec = claimed_job if claimed_job is not None else app.state.runtime.store.start_run(job_id)
        if rec:
            pub = publish_job_outputs(
                ws,
                job_id=job_id,
                run_id=str(rec["run_id"]),
                video_path=Path(rec["video_path"]),
                target_srt_path=Path(rec["output_path"]),
                mode=str(rec["mode"]),
                target_lang=str(rec["target_lang"]),
                cues=[{"start": 0.5, "end": 2.5, "speaker": "S01", "text": "おはよう。"}],
                translations=None if rec["mode"] == "ja_only" else ["早安。"],
                run_log_path=None,
                metadata={
                    "asr_degraded_ranges": [
                        {"start": 10.0, "end": 40.0, "reason": "loop_detected", "empty": True},
                        {"start": 60.0, "end": 70.0, "reason": "truncated_at_cap", "empty": False},
                    ]
                },
            )
            done_rec = app.state.runtime.store.finish_run(
                job_id,
                rec["run_id"],
                status="done",
                subtitle_cue_count=12,
                generation_dir=str(pub.generation_dir),
            )
            app.state.runtime.runner._emit_terminal(done_rec)

    monkeypatch.setattr(app.state.runtime.runner, "execute_job", _fast_done)

    app_port = _free_port()
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=app_port, log_level="error"))
    srv_thread = threading.Thread(target=srv.run, daemon=True)
    srv_thread.start()
    deadline = time.monotonic() + 10.0
    while not srv.started and time.monotonic() < deadline:
        time.sleep(0.05)
    assert srv.started

    cdp_port = _free_port()
    user_data = tmp_path / "edge_profile"
    proc = subprocess.Popen(
        [
            str(browser_exe),
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-extensions",
            "--disable-background-networking",
            f"--user-data-dir={user_data}",
            f"--remote-debugging-port={cdp_port}",
            "--window-size=1280,820",
            f"http://127.0.0.1:{app_port}/",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        ws_url = ""
        for _ in range(120):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{cdp_port}/json/list", timeout=1) as resp:
                    pages = json.loads(resp.read().decode("utf-8"))
                    for p in pages:
                        if (
                            p.get("type") == "page"
                            and str(p.get("url") or "").startswith(f"http://127.0.0.1:{app_port}")
                            and p.get("webSocketDebuggerUrl")
                        ):
                            ws_url = p["webSocketDebuggerUrl"]
                            break
                if ws_url:
                    break
            except Exception:
                time.sleep(0.1)
        assert ws_url, "CDP page websocket did not become ready"

        async def _drive_browser() -> None:
            exceptions: list[str] = []
            console_errors: list[str] = []
            http_errors: list[tuple[int, str]] = []
            msg_id = 0

            async with websockets.connect(ws_url, max_size=16 * 1024 * 1024) as conn:
                pending: dict[int, asyncio.Future[dict[str, Any]]] = {}

                async def _reader() -> None:
                    async for raw in conn:
                        data = json.loads(raw)
                        if "id" in data:
                            fut = pending.pop(data["id"], None)
                            if fut and not fut.done():
                                fut.set_result(data.get("result") or {})
                            continue
                        method = data.get("method", "")
                        params = data.get("params") or {}
                        if method == "Runtime.exceptionThrown":
                            exceptions.append(str(params))
                        elif method == "Runtime.consoleAPICalled" and params.get("type") == "error":
                            console_errors.append(str(params.get("args")))
                        elif method == "Network.responseReceived":
                            resp_info = params.get("response") or {}
                            status = int(resp_info.get("status") or 0)
                            url = str(resp_info.get("url") or "")
                            if status >= 400 and not url.endswith("/favicon.ico"):
                                http_errors.append((status, url))

                reader_task = asyncio.create_task(_reader())
                try:
                    async def _send(method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
                        nonlocal msg_id
                        msg_id += 1
                        fut: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
                        pending[msg_id] = fut
                        await conn.send(json.dumps({"id": msg_id, "method": method, "params": params or {}}))
                        return await asyncio.wait_for(fut, timeout=10.0)

                    async def _eval(expr: str) -> Any:
                        res = await _send(
                            "Runtime.evaluate",
                            {"expression": expr, "returnByValue": True, "awaitPromise": True},
                        )
                        return (res.get("result") or {}).get("value")

                    async def _wait_until(expr: str, *, tries: int = 60, delay: float = 0.05) -> bool:
                        for _ in range(tries):
                            if await _eval(expr):
                                return True
                            await asyncio.sleep(delay)
                        return bool(await _eval(expr))

                    await _send("Runtime.enable")
                    await _send("Network.enable")
                    await _send("Page.enable")

                    # Wait for SSE green dot (`conn-indicator connected`).
                    assert await _wait_until(
                        "document.getElementById('conn-dot')?.classList.contains('connected') || false",
                        tries=40,
                        delay=0.1,
                    ) is True

                    # Expand translation settings, change target language, save.
                    await _eval("document.querySelector('#panel-translation > summary').click()")
                    await _eval(
                        "const s = document.getElementById('api-target-lang');"
                        "s.value = '繁體中文'; s.dispatchEvent(new Event('change', {bubbles:true}));"
                        "document.getElementById('btn-save-translation').click();"
                    )
                    assert await _wait_until(
                        "!document.getElementById('btn-save-translation').disabled"
                        " && !document.getElementById('btn-save-translation').classList.contains('btn-save-dirty')"
                        " && document.getElementById('translation-summary-tag').textContent === '本地 · 繁中'"
                    ) is True
                    zh_label = await _eval("document.querySelector('#r-mode option[value=\"zh\"]').textContent")
                    assert zh_label == "繁體中文"
                    seg_zh_label = await _eval("document.querySelector('#mode-segmented [data-mode=\"zh\"]').textContent")
                    assert seg_zh_label == "繁體中文"
                    assert await _eval("document.getElementById('translation-summary-tag').textContent") == "本地 · 繁中"

                    # Verify Apple 3-way segmented control, theme toggle, 4-item context menu, and collapsible log drawer.
                    await _eval("document.querySelector('#mode-segmented [data-mode=\"ja_only\"]').click()")
                    assert await _eval("document.getElementById('translation-summary-tag').textContent") == "仅日文 · 已跳过"
                    await _eval("document.querySelector('#mode-segmented [data-mode=\"bilingual\"]').click()")
                    assert await _eval("document.getElementById('r-mode').value") == "bilingual"
                    await _eval("document.querySelector('#mode-segmented [data-mode=\"zh\"]').click()")
                    assert await _eval("document.getElementById('r-mode').value") == "zh"

                    # Verify vocalisation filter switch is first in #panel-translation, defaults OFF,
                    # persists immediately, and updates #translation-summary-tag in zh and ja_only modes.
                    assert await _eval("Boolean(document.querySelector('#panel-translation .collapsible-body > :first-child #filter-vocalisations'))") is True
                    assert await _eval("document.getElementById('filter-vocalisations').checked") is False
                    assert await _eval("document.getElementById('translation-summary-tag').textContent") == "本地 · 繁中"
                    await _eval("document.getElementById('filter-vocalisations').click()")
                    assert await _wait_until(
                        "!document.getElementById('filter-vocalisations').disabled"
                        " && document.getElementById('filter-vocalisations').checked === true"
                        " && document.getElementById('translation-summary-tag').textContent === '本地 · 繁中 · 过滤'"
                    ) is True
                    assert await _eval("(async () => (await (await fetch('/api/settings')).json()).filter_vocalisations)()") is True
                    await _eval("document.querySelector('#mode-segmented [data-mode=\"ja_only\"]').click()")
                    assert await _eval("document.getElementById('translation-summary-tag').textContent") == "仅日文 · 过滤"
                    assert await _eval("document.getElementById('translation-summary-tag').dataset.on") == "on"
                    await _eval("document.querySelector('#mode-segmented [data-mode=\"zh\"]').click()")
                    await _eval("document.getElementById('filter-vocalisations').click()")
                    assert await _wait_until(
                        "!document.getElementById('filter-vocalisations').disabled"
                        " && document.getElementById('filter-vocalisations').checked === false"
                        " && document.getElementById('translation-summary-tag').textContent === '本地 · 繁中'"
                    ) is True
                    assert await _eval("(async () => (await (await fetch('/api/settings')).json()).filter_vocalisations)()") is False

                    # Verify strip-punctuation switch defaults OFF, persists immediately, and updates summary tag.
                    assert await _eval("document.getElementById('strip-punctuation').checked") is False
                    await _eval("document.getElementById('strip-punctuation').click()")
                    assert await _wait_until(
                        "!document.getElementById('strip-punctuation').disabled"
                        " && document.getElementById('strip-punctuation').checked === true"
                        " && document.getElementById('translation-summary-tag').textContent === '本地 · 繁中 · 去标点'"
                    ) is True
                    assert await _eval("(async () => (await (await fetch('/api/settings')).json()).strip_punctuation)()") is True
                    await _eval("document.getElementById('strip-punctuation').click()")
                    assert await _wait_until(
                        "!document.getElementById('strip-punctuation').disabled"
                        " && document.getElementById('strip-punctuation').checked === false"
                        " && document.getElementById('translation-summary-tag').textContent === '本地 · 繁中'"
                    ) is True
                    assert await _eval("(async () => (await (await fetch('/api/settings')).json()).strip_punctuation)()") is False

                    # Verify wrap-lines switch defaults ON, persists immediately, and updates summary tag only when OFF.
                    assert await _eval("document.getElementById('wrap-lines').checked") is True
                    await _eval("document.getElementById('wrap-lines').click()")
                    assert await _wait_until(
                        "!document.getElementById('wrap-lines').disabled"
                        " && document.getElementById('wrap-lines').checked === false"
                        " && document.getElementById('translation-summary-tag').textContent === '本地 · 繁中 · 不拆行'"
                    ) is True
                    assert await _eval("(async () => (await (await fetch('/api/settings')).json()).wrap_lines)()") is False
                    await _eval("document.getElementById('wrap-lines').click()")
                    assert await _wait_until(
                        "!document.getElementById('wrap-lines').disabled"
                        " && document.getElementById('wrap-lines').checked === true"
                        " && document.getElementById('translation-summary-tag').textContent === '本地 · 繁中'"
                    ) is True
                    assert await _eval("(async () => (await (await fetch('/api/settings')).json()).wrap_lines)()") is True

                    t0 = await _eval("document.documentElement.dataset.theme || 'light'")
                    await _eval("document.getElementById('btn-theme-toggle').click()")
                    t1 = await _eval("document.documentElement.dataset.theme || 'light'")
                    assert t1 != t0
                    sun_disp = await _eval("getComputedStyle(document.getElementById('icon-theme-sun')).display")
                    moon_disp = await _eval("getComputedStyle(document.getElementById('icon-theme-moon')).display")
                    if t1 == "dark":
                        assert sun_disp != "none" and moon_disp == "none"
                    else:
                        assert sun_disp == "none" and moon_disp != "none"
                    await _eval("document.getElementById('btn-theme-toggle').click()")
                    t2 = await _eval("document.documentElement.dataset.theme || 'light'")
                    assert t2 == t0

                    # Verify toggling the independent CN mirror switch updates the network badge without errors.
                    assert await _eval("document.getElementById('cn-mirror-enabled').checked") is False
                    await _eval(
                        "(() => {"
                        "  const el = document.getElementById('cn-mirror-enabled');"
                        "  el.checked = true; el.dispatchEvent(new Event('change', {bubbles:true}));"
                        "})()"
                    )
                    assert await _wait_until(
                        "!document.getElementById('cn-mirror-enabled').disabled"
                        " && document.getElementById('proxy-status-tag').textContent === '国内镜像'"
                    ) is True
                    assert await _eval("document.getElementById('proxy-status-tag').dataset.on") == "on"
                    await _eval(
                        "(() => {"
                        "  const el = document.getElementById('cn-mirror-enabled');"
                        "  el.checked = false; el.dispatchEvent(new Event('change', {bubbles:true}));"
                        "})()"
                    )
                    assert await _wait_until(
                        "!document.getElementById('cn-mirror-enabled').disabled"
                        " && document.getElementById('proxy-status-tag').textContent === '未启用'"
                    ) is True

                    # Verify selecting a model from combobox marks translation settings dirty.
                    await _eval(
                        "(() => {"
                        "  const b = document.getElementById('translation-backend');"
                        "  b.value = 'openai'; b.dispatchEvent(new Event('change', {bubbles:true}));"
                        "  const k = document.getElementById('api-key');"
                        "  k.value = 'sk-e2e-test'; k.dispatchEvent(new Event('input', {bubbles:true}));"
                        "})()"
                    )
                    await _eval("document.getElementById('btn-fetch-models').click()")
                    for _ in range(40):
                        fetched = await _eval(
                            "!document.getElementById('btn-save-translation').classList.contains('btn-save-dirty')"
                            " && document.querySelectorAll('#api-model-list li').length > 0"
                        )
                        if fetched:
                            break
                        await asyncio.sleep(0.1)
                    assert await _eval("document.getElementById('btn-save-translation').classList.contains('btn-save-dirty')") is False
                    await _eval(
                        "(() => {"
                        "  const li = Array.from(document.querySelectorAll('#api-model-list li')).find(x => x.textContent === 'openai/gpt-5.2-mini');"
                        "  li.dispatchEvent(new MouseEvent('mousedown', {bubbles:true, cancelable:true}));"
                        "})()"
                    )
                    assert await _eval("document.getElementById('api-model').value") == "openai/gpt-5.2-mini"
                    assert await _eval("document.getElementById('btn-save-translation').classList.contains('btn-save-dirty')") is True
                    # Switch back to local llamacpp and save cleanly for subsequent assertions.
                    await _eval(
                        "(() => {"
                        "  const b = document.getElementById('translation-backend');"
                        "  b.value = 'llamacpp'; b.dispatchEvent(new Event('change', {bubbles:true}));"
                        "  document.getElementById('btn-save-translation').click();"
                        "})()"
                    )
                    for _ in range(40):
                        if not await _eval("document.getElementById('btn-save-translation').classList.contains('btn-save-dirty')"):
                            break
                        await asyncio.sleep(0.1)
                    assert await _eval("document.getElementById('btn-save-translation').classList.contains('btn-save-dirty')") is False

                    # Verify collapsible translation style preset, tune panel, Chinese term visibility, and reset.
                    assert await _eval("document.getElementById('translation-tune-panel').hidden") is True
                    assert await _eval("document.getElementById('api-style-preset').value") == "default"
                    await _eval(
                        "(() => {"
                        "  const s = document.getElementById('api-style-preset');"
                        "  s.value = 'spicy'; s.dispatchEvent(new Event('change', {bubbles:true}));"
                        "})()"
                    )
                    assert await _eval("document.getElementById('btn-save-translation').classList.contains('btn-save-dirty')") is True
                    assert await _eval(
                        "document.getElementById('api-translation-style').value.includes('挑逗亲密')"
                        " && document.getElementById('api-translation-style').value.includes('快停下')"
                    ) is True
                    # Selecting 'custom' while collapsed auto-expands the tune panel; switching back auto-collapses it
                    # even after style textarea blurs without typing (e.g. clicking back into the preset <select>).
                    await _eval(
                        "(() => {"
                        "  const s = document.getElementById('api-style-preset');"
                        "  s.value = 'custom'; s.dispatchEvent(new Event('change', {bubbles:true}));"
                        "  document.getElementById('api-translation-style').blur();"
                        "})()"
                    )
                    assert await _eval("document.getElementById('translation-tune-panel').hidden") is False
                    assert await _eval("document.getElementById('api-style-preset').value") == "custom"
                    await _eval(
                        "(() => {"
                        "  const s = document.getElementById('api-style-preset');"
                        "  s.value = 'spicy'; s.dispatchEvent(new Event('change', {bubbles:true}));"
                        "})()"
                    )
                    assert await _eval("document.getElementById('translation-tune-panel').hidden") is True
                    # Same auto-collapse when switching from 'custom' back to 'default'.
                    await _eval(
                        "(() => {"
                        "  const s = document.getElementById('api-style-preset');"
                        "  s.value = 'custom'; s.dispatchEvent(new Event('change', {bubbles:true}));"
                        "  s.value = 'default'; s.dispatchEvent(new Event('change', {bubbles:true}));"
                        "})()"
                    )
                    assert await _eval("document.getElementById('translation-tune-panel').hidden") is True
                    # Manually opening via '微调' stays open when switching presets.
                    await _eval("document.getElementById('btn-toggle-style-tune').click()")
                    assert await _eval("document.getElementById('translation-tune-panel').hidden") is False
                    await _eval(
                        "(() => {"
                        "  const s = document.getElementById('api-style-preset');"
                        "  s.value = 'custom'; s.dispatchEvent(new Event('change', {bubbles:true}));"
                        "  s.value = 'spicy'; s.dispatchEvent(new Event('change', {bubbles:true}));"
                        "})()"
                    )
                    assert await _eval("document.getElementById('translation-tune-panel').hidden") is False
                    assert await _eval("document.getElementById('translation-terms-field').hidden") is False
                    # Switching target language to English hides Chinese body-term inputs, then restore.
                    await _eval(
                        "(() => {"
                        "  const lang = document.getElementById('api-target-lang');"
                        "  lang.value = 'English'; lang.dispatchEvent(new Event('change', {bubbles:true}));"
                        "})()"
                    )
                    assert await _eval("document.getElementById('translation-terms-field').hidden") is True
                    await _eval(
                        "(() => {"
                        "  const lang = document.getElementById('api-target-lang');"
                        "  lang.value = '繁體中文'; lang.dispatchEvent(new Event('change', {bubbles:true}));"
                        "  const m = document.getElementById('api-term-male');"
                        "  m.value = ''; m.dispatchEvent(new Event('input', {bubbles:true}));"
                        "  const g = document.getElementById('api-glossary');"
                        "  g.value = '无效行无分隔符'; g.dispatchEvent(new Event('input', {bubbles:true}));"
                        "})()"
                    )
                    assert await _eval("document.getElementById('glossary-status-hint').classList.contains('is-warn')") is True
                    assert "第 1 行格式无效" in str(await _eval("document.getElementById('glossary-status-hint').textContent"))
                    await _eval(
                        "(() => {"
                        "  const g = document.getElementById('api-glossary');"
                        "  g.value = '田中-Tanaka'; g.dispatchEvent(new Event('input', {bubbles:true}));"
                        "})()"
                    )
                    assert await _eval("document.getElementById('glossary-status-hint').classList.contains('is-warn')") is False
                    assert "已识别 1 条映射" in str(await _eval("document.getElementById('glossary-status-hint').textContent"))
                    assert await _eval("document.getElementById('style-tune-dot').hidden") is False
                    # Reset restores style and default body terms without clearing custom glossary.
                    await _eval("document.getElementById('btn-reset-style').click()")
                    assert await _eval("document.getElementById('api-style-preset').value") == "default"
                    assert await _eval("document.getElementById('api-term-male').value") == "肉棒"
                    assert await _eval("document.getElementById('api-glossary').value") == "田中-Tanaka"
                    await _eval("document.getElementById('btn-save-translation').click()")
                    for _ in range(40):
                        if not await _eval("document.getElementById('btn-save-translation').classList.contains('btn-save-dirty')"):
                            break
                        await asyncio.sleep(0.1)
                    assert await _eval("document.getElementById('btn-save-translation').classList.contains('btn-save-dirty')") is False

                    # Verify 4-item input context menu (Cut/Copy/Paste/Select All).
                    ctx_labels = await _eval(
                        "(() => {"
                        "  const el = document.getElementById('api-glossary');"
                        "  el.dispatchEvent(new MouseEvent('contextmenu', {bubbles:true, cancelable:true, clientX:20, clientY:20}));"
                        "  const btns = Array.from(document.querySelectorAll('.ctx-paste-menu button')).map(b => b.textContent);"
                        "  document.body.click();"
                        "  return btns;"
                        "})()"
                    )
                    assert ctx_labels == ["剪切", "复制", "粘贴", "全选"]

                    await _eval("document.getElementById('btn-log-toggle').click()")
                    assert await _eval("document.getElementById('log-pane').classList.contains('is-collapsed')") is True
                    await _eval("document.getElementById('btn-log-toggle').click()")
                    assert await _eval("document.getElementById('log-pane').classList.contains('is-collapsed')") is False

                    # Click drop-zone -> remove single pending item -> re-add -> submit with dirty glossary auto-flush.
                    await _eval("document.getElementById('drop-zone').click()")
                    assert await _wait_until("document.querySelectorAll('.pending-remove-btn').length === 1") is True
                    await _eval("document.querySelector('.pending-remove-btn').click()")
                    assert await _eval("document.getElementById('btn-submit').disabled") is True
                    await _eval("document.getElementById('drop-zone').click()")
                    assert await _wait_until("!document.getElementById('btn-submit').disabled") is True
                    await _eval(
                        "const g = document.getElementById('api-glossary');"
                        "g.value = 'テスト-测试'; g.dispatchEvent(new Event('input', {bubbles:true}));"
                    )
                    assert await _eval("document.getElementById('btn-save-translation').classList.contains('btn-save-dirty')") is True
                    await _eval("document.getElementById('btn-submit').click()")

                    for _ in range(40):
                        done_cards = await _eval("document.querySelectorAll('.status-pill.done').length")
                        if done_cards == 1:
                            break
                        await asyncio.sleep(0.1)
                    assert await _eval("document.querySelectorAll('.status-pill.done').length") == 1
                    assert await _eval("document.getElementById('btn-save-translation').classList.contains('btn-save-dirty')") is False
                    assert "本地" in str(await _eval("document.querySelector('.job-meta-tag').textContent"))
                    assert "耗时 --" in str(await _eval("document.querySelector('.job-detail').textContent"))

                    # Degraded badge: complete task with degraded ranges shows badge -> modal lists ranges -> copy.
                    await _eval(
                        "Object.defineProperty(navigator, 'clipboard', "
                        "{value: {writeText: async (t) => { window.__copiedText = t; }}, configurable: true})"
                    )
                    assert await _wait_until("Boolean(document.querySelector('.job-degraded-badge'))") is True
                    assert "1 段可能缺字幕" in str(await _eval("document.querySelector('.job-degraded-badge').textContent"))
                    await _eval("document.querySelector('.job-degraded-badge').focus(); document.querySelector('.job-degraded-badge').click()")
                    assert await _wait_until("!document.getElementById('degraded-modal').hidden") is True
                    assert await _eval("document.activeElement && document.activeElement.id") == "btn-degraded-close"
                    # Tab cycling stays trapped inside the open modal (never leaks to background job cards).
                    await _eval("document.getElementById('btn-degraded-copy').focus(); document.dispatchEvent(new KeyboardEvent('keydown', {key: 'Tab', bubbles: true, cancelable: true}))")
                    assert await _eval("document.activeElement && document.activeElement.id") == "btn-degraded-close"
                    assert await _eval("document.querySelectorAll('#degraded-range-list li').length") == 2
                    first_line = str(await _eval("document.querySelector('#degraded-range-list li').textContent"))
                    assert "00:00:10–00:00:40" in first_line and "重复循环" in first_line and "未产出字幕" in first_line
                    second_line = str(await _eval("document.querySelectorAll('#degraded-range-list li')[1].textContent"))
                    assert "00:01:00–00:01:10" in second_line and "触顶" in second_line and "保留部分结果" in second_line
                    await _eval("document.getElementById('btn-degraded-copy').click()")
                    for _ in range(20):
                        if await _eval("Boolean(window.__copiedText)"):
                            break
                        await asyncio.sleep(0.05)
                    copied = str(await _eval("window.__copiedText || ''"))
                    assert "降级区间清单" in copied and "00:00:10–00:00:40" in copied and "触顶" in copied
                    await _eval("document.getElementById('btn-degraded-close').click()")
                    assert await _wait_until("document.getElementById('degraded-modal').hidden") is True
                    assert await _eval("document.activeElement && document.activeElement.classList.contains('job-degraded-badge')") is True

                    # Verify completed card `···` archive menu: quick re-export bilingual, save-as modal, and retranslate.
                    await _eval("document.querySelector('.job-more-btn').click()")
                    assert await _wait_until("Boolean(document.querySelector('.job-more-menu'))") is True
                    await _eval("document.querySelector('[data-menu-action=\"export-bilingual\"]').click()")
                    for _ in range(40):
                        if (tmp_path / "sample-a.srt").is_file() and "おはよう\n早安" in (tmp_path / "sample-a.srt").read_text(encoding="utf-8"):
                            break
                        await asyncio.sleep(0.05)
                    assert "おはよう\n早安" in (tmp_path / "sample-a.srt").read_text(encoding="utf-8")

                    save_as_dir = tmp_path / "e2e_save_as"
                    await _eval("document.querySelector('.job-more-btn').click()")
                    assert await _wait_until("Boolean(document.querySelector('[data-menu-action=\"export-save-as\"]'))") is True
                    await _eval("document.querySelector('[data-menu-action=\"export-save-as\"]').click()")
                    assert await _eval("!document.getElementById('reexport-modal').hidden") is True
                    await _eval(
                        f"document.querySelector('#reexport-mode-segmented [data-mode=\"ja_only\"]').click();"
                        f"document.getElementById('reexport-output-dir').value = {json.dumps(str(save_as_dir))};"
                        "document.getElementById('btn-reexport-confirm').click();"
                    )
                    for _ in range(40):
                        if await _eval("document.getElementById('reexport-modal').hidden") and (save_as_dir / "sample-a.ja.srt").is_file():
                            break
                        await asyncio.sleep(0.05)
                    assert (save_as_dir / "sample-a.ja.srt").is_file()

                    # Open MKV soft-subtitle mux modal via `···` menu, switch to dual tracks, check layout, and close.
                    await _eval("document.querySelector('.job-more-btn').click()")
                    assert await _wait_until("Boolean(document.querySelector('[data-menu-action=\"mux-mkv\"]'))") is True
                    await _eval("document.querySelector('[data-menu-action=\"mux-mkv\"]').click()")
                    assert await _eval("!document.getElementById('mux-modal').hidden") is True
                    assert await _eval("document.getElementById('mux-output-dir').value") == ""
                    assert await _eval("document.querySelectorAll('#mux-mode-segmented .seg-btn').length") == 4
                    await _eval("document.querySelector('#mux-mode-segmented [data-mode=\"dual\"]').click()")
                    assert await _eval("document.getElementById('mux-mode').value") == "dual"
                    assert await _eval("!document.getElementById('mux-mode-hint').hidden") is True
                    await _eval("document.getElementById('btn-mux-cancel').click()")
                    assert await _wait_until("document.getElementById('mux-modal').hidden") is True

                    await _eval("document.querySelector('.job-more-btn').click()")
                    assert await _wait_until("Boolean(document.querySelector('[data-menu-action=\"retranslate\"]'))") is True
                    await _eval("document.querySelector('[data-menu-action=\"retranslate\"]').click()")
                    for _ in range(40):
                        if await _eval("document.querySelectorAll('.status-pill.done').length") == 2:
                            break
                        await asyncio.sleep(0.1)
                    assert await _eval("document.querySelectorAll('.status-pill.done').length") == 2

                    # Re-submit sample-a.mp4 while sample-a.srt exists -> conflict modal opens -> pick rename -> completes cleanly.
                    await _eval("document.getElementById('drop-zone').click()")
                    assert await _wait_until("!document.getElementById('btn-submit').disabled") is True
                    await _eval("document.getElementById('btn-submit').click()")
                    for _ in range(40):
                        if await _eval("!document.getElementById('conflict-modal').hidden"):
                            break
                        await asyncio.sleep(0.05)
                    assert await _eval("!document.getElementById('conflict-modal').hidden") is True
                    # While submission / conflict modal is in flight, pending queue & intake controls must stay locked.
                    assert await _eval("document.getElementById('btn-submit').disabled") is True
                    assert await _eval("document.getElementById('btn-add-folder').disabled") is True
                    assert await _eval("document.getElementById('btn-clear-pending').disabled") is True
                    assert await _eval("document.querySelector('.pending-remove-btn')?.disabled") is True
                    await _eval("window.__javSubHandleNativeDrop(['C:/fake-extra.mp4'])")
                    assert await _eval("document.querySelectorAll('.pending-item').length") == 1
                    assert await _eval("document.getElementById('btn-conflict-confirm').disabled") is True
                    await _eval("document.getElementById('conflict-opt-rename').click()")
                    assert await _eval("document.getElementById('btn-conflict-confirm').disabled") is False
                    await _eval("document.getElementById('btn-conflict-confirm').click()")
                    for _ in range(40):
                        if await _eval("document.querySelectorAll('.status-pill.done').length") == 3 and (tmp_path / "sample-a.1.srt").is_file():
                            break
                        await asyncio.sleep(0.1)
                    assert (tmp_path / "sample-a.1.srt").is_file()
                    assert await _eval("document.getElementById('btn-add-folder').disabled") is False
                    assert await _eval("document.getElementById('btn-clear-pending').disabled") is False

                    # Verify opt-in ASR model update notice appears in sidebar & version pill, then dismisses cleanly.
                    for _ in range(40):
                        visible = await _eval("!document.getElementById('sidebar-model-update').hidden")
                        if visible:
                            break
                        await asyncio.sleep(0.1)
                    assert await _eval("!document.getElementById('sidebar-model-update').hidden") is True
                    assert "模型可更新" in str(await _eval("document.getElementById('btn-update-trigger').textContent"))
                    await _eval("document.getElementById('btn-sidebar-model-dismiss').click()")
                    for _ in range(40):
                        if await _eval("document.getElementById('sidebar-model-update').hidden"):
                            break
                        await asyncio.sleep(0.1)
                    assert await _eval("document.getElementById('sidebar-model-update').hidden") is True

                    # Open online update modal, check & apply ASR model update, then check & apply app update.
                    await _eval("document.getElementById('btn-update-trigger').click()")
                    await asyncio.sleep(0.2)
                    await _eval("document.getElementById('btn-model-check').click()")
                    for _ in range(40):
                        if await _eval("!document.getElementById('btn-model-start').hidden"):
                            break
                        await asyncio.sleep(0.1)
                    assert await _eval("!document.getElementById('btn-model-start').hidden") is True
                    await _eval("document.getElementById('btn-model-start').click()")
                    for _ in range(40):
                        txt = str(await _eval("document.getElementById('model-update-active-info').textContent"))
                        if "推荐版本" in txt:
                            break
                        await asyncio.sleep(0.1)
                    assert "推荐版本" in str(await _eval("document.getElementById('model-update-active-info').textContent"))
                    await _eval("document.getElementById('btn-update-close').click()")
                    await asyncio.sleep(0.15)

                    # Seed legacy ASR cache + uv cache, open Storage modal, verify inline two-step confirm & cleanup.
                    legacy_dir = ws.asr_cache_dir / "4a4dcc17177d"
                    legacy_dir.mkdir(parents=True, exist_ok=True)
                    (legacy_dir / "signature.json").write_text(
                        '{"schema":"asr_result_cache_v1","stage":"text"}', encoding="utf-8"
                    )
                    (legacy_dir / ("e" * 64 + ".json")).write_text(
                        '{"schema":"asr_result_cache_v1"}', encoding="utf-8"
                    )
                    (ws.uv_cache_dir / "archive-v0").mkdir(parents=True, exist_ok=True)
                    (ws.uv_cache_dir / "archive-v0" / "sample.whl").write_bytes(b"z" * 4096)

                    await _eval("document.getElementById('btn-storage-trigger').click()")
                    for _ in range(40):
                        ready = await _eval("!document.getElementById('storage-content').hidden")
                        if ready:
                            break
                        await asyncio.sleep(0.1)
                    assert await _eval("!document.getElementById('storage-modal').hidden") is True
                    assert await _eval("document.getElementById('btn-storage-clean').disabled") is False

                    # Verify re-opening modal immediately clears old checkboxes & disables clean while loading (delayed fetch),
                    # and that a late POST /api/storage/clean response arriving after SSE finished never re-locks the modal.
                    await _eval("document.getElementById('btn-storage-close').click()")
                    await _eval(
                        "window.__origFetch = window.fetch.bind(window);"
                        "window.fetch = async (url, opts) => {"
                        "  const res = await window.__origFetch(url, opts);"
                        "  if (String(url).includes('/api/storage/summary') && !window.__summaryDelayedOnce) {"
                        "    window.__summaryDelayedOnce = true;"
                        "    await new Promise((r) => setTimeout(r, 250));"
                        "  } else if (String(url).includes('/api/storage/clean')) {"
                        "    await new Promise((r) => setTimeout(r, 350));"
                        "  }"
                        "  return res;"
                        "};"
                    )
                    try:
                        await _eval("document.getElementById('btn-storage-trigger').click()")
                        # Immediately during loading: old DOM cleared and clean/confirm disabled.
                        assert await _eval("document.getElementById('btn-storage-clean').disabled") is True
                        assert await _eval("document.querySelectorAll('input[data-storage-cat]').length") == 0
                        for _ in range(40):
                            if await _eval("!document.getElementById('storage-content').hidden"):
                                break
                            await asyncio.sleep(0.05)
                        assert await _eval("document.getElementById('btn-storage-clean').disabled") is False

                        await _eval("document.getElementById('btn-storage-clean').click()")
                        assert await _eval("!document.getElementById('btn-storage-confirm-run').hidden") is True
                        await _eval("document.getElementById('btn-storage-confirm-run').click()")
                        for _ in range(60):
                            if not legacy_dir.exists() and not (ws.uv_cache_dir / "archive-v0" / "sample.whl").exists():
                                badge_hidden = await _eval("document.getElementById('storage-cleaning-badge').hidden")
                                close_ok = await _eval("!document.getElementById('btn-storage-close').disabled")
                                if badge_hidden and close_ok:
                                    break
                            await asyncio.sleep(0.1)
                        # Wait past the 350ms delayed POST response and verify late cleaning=true did NOT re-lock UI.
                        await asyncio.sleep(0.45)
                        assert await _eval("document.getElementById('storage-cleaning-badge').hidden") is True
                        assert await _eval("document.getElementById('btn-storage-close').disabled") is False
                    finally:
                        await _eval("if (window.__origFetch) { window.fetch = window.__origFetch; delete window.__origFetch; }")
                    assert not legacy_dir.exists()
                    assert not (ws.uv_cache_dir / "archive-v0" / "sample.whl").exists()
                    assert "共删除" in str(await _eval("document.getElementById('storage-last-result').textContent"))
                    await _eval("document.getElementById('btn-storage-close').click()")
                    await asyncio.sleep(0.15)
                    assert await _eval("document.getElementById('storage-modal').hidden") is True

                    # Issue #32 E2E: export_failed card shows "另存到其他文件夹…" button, saves to rescue dir, and turns done.
                    from core.events import AppEvent
                    from core.store import NewJobRequest
                    from pipeline import publisher as pub_mod

                    rescue_vid = tmp_path / "sample-export-fail.mp4"
                    rescue_vid.write_bytes(b"fake-e2e-video")
                    rescue_dir = tmp_path / "e2e-rescue-out"
                    rescue_dir.mkdir()
                    rt_e2e = app.state.runtime
                    ef_ids, _, _ = rt_e2e.store.submit_batch(
                        [
                            NewJobRequest(
                                video_path=rescue_vid,
                                output_dir="",
                                mode="zh",
                                target_lang="简体中文",
                                backend="llamacpp",
                            )
                        ]
                    )
                    ef_jid = ef_ids[0]
                    ef_started = rt_e2e.store.start_run(ef_jid)
                    assert ef_started is not None
                    ef_pub = pub_mod.publish_job_outputs(
                        ws,
                        job_id=ef_jid,
                        run_id=str(ef_started["run_id"]),
                        video_path=rescue_vid,
                        target_srt_path=tmp_path / "sample-export-fail.srt",
                        mode="zh",
                        target_lang="简体中文",
                        cues=[{"start": 0.5, "end": 1.5, "speaker": "S01", "text": "はい"}],
                        translations=["好的"],
                        run_log_path=None,
                    )
                    (tmp_path / "sample-export-fail.srt").unlink(missing_ok=True)
                    ef_job = rt_e2e.store.finish_run(
                        ef_jid,
                        str(ef_started["run_id"]),
                        status="export_failed",
                        generation_dir=str(ef_pub.generation_dir),
                        error_code="EXPORT_FAILED",
                        error_message="nas path too long",
                    )
                    assert ef_job is not None
                    rt_e2e.event_bus.publish(
                        AppEvent(
                            kind="job",
                            job_id=ef_jid,
                            run_id=str(ef_job["run_id"]),
                            stage="export_failed",
                            label="字幕导出失败",
                            revision=int(ef_job["revision"]),
                            epoch=rt_e2e.store.epoch,
                            extra={"job": ef_job},
                        )
                    )
                    for _ in range(40):
                        has_btn = await _eval(
                            f"Array.from(document.querySelectorAll('.job-card[data-job-id=\"{ef_jid}\"] button'))"
                            ".some(b => b.textContent === '另存到其他文件夹…')"
                        )
                        if has_btn:
                            break
                        await asyncio.sleep(0.05)
                    assert has_btn is True
                    await _eval(
                        f"Array.from(document.querySelectorAll('.job-card[data-job-id=\"{ef_jid}\"] button'))"
                        ".find(b => b.textContent === '另存到其他文件夹…').click()"
                    )
                    assert await _eval("document.getElementById('reexport-modal').hidden") is False
                    assert await _eval("document.getElementById('reexport-mode').value") == "zh"
                    rescue_dir_js = json.dumps(str(rescue_dir))
                    await _eval(
                        f"document.getElementById('reexport-output-dir').value = {rescue_dir_js};"
                        "document.getElementById('btn-reexport-confirm').click();"
                    )
                    for _ in range(50):
                        if await _eval(
                            f"document.querySelector('.job-card[data-job-id=\"{ef_jid}\"] .status-pill')?.classList.contains('done')"
                        ):
                            break
                        await asyncio.sleep(0.05)
                    assert await _eval("document.getElementById('reexport-modal').hidden") is True
                    assert await _eval(
                        f"document.querySelector('.job-card[data-job-id=\"{ef_jid}\"] .status-pill')?.classList.contains('done')"
                    ) is True
                    assert await _eval("document.querySelectorAll('.toast-item.error').length") == 0
                    assert (rescue_dir / "sample-export-fail.srt").is_file()

                    # Issue #41 E2E: 0-cue done card explains no empty SRT was written and hides `···` menu button.
                    silent_vid = tmp_path / "sample-zero-cues.mp4"
                    silent_vid.write_bytes(b"fake-silent-video")
                    z_ids, _, _ = rt_e2e.store.submit_batch(
                        [
                            NewJobRequest(
                                video_path=silent_vid,
                                output_dir="",
                                mode="zh",
                                target_lang="简体中文",
                                backend="llamacpp",
                            )
                        ]
                    )
                    z_jid = z_ids[0]
                    z_started = rt_e2e.store.start_run(z_jid)
                    assert z_started is not None
                    z_pub = pub_mod.publish_job_outputs(
                        ws,
                        job_id=z_jid,
                        run_id=str(z_started["run_id"]),
                        video_path=silent_vid,
                        target_srt_path=tmp_path / "sample-zero-cues.srt",
                        mode="zh",
                        target_lang="简体中文",
                        cues=[],
                        translations=None,
                        run_log_path=None,
                    )
                    assert z_pub.skipped_empty_export is True
                    assert not (tmp_path / "sample-zero-cues.srt").exists()
                    z_job = rt_e2e.store.finish_run(
                        z_jid,
                        str(z_started["run_id"]),
                        status="done",
                        subtitle_cue_count=0,
                        duration_s=12.3,
                        generation_dir=str(z_pub.generation_dir),
                    )
                    assert z_job is not None
                    rt_e2e.event_bus.publish(
                        AppEvent(
                            kind="job",
                            job_id=z_jid,
                            run_id=str(z_job["run_id"]),
                            stage="done",
                            label="已完成",
                            percent=100.0,
                            revision=int(z_job["revision"]),
                            epoch=rt_e2e.store.epoch,
                            extra={"job": z_job},
                        )
                    )
                    for _ in range(40):
                        z_detail = await _eval(
                            f"document.querySelector('.job-card[data-job-id=\"{z_jid}\"] .job-detail')?.textContent || ''"
                        )
                        if "未检测到有效对白，未生成字幕文件" in str(z_detail):
                            break
                        await asyncio.sleep(0.05)
                    assert "未检测到有效对白，未生成字幕文件" in str(z_detail)
                    assert await _eval(
                        f"document.querySelector('.job-card[data-job-id=\"{z_jid}\"] .job-more-btn') === null"
                    ) is True
                    assert await _eval(
                        f"Array.from(document.querySelectorAll('.job-card[data-job-id=\"{z_jid}\"] .job-actions button'))"
                        ".map(b => b.textContent)"
                    ) == ["播放", "打开文件夹", "删除"]

                    # Has-source but 0-exported card MUST retain `···` menu for original export / retranslate.
                    stripped_vid = tmp_path / "sample-zero-export-with-source.mp4"
                    stripped_vid.write_bytes(b"fake-stripped-video")
                    zs_ids, _, _ = rt_e2e.store.submit_batch(
                        [
                            NewJobRequest(
                                video_path=stripped_vid,
                                output_dir="",
                                mode="zh",
                                target_lang="简体中文",
                                backend="llamacpp",
                            )
                        ]
                    )
                    zs_jid = zs_ids[0]
                    zs_started = rt_e2e.store.start_run(zs_jid)
                    assert zs_started is not None
                    zs_pub = pub_mod.publish_job_outputs(
                        ws,
                        job_id=zs_jid,
                        run_id=str(zs_started["run_id"]),
                        video_path=stripped_vid,
                        target_srt_path=tmp_path / "sample-zero-export-with-source.srt",
                        mode="zh",
                        target_lang="简体中文",
                        cues=[{"start": 0.5, "end": 1.5, "speaker": "S01", "text": "おはよう"}],
                        translations=["……"],
                        run_log_path=None,
                        strip_punctuation=True,
                    )
                    assert zs_pub.skipped_empty_export is True and zs_pub.source_cue_count == 1
                    zs_job = rt_e2e.store.finish_run(
                        zs_jid,
                        str(zs_started["run_id"]),
                        status="done",
                        subtitle_cue_count=0,
                        duration_s=8.4,
                        generation_dir=str(zs_pub.generation_dir),
                    )
                    assert zs_job is not None and zs_job["archive_has_source"] is True
                    rt_e2e.event_bus.publish(
                        AppEvent(
                            kind="job",
                            job_id=zs_jid,
                            run_id=str(zs_job["run_id"]),
                            stage="done",
                            label="已完成",
                            percent=100.0,
                            revision=int(zs_job["revision"]),
                            epoch=rt_e2e.store.epoch,
                            extra={"job": zs_job},
                        )
                    )
                    for _ in range(40):
                        zs_detail = await _eval(
                            f"document.querySelector('.job-card[data-job-id=\"{zs_jid}\"] .job-detail')?.textContent || ''"
                        )
                        if "当前模式无可导出字幕，未生成字幕文件" in str(zs_detail):
                            break
                        await asyncio.sleep(0.05)
                    assert "当前模式无可导出字幕，未生成字幕文件" in str(zs_detail)
                    assert await _eval(
                        f"Array.from(document.querySelectorAll('.job-card[data-job-id=\"{zs_jid}\"] .job-actions button'))"
                        ".map(b => b.textContent)"
                    ) == ["播放", "打开文件夹", "···", "删除"]

                    # Issue #44: failed non-ja_only video job shows one-click `仅日文重试` button,
                    # whereas failed SRT job does NOT; clicking `仅日文重试` switches tag to `仅日文` and exports `.ja.srt`.
                    # Also verifies toolbar `重试失败 (N)` bulk button appears for failed jobs and clears after retry.
                    fail_vid = tmp_path / "sample-api-refused.mp4"
                    fail_vid.write_bytes(b"fake-api-refused-video")
                    fail_srt = tmp_path / "sample-api-refused-src.srt"
                    fail_srt.write_text("1\n00:00:00,000 --> 00:00:01,000\nおはよう\n", encoding="utf-8")
                    f_started_vid = rt_e2e.store.submit_and_start(
                        NewJobRequest(
                            video_path=fail_vid,
                            output_dir="",
                            mode="zh",
                            target_lang="简体中文",
                            backend="api",
                        )
                    )
                    f_started_srt = rt_e2e.store.submit_and_start(
                        NewJobRequest(
                            video_path=fail_srt,
                            output_dir="",
                            mode="zh",
                            target_lang="简体中文",
                            backend="api",
                            job_kind="srt",
                        )
                    )
                    f_vid_id = str(f_started_vid["id"])
                    f_srt_id = str(f_started_srt["id"])
                    for f_started in (f_started_vid, f_started_srt):
                        fjid = str(f_started["id"])
                        f_done = rt_e2e.store.finish_run(
                            fjid,
                            str(f_started["run_id"]),
                            status="failed",
                            error_code="API_ERROR",
                            error_message="API refused content",
                        )
                        assert f_done is not None
                        rt_e2e.event_bus.publish(
                            AppEvent(
                                kind="job",
                                job_id=fjid,
                                run_id=str(f_done["run_id"]),
                                stage="failed",
                                label="失败",
                                percent=50.0,
                                revision=int(f_done["revision"]),
                                epoch=rt_e2e.store.epoch,
                                extra={"job": f_done},
                            )
                        )
                    for _ in range(40):
                        f_btns = await _eval(
                            f"Array.from(document.querySelectorAll('.job-card[data-job-id=\"{f_vid_id}\"] .job-actions button'))"
                            ".map(b => b.textContent)"
                        )
                        if f_btns == ["重试", "仅日文重试", "删除"]:
                            break
                        await asyncio.sleep(0.05)
                    assert f_btns == ["重试", "仅日文重试", "删除"]
                    assert await _eval(
                        f"Array.from(document.querySelectorAll('.job-card[data-job-id=\"{f_srt_id}\"] .job-actions button'))"
                        ".map(b => b.textContent)"
                    ) == ["重试", "删除"]
                    assert await _eval("!document.getElementById('btn-retry-failed').hidden") is True
                    assert await _eval("document.getElementById('btn-retry-failed').textContent") == "重试失败 (2)"

                    await _eval(
                        f"Array.from(document.querySelectorAll('.job-card[data-job-id=\"{f_vid_id}\"] .job-actions button'))"
                        ".find(b => b.textContent === '仅日文重试').click()"
                    )
                    for _ in range(60):
                        retried_info = await _eval(
                            f"(() => {{ const c = document.querySelector('.job-card[data-job-id=\"{f_vid_id}\"]'); "
                            "return c ? { pill: c.querySelector('.status-pill')?.textContent, tag: c.querySelector('.job-meta-tag')?.textContent } : null; })()"
                        )
                        if retried_info and retried_info.get("pill") == "已完成":
                            break
                        await asyncio.sleep(0.05)
                    assert retried_info == {"pill": "已完成", "tag": "仅日文"}
                    assert (tmp_path / "sample-api-refused.ja.srt").is_file()
                    assert await _eval("document.getElementById('btn-retry-failed').textContent") == "重试失败 (1)"

                    # Click toolbar `重试失败 (1)` to retry remaining failed SRT job -> completes and hides toolbar button.
                    await _eval("document.getElementById('btn-retry-failed').click()")
                    for _ in range(60):
                        srt_pill = await _eval(
                            f"document.querySelector('.job-card[data-job-id=\"{f_srt_id}\"] .status-pill')?.textContent || ''"
                        )
                        if srt_pill == "已完成":
                            break
                        await asyncio.sleep(0.05)
                    assert srt_pill == "已完成"
                    assert await _eval("document.getElementById('btn-retry-failed').hidden") is True

                    # Seed a paused job to verify Issue #46: paused queue does NOT show update-blocked hint
                    # and allows one-click online upgrade while preserving paused jobs intact across restart.
                    paused_vid = tmp_path / "sample-paused-for-update.mp4"
                    paused_vid.write_bytes(b"fake-paused-video")
                    p_ids, _, p_rev = rt_e2e.store.submit_batch(
                        [
                            NewJobRequest(
                                video_path=paused_vid,
                                output_dir="",
                                mode="ja_only",
                                target_lang="简体中文",
                                backend="llamacpp",
                            )
                        ],
                        paused=True,
                    )
                    p_jid = p_ids[0]
                    p_job, _, _, _ = rt_e2e.store.get_job(p_jid)
                    assert p_job is not None and p_job["status"] == "paused"
                    rt_e2e.event_bus.publish(
                        AppEvent(
                            kind="job",
                            job_id=p_jid,
                            run_id=str(p_job["run_id"]),
                            stage="paused",
                            label="已暂停",
                            percent=0.0,
                            revision=p_rev,
                            epoch=rt_e2e.store.epoch,
                            extra={"job": p_job},
                        )
                    )
                    for _ in range(40):
                        has_paused_card = await _eval(
                            f"Boolean(document.querySelector('.job-card[data-job-id=\"{p_jid}\"]'))"
                        )
                        if has_paused_card:
                            break
                        await asyncio.sleep(0.05)
                    assert has_paused_card is True

                    await _eval("document.getElementById('btn-update-trigger').click()")
                    await asyncio.sleep(0.2)
                    assert await _eval("document.getElementById('update-blocked-hint').hidden") is True
                    await _eval("document.getElementById('btn-update-check').click()")
                    for _ in range(40):
                        can_start = await _eval("!document.getElementById('btn-update-start').hidden")
                        if can_start:
                            break
                        await asyncio.sleep(0.1)
                    assert await _eval("!document.getElementById('btn-update-start').hidden") is True
                    await _eval("document.getElementById('btn-update-start').click()")

                    for _ in range(50):
                        if restarted.is_set():
                            break
                        await asyncio.sleep(0.1)
                    assert restarted.is_set()
                    assert (ws.updates_tmp_dir / "pending-update.json").is_file()
                    assert (ws.updates_tmp_dir / "release-manifest.json").is_file()
                    p_after, _, _, _ = rt_e2e.store.get_job(p_jid)
                    assert p_after is not None and p_after["status"] == "paused"

                    assert not exceptions, f"Uncaught JS exceptions: {exceptions}"
                    assert not console_errors, f"Console errors: {console_errors}"
                    assert not http_errors, f"HTTP >= 400 responses: {http_errors}"
                finally:
                    reader_task.cancel()

        asyncio.run(_drive_browser())
    finally:
        proc.kill()
        srv.should_exit = True
        srv_thread.join(timeout=4.0)
        rel_srv.shutdown()
        hf_srv.shutdown()
        app.state.runtime.shutdown()


@pytest.mark.e2e
def test_browser_e2e_whats_new_modal_and_markdown_rendering(tmp_path: Path) -> None:
    browser_exe = _find_chromium()
    if browser_exe is None:
        pytest.skip("No Edge/Chrome binary available")

    import websockets

    ws = WorkspacePaths(tmp_path / "e2e_whats_new")
    ws.ensure_runtime_dirs()
    (ws.root / "pyproject.toml").write_text('[project]\nname = "jav-sub"\nversion = "1.1.22"\n', encoding="utf-8")
    ws_static = ws.root / "src" / "web" / "static"
    ws_static.mkdir(parents=True, exist_ok=True)
    (ws_static / "release-notes.md").write_text(
        "### 核心改进\n"
        "- **稳定性提升**：减少长视频异常中断。\n"
        "- 支持 `auto` 智能并发调度。\n\n"
        "### 队列体验\n"
        "- 支持一键重试失败任务并保留原顺序。\n"
        "- 支持暂停队列后直接在线升级。\n\n"
        "### 其他优化\n"
        "- 无有效对白时不生成空字幕文件。\n"
        "- 升级后展示当前版本更新内容。\n\n"
        "---\n\n"
        "**进阶配置**\n"
        "- 可在 `config/config.json` 中调整 `GPU_MAX_WORKERS`。\n",
        encoding="utf-8",
    )
    ws.version_state_path.write_text(
        json.dumps({"last_started_version": "1.1.21", "last_acknowledged_version": "1.1.21"}),
        encoding="utf-8",
    )
    repo_assets = Path(__file__).resolve().parents[2] / "src" / "assets" / "images"
    dst_assets = ws.root / "src" / "assets" / "images"
    dst_assets.mkdir(parents=True, exist_ok=True)
    for img in repo_assets.glob("*"):
        (dst_assets / img.name).write_bytes(img.read_bytes())

    app = create_app(paths=ws, start_background_probes=False, start_worker=False)
    app_port = _free_port()
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=app_port, log_level="error"))
    srv_thread = threading.Thread(target=srv.run, daemon=True)
    srv_thread.start()
    deadline = time.monotonic() + 10.0
    while not srv.started and time.monotonic() < deadline:
        time.sleep(0.05)
    assert srv.started

    cdp_port = _free_port()
    user_data = tmp_path / "edge_profile_wn"
    proc = subprocess.Popen(
        [
            str(browser_exe),
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-extensions",
            "--disable-background-networking",
            f"--user-data-dir={user_data}",
            f"--remote-debugging-port={cdp_port}",
            "--window-size=1280,820",
            f"http://127.0.0.1:{app_port}/",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        ws_url = ""
        for _ in range(120):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{cdp_port}/json/list", timeout=1) as resp:
                    pages = json.loads(resp.read().decode("utf-8"))
                    for p in pages:
                        if (
                            p.get("type") == "page"
                            and str(p.get("url") or "").startswith(f"http://127.0.0.1:{app_port}")
                            and p.get("webSocketDebuggerUrl")
                        ):
                            ws_url = p["webSocketDebuggerUrl"]
                            break
                if ws_url:
                    break
            except Exception:
                time.sleep(0.1)
        assert ws_url, "CDP page websocket did not become ready"

        async def _drive_browser() -> None:
            exceptions: list[str] = []
            console_errors: list[str] = []
            http_errors: list[tuple[int, str]] = []
            msg_id = 0

            async with websockets.connect(ws_url, max_size=16 * 1024 * 1024) as conn:
                pending: dict[int, asyncio.Future[dict[str, Any]]] = {}

                async def _reader() -> None:
                    async for raw in conn:
                        data = json.loads(raw)
                        if "id" in data:
                            fut = pending.pop(data["id"], None)
                            if fut and not fut.done():
                                fut.set_result(data.get("result") or {})
                            continue
                        method = data.get("method", "")
                        params = data.get("params") or {}
                        if method == "Runtime.exceptionThrown":
                            exceptions.append(str(params))
                        elif method == "Runtime.consoleAPICalled" and params.get("type") == "error":
                            console_errors.append(str(params.get("args")))
                        elif method == "Network.responseReceived":
                            resp_info = params.get("response") or {}
                            status = int(resp_info.get("status") or 0)
                            url = str(resp_info.get("url") or "")
                            if status >= 400 and not url.endswith("/favicon.ico"):
                                http_errors.append((status, url))

                reader_task = asyncio.create_task(_reader())
                try:
                    async def _send(method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
                        nonlocal msg_id
                        msg_id += 1
                        fut: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
                        pending[msg_id] = fut
                        await conn.send(json.dumps({"id": msg_id, "method": method, "params": params or {}}))
                        return await asyncio.wait_for(fut, timeout=10.0)

                    async def _eval(expr: str) -> Any:
                        res = await _send(
                            "Runtime.evaluate",
                            {"expression": expr, "returnByValue": True, "awaitPromise": True},
                        )
                        return (res.get("result") or {}).get("value")

                    await _send("Runtime.enable")
                    await _send("Network.enable")
                    await _send("Page.enable")

                    # 1. Wait for SSE connection AND auto-open of #whats-new-modal.
                    for _ in range(80):
                        ready = await _eval(
                            "document.getElementById('conn-dot')?.classList.contains('connected') "
                            "&& !document.getElementById('whats-new-modal')?.hidden"
                        )
                        if ready:
                            break
                        await asyncio.sleep(0.1)
                    assert ready is True

                    # 2. Verify heading, version subtitle, 520px dialog width, structured Markdown DOM, and check badge CSS.
                    modal_info = await _eval(
                        """(() => {
                            const dialog = document.querySelector('.whats-new-dialog');
                            const notes = document.getElementById('whats-new-notes');
                            const check = document.querySelector('.whats-new-check');
                            const cs = getComputedStyle(check);
                            return {
                                title: document.getElementById('whats-new-title')?.textContent || '',
                                subtitle: document.getElementById('whats-new-subtitle')?.textContent || '',
                                subtitleHidden: Boolean(document.getElementById('whats-new-subtitle')?.hidden),
                                dialogWidth: Math.round(dialog.getBoundingClientRect().width),
                                subCount: notes.querySelectorAll('.rn-subheading').length,
                                liCount: notes.querySelectorAll('.rn-list li').length,
                                codeCount: notes.querySelectorAll('.rn-code').length,
                                hrCount: notes.querySelectorAll('.rn-divider').length,
                                text: notes.textContent || '',
                                checkBg: cs.backgroundColor,
                                checkColor: cs.color,
                            };
                        })()"""
                    )
                    assert modal_info["title"] == "已成功更新至 v1.1.22"
                    assert modal_info["subtitle"] == "v1.1.21 → v1.1.22"
                    assert modal_info["subtitleHidden"] is False
                    assert modal_info["dialogWidth"] >= 500
                    assert modal_info["subCount"] >= 3
                    assert modal_info["liCount"] >= 6
                    assert modal_info["codeCount"] >= 2
                    assert modal_info["hrCount"] >= 1
                    assert "##" not in modal_info["text"]
                    assert "**" not in modal_info["text"]
                    assert modal_info["checkBg"] not in ("", "rgba(0, 0, 0, 0)", "transparent")
                    assert modal_info["checkColor"] not in ("", "rgba(0, 0, 0, 0)", "transparent")

                    # Toggle dark theme while modal is open and verify check badge remains styled.
                    await _eval("document.getElementById('btn-theme-toggle').click()")
                    dark_bg = await _eval("getComputedStyle(document.querySelector('.whats-new-check')).backgroundColor")
                    assert dark_bg not in ("", "rgba(0, 0, 0, 0)", "transparent")

                    # 3. Verify pure-DOM Markdown renderer escapes raw HTML/XSS safely.
                    xss_check = await _eval(
                        """(async () => {
                            const mod = await import('/js/dom.js');
                            const box = document.createElement('div');
                            mod.renderReleaseNotesMarkdown(
                                box,
                                '## 标题\\n- <img src=x onerror="window.__wn_xss=1"> **加粗** `GPU_MAX_WORKERS` <script>window.__wn_xss=2</script>'
                            );
                            return {
                                xssFlag: Boolean(window.__wn_xss),
                                dangerousNodes: box.querySelectorAll('img,script,iframe').length,
                                strongText: box.querySelector('strong')?.textContent || '',
                                codeText: box.querySelector('code.rn-code')?.textContent || '',
                                rawText: box.textContent || '',
                            };
                        })()"""
                    )
                    assert xss_check["xssFlag"] is False
                    assert xss_check["dangerousNodes"] == 0
                    assert xss_check["strongText"] == "加粗"
                    assert xss_check["codeText"] == "GPU_MAX_WORKERS"
                    assert "<img" in xss_check["rawText"]

                    # 4. Verify focus-based cross-window sync & unknown-previous-version neutral title.
                    # Simulate unknown previous_version (e.g. CLI created state.db or <= v1.1.21 upgrade):
                    app.state.runtime.updater._whats_new_prev_version = ""
                    await _eval("window.dispatchEvent(new Event('focus'))")
                    for _ in range(40):
                        t_now = await _eval("document.getElementById('whats-new-title')?.textContent || ''")
                        if t_now == "v1.1.22 更新内容":
                            break
                        await asyncio.sleep(0.05)
                    assert t_now == "v1.1.22 更新内容"
                    assert await _eval("document.getElementById('whats-new-subtitle').hidden") is True

                    # Simulate another window acknowledging on disk -> window focus closes this modal automatically.
                    ws.version_state_path.write_text(
                        json.dumps({"last_started_version": "1.1.22", "last_acknowledged_version": "1.1.22"}),
                        encoding="utf-8",
                    )
                    await _eval("window.dispatchEvent(new Event('focus'))")
                    for _ in range(40):
                        if await _eval("document.getElementById('whats-new-modal').hidden") is True:
                            break
                        await asyncio.sleep(0.05)
                    assert await _eval("document.getElementById('whats-new-modal').hidden") is True

                    # Re-arm unacknowledged state, reload, and verify clicking "知道了" persists & stays hidden.
                    ws.version_state_path.write_text(
                        json.dumps({"last_started_version": "1.1.21", "last_acknowledged_version": "1.1.21"}),
                        encoding="utf-8",
                    )
                    app.state.runtime.updater._whats_new_show = True
                    app.state.runtime.updater._whats_new_prev_version = "1.1.21"
                    await _send("Page.reload", {"ignoreCache": True})
                    for _ in range(60):
                        reopened = await _eval("!document.getElementById('whats-new-modal')?.hidden")
                        if reopened:
                            break
                        await asyncio.sleep(0.1)
                    assert reopened is True

                    await _eval("document.getElementById('btn-whats-new-ok').click()")
                    assert await _eval("document.getElementById('whats-new-modal').hidden") is True
                    for _ in range(40):
                        saved = json.loads(ws.version_state_path.read_text(encoding="utf-8"))
                        if saved.get("last_acknowledged_version") == "1.1.22":
                            break
                        await asyncio.sleep(0.05)
                    assert saved["last_acknowledged_version"] == "1.1.22"

                    await _send("Page.reload", {"ignoreCache": True})
                    await asyncio.sleep(0.3)
                    for _ in range(60):
                        reconnected = await _eval(
                            "document.getElementById('conn-dot')?.classList.contains('connected')"
                        )
                        if reconnected:
                            break
                        await asyncio.sleep(0.1)
                    assert reconnected is True
                    assert await _eval("document.getElementById('whats-new-modal').hidden") is True

                    # 5. Manual check via version badge shows current version release notes cleanly.
                    await _eval("document.getElementById('btn-update-trigger').click()")
                    for _ in range(40):
                        has_current_notes = await _eval(
                            "!document.getElementById('update-notes').hidden "
                            "&& document.querySelectorAll('#update-notes .rn-list li').length >= 4"
                        )
                        if has_current_notes:
                            break
                        await asyncio.sleep(0.05)
                    assert has_current_notes is True

                    assert not exceptions, f"Uncaught JS exceptions: {exceptions}"
                    assert not console_errors, f"Console errors: {console_errors}"
                    assert not http_errors, f"HTTP >= 400 responses: {http_errors}"
                finally:
                    reader_task.cancel()

        asyncio.run(_drive_browser())
    finally:
        proc.kill()
        srv.should_exit = True
        srv_thread.join(timeout=4.0)
        app.state.runtime.shutdown()
