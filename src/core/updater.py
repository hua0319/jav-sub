"""Online GitHub release checker, SHA-256 + manifest verifier, and staging updater."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import tempfile
import threading
import time
import zipfile
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urljoin

import httpx

from core.errors import AppError, JobCancelledError, redact_sensitive_text
from core.events import AppEvent, EventBus
from core.hub import (
    USER_AGENT,
    build_sync_http_client,
    format_network_error,
    is_rate_limit_response,
    stream_download_verified,
)
from core.paths import (
    WorkspacePaths,
    default_paths,
    read_app_version,
    read_bundled_release_notes,
    write_bytes_atomic,
    write_json_atomic,
)
from core.release_bundle import (
    GITHUB_LATEST_RELEASE_URL,
    GITHUB_RELEASES_LATEST_PAGE_URL,
    GITHUB_RELEASES_PAGE_URL,
    PENDING_UPDATE_NAME as PENDING_UPDATE_FILE,
    RELEASE_INDEX_NAME as RELEASE_INDEX_NAME,
    RELEASE_INDEX_SCHEMA as RELEASE_INDEX_SCHEMA,
    RELEASE_MANIFEST_NAME as UPDATE_MANIFEST_NAME,
    RELEASE_MANIFEST_SCHEMA as RELEASE_MANIFEST_SCHEMA,
    SHA256_HEX_RE as _SHA256_RE,
    UPDATE_ARCHIVE_NAME,
    UPDATE_LIGHT_ARCHIVE_NAME,
    UPDATE_LIGHT_SHA256_NAME,
    UPDATE_SHA256_NAME,
    extract_update_zip_safely as _extract_update_zip_safely,
    hydrate_staged_bin as _hydrate_staged_bin,
    is_allowed_release_url,
    local_bin_matches_manifest as _raw_local_bin_matches_manifest,
    parse_strict_semver,
    validate_manifest_header as _validate_manifest_header,
    validate_safe_relpath as validate_safe_relpath,
    verify_staged_manifest,
)
from core.settings import SettingsManager

logger = logging.getLogger(__name__)


def _parse_asset_digest(asset: dict[str, Any]) -> str:
    digest_field = str(asset.get("digest") or "")
    if digest_field.startswith("sha256:"):
        return digest_field.split("sha256:", 1)[1].strip().lower()
    return ""


def _local_bin_matches_manifest(
    install_root: Path,
    manifest: dict[str, Any],
    *,
    cancel_ev: threading.Event | None = None,
) -> list[tuple[str, str]] | None:
    def _check_cancel() -> None:
        if cancel_ev is not None and cancel_ev.is_set():
            raise JobCancelledError("已取消更新")

    return _raw_local_bin_matches_manifest(
        install_root,
        manifest,
        on_check_cancel=_check_cancel if cancel_ev is not None else None,
    )


def _enforce_release_redirect_response(resp: httpx.Response) -> None:
    if resp.is_redirect:
        location = resp.headers.get("location") or ""
        if location:
            target = urljoin(str(resp.url), location)
            if not is_allowed_release_url(target):
                raise ValueError(f"拒绝重定向至非受信任更新地址：{target}")


def _build_release_http_client(
    snap: Any,
    *,
    timeout_s: float,
    extra_headers: dict[str, str] | None = None,
) -> httpx.Client:
    client = build_sync_http_client(snap, timeout_s=timeout_s, extra_headers=extra_headers)
    hooks = getattr(client, "event_hooks", None)
    if isinstance(hooks, dict) and isinstance(hooks.get("response"), list):
        hooks["response"].append(_enforce_release_redirect_response)
    return client


def _read_version_state_file(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else None
    except (OSError, ValueError):
        return None


def _with_optional_gate(gate_holder: Any | None):
    if gate_holder is not None and hasattr(gate_holder, "gate_lock"):
        return gate_holder.gate_lock(timeout_s=2.0)
    return nullcontext()


def reconcile_startup_version_state(
    paths: WorkspacePaths,
    current_version: str,
    *,
    had_prior_workspace: bool = False,
    has_notes: bool = True,
    gate_holder: Any | None = None,
) -> tuple[bool, str]:
    """Compare `current_version` against `cache/web/version-state.json` and return `(show_whats_new, previous_version)`.

    - Fresh install (`version-state.json` absent and no prior `state.db` / `outputs/`): marks current
      version acknowledged immediately and returns `(False, "")`.
    - First upgrade from `<= v1.1.21` (`version-state.json` absent but workspace already existed):
      returns `(has_notes, "")` without guessing the old version.
    - Subsequent upgrade (`current_version > last_started_version`): returns `(has_notes, last_started_version)`.
    - Same version restart: shows only if still unacknowledged.
    - Downgrade: resets acknowledged version to current and never shows "upgraded".
    """
    cur_ver = str(current_version or "").strip()
    cur_tuple = parse_strict_semver(cur_ver)
    state_path = paths.version_state_path
    show = False
    prev_version = ""

    def _persist(payload: dict[str, str]) -> None:
        try:
            state_path.parent.mkdir(parents=True, exist_ok=True)
            write_json_atomic(state_path, payload)
        except OSError:
            logger.debug("Unable to persist %s", state_path, exc_info=True)

    try:
        with _with_optional_gate(gate_holder):
            file_exists = state_path.is_file()
            existing = _read_version_state_file(state_path) if file_exists else None
            if not file_exists:
                if had_prior_workspace and cur_tuple is not None:
                    show = bool(has_notes)
                    prev_version = ""
                    _persist(
                        {
                            "last_started_version": cur_ver,
                            "last_acknowledged_version": "",
                            "pending_previous_version": "",
                        }
                    )
                else:
                    _persist(
                        {
                            "last_started_version": cur_ver,
                            "last_acknowledged_version": cur_ver,
                            "pending_previous_version": "",
                        }
                    )
                return (show, prev_version)

            if existing is None:
                _persist(
                    {
                        "last_started_version": cur_ver,
                        "last_acknowledged_version": cur_ver,
                        "pending_previous_version": "",
                    }
                )
                return (False, "")

            last_started = str(existing.get("last_started_version") or "").strip()
            last_ack = str(existing.get("last_acknowledged_version") or "").strip()
            pending_prev = str(existing.get("pending_previous_version") or "").strip()
            started_tuple = parse_strict_semver(last_started)
            ack_tuple = parse_strict_semver(last_ack)

            if cur_tuple is not None and started_tuple is not None and cur_tuple > started_tuple:
                show = bool(has_notes)
                prev_version = last_started
                _persist(
                    {
                        "last_started_version": cur_ver,
                        "last_acknowledged_version": last_ack,
                        "pending_previous_version": last_started,
                    }
                )
            elif cur_tuple is not None and last_started == cur_ver:
                already_ack = ack_tuple is not None and ack_tuple >= cur_tuple
                if not already_ack:
                    show = bool(has_notes)
                    prev_version = pending_prev if parse_strict_semver(pending_prev) else ""
            else:
                _persist(
                    {
                        "last_started_version": cur_ver,
                        "last_acknowledged_version": cur_ver,
                        "pending_previous_version": "",
                    }
                )
    except Exception:
        logger.debug("Startup version-state check skipped", exc_info=True)
        return (False, "")

    return (show, prev_version)


def acknowledge_version_state(
    paths: WorkspacePaths,
    current_version: str,
    *,
    gate_holder: Any | None = None,
) -> bool:
    cur_ver = str(current_version or "").strip()
    state_path = paths.version_state_path
    try:
        with _with_optional_gate(gate_holder):
            state_path.parent.mkdir(parents=True, exist_ok=True)
            write_json_atomic(
                state_path,
                {
                    "last_started_version": cur_ver,
                    "last_acknowledged_version": cur_ver,
                    "pending_previous_version": "",
                },
            )
        return True
    except Exception as exc:
        logger.warning("Failed persisting acknowledged version state (%s): %s", state_path, exc)
        return False


class UpdateManager:
    """Manages online release checks, verified staging, and restart handoff."""

    def __init__(
        self,
        paths: WorkspacePaths | None = None,
        settings: SettingsManager | None = None,
        event_bus: EventBus | None = None,
        *,
        can_apply: Callable[[], tuple[bool, str]] | None = None,
        on_ready_to_restart: Callable[[], None] | None = None,
        release_api_url: str = "",
        release_latest_page_url: str = "",
        had_prior_workspace: bool = False,
        gate_holder: Any | None = None,
    ) -> None:
        self.paths = paths or default_paths()
        self.settings = settings or SettingsManager(self.paths)
        self.event_bus = event_bus
        self._can_apply = can_apply or (lambda: (True, ""))
        self._on_ready_to_restart = on_ready_to_restart
        self._gate_holder = gate_holder
        self.release_api_url = (
            release_api_url
            or os.getenv("JAV_SUB_RELEASE_API_URL", "").strip()
            or GITHUB_LATEST_RELEASE_URL
        )
        self.release_latest_page_url = (
            release_latest_page_url.strip()
            if release_latest_page_url.strip()
            else (GITHUB_RELEASES_LATEST_PAGE_URL if self.release_api_url == GITHUB_LATEST_RELEASE_URL else "")
        )
        current_ver = read_app_version(self.paths.root)
        self._current_release_notes = read_bundled_release_notes(self.paths.root)
        self._current_release_url = (
            f"{GITHUB_RELEASES_PAGE_URL}/tag/v{current_ver}"
            if parse_strict_semver(current_ver)
            else GITHUB_RELEASES_PAGE_URL
        )
        wn_show, wn_prev = reconcile_startup_version_state(
            self.paths,
            current_ver,
            had_prior_workspace=had_prior_workspace,
            has_notes=bool(self._current_release_notes),
            gate_holder=gate_holder,
        )
        self._lock = threading.Lock()
        self._check_seq = 0
        self._cancel_event: threading.Event | None = None
        self._whats_new_show = wn_show
        self._whats_new_prev_version = wn_prev
        self._state: dict[str, Any] = {
            "current_version": current_ver,
            "latest_version": "",
            "update_available": False,
            "is_git_checkout": (self.paths.root / ".git").exists(),
            "state": "idle",  # idle | checking | available | up_to_date | downloading | ready | error
            "progress": 0.0,
            "message": "尚未检查更新",
            "error_detail": "",
            "release_notes": "",
            "html_url": "",
            "download_url": "",
            "sha256_url": "",
            "light_download_url": "",
            "light_sha256_url": "",
            "light_expected_sha256": "",
            "manifest_url": "",
            "expected_sha256": "",
        }

    def is_updating(self) -> bool:
        with self._lock:
            return self._state["state"] in ("downloading", "ready")

    def _sync_whats_new_acknowledged_from_disk(self, current_ver: str) -> bool:
        cur_tuple = parse_strict_semver(current_ver)
        if cur_tuple is None:
            return False
        existing = _read_version_state_file(self.paths.version_state_path)
        if not existing:
            return False
        ack_tuple = parse_strict_semver(str(existing.get("last_acknowledged_version") or ""))
        return ack_tuple is not None and ack_tuple >= cur_tuple

    def acknowledge_whats_new(self) -> dict[str, Any]:
        with self._lock:
            current_ver = str(self._state["current_version"])
            self._whats_new_show = False
            self._whats_new_prev_version = ""
        acknowledge_version_state(self.paths, current_ver, gate_holder=self._gate_holder)
        self._emit()
        return self.status()

    def status(self) -> dict[str, Any]:
        snap = self.settings.current()
        with self._lock:
            out = dict(self._state)
            wn_show = self._whats_new_show
            wn_prev = self._whats_new_prev_version
        current_ver = str(out["current_version"])
        if wn_show and self._sync_whats_new_acknowledged_from_disk(current_ver):
            with self._lock:
                self._whats_new_show = False
                self._whats_new_prev_version = ""
            wn_show = False
            wn_prev = ""
        out["auto_check_enabled"] = not bool(snap.get("JAV_SUB_DISABLE_UPDATE_CHECK", False))
        out["current_release_notes"] = self._current_release_notes
        out["current_release_url"] = self._current_release_url
        out["whats_new"] = {
            "show": bool(wn_show and self._current_release_notes),
            "version": current_ver,
            "previous_version": wn_prev,
            "notes": self._current_release_notes,
            "release_url": self._current_release_url,
        }
        return out

    def start_background_check_if_enabled(self) -> None:
        snap = self.settings.current()
        if snap.get("JAV_SUB_DISABLE_UPDATE_CHECK", False):
            return
        if (self.paths.root / ".git").exists():
            return
        threading.Thread(target=self._safe_bg_check, name="update-auto-check", daemon=True).start()

    def _safe_bg_check(self) -> None:
        try:
            self.check_for_updates()
        except Exception as exc:
            logger.debug("Startup update check skipped: %s", exc)

    def _emit(self) -> None:
        if self.event_bus is not None:
            self.event_bus.publish(AppEvent(kind="update", extra={"update": self.status()}))

    def _fetch_latest_via_redirect(self, client: httpx.Client) -> dict[str, Any]:
        latest_url = self.release_latest_page_url.rstrip("/")
        if not latest_url or not latest_url.endswith("/latest") or not is_allowed_release_url(latest_url):
            raise ValueError("未配置受信任的发布页回退地址")
        releases_base = latest_url[: -len("/latest")]
        tag_prefix = f"{releases_base}/tag/"
        resp = client.get(latest_url, headers={"User-Agent": USER_AGENT, "Accept": "text/html"})
        resp.raise_for_status()
        final_clean = str(resp.url).split("?", 1)[0].split("#", 1)[0].rstrip("/")
        if not is_allowed_release_url(final_clean) or not final_clean.startswith(tag_prefix):
            raise ValueError(f"发布页跳转目标异常：{final_clean}")
        tag = final_clean[len(tag_prefix) :].strip()
        if not tag or "/" in tag or parse_strict_semver(tag) is None:
            raise ValueError(f"发布页未指向正式版标签：{tag or final_clean}")
        dl_base = f"{releases_base}/download/{tag}"
        asset_names = (
            UPDATE_ARCHIVE_NAME,
            UPDATE_SHA256_NAME,
            UPDATE_LIGHT_ARCHIVE_NAME,
            UPDATE_LIGHT_SHA256_NAME,
            UPDATE_MANIFEST_NAME,
        )
        return {
            "tag_name": tag,
            "draft": False,
            "prerelease": False,
            "body": "",
            "html_url": final_clean,
            "assets": [{"name": n, "browser_download_url": f"{dl_base}/{n}"} for n in asset_names],
            "_via_redirect": True,
        }

    def check_for_updates(self) -> dict[str, Any]:
        with self._lock:
            if self._state["state"] in ("downloading", "ready"):
                in_progress = True
                seq = self._check_seq
            else:
                in_progress = False
                self._check_seq += 1
                seq = self._check_seq
                self._state["state"] = "checking"
                self._state["message"] = "正在检查新版本..."
                self._state["error_detail"] = ""
        if in_progress:
            return self.status()
        self._emit()

        snap = self.settings.current()
        current_ver = read_app_version(self.paths.root)
        current_tuple = parse_strict_semver(current_ver) or (0, 0, 0)
        fallback_note = ""

        def _commit_if_current(updates: dict[str, Any]) -> bool:
            with self._lock:
                if self._check_seq != seq or self._state["state"] in ("downloading", "ready"):
                    return False
                self._state.update(updates)
                return True

        try:
            if not is_allowed_release_url(self.release_api_url):
                raise ValueError("更新检查地址不在受信任的 GitHub 域名列表中")
            with _build_release_http_client(
                snap,
                timeout_s=20.0,
                extra_headers={"Accept": "application/vnd.github+json"},
            ) as client:
                resp = client.get(self.release_api_url)
                if is_rate_limit_response(resp) and self.release_latest_page_url:
                    try:
                        data = self._fetch_latest_via_redirect(client)
                    except Exception as fb_exc:
                        fallback_note = redact_sensitive_text(
                            f"\nFallback redirect failed: {type(fb_exc).__name__}: {fb_exc}"
                        )
                        resp.raise_for_status()
                else:
                    resp.raise_for_status()
                    data = resp.json()

            if not isinstance(data, dict) or data.get("draft") or data.get("prerelease"):
                if _commit_if_current(
                    {
                        "state": "up_to_date",
                        "current_version": current_ver,
                        "update_available": False,
                        "error_detail": "",
                        "message": f"当前已是最新版本 (v{current_ver})",
                    }
                ):
                    self._emit()
                return self.status()

            tag = str(data.get("tag_name") or "").strip()
            remote_tuple = parse_strict_semver(tag)
            if remote_tuple is None:
                if _commit_if_current(
                    {
                        "state": "up_to_date",
                        "current_version": current_ver,
                        "update_available": False,
                        "error_detail": "",
                        "message": f"当前已是最新稳定版 (v{current_ver})",
                    }
                ):
                    self._emit()
                return self.status()

            remote_ver = f"{remote_tuple[0]}.{remote_tuple[1]}.{remote_tuple[2]}"
            assets = {
                str(a.get("name") or ""): a
                for a in (data.get("assets") or [])
                if isinstance(a, dict)
            }
            zip_asset = assets.get(UPDATE_ARCHIVE_NAME) or {}
            sha_asset = assets.get(UPDATE_SHA256_NAME) or {}
            light_zip_asset = assets.get(UPDATE_LIGHT_ARCHIVE_NAME) or {}
            light_sha_asset = assets.get(UPDATE_LIGHT_SHA256_NAME) or {}
            man_asset = assets.get(UPDATE_MANIFEST_NAME) or {}

            digest_sha = _parse_asset_digest(zip_asset)
            light_digest_sha = _parse_asset_digest(light_zip_asset)
            via_redirect = bool(data.get("_via_redirect"))

            available = remote_tuple > current_tuple
            avail_msg = (
                f"发现新版本 v{remote_ver}（受 GitHub 接口限流暂未拉取更新日志，可点「查看发布页」查看）"
                if via_redirect
                else f"发现新版本 v{remote_ver}"
            )
            if _commit_if_current(
                {
                    "current_version": current_ver,
                    "latest_version": remote_ver,
                    "update_available": available,
                    "state": "available" if available else "up_to_date",
                    "message": avail_msg if available else f"当前已是最新版本 (v{current_ver})",
                    "error_detail": "",
                    "release_notes": str(data.get("body") or "").strip(),
                    "html_url": str(data.get("html_url") or ""),
                    "download_url": str(zip_asset.get("browser_download_url") or ""),
                    "sha256_url": str(sha_asset.get("browser_download_url") or ""),
                    "light_download_url": str(light_zip_asset.get("browser_download_url") or ""),
                    "light_sha256_url": str(light_sha_asset.get("browser_download_url") or ""),
                    "light_expected_sha256": light_digest_sha,
                    "manifest_url": str(man_asset.get("browser_download_url") or ""),
                    "expected_sha256": digest_sha,
                }
            ):
                self._emit()
            return self.status()
        except Exception as exc:
            msg, detail = format_network_error(exc, action="检查更新")
            with self._lock:
                stale = self._check_seq != seq or self._state["state"] in ("downloading", "ready")
                if not stale:
                    self._state.update(
                        state="error",
                        message=msg,
                        error_detail=f"{detail}{fallback_note}",
                        html_url=self._state.get("html_url") or GITHUB_RELEASES_PAGE_URL,
                    )
            if not stale:
                self._emit()
            return self.status()

    def cancel_download(self) -> dict[str, Any]:
        with self._lock:
            ev = self._cancel_event
        if ev is not None:
            ev.set()
        return self.status()

    def start_upgrade(self) -> dict[str, Any]:
        if (self.paths.root / ".git").exists():
            raise AppError("GIT_WORKTREE", "当前目录为 Git 源码仓库，请使用 git pull 更新。")
        ok, reason = self._can_apply()
        if not ok:
            raise AppError("UPDATE_CONFLICT", reason)

        with self._lock:
            already_active = self._state["state"] in ("downloading", "ready")
            if not already_active:
                if not self._state.get("update_available"):
                    raise AppError("NO_UPDATE_AVAILABLE", "请先检查并确认存在可用的新版本。")
                dl_url = str(self._state.get("download_url") or "")
                man_url = str(self._state.get("manifest_url") or "")
                sha_url = str(self._state.get("sha256_url") or "")
                light_dl_url = str(self._state.get("light_download_url") or "")
                light_sha_url = str(self._state.get("light_sha256_url") or "")
                if not dl_url or not man_url:
                    raise AppError("MISSING_RELEASE_ASSETS", "该发行版缺少完整的升级压缩包或校验清单。")
                cancel_ev = threading.Event()
                self._check_seq += 1
                self._cancel_event = cancel_ev
                self._state["state"] = "downloading"
                self._state["progress"] = 1.0
                self._state["message"] = "正在下载升级校验清单..."
                self._state["error_detail"] = ""
        if already_active:
            return self.status()
        self._emit()

        try:
            threading.Thread(
                target=self._run_download_and_stage,
                args=(dl_url, sha_url, man_url, cancel_ev, light_dl_url, light_sha_url),
                name="self-updater",
                daemon=True,
            ).start()
        except BaseException:
            with self._lock:
                self._cancel_event = None
                self._state["state"] = "available"
                self._state["progress"] = 0.0
            raise
        return self.status()

    def _download_archive_and_verify_sha(
        self,
        client: httpx.Client,
        url: str,
        dest_path: Path,
        expected_sha: str,
        *,
        label: str,
        cancel_ev: threading.Event,
    ) -> None:
        last_emit_t = 0.0

        def _progress(got: int, total: int) -> None:
            nonlocal last_emit_t
            pct = round(min(88.0, (got * 85.0 / total) + 3.0), 1) if total > 0 else 50.0
            got_mb = got / (1024 * 1024)
            size_txt = f"{got_mb:.1f} / {total / (1024 * 1024):.1f} MB" if total > 0 else f"{got_mb:.1f} MB"
            with self._lock:
                self._state["progress"] = pct
                self._state["message"] = f"正在下载{label} ({size_txt})..."
            now = time.monotonic()
            done = total > 0 and got >= total
            if done or (now - last_emit_t) >= 0.25:
                last_emit_t = now
                self._emit()

        stream_download_verified(
            url,
            dest_path,
            client=client,
            expected_sha256=expected_sha,
            attempts=1,
            cancel_event=cancel_ev,
            cancel_message="已取消下载更新",
            on_progress=_progress,
            on_mismatch=lambda _exp, _act: ValueError(f"{label} SHA-256 校验失败"),
        )

    @staticmethod
    def _resolve_archive_sha(
        client: httpx.Client,
        sha_url: str,
        digest_sha: str,
        *,
        label: str,
        ignore_404: bool = False,
    ) -> str:
        sidecar_sha = ""
        if sha_url:
            try:
                sha_resp = client.get(sha_url)
                sha_resp.raise_for_status()
            except httpx.HTTPStatusError as exc:
                if ignore_404 and exc.response.status_code == 404:
                    sha_resp = None
                else:
                    raise
            if sha_resp is not None:
                m = _SHA256_RE.search(sha_resp.text)
                if not m:
                    raise ValueError(f"{label} .sha256 校验文件格式无效")
                sidecar_sha = m.group(1).lower()

        if sidecar_sha and digest_sha and sidecar_sha != digest_sha:
            raise ValueError(f"{label} GitHub 资产摘要与 .sha256 文件不一致")
        return sidecar_sha or digest_sha

    def _run_download_and_stage(
        self,
        dl_url: str,
        sha_url: str,
        man_url: str,
        cancel_ev: threading.Event,
        light_dl_url: str = "",
        light_sha_url: str = "",
    ) -> None:
        snap = self.settings.current()
        updates_dir = self.paths.updates_tmp_dir
        zip_path = updates_dir / UPDATE_ARCHIVE_NAME
        light_zip_path = updates_dir / UPDATE_LIGHT_ARCHIVE_NAME
        active_stage_dir: Path | None = None
        try:
            urls_to_check = [dl_url, man_url]
            for opt in (sha_url, light_dl_url, light_sha_url):
                if opt:
                    urls_to_check.append(opt)
            for u in urls_to_check:
                if not is_allowed_release_url(u):
                    raise ValueError(f"不受信任的更新资源地址：{u}")

            shutil.rmtree(updates_dir, ignore_errors=True)
            updates_dir.mkdir(parents=True, exist_ok=True)

            with self._lock:
                digest_sha = str(self._state.get("expected_sha256") or "")
                light_digest_sha = str(self._state.get("light_expected_sha256") or "")
                target_version = str(self._state.get("latest_version") or "")

            indexed_files: list[str] | None = None
            with _build_release_http_client(snap, timeout_s=120.0) as client:
                man_resp = client.get(man_url)
                man_resp.raise_for_status()
                manifest_bytes = man_resp.content
                manifest = json.loads(manifest_bytes.decode("utf-8"))
                _validate_manifest_header(manifest)

                bin_entries: list[tuple[str, str]] | None = None
                if light_dl_url:
                    with self._lock:
                        self._state["progress"] = 2.0
                        self._state["message"] = "正在校验本地 FFmpeg 组件..."
                    self._emit()
                    bin_entries = _local_bin_matches_manifest(
                        self.paths.root, manifest, cancel_ev=cancel_ev
                    )

                if light_dl_url and bin_entries:
                    light_expected_sha = self._resolve_archive_sha(
                        client,
                        light_sha_url,
                        light_digest_sha,
                        label="轻量更新包",
                        ignore_404=True,
                    )
                    if light_expected_sha:
                        light_downloaded = False
                        try:
                            self._download_archive_and_verify_sha(
                                client,
                                light_dl_url,
                                light_zip_path,
                                light_expected_sha,
                                label="轻量更新包",
                                cancel_ev=cancel_ev,
                            )
                            light_downloaded = True
                        except httpx.HTTPStatusError as exc:
                            if exc.response.status_code != 404:
                                raise
                            light_zip_path.unlink(missing_ok=True)
                            logger.info("Lightweight update archive returned 404; falling back to full archive.")
                            with self._lock:
                                self._state["progress"] = 3.0
                                self._state["message"] = "轻量更新包不可用，改用完整更新包..."
                            self._emit()

                        if light_downloaded:
                            if cancel_ev.is_set():
                                raise JobCancelledError("已取消更新")
                            with self._lock:
                                self._state["progress"] = 92.0
                                self._state["message"] = "正在解压轻量更新包并校验全部文件哈希..."
                            self._emit()
                            light_stage_dir = Path(
                                tempfile.mkdtemp(prefix="staged-light-", dir=str(updates_dir))
                            )
                            try:
                                _extract_update_zip_safely(light_zip_path, light_stage_dir)
                                light_zip_path.unlink(missing_ok=True)
                                _hydrate_staged_bin(self.paths.root, light_stage_dir, bin_entries)
                                indexed_files = verify_staged_manifest(light_stage_dir, manifest)
                                active_stage_dir = light_stage_dir
                            except (ValueError, zipfile.BadZipFile) as exc:
                                light_zip_path.unlink(missing_ok=True)
                                shutil.rmtree(light_stage_dir, ignore_errors=True)
                                logger.warning(
                                    "Lightweight update archive failed manifest check (%s); falling back to full archive.",
                                    exc,
                                )
                                with self._lock:
                                    self._state["progress"] = 3.0
                                    self._state["message"] = "轻量更新包与清单不匹配，改用完整更新包..."
                                self._emit()

                if indexed_files is None:
                    expected_sha = self._resolve_archive_sha(
                        client,
                        sha_url,
                        digest_sha,
                        label="完整更新包",
                        ignore_404=False,
                    )
                    if not expected_sha:
                        raise ValueError("缺少压缩包 SHA-256 摘要，拒绝升级")

                    self._download_archive_and_verify_sha(
                        client,
                        dl_url,
                        zip_path,
                        expected_sha,
                        label="完整更新包",
                        cancel_ev=cancel_ev,
                    )

                    if cancel_ev.is_set():
                        raise JobCancelledError("已取消更新")

                    with self._lock:
                        self._state["progress"] = 92.0
                        self._state["message"] = "正在解压并校验全部文件哈希..."
                    self._emit()

                    full_stage_dir = Path(
                        tempfile.mkdtemp(prefix="staged-full-", dir=str(updates_dir))
                    )
                    _extract_update_zip_safely(zip_path, full_stage_dir)
                    zip_path.unlink(missing_ok=True)
                    indexed_files = verify_staged_manifest(full_stage_dir, manifest)
                    active_stage_dir = full_stage_dir

            ok, reason = self._can_apply()
            if not ok:
                raise ValueError(reason)

            # Persist verified release-manifest.json with fsync so bootstrap.py
            # re-verifies every staged file's SHA-256 before overlaying!
            manifest_disk = updates_dir / UPDATE_MANIFEST_NAME
            write_bytes_atomic(manifest_disk, manifest_bytes)

            with self._lock:
                if cancel_ev.is_set():
                    raise JobCancelledError("已取消更新")
                write_json_atomic(
                    updates_dir / PENDING_UPDATE_FILE,
                    {
                        "schema": "pending_update_v2",
                        "version": target_version,
                        "staged_dir": active_stage_dir.name if active_stage_dir is not None else "staged",
                        "manifest_file": UPDATE_MANIFEST_NAME,
                        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
                        "files": indexed_files,
                        "prepared_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    },
                )
                self._state.update(
                    state="ready",
                    progress=100.0,
                    message=f"v{target_version} 校验通过，正在重启完成安装...",
                )
                self._cancel_event = None
            self._emit()

            if self._on_ready_to_restart is not None:
                self._on_ready_to_restart()
        except JobCancelledError:
            shutil.rmtree(updates_dir, ignore_errors=True)
            with self._lock:
                self._cancel_event = None
                self._state.update(
                    state="available",
                    progress=0.0,
                    message="已取消下载更新",
                )
            self._emit()
        except Exception as exc:
            shutil.rmtree(updates_dir, ignore_errors=True)
            msg, detail = format_network_error(exc, action="升级")
            with self._lock:
                self._cancel_event = None
                self._state.update(
                    state="error",
                    progress=0.0,
                    message=msg,
                    error_detail=detail,
                    html_url=self._state.get("html_url") or GITHUB_RELEASES_PAGE_URL,
                )
            self._emit()
