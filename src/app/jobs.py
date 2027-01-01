"""Shared input expansion, storage protection, and job workspace cleanup helpers for Web and CLI."""

from __future__ import annotations

import shutil
from pathlib import Path

from core.errors import AppError
from core.media import AUDIO_EXTENSIONS, MEDIA_EXTENSIONS, VIDEO_EXTENSIONS
from core.paths import WorkspacePaths
from core.settings import ConfigSnapshot
from core.storage import StorageProtection, build_storage_protection
from core.store import JobStore

_SKIPPED_MEDIA_DIR_NAMES = frozenset({"BACKUP", "CLIPINF", "PLAYLIST", "META", "AUXDATA"})


def cleanup_job_tmp_dir(ws: WorkspacePaths, job_id: str) -> None:
    """Best-effort removal of a finished/deleted job's temporary extraction folder."""
    cleaned = str(job_id or "").strip()
    if not cleaned:
        return
    base = ws.jobs_tmp_dir.resolve()
    target = (base / cleaned).resolve()
    if target != base and target.is_relative_to(base):
        shutil.rmtree(target, ignore_errors=True)


def build_workspace_storage_protection(
    ws: WorkspacePaths,
    snap: ConfigSnapshot,
    store: JobStore,
    *,
    config_error: str | None = None,
) -> StorageProtection:
    """Collect active workspace protection sets shared by Web and CLI storage scans/cleanups."""
    return build_storage_protection(
        ws,
        snap,
        config_error=config_error,
        protected_tmp_ids=store.protected_tmp_job_ids(),
        failed_tmp_ids=store.failed_tmp_job_ids(),
        protected_output_dirs=store.protected_output_dir_names(ws.outputs_dir),
    )


def _collect_dir_media_files(root: Path, *, recursive: bool) -> list[Path]:
    found: list[Path] = []
    seen_dirs: set[str] = set()

    def _walk(curr: Path) -> None:
        try:
            real_dir = str(curr.resolve()).lower()
        except OSError:
            return
        if real_dir in seen_dirs:
            return
        seen_dirs.add(real_dir)
        try:
            entries = sorted(curr.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            return
        for entry in entries:
            if entry.name.startswith("."):
                continue
            try:
                is_dir = entry.is_dir()
                is_file = entry.is_file()
            except OSError:
                continue
            if is_dir:
                if recursive and entry.name.upper() not in _SKIPPED_MEDIA_DIR_NAMES:
                    _walk(entry)
            elif is_file and entry.suffix.lower() in MEDIA_EXTENSIONS:
                try:
                    found.append(entry.resolve())
                except OSError:
                    continue

    _walk(root)
    return found


def expand_run_inputs(raw_inputs: list[str], *, recursive: bool) -> list[Path]:
    """Expand explicit files and folders into deduplicated media paths (preferring video over same-stem audio)."""
    resolved_list: list[Path] = []
    seen_norms: set[str] = set()

    def _add(p: Path) -> None:
        norm = str(p).lower()
        if norm not in seen_norms:
            seen_norms.add(norm)
            resolved_list.append(p)

    for raw in raw_inputs:
        p = Path(raw).expanduser().resolve()
        if p.is_dir():
            raw_files = _collect_dir_media_files(p, recursive=recursive)
            video_keys = {
                (str(f.parent).lower(), f.stem.lower())
                for f in raw_files
                if f.suffix.lower() in VIDEO_EXTENSIONS
            }
            found = sorted(
                (
                    f
                    for f in raw_files
                    if not (
                        f.suffix.lower() in AUDIO_EXTENSIONS
                        and (str(f.parent).lower(), f.stem.lower()) in video_keys
                    )
                ),
                key=lambda item: (len(item.parts), str(item).lower()),
            )
            if not found:
                raise AppError("NO_INPUT_VIDEOS", f"目录中未找到支持的视频或音频文件：{p}")
            for item in found:
                _add(item)
        elif p.is_file():
            _add(p)
        else:
            raise AppError("INPUT_NOT_FOUND", f"找不到输入文件或目录：{p}")

    return resolved_list
