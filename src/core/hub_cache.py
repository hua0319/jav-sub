"""Safe scanning and deletion of obsolete HuggingFace Hub model cache entries."""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path

from core.paths import (
    has_reparse_point_between,
    is_reparse_point,
    normalize_path_set as _normalize_protected_set,
)

logger = logging.getLogger(__name__)

# Exact retired HuggingFace model repositories shipped by older jav-sub releases.
# Single source of truth shared between Hub cleanup and flat-dir cleanup.
OFFICIAL_RETIRED_HF_REPOS: frozenset[str] = frozenset(
    {
        "jaykwok/qwen3-asr-1.7b-ja-anime-galgame-hf",
        "jaykwok/qwen3-asr-0.6b-ja-anime-galgame-hf",
        "tencent/hy-mt1.5-7b-gguf",
        "tencent/hy-mt1.5-1.8b-gguf",
        "tencent/hy-mt2-7b-gguf",
    }
)


def _format_hf_repo_label(repo_id: str, commit_hash: str) -> str:
    low = repo_id.lower()
    short_rev = commit_hash[:7] if commit_hash else ""
    if "qwen3-asr" in low:
        base = f"Qwen3-ASR 旧版模型 ({repo_id.split('/')[-1]})"
    elif "moss-transcribe-diarize" in low:
        base = "MOSS 语音模型历史缓存 (Hub)"
    elif "hy-mt1.5" in low or "hy-mt2" in low:
        base = f"Hy-MT 旧版翻译模型 ({repo_id.split('/')[-1]})"
    elif "hy-mt3" in low:
        base = "Hy-MT3 历史版本缓存 (Hub)"
    else:
        base = f"旧版模型缓存 ({repo_id})"
    return f"{base} [{short_rev}]" if short_rev else base


@dataclass(frozen=True)
class HubObsoleteRevision:
    item_id: str
    repo_id: str
    commit_hash: str
    repo_path: Path
    label: str
    size_bytes: int
    file_count: int
    filename: str = ""
    file_path: Path | None = None
    blob_path: Path | None = None


def scan_dir_lstat_bytes_files(root: Path) -> tuple[int, int]:
    if not root.exists() or is_reparse_point(root):
        return (0, 0)
    total_b = 0
    total_c = 0
    stack = [root]
    while stack:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    ep = Path(entry.path)
                    if is_reparse_point(ep):
                        continue
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(ep)
                        elif entry.is_file(follow_symlinks=False):
                            total_b += int(entry.stat(follow_symlinks=False).st_size)
                            total_c += 1
                    except OSError:
                        continue
        except OSError:
            continue
    return (total_b, total_c)


_scan_dir_lstat_bytes_files = scan_dir_lstat_bytes_files


_STANDARD_HF_REPO_TOP_ENTRIES = frozenset({"blobs", "refs", "snapshots", ".no_exist"})
_HF_ALLOWED_SNAPSHOT_EXTS = frozenset(
    {
        ".gguf",
        ".safetensors",
        ".bin",
        ".pt",
        ".pth",
        ".onnx",
        ".msgpack",
        ".h5",
        ".pb",
        ".json",
        ".jsonl",
        ".txt",
        ".md",
        ".model",
        ".tiktoken",
        ".spm",
        ".vocab",
        ".yaml",
        ".yml",
        ".jinja",
        ".py",
        ".gitattributes",
        ".gitignore",
        ".lock",
        ".metadata",
        ".incomplete",
    }
)
_HF_ALLOWED_SNAPSHOT_NAMES = frozenset({"license", "notice", "readme", ".gitattributes", ".gitignore"})
_SHARDED_GGUF_RE = re.compile(r"^(.+)-\d{5}-of-\d{5}\.gguf$", re.IGNORECASE)
_BLOB_ALLOWED_EXTS = frozenset({"", ".incomplete", ".lock", ".metadata"})


def _is_allowed_hf_snapshot_file(path: Path) -> bool:
    name_l = path.name.lower()
    if name_l in _HF_ALLOWED_SNAPSHOT_NAMES:
        return True
    return path.suffix.lower() in _HF_ALLOWED_SNAPSHOT_EXTS


def _hf_snapshot_has_only_model_files(snapshot_dir: Path) -> bool:
    """Verify every file inside a snapshot directory is a standard HF model/metadata file (no user `.srt`, media, etc.)."""
    if not snapshot_dir.is_dir() or is_reparse_point(snapshot_dir):
        return False
    stack = [snapshot_dir]
    while stack:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    ep = Path(entry.path)
                    if entry.is_dir(follow_symlinks=False):
                        if is_reparse_point(ep):
                            return False
                        stack.append(ep)
                    elif entry.is_file(follow_symlinks=False) or ep.is_symlink():
                        if not _is_allowed_hf_snapshot_file(ep):
                            return False
                    else:
                        return False
        except OSError:
            return False
    return True


def _hf_aux_dir_is_clean(aux_dir: Path, *, kind: str) -> bool:
    """Reject stranger files (e.g. `.srt` or non-empty user files) placed under `blobs/`, `refs/`, or `.no_exist/`."""
    stack = [aux_dir]
    while stack:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    ep = Path(entry.path)
                    if is_reparse_point(ep):
                        return False
                    if entry.is_dir(follow_symlinks=False):
                        if kind == "blobs":
                            return False
                        stack.append(ep)
                    elif entry.is_file(follow_symlinks=False):
                        if kind == "blobs" and ep.suffix.lower() not in _BLOB_ALLOWED_EXTS:
                            return False
                        if kind == "refs" and ep.suffix != "":
                            return False
                        if kind == ".no_exist":
                            try:
                                if entry.stat(follow_symlinks=False).st_size > 0:
                                    return False
                            except OSError:
                                return False
                            if not _is_allowed_hf_snapshot_file(ep):
                                return False
                    else:
                        return False
        except OSError:
            return False
    return True


def _hf_repo_has_only_standard_entries(repo_root: Path) -> bool:
    """Ensure no unknown user files/folders sit inside an HF cache repo root before deleting the whole repo."""
    if not repo_root.is_dir() or is_reparse_point(repo_root):
        return False
    try:
        with os.scandir(repo_root) as it:
            for entry in it:
                if entry.name not in _STANDARD_HF_REPO_TOP_ENTRIES:
                    return False
                ep = Path(entry.path)
                if is_reparse_point(ep):
                    return False
                if entry.name in ("blobs", "refs", ".no_exist"):
                    if not entry.is_dir(follow_symlinks=False) or not _hf_aux_dir_is_clean(ep, kind=entry.name):
                        return False
    except OSError:
        return False
    return True


def _strategy_paths_are_safe(
    strategy: object,
    *,
    hub_root: Path,
    repo_root: Path,
    protected_norm: set[str],
) -> bool:
    repos_to_delete = list(getattr(strategy, "repos", ()))
    for rpath in repos_to_delete:
        rp = Path(rpath)
        if not _hf_repo_has_only_standard_entries(rp):
            return False
        snaps_dir = rp / "snapshots"
        if snaps_dir.is_dir():
            try:
                for entry in os.scandir(snaps_dir):
                    ep = Path(entry.path)
                    if not entry.is_dir(follow_symlinks=False) or not _hf_snapshot_has_only_model_files(ep):
                        return False
            except OSError:
                return False
    for spath in getattr(strategy, "snapshots", ()):
        sp = Path(spath)
        if sp.is_dir() and not _hf_snapshot_has_only_model_files(sp):
            return False
    candidates: list[Path] = []
    for attr in ("repos", "snapshots", "blobs", "refs"):
        candidates.extend(list(getattr(strategy, attr, ())))
    if not candidates:
        return False
    for target in candidates:
        tpath = Path(target)
        # Never follow/delete a directory junction escaping outside repo_root/hub_root.
        if tpath.is_dir() and is_reparse_point(tpath):
            return False
        try:
            resolved = tpath.resolve() if not tpath.is_symlink() else tpath.parent.resolve() / tpath.name
            if not resolved.is_relative_to(hub_root) or not resolved.is_relative_to(repo_root):
                return False
        except OSError:
            return False
        low = str(tpath).lower()
        low_res = str(resolved).lower()
        if low in protected_norm or low_res in protected_norm:
            return False
        # Guard against deleting a repo/snapshot dir that contains a protected file.
        if tpath.is_dir():
            prefix = low_res.rstrip("\\/") + os.sep
            if any(p.startswith(prefix) for p in protected_norm):
                return False
    return True


def scan_hub_obsolete_revisions(
    hub_dir: Path,
    *,
    workspace_root: Path,
    protected_files: set[Path],
    protected_repo_ids: set[str],
) -> tuple[list[HubObsoleteRevision], bool]:
    """Identify unconfigured HF Hub revisions and unused GGUF files inside `models/hub/` based on active config."""
    if not hub_dir.is_dir() or has_reparse_point_between(hub_dir, workspace_root=workspace_root):
        return ([], True)
    hub_root = hub_dir.resolve()
    protected_norm = _normalize_protected_set(protected_files)
    protected_repos_low = {str(r).strip().lower() for r in protected_repo_ids if str(r).strip()}

    try:
        from huggingface_hub import scan_cache_dir
        from huggingface_hub.errors import CacheNotFound

        try:
            info = scan_cache_dir(cache_dir=str(hub_root))
        except CacheNotFound:
            return ([], True)
    except Exception as exc:
        logger.warning("扫描 HuggingFace 模型缓存失败，已跳过 Hub 旧模型识别：%s", exc)
        return ([], False)

    items: list[HubObsoleteRevision] = []
    for repo in sorted(info.repos, key=lambda r: r.repo_id.lower()):
        if repo.repo_type != "model":
            continue
        repo_path = Path(repo.repo_path)
        if is_reparse_point(repo_path):
            continue
        try:
            repo_root = repo_path.resolve()
            if not repo_root.is_relative_to(hub_root):
                continue
        except OSError:
            continue
        if not _hf_repo_has_only_standard_entries(repo_root):
            continue

        revisions = sorted(repo.revisions, key=lambda r: r.commit_hash)
        rev_has_protected: dict[str, bool] = {}
        blob_ref_counts: dict[str, int] = {}
        for rev in revisions:
            hit = False
            snap_low = str(Path(rev.snapshot_path)).lower()
            if snap_low in protected_norm:
                hit = True
            for f in rev.files:
                blob_low = str(Path(f.blob_path)).lower()
                blob_ref_counts[blob_low] = blob_ref_counts.get(blob_low, 0) + 1
                if not hit:
                    for fp in (Path(f.file_path), Path(f.blob_path)):
                        if str(fp).lower() in protected_norm:
                            hit = True
                            break
                        try:
                            if str(fp.resolve()).lower() in protected_norm:
                                hit = True
                                break
                        except OSError:
                            pass
            rev_has_protected[rev.commit_hash] = hit

        is_protected_repo = repo.repo_id.lower() in protected_repos_low
        any_file_protected = any(rev_has_protected.values())

        for rev in revisions:
            if rev_has_protected.get(rev.commit_hash):
                # Inside an active revision, list other unconfigured `.gguf` weights (e.g. old quant) for opt-in cleanup,
                # while keeping sibling shards of any protected sharded GGUF (`*-00001-of-00002.gguf`) intact.
                snap_root = Path(rev.snapshot_path)
                protected_shard_groups: set[tuple[str, str]] = set()
                for f in rev.files:
                    m_shard = _SHARDED_GGUF_RE.match(str(f.file_name))
                    if m_shard is None:
                        continue
                    fp_c = Path(f.file_path)
                    bp_c = Path(f.blob_path)
                    hit_prot = False
                    for cand in (fp_c, bp_c):
                        if str(cand).lower() in protected_norm:
                            hit_prot = True
                            break
                        try:
                            if str(cand.resolve()).lower() in protected_norm:
                                hit_prot = True
                                break
                        except OSError:
                            hit_prot = True
                            break
                    if hit_prot:
                        protected_shard_groups.add((fp_c.parent.as_posix().lower(), m_shard.group(1).lower()))

                for f in sorted(rev.files, key=lambda item: item.file_name.lower()):
                    if not str(f.file_name).lower().endswith(".gguf"):
                        continue
                    fp = Path(f.file_path)
                    bp = Path(f.blob_path)
                    if is_reparse_point(fp) and fp.is_dir():
                        continue
                    m_shard = _SHARDED_GGUF_RE.match(str(f.file_name))
                    if (
                        m_shard is not None
                        and (fp.parent.as_posix().lower(), m_shard.group(1).lower()) in protected_shard_groups
                    ):
                        continue
                    is_prot = False
                    for cand in (fp, bp):
                        if str(cand).lower() in protected_norm:
                            is_prot = True
                            break
                        try:
                            if str(cand.resolve()).lower() in protected_norm:
                                is_prot = True
                                break
                        except OSError:
                            is_prot = True
                            break
                    if is_prot:
                        continue
                    try:
                        fp_res = fp.resolve() if not fp.is_symlink() else fp.parent.resolve() / fp.name
                        bp_res = bp.resolve()
                        if not fp_res.is_relative_to(repo_root) or not bp_res.is_relative_to(repo_root):
                            continue
                        rel_name = fp.relative_to(snap_root).as_posix()
                    except (OSError, ValueError):
                        continue
                    if not rel_name or ".." in rel_name or "\\" in rel_name:
                        continue
                    blob_low = str(bp).lower()
                    if blob_ref_counts.get(blob_low, 0) > 1:
                        continue
                    try:
                        sz = int(os.lstat(bp if bp.exists() else fp).st_size)
                    except OSError:
                        sz = int(getattr(f, "size_on_disk", 0) or 0)
                    if sz <= 0:
                        continue
                    items.append(
                        HubObsoleteRevision(
                            item_id=f"hub-file:{repo.repo_id}:{rev.commit_hash}:{rel_name}",
                            repo_id=repo.repo_id,
                            commit_hash=rev.commit_hash,
                            repo_path=repo_root,
                            label=f"未使用的权重文件 ({repo.repo_id} / {rel_name})",
                            size_bytes=sz,
                            file_count=1,
                            filename=rel_name,
                            file_path=fp,
                            blob_path=bp,
                        )
                    )
                continue
            # Fail-closed for configured active repos when no specific file was resolved to a revision.
            if is_protected_repo and not any_file_protected:
                continue
            try:
                strategy = info.delete_revisions(rev.commit_hash)
            except Exception:
                continue
            if not _strategy_paths_are_safe(
                strategy,
                hub_root=hub_root,
                repo_root=repo_root,
                protected_norm=protected_norm,
            ):
                continue
            freed = int(getattr(strategy, "expected_freed_size", 0) or 0)
            fcount = len(rev.files)
            if freed <= 0 and fcount <= 0:
                continue
            items.append(
                HubObsoleteRevision(
                    item_id=f"hub:{repo.repo_id}:{rev.commit_hash}",
                    repo_id=repo.repo_id,
                    commit_hash=rev.commit_hash,
                    repo_path=repo_root,
                    label=_format_hf_repo_label(repo.repo_id, rev.commit_hash),
                    size_bytes=freed,
                    file_count=fcount,
                )
            )
    return (items, True)


def delete_hub_obsolete_files(
    hub_dir: Path,
    *,
    workspace_root: Path,
    target_item_ids: list[str],
    protected_files: set[Path],
    protected_repo_ids: set[str],
) -> tuple[int, int, int]:
    """Re-verify and remove unused individual GGUF files inside active HF Hub revisions."""
    if not target_item_ids or not hub_dir.is_dir() or has_reparse_point_between(hub_dir, workspace_root=workspace_root):
        return (0, 0, len(target_item_ids))
    valid_items, ok = scan_hub_obsolete_revisions(
        hub_dir,
        workspace_root=workspace_root,
        protected_files=protected_files,
        protected_repo_ids=protected_repo_ids,
    )
    if not ok:
        return (0, 0, len(target_item_ids))
    valid_by_id = {it.item_id: it for it in valid_items if it.filename}
    freed_total = 0
    deleted_files = 0
    skipped = 0

    for item_id in target_item_ids:
        hit = valid_by_id.get(item_id)
        if hit is None or hit.file_path is None:
            skipped += 1
            continue
        fp = hit.file_path
        bp = hit.blob_path
        before_b, before_c = _scan_dir_lstat_bytes_files(hit.repo_path)
        removed_any = False
        try:
            if fp.exists() or fp.is_symlink():
                fp.unlink()
                removed_any = True
            if bp is not None and bp != fp and bp.exists():
                bp.unlink()
                removed_any = True
        except OSError as exc:
            logger.warning("删除未使用的 HF 权重文件失败 (%s): %s", item_id, exc)
            skipped += 1
            continue
        after_b, after_c = _scan_dir_lstat_bytes_files(hit.repo_path)
        if removed_any:
            freed_total += max(0, before_b - after_b)
            deleted_files += max(1, before_c - after_c)
        else:
            skipped += 1

    return (freed_total, deleted_files, skipped)


def delete_hub_obsolete_revisions(
    hub_dir: Path,
    *,
    workspace_root: Path,
    targets: list[tuple[str, str]],
    protected_files: set[Path],
    protected_repo_ids: set[str],
) -> tuple[int, int, int]:
    """Re-verify and delete selected obsolete HF Hub revisions, measuring actual bytes/files removed."""
    if not targets or not hub_dir.is_dir() or has_reparse_point_between(hub_dir, workspace_root=workspace_root):
        return (0, 0, len(targets))
    hub_root = hub_dir.resolve()
    protected_norm = _normalize_protected_set(protected_files)
    valid_items, ok = scan_hub_obsolete_revisions(
        hub_dir,
        workspace_root=workspace_root,
        protected_files=protected_files,
        protected_repo_ids=protected_repo_ids,
    )
    if not ok:
        return (0, 0, len(targets))
    valid_by_key = {(item.repo_id.lower(), item.commit_hash): item for item in valid_items if not item.filename}

    try:
        from huggingface_hub import scan_cache_dir
    except Exception:
        return (0, 0, len(targets))

    freed_total = 0
    deleted_files = 0
    skipped = 0

    selected_by_repo: dict[str, list[HubObsoleteRevision]] = {}
    for repo_id, commit_hash in targets:
        hit = valid_by_key.get((repo_id.lower(), commit_hash))
        if hit is None:
            skipped += 1
            continue
        selected_by_repo.setdefault(hit.repo_id, []).append(hit)

    for _repo_id, rev_items in selected_by_repo.items():
        try:
            info = scan_cache_dir(cache_dir=str(hub_root))
            hashes = [item.commit_hash for item in rev_items]
            strategy = info.delete_revisions(*hashes)
            repo_root = rev_items[0].repo_path
            if not _strategy_paths_are_safe(
                strategy,
                hub_root=hub_root,
                repo_root=repo_root,
                protected_norm=protected_norm,
            ):
                skipped += len(rev_items)
                continue
            before_b, before_c = _scan_dir_lstat_bytes_files(repo_root)
            strategy.execute()
            after_b, after_c = _scan_dir_lstat_bytes_files(repo_root)
            actual_b = max(0, before_b - after_b)
            actual_c = max(0, before_c - after_c)
            if actual_b == 0 and actual_c == 0 and int(getattr(strategy, "expected_freed_size", 0) or 0) > 0:
                skipped += len(rev_items)
            else:
                freed_total += actual_b
                deleted_files += actual_c
        except Exception as exc:
            logger.warning("删除 HF Hub 旧模型缓存失败 (%s): %s", _repo_id, exc)
            skipped += len(rev_items)

    return (freed_total, deleted_files, skipped)
