"""Subtitle translator supporting local Hy-MT3 native protocol and OpenAI-compatible JSON batches."""

from __future__ import annotations

import concurrent.futures
import hashlib
import logging
import threading
import time
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit

from core.errors import AppError, JobCancelledError
from core.gpu import GpuCoordinator
from core.hub import check_gguf_ready
from core.paths import WorkspacePaths
from core.settings import ConfigSnapshot, is_default_japanese_source
from llm.cache import FilmTranslationCache, build_film_cache_key
from llm.local_server import LlamaServerManager
from llm.prompt import (
    LOCAL_BATCH_DELIMITER,
    LOCAL_SCENE_GAP_S,
    NO_KANA_PLAIN_GBNF,
    FormatRetryError,
    GlossaryEntry,
    SourceContext,
    build_batch_messages,
    build_local_delimiter_messages,
    build_local_single_messages,
    check_cue_issues,
    estimate_local_delimiter_budget,
    estimate_local_single_budget,
    is_source_echo,
    map_hymt_target_lang,
    parse_local_delimiter_reply,
    parse_local_single_reply,
    parse_translation_json,
    resolve_glossary_entries,
)
from subtitles.zh_style import is_chinese_target
from llm.transport import (
    ResponseTruncatedError,
    call_llamacpp_chat,
    call_openai_chat,
)

logger = logging.getLogger(__name__)


def _cache_model_identity(
    paths: WorkspacePaths,
    backend: str,
    snapshot: ConfigSnapshot,
    *,
    resolved_model_path: Path | None = None,
) -> str:
    if backend == "llamacpp":
        repo = str(snapshot.get("LOCAL_TRANSLATION_MODEL_REPO"))
        model_file = str(snapshot.get("LOCAL_TRANSLATION_MODEL_FILE"))
        explicit = snapshot.raw("LOCAL_TRANSLATION_GGUF_PATH").strip()
        target = resolved_model_path
        if target is None:
            ready, found = check_gguf_ready(paths, repo, (model_file,), (explicit,))
            if ready and found:
                target = found[0]
        if target is not None:
            try:
                resolved = target.resolve()
                st = resolved.stat()
                with resolved.open("rb") as fh:
                    head_sig = hashlib.sha256(fh.read(65536)).hexdigest()[:16]
                return f"local:{resolved}:{st.st_size}:{st.st_mtime_ns}:{head_sig}"
            except OSError:
                return f"local:{target}"
        return f"local:{explicit}" if explicit else f"{repo}/{model_file}"
    base_url = snapshot.raw("OPENAI_COMPATIBILITY_BASE_URL").strip()
    parsed = urlsplit(base_url)
    host = (parsed.hostname or "").lower()
    if parsed.port is not None:
        host = f"{host}:{parsed.port}"
    endpoint = f"{parsed.scheme.lower()}://{host}{parsed.path.rstrip('/')}" if host else ""
    model_name = str(snapshot.get("LLM_MODEL_NAME"))
    return f"{endpoint}|{model_name}" if endpoint else model_name


def plan_translation_batches(
    cues: list[dict[str, Any]],
    pending_ids: list[int],
    *,
    max_items: int,
    max_source_chars: int,
    max_gap_s: float | None = None,
) -> list[list[int]]:
    if not pending_ids:
        return []
    batches: list[list[int]] = []
    curr: list[int] = []
    curr_chars = 0

    for idx in pending_ids:
        ja_len = len(str(cues[idx].get("text", "")))
        must_keep_connected = (
            max_items > 1
            and bool(curr)
            and curr[-1] == idx - 1
            and bool(cues[idx].get("continues_from_previous"))
            and len(curr) < max_items + 4
        )
        scene_break = False
        if curr and not must_keep_connected and max_gap_s is not None and max_gap_s > 0:
            prev_cue = cues[curr[-1]]
            curr_cue = cues[idx]
            if "end" in prev_cue and "start" in curr_cue:
                try:
                    gap = float(curr_cue["start"]) - float(prev_cue["end"])
                    if gap > max_gap_s:
                        scene_break = True
                except (TypeError, ValueError):
                    pass
        if curr and not must_keep_connected and (
            scene_break or len(curr) >= max_items or (curr_chars + ja_len > max_source_chars)
        ):
            batches.append(curr)
            curr = []
            curr_chars = 0
        curr.append(idx)
        curr_chars += ja_len

    if curr:
        batches.append(curr)
    return batches


class _CompositeCancelEvent:
    """Signals cancellation when either the caller's `cancel_event` or a pool-local `abort_event` fires."""

    def __init__(self, primary: threading.Event | None, abort: threading.Event) -> None:
        self._primary = primary
        self._abort = abort

    def is_set(self) -> bool:
        return self._abort.is_set() or (self._primary is not None and self._primary.is_set())

    def wait(self, timeout: float | None = None) -> bool:
        if self.is_set():
            return True
        if self._primary is None:
            return self._abort.wait(timeout=timeout)
        deadline = None if timeout is None else (time.monotonic() + max(0.0, float(timeout)))
        while True:
            if self.is_set():
                return True
            if deadline is not None:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return False
                step = min(0.08, rem)
            else:
                step = 0.08
            self._abort.wait(timeout=step)


def _run_cancellable_pool(
    workers: int,
    items: list[Any],
    fn: Callable[[Any, Any], None],
    cancel_event: threading.Event | None,
) -> None:
    """Execute `fn(item, eff_cancel)` across a thread pool, immediately aborting peers on first fatal error."""
    if not items:
        return
    abort_ev = threading.Event()
    eff_cancel = _CompositeCancelEvent(cancel_event, abort_ev)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
        futures = [pool.submit(fn, item, eff_cancel) for item in items]
        for fut in concurrent.futures.as_completed(futures):
            try:
                fut.result()
            except BaseException:
                abort_ev.set()
                for other in futures:
                    other.cancel()
                raise


def _should_accept_repair(ja_src: str, prev: str, cand: str) -> bool:
    """Never overwrite an existing non-echo translation with a source echo."""
    return not (prev and not is_source_echo(ja_src, prev) and is_source_echo(ja_src, cand))


class SubtitleTranslator:
    """Translates planned subtitle cues via local `llama-server` or OpenAI-compatible `/chat/completions`."""

    def __init__(
        self,
        paths: WorkspacePaths,
        gpu: GpuCoordinator,
        local_server: LlamaServerManager | None = None,
    ) -> None:
        self.paths = paths
        self.gpu = gpu
        self.local_server = local_server or LlamaServerManager(paths, gpu)

    def translate_cues(
        self,
        cues: list[dict[str, Any]],
        snapshot: ConfigSnapshot,
        *,
        cancel_event: threading.Event | None = None,
        on_stage: Callable[[str, int, int], None] | None = None,
        on_status: Callable[[str], None] | None = None,
    ) -> list[str]:
        total = len(cues)
        if total == 0:
            return []

        backend = snapshot.translation_backend
        source_lang = snapshot.asr_source_lang
        target_lang = snapshot.target_lang
        style_raw = snapshot.translation_style
        term_male_raw = snapshot.term_male
        term_female_raw = snapshot.term_female
        glossary_raw = snapshot.glossary
        glossary_entries = resolve_glossary_entries(
            glossary_raw,
            target_lang=target_lang,
            term_male=term_male_raw,
            term_female=term_female_raw,
            source_lang=source_lang,
        )

        def _open_cache(mid: str) -> tuple[FilmTranslationCache, dict[int, str], list[int]]:
            fkey = build_film_cache_key(
                cues,
                backend=backend,
                model_id=mid,
                target_lang=target_lang,
                glossary=glossary_raw,
                style=style_raw,
                term_male=term_male_raw,
                term_female=term_female_raw,
                source_lang=source_lang,
            )
            store = FilmTranslationCache(self.paths.llm_cache_dir, fkey)
            cached = store.get_all()
            pending = [
                i
                for i in range(total)
                if check_cue_issues(
                    str(cues[i].get("text", "")),
                    cached.get(i),
                    target_lang=target_lang,
                    glossary_entries=glossary_entries,
                )
            ]
            return (store, cached, pending)

        model_id = _cache_model_identity(self.paths, backend, snapshot)
        cache, translations, pending_ids = _open_cache(model_id)
        if not pending_ids:
            if on_stage is not None:
                on_stage("translating", total, total)
            return [translations.get(i, "") for i in range(total)]

        if backend == "llamacpp":
            with self.gpu.lease(
                "llm",
                cancel_event=cancel_event,
                timeout_s=float(snapshot.get("LOCAL_BACKEND_WAIT_TIMEOUT_S", 600.0)),
            ):
                try:
                    endpoint = self.local_server.ensure_running(
                        snapshot,
                        cancel_event=cancel_event,
                        on_status=on_status,
                    )
                    actual_model_id = _cache_model_identity(
                        self.paths, backend, snapshot, resolved_model_path=endpoint.model_path
                    )
                    if actual_model_id != model_id:
                        cache, translations, pending_ids = _open_cache(actual_model_id)
                    if not pending_ids:
                        if on_stage is not None:
                            on_stage("translating", total, total)
                        return [translations.get(i, "") for i in range(total)]
                    self._execute_local_native_translation_and_repair(
                        cues=cues,
                        pending_ids=pending_ids,
                        translations=translations,
                        cache=cache,
                        snapshot=snapshot,
                        glossary_entries=glossary_entries,
                        local_base_url=endpoint.base_url,
                        workers=max(1, endpoint.plan.parallel),
                        batch_size=int(snapshot.get("LOCAL_TRANSLATION_BATCH_SIZE", 12)),
                        max_source_chars=int(snapshot.get("LOCAL_TRANSLATION_BATCH_MAX_SOURCE_CHARS", 1200)),
                        ctx_per_slot=endpoint.plan.ctx_per_slot,
                        cancel_event=cancel_event,
                        on_stage=on_stage,
                    )
                finally:
                    self.local_server.shutdown()
        else:
            source_ctx = SourceContext(cues)
            cfg_workers = int(snapshot.get("TRANSLATION_MAX_WORKERS", 4))
            self._execute_api_translation_and_repair(
                cues=cues,
                source_ctx=source_ctx,
                pending_ids=pending_ids,
                translations=translations,
                cache=cache,
                snapshot=snapshot,
                glossary_entries=glossary_entries,
                workers=max(1, min(64, cfg_workers)),
                batch_size=int(snapshot.get("TRANSLATION_BATCH_SIZE", 200)),
                max_source_chars=int(snapshot.get("TRANSLATION_BATCH_MAX_SOURCE_CHARS", 6000)),
                focus_radius=6,
                focus_context_chars=4000,
                cancel_event=cancel_event,
                on_stage=on_stage,
            )

        return [translations.get(i, "") for i in range(total)]

    @staticmethod
    def _collect_suspect_ids(
        cues: list[dict[str, Any]],
        translations: dict[int, str],
        *,
        target_lang: str,
        glossary_entries: list[GlossaryEntry],
    ) -> list[int]:
        return [
            i
            for i in range(len(cues))
            if check_cue_issues(
                str(cues[i].get("text", "")),
                translations.get(i),
                target_lang=target_lang,
                glossary_entries=glossary_entries,
            )
        ]

    @staticmethod
    def _verify_no_empty_translations(translations: dict[int, str], total: int) -> None:
        empty_remaining = [
            i for i in range(total) if not str(translations.get(i) or "").strip()
        ]
        if empty_remaining:
            raise AppError(
                "EMPTY_TRANSLATIONS",
                f"仍有 {len(empty_remaining)} 条字幕译文为空（首条 ID {empty_remaining[0]}），任务已失败退出。",
            )

    @staticmethod
    def _build_repair_hints(ja_source: bool, *, use_zh: bool) -> tuple[str, str]:
        if ja_source:
            stage1 = (
                "上一次译文存在假名残留、照抄日文原文或漏用术语表，请完整自然地译为目标语言。"
                if use_zh
                else "The previous translation retained kana, echoed Japanese, or missed glossary terms; translate completely and naturally."
            )
            stage2 = (
                "严禁输出任何日文平假名或片假名，必须完全翻译为目标语言。"
                if use_zh
                else "Never output any Japanese hiragana or katakana; translate completely into the target language."
            )
        else:
            stage1 = (
                "上一次译文存在照抄原文或漏用术语表，请完整自然地译为目标语言。"
                if use_zh
                else "The previous translation echoed the source text or missed glossary terms; translate completely and naturally."
            )
            stage2 = (
                "严禁照抄原文，必须完整自然地翻译为目标语言。"
                if use_zh
                else "Never echo the source text; translate completely into the target language."
            )
        return (stage1, stage2)

    @staticmethod
    def _commit_batch_result(
        *,
        state_lock: threading.Lock,
        translations: dict[int, str],
        cache: FilmTranslationCache,
        batch_ids: list[int],
        result: dict[int, str],
        progress_box: list[int],
        total: int,
        on_stage: Callable[[str, int, int], None] | None,
    ) -> None:
        cache.update_many(result)
        with state_lock:
            translations.update(result)
            progress_box[0] += len(batch_ids)
            current_done = min(total, progress_box[0])
            if on_stage is not None:
                on_stage("translating", current_done, total)

    def _execute_api_translation_and_repair(
        self,
        *,
        cues: list[dict[str, Any]],
        source_ctx: SourceContext,
        pending_ids: list[int],
        translations: dict[int, str],
        cache: FilmTranslationCache,
        snapshot: ConfigSnapshot,
        glossary_entries: list[GlossaryEntry],
        workers: int,
        batch_size: int,
        max_source_chars: int,
        focus_radius: int,
        focus_context_chars: int,
        cancel_event: threading.Event | None,
        on_stage: Callable[[str, int, int], None] | None,
    ) -> None:
        total = len(cues)
        source_lang = snapshot.asr_source_lang
        ja_source = is_default_japanese_source(source_lang)
        target_lang = snapshot.target_lang
        style_raw = snapshot.translation_style
        term_male_raw = snapshot.term_male
        term_female_raw = snapshot.term_female
        glossary_raw = snapshot.glossary
        full_prefix = None if len(cues) > 1800 else source_ctx.serialize_all()

        batches = plan_translation_batches(
            cues,
            pending_ids,
            max_items=batch_size,
            max_source_chars=max_source_chars,
        )
        state_lock = threading.Lock()
        done_box = [total - len(pending_ids)]
        prefix_disabled = False
        if on_stage is not None:
            on_stage("translating", done_box[0], total)

        def _translate_span(
            ids: list[int],
            *,
            repair_hint: str = "",
            radius: int = focus_radius,
            ctx_chars: int = focus_context_chars,
            eff_cancel: Any = None,
        ) -> dict[int, str]:
            """Iteratively translate `ids`, bisecting format/truncation failures on strict progress."""
            nonlocal prefix_disabled
            active_cancel = eff_cancel if eff_cancel is not None else cancel_event
            collected: dict[int, str] = {}
            stack: list[tuple[list[int], int, int, bool]] = [(list(ids), radius, ctx_chars, True)]
            while stack:
                span_ids, cur_radius, cur_ctx, allow_prefix = stack.pop()
                if active_cancel is not None and active_cancel.is_set():
                    raise JobCancelledError("任务已取消")

                last_err: Exception | None = None
                prev_truncated = False
                resolved = False
                for attempt in range(3):
                    if active_cancel is not None and active_cancel.is_set():
                        raise JobCancelledError("任务已取消")
                    is_single = len(span_ids) == 1
                    if is_single and attempt >= 2:
                        eff_radius = 0
                    elif is_single and attempt == 1 and prev_truncated:
                        eff_radius = min(cur_radius, 2)
                    else:
                        eff_radius = cur_radius
                    eff_ctx = (
                        0
                        if eff_radius == 0
                        else (min(cur_ctx, 800) if (is_single and prev_truncated) else cur_ctx)
                    )
                    with state_lock:
                        use_prefix = (
                            full_prefix is not None
                            and allow_prefix
                            and not prefix_disabled
                            and eff_radius > 0
                        )
                    messages = build_batch_messages(
                        source_ctx,
                        span_ids,
                        target_lang=target_lang,
                        glossary=glossary_raw,
                        style=style_raw,
                        term_male=term_male_raw,
                        term_female=term_female_raw,
                        source_lang=source_lang,
                        full_prefix_json=full_prefix if use_prefix else None,
                        focus_radius=eff_radius,
                        focus_context_chars=eff_ctx,
                        repair_hint=repair_hint,
                    )
                    try:
                        raw = call_openai_chat(
                            messages,
                            snapshot=snapshot,
                            cancel_event=active_cancel,
                        )
                        parsed = parse_translation_json(raw, span_ids)
                        missing = [i for i in span_ids if i not in parsed]
                        if not parsed:
                            raise FormatRetryError("本批译文全部为空")
                        collected.update(parsed)
                        if missing:
                            stack.append((missing, cur_radius, cur_ctx, allow_prefix))
                        resolved = True
                        break
                    except (JobCancelledError, AppError):
                        raise
                    except (ResponseTruncatedError, FormatRetryError) as exc:
                        last_err = exc
                        prev_truncated = isinstance(exc, ResponseTruncatedError)
                        is_ctx_overflow = bool(getattr(exc, "context_overflow", False))
                        if prev_truncated and use_prefix:
                            allow_prefix = False
                            if is_ctx_overflow:
                                with state_lock:
                                    prefix_disabled = True
                                # Retry the same span once without the oversized full prefix before bisecting.
                                if not is_single and attempt == 0:
                                    continue
                        if not is_single and (prev_truncated or attempt >= 1):
                            break

                if resolved:
                    continue
                if len(span_ids) > 1:
                    mid = len(span_ids) // 2
                    half_r = max(1, cur_radius // 2)
                    half_ctx = max(600, cur_ctx // 2)
                    next_allow_prefix = allow_prefix and not prev_truncated
                    stack.append((span_ids[mid:], half_r, half_ctx, next_allow_prefix))
                    stack.append((span_ids[:mid], half_r, half_ctx, next_allow_prefix))
                    continue
                raise AppError(
                    "TRANSLATION_FAILED",
                    f"第 {span_ids[0] + 1} 条字幕多次重试后仍无法得到合法译文：{last_err}",
                )
            return collected

        def _run_batch(batch_ids: list[int], eff_cancel: Any) -> None:
            result = _translate_span(batch_ids, eff_cancel=eff_cancel)
            self._commit_batch_result(
                state_lock=state_lock,
                translations=translations,
                cache=cache,
                batch_ids=batch_ids,
                result=result,
                progress_box=done_box,
                total=total,
                on_stage=on_stage,
            )

        _run_cancellable_pool(workers, batches, _run_batch, cancel_event)

        # --- Localized Repair Pass (Stage 1: contextual, Stage 2: strict no-kana prompt) ---
        suspect_ids = self._collect_suspect_ids(
            cues,
            translations,
            target_lang=target_lang,
            glossary_entries=glossary_entries,
        )
        if not suspect_ids:
            return

        if on_stage is not None:
            on_stage("repairing", 0, len(suspect_ids))

        repair_batches = plan_translation_batches(
            cues,
            suspect_ids,
            max_items=min(12, batch_size),
            max_source_chars=1200,
        )
        stage1_hint, stage2_hint = self._build_repair_hints(ja_source, use_zh=True)
        official_target, target_is_zh = map_hymt_target_lang(target_lang)
        allow_stage2 = target_is_zh or official_target == "English"
        repaired_done = 0
        for r_batch in repair_batches:
            if cancel_event is not None and cancel_event.is_set():
                raise JobCancelledError("任务已取消")
            try:
                stage1 = _translate_span(r_batch, repair_hint=stage1_hint)
                accepted: dict[int, str] = {}
                for idx, cand in stage1.items():
                    prev = translations.get(idx, "")
                    ja_src = str(cues[idx].get("text", ""))
                    if _should_accept_repair(ja_src, prev, cand):
                        accepted[idx] = cand
                if accepted:
                    translations.update(accepted)
                    cache.update_many(accepted)
            except JobCancelledError:
                raise
            except AppError as exc:
                if exc.code != "TRANSLATION_FAILED":
                    raise
                logger.warning("Repair stage 1 skipped batch %s: %s", r_batch[:3], exc)
            except Exception as exc:
                logger.warning("Repair stage 1 skipped batch %s: %s", r_batch[:3], exc)

            still_kana_or_echo = [
                idx
                for idx in r_batch
                if any(
                    k in ("kana", "echo", "empty")
                    for k in check_cue_issues(
                        str(cues[idx].get("text", "")),
                        translations.get(idx),
                        target_lang=target_lang,
                        glossary_entries=glossary_entries,
                    )
                )
            ]
            if still_kana_or_echo and allow_stage2:
                try:
                    stage2 = _translate_span(still_kana_or_echo, repair_hint=stage2_hint)
                    accepted2: dict[int, str] = {}
                    for idx, cand in stage2.items():
                        prev = translations.get(idx, "")
                        ja_src = str(cues[idx].get("text", ""))
                        if _should_accept_repair(ja_src, prev, cand):
                            accepted2[idx] = cand
                    if accepted2:
                        translations.update(accepted2)
                        cache.update_many(accepted2)
                except JobCancelledError:
                    raise
                except AppError as exc:
                    if exc.code != "TRANSLATION_FAILED":
                        raise
                    logger.warning("Repair stage 2 warning on %s: %s", still_kana_or_echo, exc)
                except Exception as exc:
                    logger.warning("Repair stage 2 warning on %s: %s", still_kana_or_echo, exc)

            repaired_done += len(r_batch)
            if on_stage is not None:
                on_stage("repairing", repaired_done, len(suspect_ids))

        self._verify_no_empty_translations(translations, total)

    def _execute_local_native_translation_and_repair(
        self,
        *,
        cues: list[dict[str, Any]],
        pending_ids: list[int],
        translations: dict[int, str],
        cache: FilmTranslationCache,
        snapshot: ConfigSnapshot,
        glossary_entries: list[GlossaryEntry],
        local_base_url: str,
        workers: int,
        batch_size: int,
        max_source_chars: int,
        ctx_per_slot: int,
        cancel_event: threading.Event | None,
        on_stage: Callable[[str, int, int], None] | None,
    ) -> None:
        total = len(cues)
        source_lang = snapshot.asr_source_lang
        ja_source = is_default_japanese_source(source_lang)
        target_lang = snapshot.target_lang
        style_raw = snapshot.translation_style
        official_lang, use_zh = map_hymt_target_lang(target_lang)
        target_supports_strict = use_zh or is_chinese_target(target_lang) or official_lang == "English"
        allow_no_kana_grammar = ja_source and target_supports_strict

        batches = plan_translation_batches(
            cues,
            pending_ids,
            max_items=max(1, batch_size),
            max_source_chars=max(200, max_source_chars),
            max_gap_s=LOCAL_SCENE_GAP_S,
        )
        state_lock = threading.Lock()
        done_box = [total - len(pending_ids)]
        if on_stage is not None:
            on_stage("translating", done_box[0], total)

        def _translate_single(
            cue_idx: int,
            *,
            forbid_kana: bool = False,
            repair_hint: str = "",
            eff_cancel: Any = None,
        ) -> str:
            active_cancel = eff_cancel if eff_cancel is not None else cancel_event
            ja = str(cues[cue_idx].get("text", "")).strip()
            base_budget = estimate_local_single_budget(ja)
            last_err: Exception | None = None
            prev_truncated = False

            for attempt in range(3):
                if active_cancel is not None and active_cancel.is_set():
                    raise JobCancelledError("任务已取消")
                include_ctx = attempt < 2
                radius = 3 if attempt == 0 else (1 if prev_truncated else 2)
                budget = base_budget
                local_temp, local_rep_pen = 0.7, 1.05
                if attempt >= 1:
                    if prev_truncated:
                        budget = int(base_budget * (1.5 if attempt == 1 else 2.0))
                    local_temp = 0.3 if attempt == 1 else 0.1
                    local_rep_pen = 1.12 if attempt == 1 else 1.20
                if ctx_per_slot > 0:
                    budget = min(budget, max(64, ctx_per_slot - 256))

                messages = build_local_single_messages(
                    cues,
                    cue_idx,
                    target_lang=target_lang,
                    glossary_entries=glossary_entries,
                    style=style_raw,
                    repair_hint=repair_hint,
                    include_context=include_ctx,
                    radius=radius,
                )
                try:
                    raw = call_llamacpp_chat(
                        local_base_url,
                        messages,
                        grammar=NO_KANA_PLAIN_GBNF if forbid_kana else "",
                        max_tokens=budget,
                        temperature=local_temp,
                        repeat_penalty=local_rep_pen,
                        cancel_event=active_cancel,
                        on_cancelled=self.local_server.mark_retiring_after_cancel,
                    )
                    return parse_local_single_reply(raw)
                except (JobCancelledError, AppError):
                    raise
                except (ResponseTruncatedError, FormatRetryError) as exc:
                    last_err = exc
                    prev_truncated = isinstance(exc, ResponseTruncatedError)

            raise AppError(
                "TRANSLATION_FAILED",
                f"第 {cue_idx + 1} 条字幕多次重试后仍无法得到合法译文：{last_err}",
            )

        def _translate_batch(batch_ids: list[int], *, eff_cancel: Any = None) -> dict[int, str]:
            active_cancel = eff_cancel if eff_cancel is not None else cancel_event
            if active_cancel is not None and active_cancel.is_set():
                raise JobCancelledError("任务已取消")
            can_use_delim = len(batch_ids) > 1 and not any(
                LOCAL_BATCH_DELIMITER in str(cues[i].get("text", "")) for i in batch_ids
            )
            if can_use_delim:
                messages = build_local_delimiter_messages(
                    cues,
                    batch_ids,
                    target_lang=target_lang,
                    glossary_entries=glossary_entries,
                    style=style_raw,
                )
                budget = estimate_local_delimiter_budget(cues, batch_ids)
                if ctx_per_slot > 0:
                    budget = min(budget, max(256, ctx_per_slot - 256))
                try:
                    raw = call_llamacpp_chat(
                        local_base_url,
                        messages,
                        max_tokens=budget,
                        temperature=0.7,
                        repeat_penalty=1.05,
                        cancel_event=active_cancel,
                        on_cancelled=self.local_server.mark_retiring_after_cancel,
                    )
                    return parse_local_delimiter_reply(raw, batch_ids)
                except (JobCancelledError, AppError):
                    raise
                except (ResponseTruncatedError, FormatRetryError) as exc:
                    logger.info(
                        "Local delimiter batch (%d cues) falling back to single-cue: %s",
                        len(batch_ids),
                        exc,
                    )

            return {idx: _translate_single(idx, eff_cancel=active_cancel) for idx in batch_ids}

        def _run_batch(batch_ids: list[int], eff_cancel: Any) -> None:
            result = _translate_batch(batch_ids, eff_cancel=eff_cancel)
            self._commit_batch_result(
                state_lock=state_lock,
                translations=translations,
                cache=cache,
                batch_ids=batch_ids,
                result=result,
                progress_box=done_box,
                total=total,
                on_stage=on_stage,
            )

        _run_cancellable_pool(workers, batches, _run_batch, cancel_event)

        # --- Localized Repair Pass (Stage 1: contextual 1-cue, Stage 2: no-kana plain GBNF / strict echo) ---
        suspect_ids = self._collect_suspect_ids(
            cues,
            translations,
            target_lang=target_lang,
            glossary_entries=glossary_entries,
        )
        if not suspect_ids:
            return

        if on_stage is not None:
            on_stage("repairing", 0, len(suspect_ids))

        repaired_done = 0
        stage1_hint, stage2_hint = self._build_repair_hints(ja_source, use_zh=use_zh)
        repaired_cache_updates: dict[int, str] = {}

        def _repair_one(idx: int, eff_cancel: Any) -> None:
            nonlocal repaired_done
            if eff_cancel.is_set():
                raise JobCancelledError("任务已取消")
            ja_src = str(cues[idx].get("text", ""))
            try:
                cand = _translate_single(idx, forbid_kana=False, repair_hint=stage1_hint, eff_cancel=eff_cancel)
                with state_lock:
                    prev = translations.get(idx, "")
                    if _should_accept_repair(ja_src, prev, cand):
                        translations[idx] = cand
                        repaired_cache_updates[idx] = cand
            except JobCancelledError:
                raise
            except AppError as exc:
                if exc.code != "TRANSLATION_FAILED":
                    raise
                logger.warning("Local repair stage 1 skipped cue %d: %s", idx, exc)
            except Exception as exc:
                logger.warning("Local repair stage 1 skipped cue %d: %s", idx, exc)

            with state_lock:
                cur_tr = translations.get(idx)
            still_bad = any(
                k in ("kana", "echo", "empty")
                for k in check_cue_issues(
                    ja_src,
                    cur_tr,
                    target_lang=target_lang,
                    glossary_entries=glossary_entries,
                )
            )
            if still_bad and target_supports_strict:
                try:
                    cand2 = _translate_single(
                        idx,
                        forbid_kana=allow_no_kana_grammar,
                        repair_hint=stage2_hint,
                        eff_cancel=eff_cancel,
                    )
                    with state_lock:
                        prev2 = translations.get(idx, "")
                        if _should_accept_repair(ja_src, prev2, cand2):
                            translations[idx] = cand2
                            repaired_cache_updates[idx] = cand2
                except JobCancelledError:
                    raise
                except AppError as exc:
                    if exc.code != "TRANSLATION_FAILED":
                        raise
                    logger.warning("Local repair stage 2 warning on cue %d: %s", idx, exc)
                except Exception as exc:
                    logger.warning("Local repair stage 2 warning on cue %d: %s", idx, exc)

            with state_lock:
                repaired_done += 1
                if on_stage is not None:
                    on_stage("repairing", repaired_done, len(suspect_ids))

        try:
            _run_cancellable_pool(workers, suspect_ids, _repair_one, cancel_event)
        finally:
            if repaired_cache_updates:
                cache.update_many(repaired_cache_updates)

        self._verify_no_empty_translations(translations, total)
