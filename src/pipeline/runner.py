"""Unified subtitle pipeline runner shared identically by Web console and CLI."""

from __future__ import annotations

import logging
import shutil
import threading
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from asr.chunking import (
    analyze_wav_energy,
    plan_chunk_cuts_detailed,
    plan_wav_chunk_specs,
)
from asr.worker import AsrWorkerManager
from core.errors import AppError, JobCancelledError, classify_job_error
from core.events import (
    STAGE_LABELS,
    AppEvent,
    EventBus,
    StageId,
    compute_overall_percent,
)
from core.gpu import GpuCoordinator, GpuTarget, SlotFileLockGuard
from core.media import (
    compute_media_fingerprint,
    extract_audio_16k_wav,
    get_wav_duration,
    probe_media_info,
)
from core.paths import WorkspacePaths
from core.settings import ConfigSnapshot, SettingsManager, is_default_japanese_source
from core.store import JobStore
from llm.local_server import LlamaServerManager
from llm.translator import SubtitleTranslator
from pipeline.audio import prepare_job_audio
from pipeline.prefetch import AudioScheduler
from core.archive import extract_source_cues_from_archive, verify_generation_dir
from pipeline.publisher import (
    export_verified_generation,
    publish_job_outputs,
    reexport_from_generation,
)
from subtitles.options import SubtitleOptions
from subtitles.planner import plan_source_cues
from subtitles.srt import load_srt_file

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class JobRunResult:
    job_id: str
    run_id: str
    status: str  # done | export_failed | failed | cancelled | paused
    srt_path: str
    cue_count: int
    duration_s: float
    error_code: str = ""
    error_message: str = ""


def _create_job_logger(log_path: Path, logger_name: str) -> tuple[logging.Logger, logging.FileHandler]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    job_logger = logging.getLogger(logger_name)
    job_logger.setLevel(logging.INFO)
    job_logger.propagate = False
    for existing in list(job_logger.handlers):
        job_logger.removeHandler(existing)
        existing.close()
    handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    )
    job_logger.addHandler(handler)
    return (job_logger, handler)


class PipelineRunner:
    """Executes end-to-end subtitle generation for a single `JobStore` record."""

    def __init__(
        self,
        paths: WorkspacePaths,
        settings: SettingsManager,
        store: JobStore,
        gpu: GpuCoordinator | None = None,
        event_bus: EventBus | None = None,
        prefetch_manager: AudioScheduler | None = None,
        *,
        gpu_index: int = 0,
        gpu_target: GpuTarget | None = None,
        gpu_label: str = "",
        slot_lock: SlotFileLockGuard | None = None,
        has_peers_fn: Any | None = None,
    ) -> None:
        self.paths = paths
        self.settings = settings
        self.store = store
        self.gpu = gpu or GpuCoordinator()
        self.gpu_target = gpu_target
        self.gpu_index = (
            max(0, int(gpu_target.probe_index)) if gpu_target is not None else max(0, int(gpu_index))
        )
        self.gpu_label = str(gpu_label or "").strip()
        self.slot_lock = slot_lock
        self.event_bus = event_bus or EventBus()
        self.prefetch_manager = prefetch_manager
        self.asr_worker = AsrWorkerManager(
            self.paths,
            self.gpu,
            gpu_index=self.gpu_index,
            gpu_target=self.gpu_target,
            slot_lock=self.slot_lock,
            has_peers_fn=has_peers_fn,
        )
        self.llama_server = LlamaServerManager(
            self.paths,
            self.gpu,
            gpu_index=self.gpu_index,
            gpu_target=self.gpu_target,
        )
        self.translator = SubtitleTranslator(
            self.paths, self.gpu, local_server=self.llama_server
        )

    def shutdown(self) -> None:
        try:
            try:
                self.asr_worker.shutdown()
            except Exception:
                logger.exception("ASR worker shutdown failed")
            try:
                self.llama_server.shutdown()
            except Exception:
                logger.exception("Local llama-server shutdown failed")
        finally:
            if self.slot_lock is not None:
                self.slot_lock.force_release()

    def _finish_job(
        self,
        job_id: str,
        run_id: str,
        *,
        status: str,
        srt_path: str,
        cue_count: int = 0,
        duration_s: float = 0.0,
        store_duration_s: float | None = None,
        generation_dir: str = "",
        output_srt_path: str = "",
        error_code: str = "",
        error_message: str = "",
    ) -> tuple[dict[str, Any] | None, JobRunResult]:
        rec = self.store.finish_run(
            job_id,
            run_id,
            status=status,
            subtitle_cue_count=cue_count,
            duration_s=duration_s if store_duration_s is None and status != "paused" else store_duration_s,
            generation_dir=generation_dir,
            output_srt_path=output_srt_path,
            error_code=error_code,
            error_message=error_message,
        )
        final_status = str(rec["status"]) if rec is not None else status
        final_code = "" if final_status == "paused" else error_code
        final_msg = "" if final_status == "paused" else error_message
        self._emit_terminal(rec)
        return (
            rec,
            JobRunResult(
                job_id=job_id,
                run_id=run_id,
                status=final_status,
                srt_path=srt_path,
                cue_count=cue_count,
                duration_s=duration_s,
                error_code=final_code,
                error_message=final_msg,
            ),
        )

    def _try_recover_existing_generation(
        self,
        job: dict[str, Any],
        *,
        job_id: str,
        run_id: str,
        target_srt_path: Path,
        mode: str,
        on_exists: str,
        snapshot: ConfigSnapshot,
        job_tmp_dir: Path,
        started_t: float,
        protected_norms: set[str],
        cancel_event: threading.Event | None,
        report_stage: Any,
        log_fn: Any,
    ) -> JobRunResult | None:
        existing_gen_str = str(job.get("generation_dir") or "").strip()
        if not existing_gen_str:
            return None
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("任务已取消")
        existing_gen = Path(existing_gen_str)
        verified_manifest = verify_generation_dir(existing_gen)
        if verified_manifest is None:
            return None

        report_stage(StageId.EXPORTING.value, 0, 1)
        try:
            bilingual_name = str(verified_manifest.get("bilingual_filename") or "")
            if bilingual_name and (existing_gen / bilingual_name).is_file():
                exported_path, cue_count = reexport_from_generation(
                    existing_gen,
                    mode=str(verified_manifest.get("mode") or mode),
                    target_srt_path=target_srt_path,
                    target_lang=str(verified_manifest.get("target_lang") or snapshot.target_lang),
                    on_exists=on_exists,
                    protected_norms=protected_norms,
                    reserved_output_norms=self.store.active_output_srt_norms(exclude_job_id=job_id),
                    options=SubtitleOptions.from_snapshot(snapshot),
                    forbidden_dir=self.paths.outputs_dir,
                )
            else:
                exported_path, cue_count = export_verified_generation(
                    existing_gen,
                    target_srt_path,
                    on_exists=on_exists,
                    protected_norms=protected_norms,
                    reserved_output_norms=self.store.active_output_srt_norms(exclude_job_id=job_id),
                    forbidden_dir=self.paths.outputs_dir,
                )
        except AppError as exc:
            if exc.code not in ("TARGET_EXISTS", "EXPORT_FAILED"):
                raise
            elapsed = round(time.perf_counter() - started_t, 2)
            saved_cues = int(verified_manifest.get("cue_count") or 0)
            log_fn(exc.user_message, level="warn")
            _, res = self._finish_job(
                job_id,
                run_id,
                status="export_failed",
                srt_path=str(target_srt_path),
                cue_count=saved_cues,
                duration_s=elapsed,
                generation_dir=str(existing_gen),
                error_code=exc.code,
                error_message=exc.user_message,
            )
            return res

        shutil.rmtree(job_tmp_dir, ignore_errors=True)
        elapsed = round(time.perf_counter() - started_t, 2)
        log_fn(f"已从归档产物直接恢复导出 -> {exported_path.name}（共 {cue_count} 条字幕，耗时 {elapsed:.1f}s）")
        _, res = self._finish_job(
            job_id,
            run_id,
            status="done",
            srt_path=str(exported_path),
            cue_count=cue_count,
            duration_s=elapsed,
            generation_dir=str(existing_gen),
            output_srt_path=str(exported_path)
            if str(exported_path).lower() != str(target_srt_path).lower()
            else "",
        )
        return res

    def execute_job(
        self,
        job_id: str,
        *,
        cancel_event: threading.Event | None = None,
        claimed_job: dict[str, Any] | None = None,
        is_pause_requested: Any | None = None,
        snapshot_overrides: dict[str, Any] | None = None,
        prefetch_key: str | None = None,
    ) -> JobRunResult | None:
        job = claimed_job if claimed_job is not None else self.store.start_run(job_id)
        if job is None:
            return None
        self._emit_terminal(job)

        run_id = str(job["run_id"])
        video_path = Path(job["video_path"])
        target_srt_path = Path(job["output_path"])
        mode = str(job["mode"])
        job_kind = str(job.get("job_kind") or "video")
        source_gen_str = str(job.get("source_generation_dir") or "").strip()
        on_exists = str(job.get("on_exists") or "overwrite")
        skip_translation = mode == "ja_only"
        skip_asr = job_kind in ("retranslate", "srt")
        started_t = time.perf_counter()

        def _protected_input_norms() -> set[str]:
            protected = self.store.active_input_srt_norms()
            if job_kind == "srt" or video_path.suffix.lower() == ".srt":
                protected.add(str(video_path.expanduser().resolve()).lower())
            return protected

        merged_overrides: dict[str, Any] = dict(snapshot_overrides or {})
        merged_overrides.update(
            TRANSLATION_BACKEND=job["backend"],
            TARGET_LANG=job["target_lang"],
            TRANSLATION_MAX_WORKERS=job["max_workers"],
        )
        snapshot: ConfigSnapshot = self.settings.current().with_overrides(**merged_overrides)

        run_log_enabled = bool(snapshot.get("RUN_LOG_ENABLED", True))
        run_log_path = (
            self.paths.job_logs_dir / job_id / f"{video_path.stem}.run.log"
            if run_log_enabled
            else None
        )
        job_logger: logging.Logger | None = None
        log_handler: logging.FileHandler | None = None

        def _log(msg: str, *, level: str = "info") -> None:
            if job_logger is not None:
                getattr(job_logger, "warning" if level == "warn" else ("error" if level == "stage-error" else "info"))(msg)
            self.event_bus.publish(
                AppEvent(
                    kind="log",
                    job_id=job_id,
                    run_id=run_id,
                    message=f"[{video_path.name}] {msg}",
                    level=level,
                )
            )

        def _report_stage(stage: str, done: int = 0, total: int = 0) -> None:
            base_label = STAGE_LABELS.get(stage, stage)
            if stage == StageId.EXTRACTING_AUDIO.value and total == 100:
                label = f"{base_label} {min(100, max(0, done))}%" if done > 0 else base_label
            else:
                label = f"{base_label} {done}/{total}" if total > 0 else base_label
            pct = compute_overall_percent(
                stage,
                done,
                total,
                skip_translation=skip_translation,
                skip_asr=skip_asr,
            )
            rev = self.store.update_progress(
                job_id,
                run_id,
                stage=stage,
                stage_label=label,
                percent=pct,
                done_units=done,
                total_units=total,
            )
            if rev is not None:
                self.event_bus.publish(
                    AppEvent(
                        kind="job",
                        job_id=job_id,
                        run_id=run_id,
                        stage=stage,
                        label=label,
                        done=done,
                        total=total,
                        percent=pct,
                        revision=rev,
                        epoch=self.store.epoch,
                    )
                )

        job_tmp_dir = self.paths.jobs_tmp_dir / job_id
        audio_tmp_dir = job_tmp_dir / "audio"

        try:
            if run_log_path is not None:
                job_logger, log_handler = _create_job_logger(
                    run_log_path, f"jav_sub.job.{job_id}.{run_id}"
                )
            # Fast-path export recovery if a verified generation already exists for this job.
            recovered = self._try_recover_existing_generation(
                job,
                job_id=job_id,
                run_id=run_id,
                target_srt_path=target_srt_path,
                mode=mode,
                on_exists=on_exists,
                snapshot=snapshot,
                job_tmp_dir=job_tmp_dir,
                started_t=started_t,
                protected_norms=_protected_input_norms(),
                cancel_event=cancel_event,
                report_stage=_report_stage,
                log_fn=_log,
            )
            if recovered is not None:
                return recovered

            publish_meta: dict[str, Any] = {
                "job_kind": job_kind,
                "backend": "none" if skip_translation else snapshot.translation_backend,
            }
            if skip_translation:
                model_note = ""
            elif snapshot.translation_backend == "openai":
                model_note = f"，模型={snapshot.raw('LLM_MODEL_NAME').strip() or '未设置'}"
            else:
                model_note = f"，模型={snapshot.get('LOCAL_TRANSLATION_MODEL_FILE')}"

            gpu_note = f"，设备={self.gpu_label}" if self.gpu_label else ""
            if job_kind == "retranslate":
                if skip_translation:
                    raise AppError("INVALID_MODE", "重新翻译仅支持译文或双语模式。")
                if not source_gen_str:
                    raise AppError("CORRUPT_GENERATION", "缺少源任务归档路径，无法重新翻译。")
                _log(f"开始重新翻译任务（模式={mode}，后端={snapshot.translation_backend}{model_note}{gpu_note}，跳过语音识别）")
                _report_stage(StageId.PROBING.value, 0, 1)
                cues, orig_meta = extract_source_cues_from_archive(Path(source_gen_str))
                if orig_meta.get("video_duration_s") is not None:
                    publish_meta["video_duration_s"] = orig_meta["video_duration_s"]
                if isinstance(orig_meta.get("asr_degraded_ranges"), list) and orig_meta["asr_degraded_ranges"]:
                    publish_meta["asr_degraded_ranges"] = orig_meta["asr_degraded_ranges"]
                orig_source_lang = str(orig_meta.get("source_lang") or "").strip()
                explicit_source_override = bool(
                    snapshot_overrides and "ASR_SOURCE_LANG" in snapshot_overrides
                )
                if not explicit_source_override:
                    snapshot = snapshot.with_overrides(ASR_SOURCE_LANG=orig_source_lang)
                publish_meta["source_generation_dir"] = source_gen_str
                _log(f"已从历史归档读取 {len(cues)} 条原文，准备按当前设置重新翻译")
            elif job_kind == "srt":
                if skip_translation:
                    raise AppError("INVALID_MODE", "导入已有 SRT 仅支持翻译输出（译文或双语模式）。")
                if not video_path.is_file():
                    raise AppError("SRT_NOT_FOUND", f"找不到源字幕文件：{video_path}")
                _log(f"开始 SRT 翻译任务（模式={mode}，后端={snapshot.translation_backend}{model_note}{gpu_note}）")
                _report_stage(StageId.PROBING.value, 0, 1)
                cues = load_srt_file(video_path)
                publish_meta["source_srt"] = video_path.name
                _log(f"已解析 SRT 文件，共 {len(cues)} 条字幕，跳过语音识别直接翻译")
            else:
                if not video_path.is_file():
                    raise AppError("VIDEO_NOT_FOUND", f"找不到源媒体文件：{video_path}")

                _log(f"开始任务（模式={mode}，后端={'跳过翻译' if skip_translation else snapshot.translation_backend}{model_note}{gpu_note}）")
                _report_stage(StageId.PROBING.value, 0, 1)

                def _on_extract_progress(frac: float) -> None:
                    pct_units = max(0, min(100, int(round(frac * 100.0))))
                    _report_stage(StageId.EXTRACTING_AUDIO.value, pct_units, 100)

                def _on_before_extract(_info: Any, _wav: Path, _est: int | None) -> None:
                    _report_stage(StageId.EXTRACTING_AUDIO.value, 0, 100)

                if self.prefetch_manager is not None:
                    prepared = self.prefetch_manager.acquire_audio(
                        prefetch_key or job_id,
                        video_path,
                        audio_tmp_dir,
                        snapshot,
                        cancel_event=cancel_event,
                        on_progress=_on_extract_progress,
                        on_status=_log,
                        on_warning=lambda msg: _log(msg, level="warn"),
                        before_extract=_on_before_extract,
                        on_wait_prefetch=lambda: _report_stage(StageId.EXTRACTING_AUDIO.value, 0, 100),
                        probe_fn=probe_media_info,
                        extract_fn=extract_audio_16k_wav,
                        fingerprint_fn=compute_media_fingerprint,
                        wav_duration_fn=get_wav_duration,
                    )
                else:
                    prepared = prepare_job_audio(
                        video_path,
                        audio_tmp_dir,
                        snapshot,
                        paths=self.paths,
                        cancel_event=cancel_event,
                        on_progress=_on_extract_progress,
                        on_status=_log,
                        on_warning=lambda msg: _log(msg, level="warn"),
                        before_extract=_on_before_extract,
                        probe_fn=probe_media_info,
                        extract_fn=extract_audio_16k_wav,
                        fingerprint_fn=compute_media_fingerprint,
                        wav_duration_fn=get_wav_duration,
                    )
                if prepared.selected_ordinal is not None:
                    publish_meta["audio_stream_ordinal"] = prepared.selected_ordinal
                wav_path = prepared.wav_path
                wav_dur = prepared.wav_dur
                publish_meta["video_duration_s"] = round(wav_dur, 2)

                _report_stage(StageId.CHUNKING.value, 0, 1)
                max_chunk_s = float(snapshot.get("ASR_CHUNK_MAX_S", 180.0))
                min_chunk_s = float(snapshot.get("ASR_CHUNK_MIN_S", 30.0))
                min_pause_s = float(snapshot.get("ASR_CHUNK_MIN_PAUSE_S", 0.6))
                if wav_dur <= max_chunk_s:
                    spans = [(0.0, wav_dur)]
                    cut_kinds = ["end"]
                else:
                    energy = analyze_wav_energy(wav_path, min_pause_s=min_pause_s)
                    planned_spans = plan_chunk_cuts_detailed(
                        energy.pause_runs,
                        energy.duration_s or wav_dur,
                        max_s=max_chunk_s,
                        min_s=min_chunk_s,
                        rms=energy.rms,
                        frame_s=energy.frame_s,
                    )
                    spans = [(p.start_s, p.end_s) for p in planned_spans]
                    cut_kinds = [p.cut_kind for p in planned_spans]

                chunk_specs = plan_wav_chunk_specs(
                    wav_path,
                    spans,
                    cut_kinds=cut_kinds,
                    cancel_event=cancel_event,
                )
                _log(f"音频时长 {wav_dur:.1f}s，规划为 {len(chunk_specs)} 个识别分块（按帧直接读取）")

                asr_degraded_ranges: list[dict[str, Any]] = []
                raw_segments = self.asr_worker.transcribe_chunks(
                    chunk_specs,
                    snapshot,
                    cancel_event=cancel_event,
                    on_stage=_report_stage,
                    on_status=_log,
                    on_warning=lambda msg: _log(msg, level="warn"),
                    out_degraded_ranges=asr_degraded_ranges,
                )
                if asr_degraded_ranges:
                    publish_meta["asr_degraded_ranges"] = asr_degraded_ranges

                _report_stage(StageId.PLANNING_CUES.value, 0, 1)
                filter_vocalisations = snapshot.filter_vocalisations
                raw_max_src_chars = int(snapshot.get("SUBTITLE_MAX_SOURCE_CHARS", 32))
                eff_max_src_chars = (
                    raw_max_src_chars
                    if is_default_japanese_source(snapshot.asr_source_lang) or raw_max_src_chars != 32
                    else 72
                )
                cues = plan_source_cues(
                    raw_segments,
                    max_source_chars=eff_max_src_chars,
                    max_display_s=float(snapshot.get("SUBTITLE_MAX_DISPLAY_DURATION_S", 7.0)),
                    min_duration_s=float(snapshot.get("SUBTITLE_MIN_DURATION_S", 0.6)),
                    linger_s=float(snapshot.get("SUBTITLE_LINGER_S", 0.35)),
                    filter_vocalisations=filter_vocalisations,
                )
                filter_note = "（已开启纯喘息/语气词过滤）" if filter_vocalisations else ""
                _log(f"原文断句完成：共规划 {len(cues)} 条字幕单元{filter_note}")

            translations: list[str] | None = None
            if not skip_translation and cues:
                translations = self.translator.translate_cues(
                    cues,
                    snapshot,
                    cancel_event=cancel_event,
                    on_stage=_report_stage,
                    on_status=_log,
                )

            if cancel_event is not None and cancel_event.is_set():
                raise JobCancelledError("任务已取消")

            _report_stage(StageId.EXPORTING.value, 0, 1)
            if log_handler is not None:
                log_handler.flush()

            publish_meta["source_lang"] = snapshot.asr_source_lang or "ja"

            def _log_empty_before_archive(src_count: int) -> None:
                if src_count > 0:
                    _log(f"当前模式下无可导出字幕（归档保留 {src_count} 条原文），将跳过生成外部字幕文件")
                else:
                    _log("未检测到有效对白（共 0 条字幕），将跳过生成外部字幕文件")
                if log_handler is not None:
                    log_handler.flush()

            published = publish_job_outputs(
                self.paths,
                job_id=job_id,
                run_id=run_id,
                video_path=video_path,
                target_srt_path=target_srt_path,
                mode=mode,
                target_lang=snapshot.target_lang,
                cues=cues,
                translations=translations,
                run_log_path=run_log_path,
                metadata=publish_meta,
                on_exists=on_exists,
                protected_norms=_protected_input_norms(),
                reserved_output_norms=self.store.active_output_srt_norms(exclude_job_id=job_id),
                options=SubtitleOptions.from_snapshot(snapshot),
                source_lang=snapshot.asr_source_lang,
                on_empty_export_log=_log_empty_before_archive,
            )

            elapsed = round(time.perf_counter() - started_t, 2)
            if published.export_error:
                err_code = published.export_error_code or "EXPORT_FAILED"
                _log(published.export_error, level="warn")
                _, res = self._finish_job(
                    job_id,
                    run_id,
                    status="export_failed",
                    srt_path=str(published.exported_srt_path),
                    cue_count=published.cue_count,
                    duration_s=elapsed,
                    generation_dir=str(published.generation_dir),
                    error_code=err_code,
                    error_message=published.export_error,
                )
                return res

            shutil.rmtree(job_tmp_dir, ignore_errors=True)
            if published.skipped_empty_export:
                if published.source_cue_count > 0:
                    _log(
                        f"任务完成：当前模式无可导出字幕（归档保留 {published.source_cue_count} 条原文），"
                        f"未生成字幕文件（耗时 {elapsed:.1f}s）"
                    )
                else:
                    _log(f"任务完成：未检测到有效对白（共 0 条字幕），未生成字幕文件（耗时 {elapsed:.1f}s）")
                _, res = self._finish_job(
                    job_id,
                    run_id,
                    status="done",
                    srt_path="",
                    cue_count=0,
                    duration_s=elapsed,
                    generation_dir=str(published.generation_dir),
                )
                return res

            final_srt = published.exported_srt_path
            degraded_meta = publish_meta.get("asr_degraded_ranges")
            degraded_note = ""
            if isinstance(degraded_meta, list) and degraded_meta:
                deg_total_s = sum(
                    max(0.0, float(r.get("end", 0.0)) - float(r.get("start", 0.0)))
                    for r in degraded_meta
                    if isinstance(r, dict)
                )
                degraded_note = f"；含 {len(degraded_meta)} 处未完全恢复识别区间（共 {deg_total_s:.1f}s，详见日志告警）"
            _log(f"任务完成：共导出 {published.cue_count} 条字幕 -> {final_srt.name}（耗时 {elapsed:.1f}s{degraded_note}）")
            _, res = self._finish_job(
                job_id,
                run_id,
                status="done",
                srt_path=str(final_srt),
                cue_count=published.cue_count,
                duration_s=elapsed,
                generation_dir=str(published.generation_dir),
                output_srt_path=str(final_srt) if str(final_srt).lower() != str(target_srt_path).lower() else "",
            )
            return res

        except JobCancelledError:
            elapsed = round(time.perf_counter() - started_t, 2)
            pause_intent = bool(is_pause_requested is not None and is_pause_requested())
            _, res = self._finish_job(
                job_id,
                run_id,
                status="paused" if pause_intent else "cancelled",
                srt_path=str(target_srt_path),
                duration_s=elapsed,
                store_duration_s=None if pause_intent else elapsed,
                error_code="" if pause_intent else "CANCELLED",
                error_message="" if pause_intent else "任务已取消",
            )
            if res.status == "paused":
                _log("任务已暂停，恢复后将自动复用已完成缓存", level="warn")
            else:
                _log("任务已取消", level="warn")
            return res
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as exc:
            # Preserve `tmp/jobs/<id>/audio/` so failed runs can retry without re-extracting audio.
            code, user_msg = classify_job_error(exc)
            elapsed = round(time.perf_counter() - started_t, 2)
            if not isinstance(exc, AppError):
                tb_text = traceback.format_exc().rstrip()
                if job_logger is not None:
                    job_logger.error("Unexpected pipeline exception [%s]:\n%s", code, tb_text)
                logger.exception("Unexpected pipeline exception for job %s [%s]", job_id, code)
            _log(f"任务失败 [{code}]：{user_msg}", level="stage-error")
            _, res = self._finish_job(
                job_id,
                run_id,
                status="failed",
                srt_path=str(target_srt_path),
                duration_s=elapsed,
                error_code=code,
                error_message=user_msg,
            )
            return res
        finally:
            if log_handler is not None and job_logger is not None:
                job_logger.removeHandler(log_handler)
                log_handler.close()
                logging.Logger.manager.loggerDict.pop(job_logger.name, None)

    def _emit_terminal(self, record: dict[str, Any] | None) -> None:
        if record is None:
            return
        self.event_bus.publish(
            AppEvent(
                kind="job",
                job_id=str(record["job_id"]),
                run_id=str(record["run_id"]),
                stage=str(record["stage"]),
                label=str(record["stage_label"]),
                percent=float(record["progress"]),
                revision=int(record["revision"]),
                epoch=self.store.epoch,
                extra={"job": record},
            )
        )
