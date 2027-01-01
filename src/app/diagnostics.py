"""Unified environment, GPU, and model readiness diagnostics shared by Web and CLI."""

from __future__ import annotations

from typing import Any

from core.gpu import (
    RECOMMENDED_LOCAL_LLM_VRAM_MB,
    build_gpu_inventory,
    format_local_llm_vram_advisory,
    resolve_gpu_backend_preference,
    resolve_gpu_worker_limit,
    resolve_min_physical_vram_mb,
    resolve_recommended_vram_mb,
)
from core.hub import check_gguf_ready
from core.llama_runtime import (
    PINNED_LLAMACPP_ABI_TAG,
    check_llama_runtime_ready,
    runtime_spec_for_backend,
    select_runtime_spec,
)
from core.media import find_media_tool
from core.model_updater import inspect_local_asr_pair, is_custom_asr_model
from core.paths import WorkspacePaths, read_app_version
from core.settings import ConfigSnapshot, SettingsManager


def _serialize_gpu_device(device: Any, *, include_driver: bool = False) -> dict[str, Any]:
    item: dict[str, Any] = {
        "index": device.index,
        "name": device.name,
        "total_mb": device.total_mb,
        "free_mb": device.free_mb,
        "backend": device.backend,
        "vendor": device.vendor,
    }
    if include_driver:
        item["driver_version"] = device.driver_version
    return item


def _probe_runtime_and_models(
    ws: WorkspacePaths,
    snap: ConfigSnapshot,
    *,
    probe_hardware: bool = True,
    inspect_asr_pair: bool = True,
) -> tuple[Any, list[Any], str, bool, str, Any, bool, list[Any]]:
    spec, gpus = select_runtime_spec(snap, ws, probe_hardware=probe_hardware)
    active_backend = gpus[0].backend if gpus else spec.backend
    runtime_ok, runtime_reason = check_llama_runtime_ready(ws, snap, backend=active_backend)
    asr_pair = (
        inspect_local_asr_pair(ws, snap, allow_compute_hash=False)
        if inspect_asr_pair
        else None
    )
    llm_ready, llm_paths = check_gguf_ready(
        ws,
        str(snap.get("LOCAL_TRANSLATION_MODEL_REPO")),
        (str(snap.get("LOCAL_TRANSLATION_MODEL_FILE")),),
        (snap.raw("LOCAL_TRANSLATION_GGUF_PATH"),),
    )
    return (
        spec,
        gpus,
        active_backend,
        runtime_ok,
        runtime_reason or "",
        asr_pair,
        llm_ready,
        llm_paths,
    )


def build_doctor_report(paths: WorkspacePaths, settings: SettingsManager) -> dict[str, Any]:
    snap = settings.current()
    ffmpeg_ok = False
    ffmpeg_path = ""
    ffprobe_ok = False
    try:
        ffmpeg_path = str(find_media_tool("ffmpeg", paths))
        ffmpeg_ok = True
    except Exception:
        pass
    try:
        find_media_tool("ffprobe", paths)
        ffprobe_ok = True
    except Exception:
        pass

    spec, gpus, _backend, runtime_ok, runtime_reason, asr_pair, llm_ready, _llm_paths = (
        _probe_runtime_and_models(paths, snap, probe_hardware=True)
    )
    asr_ready = asr_pair is not None

    min_asr = resolve_min_physical_vram_mb(snap)
    min_vram = resolve_recommended_vram_mb(snap)
    inventory = build_gpu_inventory(snap, min_physical_vram_mb=min_asr, gpus=gpus)
    gpu_warning = ""
    if not inventory.detected:
        gpu_ok = False
    elif inventory.primary is None:
        gpu_ok = False
        gpu_warning = inventory.ineligible_reason
    else:
        gpu_ok = True
        if snap.translation_backend == "llamacpp" and inventory.primary.total_mb < RECOMMENDED_LOCAL_LLM_VRAM_MB:
            gpu_warning = format_local_llm_vram_advisory(inventory.primary.name, inventory.primary.total_mb)
    active_backend = inventory.backend or spec.backend
    eligible_gpu_count = len(inventory.eligible)
    parallel_gpu_workers = resolve_gpu_worker_limit(eligible_gpu_count, snap) if eligible_gpu_count > 0 else 0

    return {
        "ok": bool(ffmpeg_ok and ffprobe_ok and gpu_ok and not settings.file_error),
        "version": read_app_version(paths.root),
        "ffmpeg": {"ok": ffmpeg_ok and ffprobe_ok, "path": ffmpeg_path},
        "cuda": {
            "ok": gpu_ok,
            "backend": active_backend,
            "recommended_vram_mb": min_vram,
            "eligible_count": eligible_gpu_count,
            "parallel_gpu_workers": parallel_gpu_workers,
            "warning": gpu_warning,
            "devices": [_serialize_gpu_device(g, include_driver=True) for g in gpus],
        },
        "models": {
            "llama_cpp_runtime_ready": runtime_ok,
            "llama_cpp_runtime_missing_reason": runtime_reason,
            "asr_gguf_ready": asr_ready,
            "local_llm_gguf_ready": llm_ready,
        },
        "config": {
            "file": str(paths.config_file),
            "file_error": settings.file_error,
            "issues": [
                {"key": iss.key, "raw": iss.raw_value, "message": iss.message}
                for iss in snap.issues
            ],
        },
    }


def build_models_status(ws: WorkspacePaths, snap: ConfigSnapshot) -> dict[str, Any]:
    _spec, gpus, active_backend, runtime_ok, runtime_reason, asr_pair, llm_ready, llm_paths = (
        _probe_runtime_and_models(ws, snap, probe_hardware=True)
    )
    rt_spec = runtime_spec_for_backend(active_backend)
    return {
        "ok": True,
        "gpu": {
            "backend": active_backend,
            "devices": [_serialize_gpu_device(g) for g in gpus],
        },
        "runtime": {
            "ready": runtime_ok,
            "backend": active_backend,
            "display_name": rt_spec.display_name,
            "dir": str(ws.runtime_llama_dir),
            "missing_reason": runtime_reason,
        },
        "asr": {
            "ready": asr_pair is not None,
            "repo": str(snap.get("ASR_MODEL_REPO")),
            "model_file": str(snap.get("ASR_MODEL_FILE")),
            "mmproj_file": str(snap.get("ASR_MMPROJ_FILE")),
            "is_custom": is_custom_asr_model(snap),
            "revision": asr_pair.revision if asr_pair is not None else "",
            "model_path": str(asr_pair.model_path) if asr_pair is not None else "",
            "mmproj_path": str(asr_pair.mmproj_path) if asr_pair is not None else "",
        },
        "local_llm": {
            "ready": llm_ready,
            "repo": str(snap.get("LOCAL_TRANSLATION_MODEL_REPO")),
            "model_file": str(snap.get("LOCAL_TRANSLATION_MODEL_FILE")),
            "paths": [str(p) for p in llm_paths],
        },
    }


def build_model_readiness(
    ws: WorkspacePaths,
    snap: ConfigSnapshot,
    *,
    include_cuda_probe: bool = True,
    model_update_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute Web UI model & GPU readiness summary using the shared runtime/model probe."""
    use_local_llm = snap.translation_backend == "llamacpp"
    pref = resolve_gpu_backend_preference(snap)
    spec, probed_gpus, _backend, rt_ready, _rt_reason, asr_pair, llm_ready, _llm_paths = (
        _probe_runtime_and_models(
            ws,
            snap,
            probe_hardware=include_cuda_probe,
            inspect_asr_pair=model_update_state is None,
        )
    )
    asr_ready = (
        bool(model_update_state.get("ready"))
        if model_update_state is not None
        else (asr_pair is not None)
    )

    rt_label = f"{spec.display_name} 推理运行库 (llama.cpp {PINNED_LLAMACPP_ABI_TAG})"
    items: list[dict[str, Any]] = [
        {
            "id": "llama_cpp_runtime",
            "label": rt_label,
            "size_hint": spec.size_hint,
            "ready": rt_ready,
        },
        {
            "id": "moss_asr",
            "label": "语音识别模型 (MOSS-Transcribe-Diarize BF16)",
            "size_hint": "~1.83 GB",
            "ready": asr_ready,
        },
    ]
    if use_local_llm:
        items.append(
            {
                "id": "hymt3_llm",
                "label": "本地翻译模型 (Hy-MT3-7B Q4)",
                "size_hint": "~4.8 GB",
                "ready": llm_ready,
            }
        )

    cuda_info: dict[str, Any] = {
        "checked": False,
        "ok": True,
        "backend": spec.backend,
        "warning": "",
    }
    if include_cuda_probe:
        inventory = build_gpu_inventory(snap, gpus=probed_gpus)
        if not inventory.detected:
            if pref == "cuda":
                warn_msg = "未检测到 NVIDIA CUDA 显卡（程序不支持 CPU 回退），请检查驱动。"
            elif pref == "vulkan":
                warn_msg = "未检测到可用的 Vulkan 独立显卡（程序不支持 CPU 回退），请检查驱动。"
            else:
                warn_msg = (
                    "未检测到 NVIDIA (CUDA) 或 AMD / Intel (Vulkan) 独立显卡"
                    "（程序不支持 CPU 回退），请检查显卡与驱动。"
                )
            cuda_info = {
                "checked": True,
                "ok": False,
                "backend": spec.backend,
                "warning": warn_msg,
            }
        elif inventory.primary is None:
            g0 = inventory.detected[0]
            cuda_info = {
                "checked": True,
                "ok": False,
                "backend": g0.backend,
                "device": g0.name,
                "total_mb": g0.total_mb,
                "warning": inventory.ineligible_reason,
            }
        else:
            primary = inventory.primary
            advisory = (
                format_local_llm_vram_advisory(primary.name, primary.total_mb)
                if (use_local_llm and primary.total_mb < RECOMMENDED_LOCAL_LLM_VRAM_MB)
                else ""
            )
            cuda_info = {
                "checked": True,
                "ok": True,
                "backend": primary.backend,
                "device": primary.name,
                "total_mb": primary.total_mb,
                "gpu_count": len(inventory.detected),
                "eligible_count": len(inventory.eligible),
                "parallel_gpu_workers": resolve_gpu_worker_limit(len(inventory.eligible), snap),
                "warning": advisory,
            }

    missing = [it for it in items if not it["ready"]]
    return {
        "pipeline_ready": len(missing) == 0 and cuda_info["ok"] and not cuda_info["warning"],
        "auto_download": bool(snap.get("LLAMACPP_AUTO_DOWNLOAD", True)),
        "items": items,
        "missing_count": len(missing),
        "cuda": cuda_info,
        "asr_model_update": model_update_state,
    }
