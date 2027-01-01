"""Issue #53 & unified GPU VRAM policy tests (6 GB support, non-isolatable GPU_VRAM_BELOW_MINIMUM)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from app.diagnostics import build_doctor_report
from core.errors import FatalCudaError, GpuVramBelowMinimumError, classify_job_error
from core.gpu import (
    DEFAULT_MIN_PHYSICAL_VRAM_MB,
    RECOMMENDED_LOCAL_LLM_VRAM_MB,
    GpuDeviceInfo,
    build_gpu_inventory,
    require_cuda_gpu,
)
from core.paths import WorkspacePaths
from core.settings import SettingsManager
from pipeline.dispatcher import DispatchSlot, JobDispatcher
from web.runtime import WebRuntime


def test_issue53_six_gb_gpu_admitted_and_below_min_never_isolates(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import app.diagnostics as diag_mod
    import core.gpu.discovery as gpu_disc
    import core.llama_runtime as rt_mod

    ws = WorkspacePaths(tmp_path / "issue53_ws")
    ws.ensure_runtime_dirs()
    settings = SettingsManager(ws)

    assert DEFAULT_MIN_PHYSICAL_VRAM_MB == 5120
    assert RECOMMENDED_LOCAL_LLM_VRAM_MB == 7168
    assert int(settings.current().get("GPU_MIN_PHYSICAL_VRAM_MB")) == 5120

    # `GPU_MIN_PHYSICAL_VRAM_MB=0` is accepted for explicit manual override.
    snap_zero = settings.save({"GPU_MIN_PHYSICAL_VRAM_MB": "0"})
    assert int(snap_zero.get("GPU_MIN_PHYSICAL_VRAM_MB")) == 0
    settings.reset(["GPU_MIN_PHYSICAL_VRAM_MB"])

    rtx3060_6g = GpuDeviceInfo(
        index=0,
        name="NVIDIA GeForce RTX 3060 Laptop GPU",
        total_mb=6144,
        free_mb=5400,
        used_mb=744,
        compute_cap="8.6",
        backend="cuda",
        vendor="nvidia",
        device_id="pci:0000:01:00.0",
    )
    gtx_4g = GpuDeviceInfo(
        index=0,
        name="NVIDIA GeForce GTX 1650",
        total_mb=4096,
        free_mb=3600,
        used_mb=496,
        compute_cap="7.5",
        backend="cuda",
        vendor="nvidia",
        device_id="pci:0000:02:00.0",
    )

    # 1. 6 GB RTX 3060 Laptop is eligible under default settings (5120 MiB gate).
    snap_local = settings.current()
    inv_6g = build_gpu_inventory(snap_local, gpus=[rtx3060_6g])
    assert inv_6g.primary is not None and inv_6g.primary.name == rtx3060_6g.name
    assert require_cuda_gpu(snapshot=snap_local, gpus=[rtx3060_6g]).total_mb == 6144

    # Doctor & Web model_readiness admit 6 GB GPU (`ok=True`) with a soft advisory for local 7B LLM,
    # and zero warning when using OpenAI API or `ja_only`.
    monkeypatch.setattr(diag_mod, "find_media_tool", lambda name, _p=None: Path(f"C:/bin/{name}.exe"))
    monkeypatch.setattr(rt_mod, "probe_gpus", lambda _s=None: [rtx3060_6g])
    monkeypatch.setattr(gpu_disc, "probe_gpus", lambda _s=None: [rtx3060_6g])

    doc_local = build_doctor_report(ws, settings)
    assert doc_local["ok"] is True and doc_local["cuda"]["ok"] is True
    assert doc_local["cuda"]["recommended_vram_mb"] == RECOMMENDED_LOCAL_LLM_VRAM_MB
    assert "推荐显存" in doc_local["cuda"]["warning"]

    rt = WebRuntime(ws, start_worker=False)
    try:
        readiness_local = rt.model_readiness(include_cuda_probe=True)
        assert readiness_local["cuda"]["ok"] is True
        assert "推荐显存" in readiness_local["cuda"]["warning"]

        rt.settings.save({"TRANSLATION_BACKEND": "openai"})
        readiness_api = rt.model_readiness(include_cuda_probe=True)
        assert readiness_api["cuda"]["ok"] is True
        assert readiness_api["cuda"]["warning"] == ""
    finally:
        rt.shutdown()

    # 2. 4 GB card below default 5120 MiB raises `GpuVramBelowMinimumError` (NOT `FatalCudaError`),
    #    classified as `GPU_VRAM_BELOW_MINIMUM`, and NEVER isolates the GPU slot in `JobDispatcher`.
    with pytest.raises(GpuVramBelowMinimumError) as exc_low:
        require_cuda_gpu(snapshot=snap_local, gpus=[gtx_4g])
    assert not isinstance(exc_low.value, FatalCudaError)
    assert exc_low.value.code == "GPU_VRAM_BELOW_MINIMUM"
    assert classify_job_error(exc_low.value)[0] == "GPU_VRAM_BELOW_MINIMUM"

    # Manual override `GPU_MIN_PHYSICAL_VRAM_MB=0` admits the 4 GB card cleanly even without passing explicit kwarg.
    snap_override = snap_local.with_overrides(GPU_MIN_PHYSICAL_VRAM_MB="0")
    assert require_cuda_gpu(snapshot=snap_override, gpus=[gtx_4g]).total_mb == 4096
    # Stricter `GPU_MIN_PHYSICAL_VRAM_MB=7168` rejects 6 GB card via snapshot, while explicit `min_physical_vram_mb=0` wins.
    snap_strict = snap_local.with_overrides(GPU_MIN_PHYSICAL_VRAM_MB="7168")
    with pytest.raises(GpuVramBelowMinimumError):
        require_cuda_gpu(snapshot=snap_strict, gpus=[rtx3060_6g])
    assert require_cuda_gpu(snapshot=snap_strict, min_physical_vram_mb=0, gpus=[gtx_4g]).total_mb == 4096

    # Verify JobDispatcher never isolates a GPU slot on `GPU_VRAM_BELOW_MINIMUM`.
    isolated_slots: list[int] = []
    all_isolated: list[str] = []
    slot = DispatchSlot(slot_index=0, runner=object(), target=inv_6g.primary)
    work_left = [2]

    def _claim(_slot: DispatchSlot) -> int | None:
        if work_left[0] <= 0:
            return None
        work_left[0] -= 1
        return work_left[0]

    executed: list[int] = []

    def _exec(_slot: DispatchSlot, item: int) -> object:
        executed.append(item)
        return SimpleNamespace(status="failed", error_code="GPU_VRAM_BELOW_MINIMUM", error_message="vram low")

    disp = JobDispatcher(
        [slot],
        get_worker_limit=lambda: 1,
        has_pending=lambda: work_left[0] > 0,
        claim_next=_claim,
        execute_item=_exec,
        on_item_done=lambda *_a: None,
        on_slot_isolated=lambda s, _r: isolated_slots.append(s.slot_index),
        on_all_slots_isolated=lambda r: all_isolated.append(r),
        stop_when_idle=True,
    )
    disp.run_blocking()
    assert executed == [1, 0]
    assert slot.isolated is False
    assert isolated_slots == []
    assert all_isolated == []
