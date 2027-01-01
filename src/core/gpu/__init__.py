"""GPU discovery (NVIDIA CUDA / AMD & Intel Vulkan), VRAM policy, and exclusive ASR/LLM arbitration."""

from __future__ import annotations

from core.gpu.coordinator import (
    GpuCoordinator,
    GpuPoolCoordinator,
    SlotFileLockGuard,
    WorkspaceGpuLock,
    terminate_process_tree,
)
from core.gpu.discovery import (
    GGML_BACKEND_DEVICE_TYPE_GPU,
    GpuDeviceInfo,
    find_nvidia_smi,
    ggml_device_to_gpu_info,
    probe_gpus,
    probe_nvidia_gpus,
    probe_vulkan_gpus,
    resolve_gpu_backend_preference,
    supports_cuda13,
)
from core.gpu.policy import (
    DEFAULT_MIN_PHYSICAL_VRAM_MB,
    RECOMMENDED_LOCAL_LLM_VRAM_MB,
    GpuInventory,
    GpuTarget,
    allow_all_vulkan_discrete_devices,
    build_gpu_inventory,
    format_local_llm_vram_advisory,
    require_cuda_gpu,
    resolve_gpu_worker_limit,
    resolve_min_physical_vram_mb,
    resolve_recommended_vram_mb,
    select_ggml_discrete_devices,
    validate_vulkan_device_identity,
)

__all__ = [
    "DEFAULT_MIN_PHYSICAL_VRAM_MB",
    "GGML_BACKEND_DEVICE_TYPE_GPU",
    "GpuCoordinator",
    "GpuDeviceInfo",
    "GpuInventory",
    "GpuPoolCoordinator",
    "GpuTarget",
    "RECOMMENDED_LOCAL_LLM_VRAM_MB",
    "SlotFileLockGuard",
    "WorkspaceGpuLock",
    "allow_all_vulkan_discrete_devices",
    "build_gpu_inventory",
    "find_nvidia_smi",
    "format_local_llm_vram_advisory",
    "ggml_device_to_gpu_info",
    "probe_gpus",
    "probe_nvidia_gpus",
    "probe_vulkan_gpus",
    "require_cuda_gpu",
    "resolve_gpu_backend_preference",
    "resolve_gpu_worker_limit",
    "resolve_min_physical_vram_mb",
    "resolve_recommended_vram_mb",
    "select_ggml_discrete_devices",
    "supports_cuda13",
    "terminate_process_tree",
    "validate_vulkan_device_identity",
]
