"""Unified GPU eligibility, VRAM policy, inventory construction, and fail-closed device binding."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from core.errors import FatalCudaError, GpuVramBelowMinimumError
from core.gpu import discovery as _discovery
from core.gpu.discovery import (
    GGML_BACKEND_DEVICE_TYPE_GPU,
    GpuDeviceInfo,
    resolve_gpu_backend_preference,
    supports_cuda13,
    vulkan_device_rank,
)

# Default physical VRAM gate admits 6 GB discrete GPUs (e.g. RTX 3060 Laptop 6144 MiB) out-of-the-box
# while still filtering 2–4 GB display cards in heterogeneous multi-GPU hosts.
DEFAULT_MIN_PHYSICAL_VRAM_MB = 5120
# Soft recommendation for local 7B Q4 translation (`llamacpp`); below this triggers an advisory warning,
# never a hard hardware fault or GPU slot isolation.
RECOMMENDED_LOCAL_LLM_VRAM_MB = 7168


@dataclass(frozen=True)
class GpuTarget:
    """Immutable eligible GPU target separating scheduler slot, probe index, and runtime binding."""

    backend: str  # "cuda" | "vulkan"
    probe_index: int  # Position inside `GpuInventory.detected`
    device_index: int  # Backend native index (`dev.index`)
    runtime_name: str  # Exact GGML device name when known (e.g. "CUDA1", "Vulkan0"), else ""
    name: str
    total_mb: int
    vendor: str = "unknown"
    device_id: str = ""  # Stable physical identity (e.g. "pci:...", "luid:...")
    lock_id: str = ""  # Normalized cross-process workspace lock key

    @property
    def lock_key(self) -> str:
        raw = self.lock_id or self.device_id
        if raw:
            safe = re.sub(r"[^a-zA-Z0-9._-]+", "_", raw).strip("_")
            if safe:
                if safe.startswith("gpu-"):
                    return safe
                return f"gpu-{self.backend}-{safe}"
        if self.runtime_name:
            safe = re.sub(r"[^a-zA-Z0-9._-]+", "_", self.runtime_name.lower()).strip("_")
            if safe:
                return f"gpu-{safe}"
        return "gpu-shared"


@dataclass(frozen=True)
class GpuInventory:
    """Unified GPU hardware discovery & eligibility snapshot shared by Web, CLI, and model checks."""

    backend: str  # "cuda" | "vulkan" | ""
    detected: tuple[GpuDeviceInfo, ...]
    eligible: tuple[GpuTarget, ...]
    min_physical_vram_mb: int = DEFAULT_MIN_PHYSICAL_VRAM_MB
    ineligible_reason: str = ""

    @property
    def primary(self) -> GpuTarget | None:
        return self.eligible[0] if self.eligible else None

    def worker_targets(self, limit: int | None = None) -> tuple[GpuTarget, ...]:
        if not self.eligible:
            return ()
        if limit is None:
            return self.eligible
        cap = max(1, min(len(self.eligible), int(limit)))
        return self.eligible[:cap]


def resolve_min_physical_vram_mb(
    snapshot: Any | None = None,
    explicit: int | None = None,
) -> int:
    if explicit is not None:
        return max(0, int(explicit))
    if snapshot is not None and hasattr(snapshot, "get"):
        return max(0, int(snapshot.get("GPU_MIN_PHYSICAL_VRAM_MB", DEFAULT_MIN_PHYSICAL_VRAM_MB)))
    return DEFAULT_MIN_PHYSICAL_VRAM_MB


def resolve_recommended_vram_mb(
    snapshot: Any | None = None,
    *,
    use_local_llm: bool | None = None,
) -> int:
    min_vram = resolve_min_physical_vram_mb(snapshot)
    local_llm = (
        bool(use_local_llm)
        if use_local_llm is not None
        else (getattr(snapshot, "translation_backend", "llamacpp") == "llamacpp")
    )
    return max(min_vram, RECOMMENDED_LOCAL_LLM_VRAM_MB) if local_llm else min_vram


def format_vram_below_minimum_message(dev: GpuDeviceInfo, min_vram_mb: int) -> str:
    return (
        f"显卡 {dev.name} 物理显存为 {dev.total_mb} MB，低于当前最低显存要求 {min_vram_mb} MB"
        "（如需强制尝试，可在高级设置中调低 GPU_MIN_PHYSICAL_VRAM_MB）。"
    )


def format_local_llm_vram_advisory(name: str, total_mb: int) -> str:
    return (
        f"当前显卡 {name} ({total_mb} MB) 低于本地 7B 翻译推荐显存（8 GB），"
        "语音识别与在线 API / 仅日文模式可正常运行；本地翻译可能较慢或显存不足，如遇显存不足建议改用 API 翻译或仅日文模式。"
    )


def select_ggml_discrete_devices(
    devices: list[dict[str, Any]],
    *,
    backend: str = "cuda",
    allow_non_amd_vulkan: bool = False,
) -> tuple[list[dict[str, Any]], str]:
    """Single source of truth for selecting discrete `GGML_BACKEND_DEVICE_TYPE_GPU` devices."""
    matched: list[tuple[int, int, dict[str, Any]]] = []
    for raw in devices:
        if not isinstance(raw, dict):
            continue
        if int(raw.get("type", -1)) != GGML_BACKEND_DEVICE_TYPE_GPU:
            continue
        name = str(raw.get("name") or "").strip()
        desc = str(raw.get("description") or "").strip()
        upper_name = name.upper()
        total_mb = int(raw.get("total_mb", 0) or 0)
        free_mb = int(raw.get("free_mb", 0) or 0)
        if backend == "vulkan":
            if not upper_name.startswith("VULKAN"):
                continue
            desc_l = desc.lower()
            is_amd = "amd" in desc_l or "radeon" in desc_l
            is_intel = "intel" in desc_l or "arc" in desc_l
            vendor_rank = 2 if is_amd else (1 if is_intel else 0)
            if not allow_non_amd_vulkan and vendor_rank == 0:
                continue
            matched.append(
                (
                    vendor_rank,
                    total_mb,
                    {
                        "name": name,
                        "description": desc,
                        "type": GGML_BACKEND_DEVICE_TYPE_GPU,
                        "backend": "vulkan",
                        "total_mb": total_mb,
                        "free_mb": free_mb,
                    },
                )
            )
        else:
            if not upper_name.startswith("CUDA"):
                continue
            matched.append(
                (
                    1,
                    total_mb,
                    {
                        "name": name,
                        "description": desc,
                        "type": GGML_BACKEND_DEVICE_TYPE_GPU,
                        "backend": "cuda",
                        "total_mb": total_mb,
                        "free_mb": free_mb,
                    },
                )
            )
    if not matched:
        return ([], "")
    if backend == "vulkan":
        matched.sort(key=lambda item: vulkan_device_rank(item[1], item[0]), reverse=True)
    ordered = [item[2] for item in matched]
    return (ordered, str(ordered[0]["name"]))


def allow_all_vulkan_discrete_devices(snapshot: Any | None = None) -> bool:
    """Return True when Vulkan runtime may select any discrete GPU (forced vulkan or legacy NVIDIA fallback)."""
    if resolve_gpu_backend_preference(snapshot) == "vulkan":
        return True
    nv = _discovery.probe_nvidia_gpus()
    return bool(nv) and not any(supports_cuda13(g) for g in nv)


def _resolve_target_lock_id(
    dev: GpuDeviceInfo,
    *,
    nv_cache: list[GpuDeviceInfo] | None = None,
    nv_ordinal: int = 0,
) -> str:
    """Resolve a stable cross-process lock ID so CUDA & Vulkan targeting the same NVIDIA card share one lock."""
    backend = str(dev.backend or "cuda").strip().lower()
    if backend == "cuda":
        if dev.device_id:
            return f"gpu-cuda-{dev.device_id}"
        return f"gpu-cuda{int(dev.index)}"
    if backend == "vulkan" and str(dev.vendor or "").lower() == "nvidia":
        if dev.device_id.startswith("pci:"):
            return f"gpu-cuda-{dev.device_id}"
        nv_list = nv_cache if nv_cache is not None else []
        matched_nv: GpuDeviceInfo | None = None
        same_sig = [
            g for g in nv_list
            if g.name.strip().lower() == dev.name.strip().lower()
            and abs(int(g.total_mb) - int(dev.total_mb)) <= 256
        ]
        if len(same_sig) == 1:
            matched_nv = same_sig[0]
        elif 0 <= nv_ordinal < len(same_sig):
            matched_nv = same_sig[nv_ordinal]
        elif len(nv_list) == 1:
            matched_nv = nv_list[0]
        if matched_nv is not None:
            if matched_nv.device_id:
                return f"gpu-cuda-{matched_nv.device_id}"
            return f"gpu-cuda{int(matched_nv.index)}"
        return "gpu-shared"
    if dev.device_id:
        return f"gpu-{backend}-{dev.device_id}"
    if dev.runtime_name:
        return f"gpu-{dev.runtime_name.lower()}"
    return f"gpu-{backend}{int(dev.index)}"


def build_gpu_inventory(
    snapshot: Any | None = None,
    *,
    min_physical_vram_mb: int | None = None,
    gpus: list[GpuDeviceInfo] | None = None,
) -> GpuInventory:
    """Build the single source of truth `GpuInventory` for discovery, eligibility, and runtime binding."""
    pref = resolve_gpu_backend_preference(snapshot)
    min_vram = resolve_min_physical_vram_mb(snapshot, min_physical_vram_mb)

    detected_list = list(gpus) if gpus is not None else _discovery.probe_gpus(snapshot)
    detected = tuple(detected_list)
    nv_for_vk_match: list[GpuDeviceInfo] | None = None
    if any(
        g.backend == "vulkan"
        and str(g.vendor or "").lower() == "nvidia"
        and not g.device_id.startswith("pci:")
        for g in detected
    ):
        try:
            nv_for_vk_match = _discovery.probe_nvidia_gpus()
        except Exception:
            nv_for_vk_match = []

    eligible: list[GpuTarget] = []
    first_ineligible_reason = ""
    nv_vk_seen = 0
    for pos_idx, dev in enumerate(detected):
        if pref == "cuda" and dev.backend == "cuda" and not supports_cuda13(dev):
            if not first_ineligible_reason:
                cap_label = dev.compute_cap or "未知"
                first_ineligible_reason = (
                    f"显卡 {dev.name}（计算能力 {cap_label}）不支持 CUDA 13；"
                    "请将 GPU_BACKEND 设为 auto 或 vulkan 以自动使用 Vulkan 后端。"
                )
            continue
        if int(dev.total_mb) < min_vram:
            if not first_ineligible_reason:
                first_ineligible_reason = format_vram_below_minimum_message(dev, min_vram)
            continue
        runtime_name = (
            str(dev.runtime_name).strip()
            if str(dev.runtime_name or "").strip()
            else (f"CUDA{int(dev.index)}" if dev.backend == "cuda" else "")
        )
        lock_id = _resolve_target_lock_id(
            dev,
            nv_cache=nv_for_vk_match,
            nv_ordinal=nv_vk_seen,
        )
        if dev.backend == "vulkan" and str(dev.vendor or "").lower() == "nvidia":
            nv_vk_seen += 1
        eligible.append(
            GpuTarget(
                backend=str(dev.backend or "cuda").lower(),
                probe_index=pos_idx,
                device_index=int(dev.index),
                runtime_name=runtime_name,
                name=str(dev.name),
                total_mb=int(dev.total_mb),
                vendor=str(dev.vendor or "unknown"),
                device_id=str(dev.device_id or ""),
                lock_id=lock_id,
            )
        )

    active_backend = (
        eligible[0].backend
        if eligible
        else (detected[0].backend if detected else (pref if pref in ("cuda", "vulkan") else ""))
    )
    return GpuInventory(
        backend=active_backend,
        detected=detected,
        eligible=tuple(eligible),
        min_physical_vram_mb=min_vram,
        ineligible_reason="" if eligible else first_ineligible_reason,
    )


def resolve_gpu_worker_limit(
    eligible_count: int,
    snapshot: Any | None = None,
) -> int:
    """Resolve active parallel GPU worker count (`1..8`) from `GPU_MAX_WORKERS` and eligible GPU count."""
    detected = max(1, min(8, int(eligible_count)))
    raw = snapshot.get("GPU_MAX_WORKERS", "auto") if (snapshot is not None and hasattr(snapshot, "get")) else "auto"
    if isinstance(raw, int) and not isinstance(raw, bool):
        return max(1, min(detected, int(raw)))
    raw_str = str(raw or "auto").strip().lower()
    if raw_str.isdigit():
        return max(1, min(detected, int(raw_str)))
    return detected


def require_cuda_gpu(
    *,
    gpu_index: int = 0,
    gpu_target: GpuTarget | None = None,
    min_physical_vram_mb: int | None = None,
    snapshot: Any | None = None,
    gpus: list[GpuDeviceInfo] | None = None,
) -> GpuDeviceInfo:
    pref = resolve_gpu_backend_preference(snapshot)
    eff_min_vram = (
        max(0, int(min_physical_vram_mb))
        if min_physical_vram_mb is not None
        else resolve_min_physical_vram_mb(snapshot)
    )
    gpus = list(gpus) if gpus is not None else _discovery.probe_gpus(snapshot)
    if not gpus:
        if pref == "cuda":
            raise FatalCudaError(
                "未检测到可用的 NVIDIA CUDA 显卡（已禁用 CPU 回退），请检查显卡与 NVIDIA 驱动。"
            )
        if pref == "vulkan":
            raise FatalCudaError(
                "未检测到可用的 Vulkan 独立显卡（已禁用 CPU 回退），请检查显卡与驱动。"
            )
        raise FatalCudaError(
            "未检测到可用的 NVIDIA (CUDA) 或 AMD / Intel (Vulkan) 独立显卡（已禁用 CPU 回退），请检查显卡与驱动。"
        )
    dev: GpuDeviceInfo | None = None
    if gpu_target is not None:
        if gpu_target.device_id:
            for cand in gpus:
                if cand.backend == gpu_target.backend and cand.device_id == gpu_target.device_id:
                    dev = cand
                    break
        else:
            if gpu_target.backend == "cuda":
                for cand in gpus:
                    if cand.backend == "cuda" and int(cand.index) == int(gpu_target.device_index):
                        dev = cand
                        break
            if dev is None and 0 <= gpu_target.probe_index < len(gpus):
                cand = gpus[gpu_target.probe_index]
                if cand.backend == gpu_target.backend:
                    dev = cand
        if dev is None:
            target_desc = gpu_target.runtime_name or f"{gpu_target.backend}#{gpu_target.device_index}"
            raise FatalCudaError(
                f"目标显卡 {gpu_target.name}（{target_desc}）当前不可用，请检查显卡连接与驱动。"
            )
    else:
        if gpu_index < 0 or gpu_index >= len(gpus):
            backend_label = "Vulkan" if gpus[0].backend == "vulkan" else "CUDA"
            raise FatalCudaError(
                f"请求的 {backend_label} 设备编号 {gpu_index} 超出可用显卡数量（共 {len(gpus)} 张）。"
            )
        dev = gpus[gpu_index]
    if pref == "cuda" and dev.backend == "cuda" and not supports_cuda13(dev):
        cap_label = dev.compute_cap or "未知"
        raise FatalCudaError(
            f"显卡 {dev.name}（计算能力 {cap_label}）不支持 CUDA 13；"
            "请将 GPU_BACKEND 设为 auto 或 vulkan 以自动使用 Vulkan 后端。"
        )
    if dev.total_mb < eff_min_vram:
        raise GpuVramBelowMinimumError(format_vram_below_minimum_message(dev, eff_min_vram))
    return dev


_GPU_LABEL_NOISE_TOKENS: frozenset[str] = frozenset(
    {"graphics", "series", "corporation", "corp", "inc", "ltd", "llc", "tm"}
)
_GPU_LABEL_VENDOR_PREFIXES: frozenset[str] = frozenset({"amd", "nvidia", "intel"})


def _normalize_gpu_identity_tokens(raw: str) -> tuple[str, ...]:
    """Normalize GPU model label to strict model tokens (keeps XT/Ti/SUPER, strips trademarks & vendor prefix)."""
    cleaned = re.sub(r"\((?:r|tm|c)\)", " ", str(raw or ""), flags=re.IGNORECASE)
    tokens = [
        tok
        for tok in re.findall(r"[a-z0-9]+", cleaned.lower())
        if tok not in _GPU_LABEL_NOISE_TOKENS
    ]
    while len(tokens) > 1 and tokens[0] in _GPU_LABEL_VENDOR_PREFIXES:
        tokens.pop(0)
    return tuple(tokens)


def validate_vulkan_device_identity(
    candidate: dict[str, Any],
    *,
    expected_name: str = "",
    expected_total_mb: int = 0,
) -> None:
    """Fail-closed Vulkan device identity check comparing normalized model tokens and VRAM tier."""
    raw_desc = str(candidate.get("description") or "").strip()
    raw_name = str(candidate.get("name") or "").strip()
    cand_desc = raw_desc or ("" if raw_name.upper().startswith("VULKAN") else raw_name)
    cand_total_mb = max(0, int(candidate.get("total_mb", 0) or 0))
    exp_name = str(expected_name or "").strip()
    exp_mb = max(0, int(expected_total_mb or 0))

    if exp_name and cand_desc:
        exp_tokens = _normalize_gpu_identity_tokens(exp_name)
        cand_tokens = _normalize_gpu_identity_tokens(cand_desc)
        if exp_tokens and cand_tokens and exp_tokens != cand_tokens:
            raise FatalCudaError(
                f"目标 Vulkan 显卡 {exp_name} 与当前位置设备 {cand_desc} 不一致，已禁用设备回退，请检查显卡连接与驱动。"
            )

    if exp_mb > 0 and cand_total_mb > 0:
        vram_tol = max(1024, int(exp_mb * 0.20))
        if abs(cand_total_mb - exp_mb) > vram_tol:
            raise FatalCudaError(
                f"目标 Vulkan 显卡 {exp_name or '指定设备'}（{exp_mb} MiB）与当前位置设备 "
                f"{cand_desc or raw_name or '未知设备'}（{cand_total_mb} MiB）显存不匹配，已禁用设备回退。"
            )
