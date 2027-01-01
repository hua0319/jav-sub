"""Low-level GPU hardware discovery for NVIDIA CUDA and Windows DXGI/Vulkan devices."""

from __future__ import annotations

import ctypes
import logging
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.paths import find_windows_system_exe, no_window_kwargs as _no_window_kwargs

logger = logging.getLogger(__name__)

_NVSMI_FALLBACK_WIN = Path(r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe")
_DXGI_ADAPTER_FLAG_SOFTWARE = 0x2
_DXGI_VENDOR_AMD = 0x1002
_DXGI_VENDOR_NVIDIA = 0x10DE
_DXGI_VENDOR_INTEL = 0x8086
_DXGI_VENDOR_MICROSOFT = 0x1414
_DXGI_VENDOR_MAP: dict[int, str] = {
    _DXGI_VENDOR_AMD: "amd",
    _DXGI_VENDOR_NVIDIA: "nvidia",
    _DXGI_VENDOR_INTEL: "intel",
}
GGML_BACKEND_DEVICE_TYPE_GPU = 1

_MIN_CUDA13_COMPUTE_CAP = (7, 5)
_LEGACY_NVIDIA_NAME_RE = re.compile(
    r"\b(?:GTX\s*(?:10\d\d|9\d\d|7\d\d|6\d\d)|GT\s*10\d\d|TITAN\s*(?:X|Xp|V)|Quadro\s*(?:P|M|K)\d+|Tesla\s*(?:P|M|K|V)\d+)\b",
    re.IGNORECASE,
)

_VK_STRUCTURE_TYPE_APPLICATION_INFO = 0
_VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO = 1
_VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 = 1000059001
_VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES = 1000071004
_VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU = 1
_VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU = 2

_INTEL_DISCRETE_MIN_VRAM_MB = 1024


@dataclass(frozen=True)
class GpuDeviceInfo:
    index: int
    name: str
    total_mb: int
    free_mb: int
    used_mb: int
    driver_version: str = ""
    backend: str = "cuda"
    vendor: str = "nvidia"
    runtime_name: str = ""
    memory_kind: str = "dedicated"
    compute_cap: str = ""
    device_id: str = ""


def parse_compute_cap(raw: str) -> tuple[int, int] | None:
    """Parse an NVIDIA compute capability string like `'6.1'` or `'8.9'` into `(major, minor)`."""
    text = str(raw or "").strip()
    if not text or "." not in text:
        return None
    parts = text.split(".", 1)
    if parts[0].isdigit() and parts[1].isdigit():
        return (int(parts[0]), int(parts[1]))
    return None


def supports_cuda13(gpu: GpuDeviceInfo) -> bool:
    """Return True when an NVIDIA GPU meets CUDA 13 minimum compute capability (`>= 7.5`, Turing+)."""
    parsed = parse_compute_cap(gpu.compute_cap)
    if parsed is not None:
        return parsed >= _MIN_CUDA13_COMPUTE_CAP
    if gpu.name and _LEGACY_NVIDIA_NAME_RE.search(gpu.name):
        return False
    return True


def find_nvidia_smi() -> str | None:
    return find_windows_system_exe(
        "nvidia-smi",
        relative_subdirs=("System32", "Sysnative"),
        extra_candidates=(_NVSMI_FALLBACK_WIN,),
    )


def _parse_optional_mib(raw: str) -> int | None:
    try:
        return max(0, int(float(raw)))
    except ValueError:
        return None


def probe_nvidia_gpus() -> list[GpuDeviceInfo]:
    visible_raw = os.getenv("CUDA_VISIBLE_DEVICES")
    if visible_raw is not None and visible_raw.strip() in ("", "-1", "none"):
        logger.warning("CUDA_VISIBLE_DEVICES=%r disables NVIDIA GPU discovery", visible_raw)
        return []

    exe = find_nvidia_smi()
    if not exe:
        return []
    try:
        proc = subprocess.run(
            [
                exe,
                "--query-gpu=index,name,memory.total,memory.free,memory.used,driver_version,compute_cap,pci.bus_id",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=8,
            **_no_window_kwargs(),
        )
        if proc.returncode != 0:
            proc = subprocess.run(
                [
                    exe,
                    "--query-gpu=index,name,memory.total,memory.free,memory.used,driver_version,compute_cap",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=8,
                **_no_window_kwargs(),
            )
        if proc.returncode != 0:
            proc = subprocess.run(
                [
                    exe,
                    "--query-gpu=index,name,memory.total,memory.free,memory.used,driver_version",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=8,
                **_no_window_kwargs(),
            )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("nvidia-smi execution failed (%s): %s", exe, exc)
        return []
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()[:200]
        logger.warning("nvidia-smi exited with code %s: %s", proc.returncode, detail)
        return []

    all_gpus: list[GpuDeviceInfo] = []
    for line in proc.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        try:
            hw_idx = int(parts[0])
            name = parts[1]
            total = int(float(parts[2]))
        except ValueError:
            continue
        free_opt = _parse_optional_mib(parts[3])
        used_opt = _parse_optional_mib(parts[4])
        if free_opt is None and used_opt is None:
            continue
        free = free_opt if free_opt is not None else max(0, total - int(used_opt or 0))
        used = used_opt if used_opt is not None else max(0, total - free)
        driver = parts[5] if len(parts) > 5 else ""
        compute_cap = parts[6] if len(parts) > 6 else ""
        pci_bus_id = parts[7].strip().lower() if len(parts) > 7 and parts[7].strip() else ""
        device_id = f"pci:{pci_bus_id}" if pci_bus_id else ""
        all_gpus.append(
            GpuDeviceInfo(
                index=hw_idx,
                name=name,
                total_mb=total,
                free_mb=free,
                used_mb=used,
                driver_version=driver,
                compute_cap=compute_cap,
                device_id=device_id,
            )
        )

    if not all_gpus and proc.stdout.strip():
        logger.warning("nvidia-smi returned unparseable output: %s", proc.stdout.strip()[:200])

    if visible_raw is not None and visible_raw.strip():
        allowed: list[GpuDeviceInfo] = []
        tokens = [t.strip() for t in visible_raw.split(",") if t.strip()]
        by_hw = {gpu.index: gpu for gpu in all_gpus}
        for logical_idx, tok in enumerate(tokens):
            if tok.isdigit() and int(tok) in by_hw:
                src = by_hw[int(tok)]
                allowed.append(
                    GpuDeviceInfo(
                        index=logical_idx,
                        name=src.name,
                        total_mb=src.total_mb,
                        free_mb=src.free_mb,
                        used_mb=src.used_mb,
                        driver_version=src.driver_version,
                        compute_cap=src.compute_cap,
                        device_id=src.device_id,
                    )
                )
        if all_gpus and not allowed:
            logger.warning("CUDA_VISIBLE_DEVICES=%r excluded all detected NVIDIA GPUs", visible_raw)
        return allowed
    return all_gpus


def _normalize_dxgi_adapters(raw_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Filter software adapters, deduplicate physical LUIDs, and convert DXGI byte counts to MiB."""
    seen_luids: set[tuple[int, int]] = set()
    adapters: list[dict[str, Any]] = []
    for rec in raw_records:
        flags = int(rec.get("flags", 0) or 0)
        vendor_id = int(rec.get("vendor_id", 0) or 0)
        if (flags & _DXGI_ADAPTER_FLAG_SOFTWARE) != 0 or vendor_id == _DXGI_VENDOR_MICROSOFT:
            continue
        raw_luid = rec.get("luid")
        if isinstance(raw_luid, tuple) and len(raw_luid) == 2:
            luid = (int(raw_luid[0]), int(raw_luid[1]))
            if luid in seen_luids:
                continue
            seen_luids.add(luid)
        dedicated_bytes = max(0, int(rec.get("dedicated_bytes", 0) or 0))
        total_mb = dedicated_bytes // (1024 * 1024)
        if total_mb <= 0:
            continue
        budget_bytes = max(0, int(rec.get("budget_bytes", 0) or 0))
        current_usage_bytes = max(0, int(rec.get("current_usage_bytes", 0) or 0))
        if budget_bytes > 0:
            budget_mb = min(total_mb, budget_bytes // (1024 * 1024))
            cur_used_mb = current_usage_bytes // (1024 * 1024)
            free_mb = max(0, budget_mb - cur_used_mb)
            used_mb = max(0, total_mb - free_mb)
        else:
            free_mb = total_mb
            used_mb = 0
        vendor = _DXGI_VENDOR_MAP.get(vendor_id, f"0x{vendor_id:04x}")
        name = str(rec.get("name") or "").strip() or f"GPU ({vendor})"
        device_id = ""
        if isinstance(raw_luid, tuple) and len(raw_luid) == 2:
            device_id = f"luid:{int(raw_luid[1])}:{int(raw_luid[0])}"
        adapters.append(
            {
                "name": name,
                "vendor_id": vendor_id,
                "vendor": vendor,
                "total_mb": total_mb,
                "free_mb": free_mb,
                "used_mb": used_mb,
                "device_id": device_id,
            }
        )
    return adapters


def _enum_vulkan_physical_devices() -> list[dict[str, Any]]:
    """Enumerate real physical Vulkan GPUs via Windows system `vulkan-1.dll` (never loads workspace DLLs)."""
    if os.name != "nt":
        return []
    sys_root = Path(os.environ.get("SystemRoot") or os.environ.get("WINDIR") or r"C:\Windows")
    sys_vk = sys_root / "System32" / "vulkan-1.dll"
    if not sys_vk.is_file():
        return []
    try:
        vk = ctypes.WinDLL(str(sys_vk))

        class _VkAppInfo(ctypes.Structure):
            _fields_ = [
                ("sType", ctypes.c_uint32),
                ("pNext", ctypes.c_void_p),
                ("pApplicationName", ctypes.c_char_p),
                ("applicationVersion", ctypes.c_uint32),
                ("pEngineName", ctypes.c_char_p),
                ("engineVersion", ctypes.c_uint32),
                ("apiVersion", ctypes.c_uint32),
            ]

        class _VkInstCreateInfo(ctypes.Structure):
            _fields_ = [
                ("sType", ctypes.c_uint32),
                ("pNext", ctypes.c_void_p),
                ("flags", ctypes.c_uint32),
                ("pApplicationInfo", ctypes.POINTER(_VkAppInfo)),
                ("enabledLayerCount", ctypes.c_uint32),
                ("ppEnabledLayerNames", ctypes.c_void_p),
                ("enabledExtensionCount", ctypes.c_uint32),
                ("ppEnabledExtensionNames", ctypes.c_void_p),
            ]

        class _VkPhysDevIDProps(ctypes.Structure):
            _fields_ = [
                ("sType", ctypes.c_uint32),
                ("pNext", ctypes.c_void_p),
                ("deviceUUID", ctypes.c_ubyte * 16),
                ("driverUUID", ctypes.c_ubyte * 16),
                ("deviceLUID", ctypes.c_ubyte * 8),
                ("deviceNodeMask", ctypes.c_uint32),
                ("deviceLUIDValid", ctypes.c_uint32),
            ]

        class _VkPhysDevProps(ctypes.Structure):
            _fields_ = [
                ("apiVersion", ctypes.c_uint32),
                ("driverVersion", ctypes.c_uint32),
                ("vendorID", ctypes.c_uint32),
                ("deviceID", ctypes.c_uint32),
                ("deviceType", ctypes.c_uint32),
                ("deviceName", ctypes.c_char * 256),
                ("pipelineCacheUUID", ctypes.c_ubyte * 16),
                ("limits_and_sparse", ctypes.c_ubyte * 1024),
            ]

        class _VkPhysDevProps2(ctypes.Structure):
            _fields_ = [
                ("sType", ctypes.c_uint32),
                ("pNext", ctypes.c_void_p),
                ("properties", _VkPhysDevProps),
            ]

        class _VkMemoryType(ctypes.Structure):
            _fields_ = [
                ("propertyFlags", ctypes.c_uint32),
                ("heapIndex", ctypes.c_uint32),
            ]

        class _VkMemoryHeap(ctypes.Structure):
            _fields_ = [
                ("size", ctypes.c_uint64),
                ("flags", ctypes.c_uint32),
            ]

        class _VkPhysDevMemProps(ctypes.Structure):
            _fields_ = [
                ("memoryTypeCount", ctypes.c_uint32),
                ("memoryTypes", _VkMemoryType * 32),
                ("memoryHeapCount", ctypes.c_uint32),
                ("memoryHeaps", _VkMemoryHeap * 16),
            ]

        app_info = _VkAppInfo(
            sType=_VK_STRUCTURE_TYPE_APPLICATION_INFO,
            apiVersion=(1 << 22) | (1 << 12),
        )
        ci = _VkInstCreateInfo(
            sType=_VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            pApplicationInfo=ctypes.pointer(app_info),
        )
        inst = ctypes.c_void_p(0)
        vk.vkCreateInstance.argtypes = [
            ctypes.POINTER(_VkInstCreateInfo),
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        vk.vkCreateInstance.restype = ctypes.c_int32
        if vk.vkCreateInstance(ctypes.byref(ci), None, ctypes.byref(inst)) != 0 or not inst.value:
            return []

        vk.vkDestroyInstance.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        vk.vkDestroyInstance.restype = None
        try:
            count = ctypes.c_uint32(0)
            vk.vkEnumeratePhysicalDevices.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.c_void_p,
            ]
            vk.vkEnumeratePhysicalDevices.restype = ctypes.c_int32
            if vk.vkEnumeratePhysicalDevices(inst, ctypes.byref(count), None) != 0 or count.value == 0:
                return []
            handles = (ctypes.c_void_p * count.value)()
            if vk.vkEnumeratePhysicalDevices(inst, ctypes.byref(count), handles) != 0:
                return []
            vk.vkGetPhysicalDeviceProperties2.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(_VkPhysDevProps2),
            ]
            vk.vkGetPhysicalDeviceProperties2.restype = None
            vk.vkGetPhysicalDeviceMemoryProperties.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(_VkPhysDevMemProps),
            ]
            vk.vkGetPhysicalDeviceMemoryProperties.restype = None

            out: list[dict[str, Any]] = []
            for idx in range(count.value):
                id_props = _VkPhysDevIDProps(sType=_VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES)
                props2 = _VkPhysDevProps2(
                    sType=_VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
                    pNext=ctypes.addressof(id_props),
                )
                vk.vkGetPhysicalDeviceProperties2(handles[idx], ctypes.byref(props2))
                dev_type = int(props2.properties.deviceType)
                if dev_type not in (_VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU, _VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU):
                    continue
                mem_props = _VkPhysDevMemProps()
                vk.vkGetPhysicalDeviceMemoryProperties(handles[idx], ctypes.byref(mem_props))
                heap_count = min(16, int(mem_props.memoryHeapCount))
                total_mb = max(
                    (
                        int(mem_props.memoryHeaps[h].size) // (1024 * 1024)
                        for h in range(heap_count)
                        if int(mem_props.memoryHeaps[h].flags) & 0x1
                    ),
                    default=0,
                )
                vendor_id = int(props2.properties.vendorID)
                vendor = _DXGI_VENDOR_MAP.get(vendor_id, f"0x{vendor_id:04x}")
                name = bytes(props2.properties.deviceName).split(b"\x00", 1)[0].decode("utf-8", errors="replace").strip()
                if int(id_props.deviceLUIDValid) != 0:
                    luid_bytes = bytes(id_props.deviceLUID)
                    low = int.from_bytes(luid_bytes[:4], "little", signed=False)
                    high = int.from_bytes(luid_bytes[4:8], "little", signed=True)
                    device_id = f"luid:{high}:{low}"
                else:
                    device_id = f"vk:{bytes(id_props.deviceUUID).hex()}"
                out.append(
                    {
                        "name": name or f"GPU ({vendor})",
                        "vendor_id": vendor_id,
                        "vendor": vendor,
                        "device_type": dev_type,
                        "total_mb": total_mb,
                        "device_id": device_id,
                    }
                )
            return out
        finally:
            vk.vkDestroyInstance(inst, None)
    except Exception:
        logger.debug("Windows Vulkan physical device query unavailable", exc_info=True)
        return []


def _filter_dxgi_adapters_by_vulkan(
    dxgi_adapters: list[dict[str, Any]],
    vk_devices: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Drop Windows Indirect Display Driver (IDD) virtual display clones using physical Vulkan LUIDs."""
    if not vk_devices:
        return list(dxgi_adapters)
    if any(not str(dev.get("device_id") or "").startswith("luid:") for dev in vk_devices):
        return list(dxgi_adapters)
    vk_luid_map = {str(dev["device_id"]): dev for dev in vk_devices}

    matched: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for item in dxgi_adapters:
        did = str(item.get("device_id") or "")
        if did in vk_luid_map and did not in seen_ids:
            seen_ids.add(did)
            matched.append(item)
    for did, vk_dev in vk_luid_map.items():
        if did in seen_ids:
            continue
        total_mb = max(0, int(vk_dev.get("total_mb", 0) or 0))
        if int(vk_dev.get("device_type", 0) or 0) == _VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU and total_mb > 0:
            seen_ids.add(did)
            matched.append(
                {
                    "name": str(vk_dev.get("name") or f"GPU ({vk_dev.get('vendor') or 'unknown'})"),
                    "vendor_id": int(vk_dev.get("vendor_id", 0) or 0),
                    "vendor": str(vk_dev.get("vendor") or "unknown"),
                    "total_mb": total_mb,
                    "free_mb": total_mb,
                    "used_mb": 0,
                    "device_id": did,
                }
            )
    return matched if matched else list(dxgi_adapters)


def _enum_dxgi_hardware_adapters() -> list[dict[str, Any]]:
    """Enumerate Windows hardware display adapters via `dxgi.dll` without loading workspace DLLs."""
    if os.name != "nt":
        return []
    try:
        from ctypes import wintypes

        class _GUID(ctypes.Structure):
            _fields_ = [
                ("Data1", ctypes.c_uint32),
                ("Data2", ctypes.c_uint16),
                ("Data3", ctypes.c_uint16),
                ("Data4", ctypes.c_ubyte * 8),
            ]

        class _LUID(ctypes.Structure):
            _fields_ = [
                ("LowPart", wintypes.DWORD),
                ("HighPart", wintypes.LONG),
            ]

        class _DXGI_ADAPTER_DESC1(ctypes.Structure):
            _fields_ = [
                ("Description", ctypes.c_wchar * 128),
                ("VendorId", ctypes.c_uint),
                ("DeviceId", ctypes.c_uint),
                ("SubSysId", ctypes.c_uint),
                ("Revision", ctypes.c_uint),
                ("DedicatedVideoMemory", ctypes.c_size_t),
                ("DedicatedSystemMemory", ctypes.c_size_t),
                ("SharedSystemMemory", ctypes.c_size_t),
                ("AdapterLuid", _LUID),
                ("Flags", ctypes.c_uint),
            ]

        class _DXGI_QUERY_VIDEO_MEMORY_INFO(ctypes.Structure):
            _fields_ = [
                ("Budget", ctypes.c_uint64),
                ("CurrentUsage", ctypes.c_uint64),
                ("AvailableForReservation", ctypes.c_uint64),
                ("CurrentReservation", ctypes.c_uint64),
            ]

        iid_factory1 = _GUID(
            0x770AAE78,
            0xF26F,
            0x4DBA,
            (ctypes.c_ubyte * 8)(0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87),
        )
        iid_adapter3 = _GUID(
            0x645967A4,
            0x1392,
            0x4310,
            (ctypes.c_ubyte * 8)(0xA7, 0x98, 0x80, 0x53, 0xCE, 0x3E, 0x93, 0xFD),
        )

        dxgi = ctypes.WinDLL("dxgi")
        dxgi.CreateDXGIFactory1.argtypes = [ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p)]
        dxgi.CreateDXGIFactory1.restype = ctypes.c_long

        factory = ctypes.c_void_p(0)
        hr = dxgi.CreateDXGIFactory1(ctypes.byref(iid_factory1), ctypes.byref(factory))
        if hr != 0 or not factory.value:
            return []

        raw_records: list[dict[str, Any]] = []
        f_vtbl = ctypes.cast(
            ctypes.cast(factory, ctypes.POINTER(ctypes.c_void_p))[0],
            ctypes.POINTER(ctypes.c_void_p),
        )
        enum_adapters1 = ctypes.WINFUNCTYPE(
            ctypes.c_long, ctypes.c_void_p, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)
        )(f_vtbl[12])
        factory_release = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(f_vtbl[2])

        try:
            idx = 0
            while True:
                adapter = ctypes.c_void_p(0)
                if enum_adapters1(factory, idx, ctypes.byref(adapter)) != 0 or not adapter.value:
                    break
                a_vtbl = ctypes.cast(
                    ctypes.cast(adapter, ctypes.POINTER(ctypes.c_void_p))[0],
                    ctypes.POINTER(ctypes.c_void_p),
                )
                query_interface = ctypes.WINFUNCTYPE(
                    ctypes.c_long,
                    ctypes.c_void_p,
                    ctypes.POINTER(_GUID),
                    ctypes.POINTER(ctypes.c_void_p),
                )(a_vtbl[0])
                adapter_release = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(a_vtbl[2])
                get_desc1 = ctypes.WINFUNCTYPE(
                    ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(_DXGI_ADAPTER_DESC1)
                )(a_vtbl[10])
                try:
                    desc = _DXGI_ADAPTER_DESC1()
                    if get_desc1(adapter, ctypes.byref(desc)) == 0:
                        budget_bytes = 0
                        cur_usage_bytes = 0
                        adapter3 = ctypes.c_void_p(0)
                        if (
                            query_interface(adapter, ctypes.byref(iid_adapter3), ctypes.byref(adapter3)) == 0
                            and adapter3.value
                        ):
                            a3_vtbl = ctypes.cast(
                                ctypes.cast(adapter3, ctypes.POINTER(ctypes.c_void_p))[0],
                                ctypes.POINTER(ctypes.c_void_p),
                            )
                            a3_release = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(a3_vtbl[2])
                            query_vmem = ctypes.WINFUNCTYPE(
                                ctypes.c_long,
                                ctypes.c_void_p,
                                ctypes.c_uint,
                                ctypes.c_int,
                                ctypes.POINTER(_DXGI_QUERY_VIDEO_MEMORY_INFO),
                            )(a3_vtbl[14])
                            try:
                                mem = _DXGI_QUERY_VIDEO_MEMORY_INFO()
                                if query_vmem(adapter3, 0, 0, ctypes.byref(mem)) == 0:
                                    budget_bytes = int(mem.Budget)
                                    cur_usage_bytes = int(mem.CurrentUsage)
                            finally:
                                a3_release(adapter3)

                        raw_records.append(
                            {
                                "name": str(desc.Description).strip(),
                                "vendor_id": int(desc.VendorId),
                                "flags": int(desc.Flags),
                                "luid": (int(desc.AdapterLuid.LowPart), int(desc.AdapterLuid.HighPart)),
                                "dedicated_bytes": int(desc.DedicatedVideoMemory),
                                "budget_bytes": budget_bytes,
                                "current_usage_bytes": cur_usage_bytes,
                            }
                        )
                finally:
                    adapter_release(adapter)
                idx += 1
        finally:
            factory_release(factory)

        normalized = _normalize_dxgi_adapters(raw_records)
        return _filter_dxgi_adapters_by_vulkan(normalized, _enum_vulkan_physical_devices())
    except Exception:
        logger.debug("Windows DXGI GPU enumeration unavailable", exc_info=True)
        return []


def vulkan_device_rank(total_mb: int, vendor_rank: int) -> tuple[int, int, int]:
    """Shared Vulkan ranking key: GiB tier first, then vendor preference (AMD > Intel > other), then exact MiB."""
    mb = max(0, int(total_mb))
    return (round(mb / 1024.0), int(vendor_rank), mb)


def _vulkan_dxgi_sort_key(item: dict[str, Any]) -> tuple[int, int, int]:
    total_mb = int(item.get("total_mb", 0) or 0)
    vendor = str(item.get("vendor") or "").lower()
    vendor_rank = 2 if vendor == "amd" else (1 if vendor == "intel" else 0)
    return vulkan_device_rank(total_mb, vendor_rank)


def probe_vulkan_gpus(*, include_non_amd: bool = False) -> list[GpuDeviceInfo]:
    """Return hardware GPUs eligible for the Vulkan backend."""
    raw_items = list(_enum_dxgi_hardware_adapters())
    if include_non_amd:
        hw_items = raw_items
    else:
        hw_items = [
            item
            for item in raw_items
            if item.get("vendor") == "amd"
            or (
                item.get("vendor") == "intel"
                and int(item.get("total_mb", 0) or 0) >= _INTEL_DISCRETE_MIN_VRAM_MB
            )
        ]
    hw_items.sort(key=_vulkan_dxgi_sort_key, reverse=True)
    return [
        GpuDeviceInfo(
            index=idx,
            name=str(item["name"]),
            total_mb=int(item["total_mb"]),
            free_mb=int(item["free_mb"]),
            used_mb=int(item["used_mb"]),
            driver_version="",
            backend="vulkan",
            vendor=str(item.get("vendor") or "unknown"),
            device_id=str(item.get("device_id") or ""),
        )
        for idx, item in enumerate(hw_items)
    ]


def resolve_gpu_backend_preference(snapshot: Any | None = None) -> str:
    """Resolve configured `GPU_BACKEND` preference (`auto` | `cuda` | `vulkan`)."""
    raw: Any = "auto"
    if snapshot is not None and hasattr(snapshot, "get"):
        raw = snapshot.get("GPU_BACKEND", "auto")
    else:
        raw = os.getenv("GPU_BACKEND", "auto")
    cleaned = str(raw or "auto").strip().lower()
    return cleaned if cleaned in ("auto", "cuda", "vulkan") else "auto"


def ggml_device_to_gpu_info(dev: dict[str, Any], *, index: int = 0) -> GpuDeviceInfo:
    """Convert an enumerated `ggml` discrete device dict into a unified `GpuDeviceInfo`."""
    name = str(dev.get("description") or dev.get("name") or "").strip()
    runtime_name = str(dev.get("name") or "").strip()
    backend = str(dev.get("backend") or ("vulkan" if runtime_name.upper().startswith("VULKAN") else "cuda")).lower()
    low = name.lower()
    if "amd" in low or "radeon" in low:
        vendor = "amd"
    elif "nvidia" in low or "geforce" in low or "rtx" in low or "gtx" in low or backend == "cuda":
        vendor = "nvidia"
    elif "intel" in low or "arc" in low:
        vendor = "intel"
    else:
        vendor = "unknown"
    total_mb = max(0, int(dev.get("total_mb", 0) or 0))
    free_mb = (
        max(0, min(total_mb, int(dev.get("free_mb", 0) or 0)))
        if total_mb > 0
        else max(0, int(dev.get("free_mb", 0) or 0))
    )
    used_mb = max(0, total_mb - free_mb)
    return GpuDeviceInfo(
        index=index,
        name=name or runtime_name,
        total_mb=total_mb,
        free_mb=free_mb,
        used_mb=used_mb,
        driver_version="",
        backend=backend,
        vendor=vendor,
        runtime_name=runtime_name,
        memory_kind="dedicated",
    )


def _legacy_nvidia_as_vulkan(nv_gpus: list[GpuDeviceInfo]) -> list[GpuDeviceInfo]:
    """Convert pre-Turing NVIDIA GPUs (compute_cap < 7.5) into Vulkan fallback candidates."""
    ordered = sorted(nv_gpus, key=lambda g: g.total_mb, reverse=True)
    return [
        GpuDeviceInfo(
            index=idx,
            name=g.name,
            total_mb=g.total_mb,
            free_mb=g.free_mb,
            used_mb=g.used_mb,
            driver_version=g.driver_version,
            backend="vulkan",
            vendor="nvidia",
            runtime_name=g.runtime_name,
            memory_kind=g.memory_kind,
            compute_cap=g.compute_cap,
            device_id=g.device_id,
        )
        for idx, g in enumerate(ordered)
    ]


def probe_gpus(snapshot: Any | None = None) -> list[GpuDeviceInfo]:
    """Discover eligible GPUs according to `GPU_BACKEND` (`auto`: CUDA 13 NVIDIA first, else Vulkan fallback)."""
    pref = resolve_gpu_backend_preference(snapshot)
    if pref == "cuda":
        return probe_nvidia_gpus()
    if pref == "vulkan":
        return probe_vulkan_gpus(include_non_amd=True)
    nv = probe_nvidia_gpus()
    nv_cuda13 = [g for g in nv if supports_cuda13(g)]
    if nv_cuda13:
        return nv_cuda13
    if nv:
        vk_all = probe_vulkan_gpus(include_non_amd=True)
        return vk_all if vk_all else _legacy_nvidia_as_vulkan(nv)
    return probe_vulkan_gpus(include_non_amd=False)
