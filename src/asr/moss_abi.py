"""Pinned `ggml-org/llama.cpp` (`b12977`) C ABI structs, DLL loader, and GPU device enumeration."""

from __future__ import annotations

import ctypes
import logging
import os
import re
import threading
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from core.gpu import GGML_BACKEND_DEVICE_TYPE_GPU
from core.llama_runtime import PINNED_LLAMACPP_ABI_TAG, PINNED_LLAMACPP_VERSION

logger = logging.getLogger(__name__)

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_BF16 = 30

GGML_STATUS_SUCCESS = 0
LLAMA_PROCESS_TYPE_DECODE = 1
LLAMA_FLASH_ATTN_TYPE_ENABLED = 1
LLAMA_SPLIT_MODE_NONE = 0

_DLL_LOCK = threading.Lock()
_REGISTERED_DLL_DIRS: dict[str, Any] = {}


class _ContextOomError(RuntimeError):
    """Raised when llama_init_from_model fails to allocate a GPU context."""


_FATAL_GPU_ERROR_MARKERS = (
    "illegal memory access",
    "device-side assert",
    "device lost",
    "devicelost",
    "error_device_lost",
    "invalid device",
    "access violation",
)
_FATAL_GPU_WORD_RE = re.compile(r"\babi\b", re.IGNORECASE)

_CONTEXT_OOM_MARKERS = (
    "out of memory",
    "out_of_device_memory",
    "outofdevicememory",
    "failed to allocate",
    "unable to allocate",
    "insufficient memory",
    "bad_alloc",
    "oom",
)


def _has_fatal_gpu_marker(text: str) -> bool:
    low = (text or "").lower()
    if any(tok in low for tok in _FATAL_GPU_ERROR_MARKERS):
        return True
    return bool(_FATAL_GPU_WORD_RE.search(low))


def _is_context_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, _ContextOomError):
        return True
    if not isinstance(exc, RuntimeError):
        return False
    msg = str(exc).lower()
    if _has_fatal_gpu_marker(msg):
        return False
    return any(tok in msg for tok in _CONTEXT_OOM_MARKERS)


class GgmlInitParams(ctypes.Structure):
    _fields_ = [
        ("mem_size", ctypes.c_size_t),
        ("mem_buffer", ctypes.c_void_p),
        ("no_alloc", ctypes.c_bool),
    ]


class GgufInitParams(ctypes.Structure):
    _fields_ = [
        ("no_alloc", ctypes.c_bool),
        ("ctx", ctypes.POINTER(ctypes.c_void_p)),
    ]


class LlamaModelParams(ctypes.Structure):
    _fields_ = [
        ("devices", ctypes.c_void_p),
        ("tensor_buft_overrides", ctypes.c_void_p),
        ("n_gpu_layers", ctypes.c_int32),
        ("split_mode", ctypes.c_int32),
        ("load_mode", ctypes.c_int32),
        ("lazy_mode", ctypes.c_int32),
        ("main_gpu", ctypes.c_int32),
        ("tensor_split", ctypes.c_void_p),
        ("progress_callback", ctypes.c_void_p),
        ("progress_callback_user_data", ctypes.c_void_p),
        ("kv_overrides", ctypes.c_void_p),
        ("vocab_only", ctypes.c_bool),
        ("check_tensors", ctypes.c_bool),
        ("use_extra_bufts", ctypes.c_bool),
        ("no_host", ctypes.c_bool),
        ("no_alloc", ctypes.c_bool),
        ("load_mtp", ctypes.c_bool),
    ]


class LlamaContextParams(ctypes.Structure):
    _fields_ = [
        ("n_ctx", ctypes.c_uint32),
        ("n_batch", ctypes.c_uint32),
        ("n_ubatch", ctypes.c_uint32),
        ("n_seq_max", ctypes.c_uint32),
        ("n_rs_seq", ctypes.c_uint32),
        ("n_outputs_max", ctypes.c_uint32),
        ("n_outputs_max_per_seq", ctypes.c_uint32),
        ("n_threads", ctypes.c_int32),
        ("n_threads_batch", ctypes.c_int32),
        ("ctx_type", ctypes.c_int32),
        ("rope_scaling_type", ctypes.c_int32),
        ("pooling_type", ctypes.c_int32),
        ("attention_type", ctypes.c_int32),
        ("flash_attn_type", ctypes.c_int32),
        ("rope_freq_base", ctypes.c_float),
        ("rope_freq_scale", ctypes.c_float),
        ("yarn_ext_factor", ctypes.c_float),
        ("yarn_attn_factor", ctypes.c_float),
        ("yarn_beta_fast", ctypes.c_float),
        ("yarn_beta_slow", ctypes.c_float),
        ("yarn_orig_ctx", ctypes.c_uint32),
        ("cb_eval", ctypes.c_void_p),
        ("cb_eval_user_data", ctypes.c_void_p),
        ("type_k", ctypes.c_int32),
        ("type_v", ctypes.c_int32),
        ("moe_cache_size", ctypes.c_size_t),
        ("moe_cache_cpu_share", ctypes.c_float),
        ("abort_callback", ctypes.c_void_p),
        ("abort_callback_data", ctypes.c_void_p),
        ("embeddings", ctypes.c_bool),
        ("offload_kqv", ctypes.c_bool),
        ("no_perf", ctypes.c_bool),
        ("op_offload", ctypes.c_bool),
        ("swa_full", ctypes.c_bool),
        ("kv_unified", ctypes.c_bool),
        ("samplers", ctypes.c_void_p),
        ("n_samplers", ctypes.c_size_t),
        ("ctx_other", ctypes.c_void_p),
    ]


class LlamaEmbd(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.POINTER(ctypes.c_float)),
        ("n_rows", ctypes.c_size_t),
        ("n_embd", ctypes.c_size_t),
    ]


_LOG_CALLBACK_TYPE = ctypes.CFUNCTYPE(
    None, ctypes.c_int32, ctypes.c_char_p, ctypes.c_void_p
)

_RECENT_LLAMA_ERRORS: deque[str] = deque(maxlen=8)
_FIRST_FATAL_LLAMA_ERROR: str = ""
_LLAMA_VERBOSE = False


def clear_llama_error_log() -> None:
    global _FIRST_FATAL_LLAMA_ERROR
    _RECENT_LLAMA_ERRORS.clear()
    _FIRST_FATAL_LLAMA_ERROR = ""


def get_llama_error_state() -> tuple[str, str]:
    return (_FIRST_FATAL_LLAMA_ERROR, " | ".join(_RECENT_LLAMA_ERRORS))


def _llama_log_callback(level: int, text: bytes, _user_data: ctypes.c_void_p) -> None:
    global _FIRST_FATAL_LLAMA_ERROR
    if not text:
        return
    try:
        msg = text.decode("utf-8", "replace").rstrip()
        if not msg:
            return
        if level == 4:
            _RECENT_LLAMA_ERRORS.append(msg)
            if not _FIRST_FATAL_LLAMA_ERROR and _has_fatal_gpu_marker(msg):
                _FIRST_FATAL_LLAMA_ERROR = msg
            logger.error("[llama.cpp] %s", msg)
        elif _LLAMA_VERBOSE:
            logger.info("[llama.cpp] %s", msg)
    except Exception:
        pass


_LLAMA_LOG_CB = _LOG_CALLBACK_TYPE(_llama_log_callback)


def _shared_lib_names() -> tuple[str, str, str]:
    return ("ggml-base.dll", "ggml.dll", "llama.dll")


def _decode_raw_tensor_f32(raw: bytes, ggml_type: int, shape: tuple[int, int]) -> np.ndarray:
    expected_elems = shape[0] * shape[1]
    if ggml_type == GGML_TYPE_F32:
        arr = np.frombuffer(raw, dtype=np.float32)
    elif ggml_type == GGML_TYPE_F16:
        arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
    elif ggml_type == GGML_TYPE_BF16:
        u16 = np.frombuffer(raw, dtype=np.uint16)
        u32 = u16.astype(np.uint32) << 16
        arr = u32.view(np.float32)
    else:
        raise RuntimeError(f"Unsupported digit_embd ggml tensor type: {ggml_type}")
    if arr.size != expected_elems:
        raise RuntimeError(
            f"digit_embd element count mismatch: got {arr.size}, expected {expected_elems}"
        )
    return arr.reshape(shape).copy()


class _GgmlLlamaLibs:
    """Loader for `ggml-org/llama.cpp` (b12977) shared libs (backends initialized once per dir)."""

    _backends_loaded_from: str = ""

    def __init__(self, runtime_dir: Path) -> None:
        self.runtime_dir = Path(runtime_dir).resolve()
        rt_str = str(self.runtime_dir)

        if os.name == "nt" and hasattr(os, "add_dll_directory"):
            with _DLL_LOCK:
                if rt_str not in _REGISTERED_DLL_DIRS:
                    _REGISTERED_DLL_DIRS[rt_str] = os.add_dll_directory(rt_str)

        current_path = os.environ.get("PATH", "")
        if rt_str not in current_path.split(os.pathsep):
            os.environ["PATH"] = rt_str + os.pathsep + current_path

        base_name, ggml_name, llama_name = _shared_lib_names()
        for name in (base_name, ggml_name, llama_name):
            candidate = self.runtime_dir / name
            if not candidate.is_file():
                raise FileNotFoundError(
                    f"受管 llama.cpp 运行时目录缺少必要共享库 {name}：{self.runtime_dir}"
                )

        self.ggml_base = ctypes.CDLL(str(self.runtime_dir / base_name))
        self.ggml = ctypes.CDLL(str(self.runtime_dir / ggml_name))
        self.llama = ctypes.CDLL(str(self.runtime_dir / llama_name))
        self._bind_signatures()
        self._verify_abi()

        global _LLAMA_VERBOSE
        _LLAMA_VERBOSE = os.getenv("MOSS_GGML_VERBOSE", "0").strip() == "1"
        self.llama.llama_log_set(_LLAMA_LOG_CB, None)

        with _DLL_LOCK:
            if _GgmlLlamaLibs._backends_loaded_from != rt_str:
                self.ggml.ggml_backend_load_all_from_path(rt_str.encode("utf-8"))
                self.llama.llama_backend_init()
                _GgmlLlamaLibs._backends_loaded_from = rt_str

    def _bind_signatures(self) -> None:
        b = self.ggml_base
        g = self.ggml
        l = self.llama
        c_vp = ctypes.c_void_p
        c_i32 = ctypes.c_int32
        c_i64 = ctypes.c_int64
        c_u32 = ctypes.c_uint32
        c_sz = ctypes.c_size_t
        c_f32 = ctypes.c_float
        c_b = ctypes.c_bool
        c_cp = ctypes.c_char_p

        g.ggml_backend_load_all_from_path.argtypes = [c_cp]
        g.ggml_backend_load_all_from_path.restype = None
        g.ggml_backend_dev_count.argtypes = []
        g.ggml_backend_dev_count.restype = c_sz
        g.ggml_backend_dev_get.argtypes = [c_sz]
        g.ggml_backend_dev_get.restype = c_vp

        b.ggml_backend_dev_name.argtypes = [c_vp]
        b.ggml_backend_dev_name.restype = c_cp
        b.ggml_backend_dev_description.argtypes = [c_vp]
        b.ggml_backend_dev_description.restype = c_cp
        b.ggml_backend_dev_memory.argtypes = [c_vp, ctypes.POINTER(c_sz), ctypes.POINTER(c_sz)]
        b.ggml_backend_dev_memory.restype = None
        b.ggml_backend_dev_type.argtypes = [c_vp]
        b.ggml_backend_dev_type.restype = c_i32
        b.ggml_backend_dev_init.argtypes = [c_vp, c_cp]
        b.ggml_backend_dev_init.restype = c_vp
        b.ggml_backend_free.argtypes = [c_vp]
        b.ggml_backend_free.restype = None
        b.ggml_backend_get_default_buffer_type.argtypes = [c_vp]
        b.ggml_backend_get_default_buffer_type.restype = c_vp
        b.ggml_backend_alloc_ctx_tensors.argtypes = [c_vp, c_vp]
        b.ggml_backend_alloc_ctx_tensors.restype = c_vp
        b.ggml_backend_buffer_free.argtypes = [c_vp]
        b.ggml_backend_buffer_free.restype = None
        b.ggml_backend_buffer_set_usage.argtypes = [c_vp, c_i32]
        b.ggml_backend_buffer_set_usage.restype = None
        b.ggml_backend_tensor_set.argtypes = [c_vp, c_vp, c_sz, c_sz]
        b.ggml_backend_tensor_set.restype = None
        b.ggml_backend_tensor_get.argtypes = [c_vp, c_vp, c_sz, c_sz]
        b.ggml_backend_tensor_get.restype = None
        b.ggml_backend_graph_compute.argtypes = [c_vp, c_vp]
        b.ggml_backend_graph_compute.restype = c_i32
        b.ggml_backend_synchronize.argtypes = [c_vp]
        b.ggml_backend_synchronize.restype = None

        b.ggml_gallocr_new.argtypes = [c_vp]
        b.ggml_gallocr_new.restype = c_vp
        b.ggml_gallocr_free.argtypes = [c_vp]
        b.ggml_gallocr_free.restype = None
        b.ggml_gallocr_alloc_graph.argtypes = [c_vp, c_vp]
        b.ggml_gallocr_alloc_graph.restype = c_b

        b.gguf_init_from_file.argtypes = [c_cp, GgufInitParams]
        b.gguf_init_from_file.restype = c_vp
        b.gguf_free.argtypes = [c_vp]
        b.gguf_free.restype = None
        b.gguf_get_data_offset.argtypes = [c_vp]
        b.gguf_get_data_offset.restype = c_sz
        b.gguf_get_n_tensors.argtypes = [c_vp]
        b.gguf_get_n_tensors.restype = c_i64
        b.gguf_get_tensor_name.argtypes = [c_vp, c_i64]
        b.gguf_get_tensor_name.restype = c_cp
        b.gguf_get_tensor_offset.argtypes = [c_vp, c_i64]
        b.gguf_get_tensor_offset.restype = c_sz
        b.gguf_get_tensor_size.argtypes = [c_vp, c_i64]
        b.gguf_get_tensor_size.restype = c_sz
        b.gguf_get_tensor_type.argtypes = [c_vp, c_i64]
        b.gguf_get_tensor_type.restype = c_i32
        b.gguf_find_key.argtypes = [c_vp, c_cp]
        b.gguf_find_key.restype = c_i64
        b.gguf_get_val_u32.argtypes = [c_vp, c_i64]
        b.gguf_get_val_u32.restype = c_u32
        b.gguf_get_val_f32.argtypes = [c_vp, c_i64]
        b.gguf_get_val_f32.restype = c_f32

        b.ggml_init.argtypes = [GgmlInitParams]
        b.ggml_init.restype = c_vp
        b.ggml_free.argtypes = [c_vp]
        b.ggml_free.restype = None
        b.ggml_tensor_overhead.argtypes = []
        b.ggml_tensor_overhead.restype = c_sz
        b.ggml_graph_overhead_custom.argtypes = [c_sz, c_b]
        b.ggml_graph_overhead_custom.restype = c_sz
        b.ggml_get_tensor.argtypes = [c_vp, c_cp]
        b.ggml_get_tensor.restype = c_vp
        b.ggml_new_tensor_2d.argtypes = [c_vp, c_i32, c_i64, c_i64]
        b.ggml_new_tensor_2d.restype = c_vp
        b.ggml_set_input.argtypes = [c_vp]
        b.ggml_set_input.restype = None
        b.ggml_set_output.argtypes = [c_vp]
        b.ggml_set_output.restype = None
        b.ggml_new_graph_custom.argtypes = [c_vp, c_sz, c_b]
        b.ggml_new_graph_custom.restype = c_vp
        b.ggml_build_forward_expand.argtypes = [c_vp, c_vp]
        b.ggml_build_forward_expand.restype = None

        b.ggml_conv_1d.argtypes = [c_vp, c_vp, c_vp, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        b.ggml_conv_1d.restype = c_vp
        b.ggml_add.argtypes = [c_vp, c_vp, c_vp]
        b.ggml_add.restype = c_vp
        b.ggml_mul.argtypes = [c_vp, c_vp, c_vp]
        b.ggml_mul.restype = c_vp
        b.ggml_mul_mat.argtypes = [c_vp, c_vp, c_vp]
        b.ggml_mul_mat.restype = c_vp
        b.ggml_norm.argtypes = [c_vp, c_vp, c_f32]
        b.ggml_norm.restype = c_vp
        b.ggml_gelu_erf.argtypes = [c_vp, c_vp]
        b.ggml_gelu_erf.restype = c_vp
        b.ggml_silu.argtypes = [c_vp, c_vp]
        b.ggml_silu.restype = c_vp
        b.ggml_transpose.argtypes = [c_vp, c_vp]
        b.ggml_transpose.restype = c_vp
        b.ggml_cont.argtypes = [c_vp, c_vp]
        b.ggml_cont.restype = c_vp
        b.ggml_reshape_2d.argtypes = [c_vp, c_vp, c_i64, c_i64]
        b.ggml_reshape_2d.restype = c_vp
        b.ggml_reshape_3d.argtypes = [c_vp, c_vp, c_i64, c_i64, c_i64]
        b.ggml_reshape_3d.restype = c_vp
        b.ggml_permute.argtypes = [
            c_vp,
            c_vp,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        b.ggml_permute.restype = c_vp
        b.ggml_soft_max_ext.argtypes = [c_vp, c_vp, c_vp, c_f32, c_f32]
        b.ggml_soft_max_ext.restype = c_vp

        l.llama_log_set.argtypes = [_LOG_CALLBACK_TYPE, c_vp]
        l.llama_log_set.restype = None
        l.llama_backend_init.argtypes = []
        l.llama_backend_init.restype = None
        l.llama_supports_gpu_offload.argtypes = []
        l.llama_supports_gpu_offload.restype = c_b
        l.llama_model_default_params.argtypes = []
        l.llama_model_default_params.restype = LlamaModelParams
        l.llama_context_default_params.argtypes = []
        l.llama_context_default_params.restype = LlamaContextParams
        l.llama_model_load_from_file.argtypes = [c_cp, LlamaModelParams]
        l.llama_model_load_from_file.restype = c_vp
        l.llama_model_free.argtypes = [c_vp]
        l.llama_model_free.restype = None
        l.llama_model_get_vocab.argtypes = [c_vp]
        l.llama_model_get_vocab.restype = c_vp
        l.llama_model_n_embd.argtypes = [c_vp]
        l.llama_model_n_embd.restype = c_i32
        l.llama_model_n_ctx_train.argtypes = [c_vp]
        l.llama_model_n_ctx_train.restype = c_i32
        l.llama_init_from_model.argtypes = [c_vp, LlamaContextParams]
        l.llama_init_from_model.restype = c_vp
        l.llama_free.argtypes = [c_vp]
        l.llama_free.restype = None
        l.llama_get_memory.argtypes = [c_vp]
        l.llama_get_memory.restype = c_vp
        l.llama_memory_clear.argtypes = [c_vp, c_b]
        l.llama_memory_clear.restype = None
        l.llama_memory_seq_rm.argtypes = [c_vp, c_i32, c_i32, c_i32]
        l.llama_memory_seq_rm.restype = c_b

        l.llama_batch_ext_init.argtypes = [c_vp]
        l.llama_batch_ext_init.restype = c_vp
        l.llama_batch_ext_free.argtypes = [c_vp]
        l.llama_batch_ext_free.restype = None
        l.llama_batch_ext_clear.argtypes = [c_vp]
        l.llama_batch_ext_clear.restype = None
        l.llama_batch_ext_add_token.argtypes = [c_vp, c_i32, c_i32]
        l.llama_batch_ext_add_token.restype = c_i32
        l.llama_batch_ext_add_embd.argtypes = [c_vp, c_i32, LlamaEmbd]
        l.llama_batch_ext_add_embd.restype = c_i32
        l.llama_batch_ext_set_pos.argtypes = [c_vp, c_i32, ctypes.POINTER(c_i32)]
        l.llama_batch_ext_set_pos.restype = c_b
        l.llama_batch_ext_set_output_logits.argtypes = [c_vp, c_i32, c_b]
        l.llama_batch_ext_set_output_logits.restype = c_b
        l.llama_process.argtypes = [c_vp, c_i32, c_vp]
        l.llama_process.restype = c_i32
        l.llama_get_logits_ith.argtypes = [c_vp, c_i32]
        l.llama_get_logits_ith.restype = ctypes.POINTER(c_f32)

        l.llama_vocab_n_tokens.argtypes = [c_vp]
        l.llama_vocab_n_tokens.restype = c_i32
        l.llama_vocab_get_text.argtypes = [c_vp, c_i32]
        l.llama_vocab_get_text.restype = c_cp
        l.llama_vocab_is_eog.argtypes = [c_vp, c_i32]
        l.llama_vocab_is_eog.restype = c_b
        l.llama_vocab_is_control.argtypes = [c_vp, c_i32]
        l.llama_vocab_is_control.restype = c_b
        l.llama_tokenize.argtypes = [
            c_vp,
            c_cp,
            c_i32,
            ctypes.POINTER(c_i32),
            c_i32,
            c_b,
            c_b,
        ]
        l.llama_tokenize.restype = c_i32
        l.llama_token_to_piece.argtypes = [
            c_vp,
            c_i32,
            ctypes.c_char_p,
            c_i32,
            c_i32,
            c_b,
        ]
        l.llama_token_to_piece.restype = c_i32

    def _verify_abi(self) -> None:
        mp = self.llama.llama_model_default_params()
        cp = self.llama.llama_context_default_params()
        if (
            mp.main_gpu != 0
            or mp.vocab_only is not False
            or cp.n_ctx != 512
            or cp.offload_kqv is not True
        ):
            raise RuntimeError(
                f"llama.dll C ABI 与锁定版本 {PINNED_LLAMACPP_VERSION} ({PINNED_LLAMACPP_ABI_TAG}) 不一致；"
                "请删除 models/runtime/llama-cpp 后重新自动安装受管运行库。"
            )


def _collect_ggml_gpu_devices(libs: _GgmlLlamaLibs) -> list[tuple[dict[str, Any], Any]]:
    """Collect discrete `GGML_BACKEND_DEVICE_TYPE_GPU` `(info, dev_handle)` pairs from loaded libs."""
    b = libs.ggml_base
    g = libs.ggml
    out: list[tuple[dict[str, Any], Any]] = []
    n_devs = int(g.ggml_backend_dev_count())
    for i in range(n_devs):
        dev = g.ggml_backend_dev_get(i)
        dtype = int(b.ggml_backend_dev_type(dev))
        if dtype != GGML_BACKEND_DEVICE_TYPE_GPU:
            continue
        name = (b.ggml_backend_dev_name(dev) or b"").decode("utf-8", "replace").strip()
        upper_name = name.upper()
        if upper_name.startswith("CUDA"):
            backend = "cuda"
        elif upper_name.startswith("VULKAN"):
            backend = "vulkan"
        else:
            continue
        desc = (b.ggml_backend_dev_description(dev) or b"").decode("utf-8", "replace").strip()
        free_b = ctypes.c_size_t(0)
        tot_b = ctypes.c_size_t(0)
        b.ggml_backend_dev_memory(dev, ctypes.byref(free_b), ctypes.byref(tot_b))
        out.append(
            (
                {
                    "name": name,
                    "description": desc,
                    "type": dtype,
                    "backend": backend,
                    "total_mb": int(tot_b.value // (1024 * 1024)),
                    "free_mb": int(free_b.value // (1024 * 1024)),
                },
                dev,
            )
        )
    return out


def enumerate_ggml_gpu_devices(runtime_dir: Path) -> list[dict[str, Any]]:
    """Enumerate discrete `GGML_BACKEND_DEVICE_TYPE_GPU` CUDA/Vulkan devices from `runtime_dir`."""
    return [info for info, _dev in _collect_ggml_gpu_devices(_GgmlLlamaLibs(runtime_dir))]
