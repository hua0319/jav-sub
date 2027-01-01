"""Structured application errors, cancellation, and fatal GPU failure detection."""

from __future__ import annotations

import re
from typing import Any

import httpx

_CREDENTIAL_URL_RE = re.compile(r"((?:https?|socks[45][ah]?)://)([^/\s:@]+:[^/\s@]+@)", re.I)
_BEARER_TOKEN_RE = re.compile(r"(?i)\b(Bearer\s+)([^\s\"',;)}\]]+)")
_QUERY_SECRET_RE = re.compile(
    r"(?i)([?&](?:api[_-]?key|access[_-]?token|auth[_-]?token|token|key)=)([^&\s\"',;)}\]]+)"
)
_SK_KEY_RE = re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b")
_HTTPX_MDN_SUFFIX_RE = re.compile(
    r"\s*For more information check:\s*https?://developer\.mozilla\.org/\S+",
    re.I,
)


def redact_url_credentials(text: str) -> str:
    return _CREDENTIAL_URL_RE.sub(r"\1***@", str(text or ""))


def redact_sensitive_text(text: str, *, extra_secrets: tuple[str, ...] = ()) -> str:
    cleaned = redact_url_credentials(text)
    for secret in extra_secrets:
        tok = str(secret or "").strip()
        if len(tok) >= 6:
            cleaned = cleaned.replace(tok, "***")
    cleaned = _BEARER_TOKEN_RE.sub(r"\1***", cleaned)
    cleaned = _QUERY_SECRET_RE.sub(r"\1***", cleaned)
    cleaned = _SK_KEY_RE.sub("sk-***", cleaned)
    return cleaned


def _extract_request_secrets(exc: httpx.HTTPStatusError) -> tuple[str, ...]:
    req = getattr(exc, "request", None)
    if req is None:
        return ()
    headers = getattr(req, "headers", None)
    if headers is None:
        return ()
    secrets: list[str] = []
    for hdr_name in ("authorization", "x-api-key", "api-key"):
        val = str(headers.get(hdr_name) or "").strip()
        if not val:
            continue
        if hdr_name == "authorization" and val.lower().startswith("bearer "):
            tok = val[7:].strip()
            if len(tok) >= 6:
                secrets.append(tok)
        elif len(val) >= 6:
            secrets.append(val)
    return tuple(secrets)


def extract_http_error_detail(exc: httpx.HTTPStatusError, *, max_chars: int = 240) -> str:
    """Extract a clean, credential-redacted provider error detail from an HTTPStatusError."""
    resp = exc.response
    detail = ""
    if resp is not None:
        parsed_json = False
        data: Any = None
        try:
            data = resp.json()
            parsed_json = True
        except Exception:
            data = None
        if isinstance(data, dict):
            err = data.get("error")
            if isinstance(err, dict):
                msg = err.get("message") or err.get("detail")
                if isinstance(msg, str) and msg.strip():
                    detail = msg
            elif isinstance(err, str) and err.strip():
                detail = err
            if not detail:
                for key in ("message", "detail"):
                    val = data.get(key)
                    if isinstance(val, str) and val.strip():
                        detail = val
                        break
        if not detail and not parsed_json:
            try:
                content_type = str(resp.headers.get("content-type", "")).lower()
            except Exception:
                content_type = ""
            if "json" not in content_type:
                try:
                    body_text = (resp.text or "").strip()
                except Exception:
                    body_text = ""
                if body_text and not body_text.lstrip().startswith(("<", "{", "[")):
                    detail = body_text
        if not detail:
            reason = (getattr(resp, "reason_phrase", "") or "").strip()
            if reason:
                detail = f"{resp.status_code} {reason}"
    if not detail:
        detail = _HTTPX_MDN_SUFFIX_RE.sub("", str(exc).strip())
    cleaned = redact_sensitive_text(
        re.sub(r"\s+", " ", detail).strip(),
        extra_secrets=_extract_request_secrets(exc),
    )
    if not cleaned:
        cleaned = type(exc).__name__
    return cleaned[:max_chars]


class JobCancelledError(Exception):
    """Raised when a job or stage is cooperatively cancelled."""


class AppError(RuntimeError):
    """Structured error carrying an API/CLI error code and user-facing Chinese message."""

    def __init__(self, code: str, user_message: str) -> None:
        super().__init__(user_message)
        self.code = code
        self.user_message = user_message


class OutputConflictError(AppError):
    def __init__(
        self,
        output_path: str,
        existing_job_id: str | None = None,
        *,
        message: str = "",
    ) -> None:
        super().__init__(
            "OUTPUT_CONFLICT",
            message or f"目标字幕路径正在被其他任务使用：{output_path}",
        )
        self.output_path = output_path
        self.existing_job_id = existing_job_id


class FatalCudaError(AppError):
    def __init__(self, user_message: str) -> None:
        super().__init__("CUDA_FATAL", user_message)


class GpuVramBelowMinimumError(AppError):
    """Raised when a healthy GPU is below the configured minimum VRAM threshold (never isolates GPU)."""

    def __init__(self, user_message: str) -> None:
        super().__init__("GPU_VRAM_BELOW_MINIMUM", user_message)


_NTSTATUS_NAMES: dict[int, tuple[str, str]] = {
    0xC0000005: ("STATUS_ACCESS_VIOLATION", "原生库发生内存访问越界"),
    0xC000001D: ("STATUS_ILLEGAL_INSTRUCTION", "CPU 不支持所需指令集（如 AVX2）"),
    0xC000007B: ("STATUS_INVALID_IMAGE_FORMAT", "32/64 位 DLL 架构不匹配"),
    0xC0000135: ("STATUS_DLL_NOT_FOUND", "缺少必要的运行时 DLL（如显卡驱动、CUDA 或 VC++ 运行库）"),
    0xC0000142: ("STATUS_DLL_INIT_FAILED", "DLL 初始化失败（常见于显卡驱动异常或桌面会话受限）"),
    0xC0000409: ("STATUS_STACK_BUFFER_OVERRUN", "原生库触发栈保护中止"),
}

_FATAL_CUDA_PATTERNS: tuple[str, ...] = (
    "cuda out of memory",
    "out of memory allocating",
    "out of memory creating llama_context",
    "out of memory or invalid gguf",
    "cuda 显存不足",
    "显存不足：",
    "ggml cuda 设备不可用",
    "ggml gpu 设备不可用",
    "已禁用设备回退",
    "无法初始化 ggml cuda",
    "无法初始化 ggml",
    "cuda graph compute failed",
    "graph compute failed",
    "llama_init_from_model",
    "llama_batch_ext",
    "llama_process(",
    "llama_get_logits_ith",
    "cuda error",
    "vulkan error",
    "ggml_vulkan",
    "vk::",
    "outofdevicememory",
    "out_of_device_memory",
    "devicelost",
    "device lost",
    "no vulkan",
    "cublas",
    "illegal memory access",
    "device-side assert",
    "driver version is insufficient",
    "no cuda-capable device",
)


_OOM_ERROR_PATTERNS: tuple[str, ...] = (
    "out of memory",
    "outofdevicememory",
    "out_of_device_memory",
    "显存不足",
    "status=-2",
)


def is_oom_error_text(text: str) -> bool:
    lower = str(text or "").lower()
    return any(pat in lower for pat in _OOM_ERROR_PATTERNS)


def is_fatal_ntstatus_exit_code(exit_code: int | None) -> bool:
    if exit_code is None:
        return False
    return (exit_code & 0xFFFFFFFF) in _NTSTATUS_NAMES


def format_exit_code(exit_code: int | None) -> str:
    if exit_code is None:
        return "running"
    unsigned = exit_code & 0xFFFFFFFF
    if unsigned in _NTSTATUS_NAMES:
        symbol, desc = _NTSTATUS_NAMES[unsigned]
        return f"{exit_code} (0x{unsigned:08X} {symbol}: {desc})"
    if unsigned >= 0x80000000:
        return f"{exit_code} (0x{unsigned:08X})"
    return str(exit_code)


def is_fatal_cuda_error(exc: BaseException | None) -> bool:
    if exc is None:
        return False
    seen: set[int] = set()
    curr: BaseException | None = exc
    while curr is not None and id(curr) not in seen:
        seen.add(id(curr))
        if isinstance(curr, FatalCudaError):
            return True
        msg = str(curr).lower()
        if any(pat in msg for pat in _FATAL_CUDA_PATTERNS):
            return True
        curr = curr.__cause__ or curr.__context__
    return False


def _exception_chain_has_oom(exc: BaseException | None) -> bool:
    seen: set[int] = set()
    curr: BaseException | None = exc
    while curr is not None and id(curr) not in seen:
        seen.add(id(curr))
        if is_oom_error_text(str(curr)):
            return True
        curr = curr.__cause__ or curr.__context__
    return False


def classify_job_error(exc: BaseException) -> tuple[str, str]:
    """Map an exception into ``(error_code, clean_user_message)``."""
    if isinstance(exc, JobCancelledError):
        return ("CANCELLED", "任务已取消")
    if isinstance(exc, AppError):
        return (exc.code, redact_sensitive_text(exc.user_message))

    raw = str(exc).strip() or type(exc).__name__

    if is_fatal_cuda_error(exc):
        if _exception_chain_has_oom(exc):
            return (
                "OUT_OF_MEMORY",
                "显卡显存不足，请关闭其他占用显存的程序后重试（本地翻译建议 ≥ 8 GB 显存，6 GB 显存可改用在线 API 或仅日文模式）。",
            )
        return (
            "CUDA_ERROR",
            f"GPU 推理引擎运行异常，请检查显卡驱动与显存状态：{redact_sensitive_text(raw)[:240]}",
        )

    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        if status in (401, 403):
            return ("API_AUTH_ERROR", f"API 鉴权失败（HTTP {status}），请检查 API Key 是否有效。")
        if status == 404:
            return (
                "API_ENDPOINT_NOT_FOUND",
                "API 返回 HTTP 404，请检查 Base URL、模型名称及该服务是否支持 /chat/completions 接口。",
            )
        if status == 429:
            return ("API_RATE_LIMITED", "API 触发限流（HTTP 429），请调低并发请求数或稍后重试。")
        detail = extract_http_error_detail(exc, max_chars=240)
        return ("API_HTTP_ERROR", f"API 请求失败（HTTP {status}）：{detail}")

    if isinstance(exc, (httpx.TransportError, httpx.TimeoutException)):
        return (
            "NETWORK_ERROR",
            f"网络连接超时或失败，请检查网络与代理设置：{redact_sensitive_text(raw)[:200]}",
        )

    return ("PIPELINE_ERROR", redact_sensitive_text(raw)[:320])
