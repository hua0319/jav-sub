"""Cancellable HTTP transports for OpenAI-compatible `/chat/completions` APIs and local `llama-server`."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from typing import Any
from urllib.parse import urlsplit

import httpx

from core.errors import (
    AppError,
    JobCancelledError,
    extract_http_error_detail,
    redact_sensitive_text,
)
from core.hub import build_async_http_client, build_sync_http_client
from core.settings import ConfigSnapshot, normalize_base_url, resolve_api_key

_CONTEXT_OVERFLOW_TOKENS = (
    "context_length_exceeded",
    "maximum context length",
    "context window",
    "too many tokens",
)

_POLICY_REFUSAL_TOKENS = (
    "content_filter",
    "content_policy",
    "cyber_policy",
    "moderation",
    "safety_system",
    "violates our usage",
)


class ResponseTruncatedError(RuntimeError):
    """Raised when an LLM output hits length / context truncation."""

    def __init__(self, message: str, *, context_overflow: bool = False) -> None:
        super().__init__(message)
        self.context_overflow = bool(context_overflow)


def run_async_cancellable(
    coro_factory,
    cancel_event: threading.Event | None = None,
) -> Any:
    """Run an async coroutine while polling `cancel_event` every 80ms."""

    async def _runner():
        task = asyncio.create_task(coro_factory())
        try:
            while not task.done():
                if cancel_event is not None and cancel_event.is_set():
                    task.cancel()
                    try:
                        await task
                    except BaseException:
                        pass
                    raise JobCancelledError("任务已取消")
                await asyncio.sleep(0.08)
            return task.result()
        finally:
            if not task.done():
                task.cancel()

    return asyncio.run(_runner())


def _resolve_openai_endpoint(base_url: str, suffix: str) -> str:
    clean_suffix = suffix.lstrip("/")
    if base_url.endswith(f"/{clean_suffix}"):
        return base_url
    path = (urlsplit(base_url).path or "").strip("/")
    if path:
        return f"{base_url}/{clean_suffix}"
    return f"{base_url}/v1/{clean_suffix}"


def _raise_embedded_api_error(
    api_err: dict[str, Any],
    *,
    extra_secrets: tuple[str, ...] = (),
) -> None:
    raw_msg = api_err.get("message") or api_err.get("detail")
    if isinstance(raw_msg, str) and raw_msg.strip():
        base_msg = raw_msg.strip()
    elif api_err.get("code") is not None:
        base_msg = f"code={api_err.get('code')}"
    else:
        base_msg = "未知服务端错误"
    err_msg = redact_sensitive_text(base_msg, extra_secrets=extra_secrets)[:240]
    lower_err = err_msg.lower()
    if any(tok in lower_err for tok in _POLICY_REFUSAL_TOKENS):
        raise AppError(
            "CONTENT_POLICY_BLOCKED",
            f"API 服务商内容策略拦截了请求：{err_msg[:160]}",
        )
    code = api_err.get("code")
    if isinstance(code, int) and code in (408, 429, 500, 502, 503, 504):
        raise httpx.RemoteProtocolError(f"API 上游临时错误 ({code}): {err_msg}")
    raise AppError("API_HTTP_ERROR", f"API 返回错误：{err_msg}")


def _extract_chat_completion_text(
    data: Any,
    *,
    extra_secrets: tuple[str, ...] = (),
) -> str:
    if not isinstance(data, dict):
        raise ResponseTruncatedError(f"API 返回了非对象 JSON 响应：{type(data).__name__}")
    top_err = data.get("error")
    if isinstance(top_err, dict):
        _raise_embedded_api_error(top_err, extra_secrets=extra_secrets)
    choices = data.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        raise ResponseTruncatedError("API 返回了空 choices")
    first = choices[0]
    choice_err = first.get("error")
    if isinstance(choice_err, dict):
        _raise_embedded_api_error(choice_err, extra_secrets=extra_secrets)
    msg = first.get("message") if isinstance(first.get("message"), dict) else {}
    finish_reason = str(first.get("finish_reason") or "").lower()
    if finish_reason == "length":
        reasoning = msg.get("reasoning_content") or msg.get("reasoning")
        has_reasoning = (isinstance(reasoning, str) and bool(reasoning.strip())) or (
            isinstance(reasoning, list) and bool(reasoning)
        )
        if has_reasoning:
            raise ResponseTruncatedError("API 思考与输出总长度达到上限被截断")
        raise ResponseTruncatedError("API 输出达到长度上限被截断")
    if finish_reason == "content_filter":
        raise AppError(
            "CONTENT_POLICY_BLOCKED",
            "API 服务商内容审查拒绝了本次翻译请求，建议更换无审查模型或使用本地翻译。",
        )

    refusal = msg.get("refusal")
    if isinstance(refusal, str) and refusal.strip():
        raise AppError(
            "CONTENT_POLICY_BLOCKED",
            f"API 服务商内容审查拒绝了本次翻译请求：{refusal.strip()[:160]}",
        )

    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "refusal":
                raise AppError(
                    "CONTENT_POLICY_BLOCKED",
                    f"API 服务商内容审查拒绝了本次翻译请求：{str(block.get('refusal') or '')[:160]}",
                )
            txt = block.get("text")
            if isinstance(txt, str) and txt:
                parts.append(txt)
        return "".join(parts)
    return ""


def call_openai_chat(
    messages: list[dict[str, str]],
    *,
    snapshot: ConfigSnapshot,
    cancel_event: threading.Event | None = None,
) -> str:
    api_key = resolve_api_key(snapshot, allow_env_fallback=True)

    base_url = normalize_base_url(snapshot.raw("OPENAI_COMPATIBILITY_BASE_URL"))
    endpoint = _resolve_openai_endpoint(base_url, "chat/completions")
    model = snapshot.raw("LLM_MODEL_NAME").strip()
    if not model:
        raise AppError("MODEL_NAME_MISSING", "尚未选择 API 翻译模型，请在「翻译设置」中获取并保存模型。")

    body: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": m["role"], "content": m["content"]}
            for m in messages
        ],
    }

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    async def _send_once() -> str:
        async with build_async_http_client(
            snapshot,
            timeout_s=240.0,
            extra_headers=headers,
            use_proxy=True,
        ) as client:
            resp = await client.post(endpoint, json=body)
            if resp.status_code >= 400:
                err_text = resp.text[:600]
                lower_err = err_text.lower()
                if any(tok in lower_err for tok in _POLICY_REFUSAL_TOKENS):
                    raise AppError(
                        "CONTENT_POLICY_BLOCKED",
                        f"API 服务商内容策略拦截了请求（HTTP {resp.status_code}），建议更换无审查模型或使用本地翻译。",
                    )
                if resp.status_code == 400 and any(tok in lower_err for tok in _CONTEXT_OVERFLOW_TOKENS):
                    raise ResponseTruncatedError("API 请求超出模型上下文窗口", context_overflow=True)
                resp.raise_for_status()
            return _extract_chat_completion_text(resp.json(), extra_secrets=(api_key,))

    last_exc: Exception | None = None
    for attempt in range(3):
        try:
            return run_async_cancellable(_send_once, cancel_event)
        except (JobCancelledError, AppError, ResponseTruncatedError):
            raise
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code not in (408, 429, 500, 502, 503, 504) or attempt == 2:
                raise
            last_exc = exc
        except (httpx.TransportError, json.JSONDecodeError) as exc:
            if attempt == 2:
                raise
            last_exc = exc
        delay_s = 1.5 * (attempt + 1)
        if cancel_event is not None:
            if cancel_event.wait(timeout=delay_s):
                raise JobCancelledError("任务已取消")
        else:
            time.sleep(delay_s)
    assert last_exc is not None
    raise last_exc


def call_llamacpp_chat(
    base_url: str,
    messages: list[dict[str, str]],
    *,
    grammar: str = "",
    max_tokens: int,
    temperature: float = 0.7,
    repeat_penalty: float = 1.05,
    cancel_event: threading.Event | None = None,
    on_cancelled: Any = None,
) -> str:
    payload: dict[str, Any] = {
        "model": "hy-mt3-7b",
        "messages": messages,
        "temperature": float(temperature),
        "top_p": 0.6,
        "top_k": 20,
        "repeat_penalty": float(repeat_penalty),
        "max_tokens": max(64, int(max_tokens)),
    }
    if grammar:
        payload["grammar"] = grammar

    async def _post() -> str:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(300.0, connect=10.0),
            trust_env=False,
        ) as client:
            resp = await client.post(f"{base_url}/v1/chat/completions", json=payload)
            if resp.status_code == 400 and "exceed" in resp.text.lower():
                raise ResponseTruncatedError("本地翻译批次超出单槽上下文窗口")
            resp.raise_for_status()
            data = resp.json()
            choices = data.get("choices") or []
            if not choices:
                raise ResponseTruncatedError("本地 llama-server 返回了空 choices")
            first = choices[0]
            if first.get("finish_reason") == "length":
                raise ResponseTruncatedError("本地 llama-server 输出达到长度上限被截断")
            content = (first.get("message") or {}).get("content")
            return str(content or "")

    try:
        return run_async_cancellable(_post, cancel_event)
    except JobCancelledError:
        if on_cancelled is not None:
            on_cancelled()
        raise


def fetch_available_models(
    snapshot: ConfigSnapshot,
    *,
    api_key_override: str = "",
    base_url_override: str = "",
) -> list[str]:
    api_key = resolve_api_key(
        snapshot,
        allow_env_fallback=False,
        explicit_key=api_key_override,
        base_url_override=base_url_override,
    )
    raw_base = base_url_override.strip() or snapshot.raw("OPENAI_COMPATIBILITY_BASE_URL")
    base_url = normalize_base_url(raw_base)
    models_base = (
        base_url[: -len("/chat/completions")]
        if base_url.endswith("/chat/completions")
        else base_url
    )
    models_url = _resolve_openai_endpoint(models_base, "models")

    try:
        with build_sync_http_client(snapshot, timeout_s=20.0) as client:
            resp = client.get(
                models_url,
                headers={"Authorization": f"Bearer {api_key}"},
            )
            resp.raise_for_status()
            data = resp.json()
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        if status in (401, 403):
            raise AppError(
                "MODELS_FETCH_FAILED",
                f"拉取模型列表失败（HTTP {status}）：API 鉴权失败，请检查 API Key 是否有效。",
            ) from exc
        detail = extract_http_error_detail(exc)
        raise AppError(
            "MODELS_FETCH_FAILED",
            f"拉取模型列表失败（HTTP {status}）：{detail}",
        ) from exc
    except Exception as exc:
        safe_msg = redact_sensitive_text(str(exc), extra_secrets=(api_key,))
        raise AppError("MODELS_FETCH_FAILED", f"拉取模型列表失败：{safe_msg}") from exc

    raw_list = data.get("data") if isinstance(data, dict) else None
    if not isinstance(raw_list, list):
        raise AppError("MODELS_INVALID_RESPONSE", "服务端返回的模型列表格式无效")
    models = sorted(
        {
            str(item.get("id") or "").strip()
            for item in raw_list
            if isinstance(item, dict) and str(item.get("id") or "").strip()
        }
    )
    return models
