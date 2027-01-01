"""Unified proxy connectivity testing and cross-origin-safe remote API model listing."""

from __future__ import annotations

import os
import time
from typing import Any

from core.errors import AppError, redact_sensitive_text, redact_url_credentials
from core.hub import build_sync_http_client
from core.settings import (
    VALID_PROXY_PROTOCOLS,
    ConfigSnapshot,
    build_proxy_url,
    normalize_base_url,
    url_origin,
    validate_proxy_host,
    validate_proxy_port,
)
from llm.transport import fetch_available_models


def test_proxy_connectivity(
    snap: ConfigSnapshot,
    *,
    protocol: str,
    host: str,
    port: str | int,
) -> dict[str, Any]:
    """Validate proxy parameters and test TLS/HTTP reachability to the configured HF endpoint."""
    proto = str(protocol or "http").strip().lower()
    if proto not in VALID_PROXY_PROTOCOLS:
        raise AppError(
            "INVALID_PROXY",
            f"不支持的代理协议：{proto}（允许取值：{', '.join(VALID_PROXY_PROTOCOLS)}）",
        )
    try:
        clean_host = validate_proxy_host(host)
        clean_port = validate_proxy_port(port)
    except ValueError as exc:
        raise AppError("INVALID_PROXY", str(exc)) from exc
    if not clean_host or not clean_port:
        raise AppError("PROXY_NOT_CONFIGURED", "请先完整填写代理地址与端口。")

    probe_snap = snap.with_overrides(
        PROXY_PROTOCOL=proto,
        PROXY_HOST=clean_host,
        PROXY_PORT=clean_port,
    )
    probe_url = probe_snap.hf_endpoint + "/api/whoami-v2"
    proxy_url = build_proxy_url(proto, clean_host, clean_port)

    t0 = time.perf_counter()
    ok = False
    latency_ms: int | None = None
    try:
        with build_sync_http_client(probe_snap, timeout_s=12.0, proxy_override=proxy_url) as client:
            resp = client.get(probe_url)
            # 200 or 401 on /api/whoami-v2 both prove TLS + HTTP reachability to HuggingFace.
            if resp.status_code in (200, 401):
                latency_ms = int((time.perf_counter() - t0) * 1000)
                ok = True
                detail = f"连接成功 ({latency_ms} ms)"
            else:
                detail = f"远端返回 HTTP {resp.status_code}"
    except Exception as exc:
        detail = redact_sensitive_text(redact_url_credentials(str(exc)))[:180]

    safe_target = redact_sensitive_text(redact_url_credentials(probe_url))
    return {
        "ok": ok,
        "protocol": proto,
        "host": clean_host,
        "port": clean_port,
        "proxy": proxy_url,
        "target": safe_target,
        "latency_ms": latency_ms,
        "message": detail,
    }


def list_remote_api_models(
    saved_snap: ConfigSnapshot,
    *,
    overrides: dict[str, Any] | None = None,
    base_url_override: str = "",
    allow_env_key: bool = False,
) -> tuple[str, list[str]]:
    """Fetch remote OpenAI-compatible model IDs while blocking cross-origin reuse of saved API keys."""
    eff_overrides = dict(overrides or {})
    eff_snap = saved_snap.with_overrides(**eff_overrides)
    explicit_key = str(eff_overrides.get("API_KEY") or "").strip()

    raw_base = base_url_override.strip() or eff_snap.raw("OPENAI_COMPATIBILITY_BASE_URL")
    normalized_base = normalize_base_url(raw_base)
    target_origin = url_origin(normalized_base)

    url_overridden = bool(
        base_url_override.strip() or ("OPENAI_COMPATIBILITY_BASE_URL" in eff_overrides)
    )
    orig_origin = url_origin(saved_snap.raw("OPENAI_COMPATIBILITY_BASE_URL"))
    if url_overridden and not explicit_key and (orig_origin is None or target_origin != orig_origin):
        raise AppError(
            "API_KEY_MISSING",
            "目标 API 地址与当前已保存配置来源不同或无法确认同源，为保护 API Key 已拒绝沿用旧凭据，请显式提供目标端点的 API Key。",
        )

    env_blocked = eff_snap.api_key_origin_blocked or eff_snap.api_key_cleared_by_origin_change
    env_key = (
        ""
        if (not allow_env_key or env_blocked or eff_snap.raw("API_KEY").strip())
        else os.getenv("OPENAI_API_KEY", "").strip()
    )
    models = fetch_available_models(
        eff_snap,
        api_key_override=explicit_key or env_key,
        base_url_override=base_url_override,
    )
    safe_base = redact_sensitive_text(redact_url_credentials(normalized_base))
    return (safe_base, models)
